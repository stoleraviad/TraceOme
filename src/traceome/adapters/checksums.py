"""Hardware CRC32C and ``O_NOFOLLOW`` local-file checksumming shared across adapters."""

from __future__ import annotations

import base64
import hashlib
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass

import crc32c as _crc32c  # type: ignore[import-untyped]

from traceome.adapters.policies import ARTIFACT_IO_POLICY
from traceome.domain.contracts import crc32c_base64
from traceome.domain.faults import ProviderError


def crc32c_update(crc: int, data: bytes) -> int:
    """Update a running hardware-accelerated Castagnoli CRC32C value with ``data``."""
    return int(_crc32c.crc32c(data, crc))


def crc32c_raw(data: bytes) -> bytes:
    """Return the 4-byte big-endian Castagnoli CRC32C digest of ``data``."""
    return struct.pack(">I", crc32c_update(0, data))


def crc32c_composite_base64(part_raw_digests: Sequence[bytes]) -> str:
    """Compute the exact AWS/Nebius S3 composite multipart CRC32C (``<b64>-<N>``)."""
    if not part_raw_digests:
        raise ValueError("composite CRC32C requires at least one part digest")
    combined_raw = crc32c_raw(b"".join(part_raw_digests))
    return f"{base64.b64encode(combined_raw).decode('ascii')}-{len(part_raw_digests)}"


@dataclass(frozen=True, slots=True)
class LocalFileFingerprint:
    """Observed identity and per-part CRC32C digests for one local file."""

    size: int
    dev: int
    ino: int
    mtime_ns: int
    whole_crc32c: str
    composite_crc32c: str | None
    part_crc32c_b64s: tuple[str, ...]
    sha256: str | None


def hash_local_file(
    path: str,
    *,
    compute_sha256: bool = True,
    compute_crc32c: bool = True,
    chunk_bytes: int = ARTIFACT_IO_POLICY.copy_chunk_bytes,
) -> tuple[int, str | None, str | None]:
    """Stream one local file and return ``(byte_count, sha256_hex, crc32c_b64)``."""
    size = 0
    crc = 0
    digest = hashlib.sha256() if compute_sha256 else None
    with open(path, "rb") as stream:
        while chunk := stream.read(chunk_bytes):
            size += len(chunk)
            if digest is not None:
                digest.update(chunk)
            if compute_crc32c:
                crc = crc32c_update(crc, chunk)
    sha = digest.hexdigest() if digest is not None else None
    crc_b64 = base64.b64encode(struct.pack(">I", crc)).decode("ascii") if compute_crc32c else None
    return size, sha, crc_b64


def fingerprint_local_file(
    path: str,
    *,
    multipart_threshold: int,
    part_size: int,
    compute_sha256: bool,
) -> LocalFileFingerprint:
    """Open ``path`` with ``O_NOFOLLOW`` and compute whole + per-part CRC32C digests."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ProviderError(
            "rejected",
            "local_source_unreadable",
            {"error_type": type(exc).__name__},
        ) from None
    st = os.fstat(fd)
    size = 0
    whole_crc = 0
    sha = hashlib.sha256() if compute_sha256 else None
    part_raw_digests: list[bytes] = []
    part_b64s: list[str] = []
    current_part_crc = 0
    current_part_len = 0
    with os.fdopen(fd, "rb") as handle:
        while True:
            to_read = min(ARTIFACT_IO_POLICY.copy_chunk_bytes, part_size - current_part_len)
            chunk = handle.read(to_read)
            if not chunk:
                break
            size += len(chunk)
            whole_crc = crc32c_update(whole_crc, chunk)
            current_part_crc = crc32c_update(current_part_crc, chunk)
            current_part_len += len(chunk)
            if sha is not None:
                sha.update(chunk)
            if current_part_len == part_size:
                raw = struct.pack(">I", current_part_crc)
                part_raw_digests.append(raw)
                part_b64s.append(base64.b64encode(raw).decode("ascii"))
                current_part_crc = 0
                current_part_len = 0
    if current_part_len > 0:
        raw = struct.pack(">I", current_part_crc)
        part_raw_digests.append(raw)
        part_b64s.append(base64.b64encode(raw).decode("ascii"))

    whole_b64 = base64.b64encode(struct.pack(">I", whole_crc)).decode("ascii")
    composite = (
        crc32c_composite_base64(part_raw_digests)
        if size > multipart_threshold and part_raw_digests
        else None
    )
    return LocalFileFingerprint(
        size=size,
        dev=st.st_dev,
        ino=st.st_ino,
        mtime_ns=st.st_mtime_ns,
        whole_crc32c=whole_b64,
        composite_crc32c=composite,
        part_crc32c_b64s=tuple(part_b64s),
        sha256=sha.hexdigest() if sha is not None else None,
    )


def read_verified_file_bytes(path: str, fp: LocalFileFingerprint) -> bytes:
    """Read ``path`` with ``O_NOFOLLOW`` and confirm identity + CRC32C still match ``fp``."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as handle:
        st = os.fstat(handle.fileno())
        if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != (
            fp.dev,
            fp.ino,
            fp.size,
            fp.mtime_ns,
        ):
            raise ProviderError("semantic", "local_source_modified_during_upload")
        data = handle.read()
    if len(data) != fp.size or crc32c_base64(data) != fp.whole_crc32c:
        raise ProviderError("semantic", "local_source_modified_during_upload")
    return data
