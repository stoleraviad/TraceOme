"""Persist local bytes atomically and supply canonical UTC timestamps."""

import contextlib
import fcntl
import hashlib
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from traceome.domain.contracts import ARTIFACT_IO_POLICY
from traceome.engine.errors import JourneyChanged


def fsync_directory(directory: Path) -> None:
    """Sync ``directory``'s entries so a newly linked or created name survives a crash."""
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def read_published(path: Path, *, journal: bool = False) -> bytes:
    """Read exact bytes of a published file, refusing symbolic links (``O_NOFOLLOW``)."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        if journal:
            fcntl.flock(descriptor, fcntl.LOCK_SH)
        return stream.read()


def verify_published_sha256(
    path: Path,
    expected_sha256: str,
    expected_byte_count: int,
    *,
    chunk_bytes: int = ARTIFACT_IO_POLICY.copy_chunk_bytes,
) -> None:
    """Stream-verify a published file's byte count and SHA-256 in O(1) RAM (refusing symlinks)."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        if os.fstat(stream.fileno()).st_size != expected_byte_count:
            raise ValueError("referenced artifact byte count does not match")
        hasher = hashlib.sha256()
        total = 0
        while True:
            chunk = stream.read(chunk_bytes)
            if not chunk:
                break
            total += len(chunk)
            hasher.update(chunk)
        if total != expected_byte_count or hasher.hexdigest() != expected_sha256:
            raise ValueError("referenced artifact digest or byte count does not match")


def publish_once(
    path: Path,
    content: bytes,
    *,
    mode: int | None = None,
    reuse_equal: bool = False,
) -> None:
    """Atomically publish ``content`` at ``path`` without replacing any existing file."""
    path = Path(path)
    descriptor, stage = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    linked = False
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if stream.write(content) != len(content):
                raise OSError("short write")
            stream.flush()
            os.fsync(stream.fileno())
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
        try:
            os.link(stage, path)
        except FileExistsError:
            if reuse_equal and read_published(path) == content:
                return
            raise
        linked = True
        os.unlink(stage)
        fsync_directory(path.parent)
    except BaseException:
        if linked:
            with contextlib.suppress(OSError):
                os.unlink(path)
                fsync_directory(path.parent)
        raise
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(stage)


def append_durable(path: Path, content: bytes, *, expected_bytes: int | None = None) -> None:
    """Durably append exact bytes to ``path``, syncing parent directory on initial creation."""
    path = Path(path)
    created = not path.exists()
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o644)
    with os.fdopen(descriptor, "ab") as stream:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if expected_bytes is not None and os.fstat(descriptor).st_size != expected_bytes:
            raise JourneyChanged("The Journey changed before append")
        if stream.write(content) != len(content):
            raise OSError("short journal write")
        stream.flush()
        os.fsync(stream.fileno())
    if created:
        fsync_directory(path.parent)


def retain_immutable(path: Path, content: bytes) -> None:
    """Retain exact content once; an existing path must hold identical bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        publish_once(path, content, reuse_equal=True)
    except FileExistsError as error:
        raise ValueError("immutable content changed") from error


def retain_immutable_file(
    source_path: Path,
    artifacts_dir: Path,
    *,
    chunk_bytes: int = ARTIFACT_IO_POLICY.copy_chunk_bytes,
) -> tuple[str, int]:
    """Stream-copy ``source_path`` into ``artifacts_dir/<sha256>`` in O(1) RAM (no symlinks).

    Returns ``(sha256_hex, byte_count)`` after fsyncing and atomically linking into place.
    """
    source_path = Path(source_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    src_fd = os.open(source_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    stage_fd, stage_name = tempfile.mkstemp(prefix=".stream-", dir=artifacts_dir)
    stage_path = Path(stage_name)
    hasher = hashlib.sha256()
    total = 0
    linked = False
    final_path: Path | None = None
    try:
        with os.fdopen(src_fd, "rb") as src_stream, os.fdopen(stage_fd, "wb") as dst_stream:
            while True:
                chunk = src_stream.read(chunk_bytes)
                if not chunk:
                    break
                hasher.update(chunk)
                total += len(chunk)
                if dst_stream.write(chunk) != len(chunk):
                    raise OSError("short write")
            dst_stream.flush()
            os.fsync(dst_stream.fileno())
        digest = hasher.hexdigest()
        final_path = artifacts_dir / digest
        try:
            os.link(stage_path, final_path)
        except FileExistsError:
            verify_published_sha256(final_path, digest, total, chunk_bytes=chunk_bytes)
            return digest, total
        linked = True
        os.unlink(stage_path)
        fsync_directory(artifacts_dir)
        return digest, total
    except BaseException:
        if linked and final_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(final_path)
                fsync_directory(artifacts_dir)
        raise
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(stage_path)


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def utc_text(moment: datetime | None = None) -> str:
    """Format ``moment`` (or now) as canonical ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    moment = utc_now() if moment is None else moment
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("a recorded moment must carry its timezone")
    return moment.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
