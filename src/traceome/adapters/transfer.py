"""Stream public downloads to a temporary file and verify each transfer before replacement."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import httpx

from traceome.adapters.http import ALLOWED_HOSTS, AllowedHost, validate_allowed_url
from traceome.adapters.policies import WORKER_TRANSFER_POLICY
from traceome.adapters.retry import call_with_retries, raise_for_retryable_status
from traceome.domain.faults import FailurePolicy, ProviderCode, ProviderError

DEFAULT_RANGE_CHUNK_BYTES = WORKER_TRANSFER_POLICY.range_chunk_bytes
DEFAULT_STREAM_READ_BYTES = WORKER_TRANSFER_POLICY.stream_read_bytes
DEFAULT_TRANSFER_FAILURE_POLICY = WORKER_TRANSFER_POLICY.failure_policy


@dataclass(frozen=True, slots=True)
class TransferReceipt:
    """Verified download from one public mirror."""

    url: str
    local_path: str
    byte_count: int
    md5: str
    used_ranges: bool = False


def fetch_verified_file(
    urls: tuple[str, ...],
    destination: Path,
    *,
    expected_byte_count: int | None = None,
    expected_md5: str | None = None,
    range_chunk_bytes: int = DEFAULT_RANGE_CHUNK_BYTES,
    timeout_seconds: float = WORKER_TRANSFER_POLICY.timeout_seconds,
    failure_policy: FailurePolicy = DEFAULT_TRANSFER_FAILURE_POLICY,
    allowed_hosts: Mapping[str, AllowedHost] = ALLOWED_HOSTS,
    http_transport: httpx.BaseTransport | None = None,
    user_agent: str = WORKER_TRANSFER_POLICY.user_agent,
    sleep: Callable[[float], None] = time.sleep,
) -> TransferReceipt:
    """Try each public mirror in order. Publish only a complete, verified transfer."""
    if range_chunk_bytes <= 0:
        raise ValueError("range_chunk_bytes must be positive")
    if not urls:
        raise ProviderError("rejected", "empty_transfer_urls")
    if destination.is_symlink():
        raise ProviderError("rejected", "transfer_destination_symlink_forbidden")
    for url in urls:
        validate_allowed_url(url, allowed_hosts=allowed_hosts)

    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: ProviderError | None = None

    with httpx.Client(
        follow_redirects=False,
        transport=http_transport,
        headers={"User-Agent": user_agent, "Accept-Encoding": "identity"},
    ) as client:
        for url in urls:
            try:
                return _pull_from_one_mirror(
                    client,
                    url,
                    destination,
                    expected_byte_count=expected_byte_count,
                    expected_md5=expected_md5,
                    range_chunk_bytes=range_chunk_bytes,
                    timeout_seconds=timeout_seconds,
                    failure_policy=failure_policy,
                    sleep=sleep,
                )
            except ProviderError as exc:
                last_error = exc
                continue

    assert last_error is not None
    raise last_error


def _check_http_response(resp: httpx.Response, *, unavailable_detail: str) -> None:
    if 300 <= resp.status_code < 400:
        raise ProviderError("rejected", "http_redirect_refused", {"status": resp.status_code})
    raise_for_retryable_status(resp, unavailable_detail)


def _retry_transport[T](
    action: Callable[[], T],
    *,
    error_prefix: str,
    failure_policy: FailurePolicy,
    sleep: Callable[[float], None],
) -> T:
    def attempt_once(_attempt: int) -> T:
        try:
            return action()
        except (httpx.RequestError, httpx.StreamError) as exc:
            raise ProviderError(
                "transient", f"{error_prefix}: {type(exc).__name__}", source_down=True
            ) from None

    return call_with_retries(attempt_once, policy=failure_policy, sleep=sleep)


def _pull_from_one_mirror(
    client: httpx.Client,
    url: str,
    destination: Path,
    *,
    expected_byte_count: int | None,
    expected_md5: str | None,
    range_chunk_bytes: int,
    timeout_seconds: float,
    failure_policy: FailurePolicy,
    sleep: Callable[[float], None],
) -> TransferReceipt:
    total_size, supports_ranges, etag = _probe_mirror(
        client,
        url,
        timeout_seconds=timeout_seconds,
        failure_policy=failure_policy,
        sleep=sleep,
    )
    if (
        expected_byte_count is not None
        and total_size is not None
        and total_size != expected_byte_count
    ):
        raise ProviderError(
            "semantic",
            "transfer_source_size_drifted",
            {"expected": expected_byte_count, "actual": total_size},
        )

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".part",
        dir=str(destination.parent),
    )
    tmp_path = Path(tmp_name)
    if etag and etag.startswith("W/"):
        etag = None
    used_ranges = bool(
        supports_ranges
        and (etag or expected_md5)
        and total_size is not None
        and total_size > range_chunk_bytes
    )
    try:
        actual_md5 = ""
        written = 0
        with os.fdopen(fd, "wb") as out:
            if used_ranges and total_size is not None:
                md5_hasher = hashlib.md5()
                offset = 0
                while offset < total_size:
                    end = min(offset + range_chunk_bytes - 1, total_size - 1)
                    chunk = _fetch_range_chunk(
                        client,
                        url,
                        total=total_size,
                        start=offset,
                        end=end,
                        etag=etag,
                        timeout_seconds=timeout_seconds,
                        failure_policy=failure_policy,
                        sleep=sleep,
                    )
                    out.write(chunk)
                    md5_hasher.update(chunk)
                    written += len(chunk)
                    offset = end + 1
                actual_md5 = md5_hasher.hexdigest()
            else:
                written, actual_md5 = _stream_full_get(
                    client,
                    url,
                    out=out,
                    expected_byte_count=expected_byte_count
                    if expected_byte_count is not None
                    else total_size,
                    timeout_seconds=timeout_seconds,
                    failure_policy=failure_policy,
                    sleep=sleep,
                )
            out.flush()
            os.fsync(out.fileno())

        expected_byte_count = expected_byte_count if expected_byte_count is not None else total_size
        if expected_byte_count is not None and written != expected_byte_count:
            raise ProviderError(
                "semantic",
                "transfer_source_size_drifted",
                {"expected": expected_byte_count, "actual": written},
            )
        if expected_md5 is not None and actual_md5 != expected_md5.lower():
            raise ProviderError(
                "semantic",
                ProviderCode.TRANSFER_SOURCE_MD5_DRIFTED,
                {"expected": expected_md5.lower(), "actual": actual_md5},
            )
        os.replace(tmp_path, destination)
        return TransferReceipt(
            url=url,
            local_path=str(destination),
            byte_count=written,
            md5=actual_md5,
            used_ranges=used_ranges,
        )
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _probe_mirror(
    client: httpx.Client,
    url: str,
    *,
    timeout_seconds: float,
    failure_policy: FailurePolicy,
    sleep: Callable[[float], None],
) -> tuple[int | None, bool, str | None]:
    def probe() -> tuple[int | None, bool, str | None]:
        resp = client.head(url, timeout=timeout_seconds)
        _check_http_response(resp, unavailable_detail="transfer_mirror_unavailable")
        if resp.status_code == 405:
            return None, False, None
        if not (200 <= resp.status_code < 300):
            raise ProviderError(
                "rejected",
                f"transfer_http_status_{resp.status_code}",
                {"status": resp.status_code},
            )
        raw_len = resp.headers.get("content-length")
        size = int(raw_len) if raw_len is not None and raw_len.isdigit() else None
        accept_ranges = (resp.headers.get("accept-ranges") or "").lower() == "bytes"
        return size, accept_ranges, resp.headers.get("etag")

    return _retry_transport(
        probe, error_prefix="transfer_head_error", failure_policy=failure_policy, sleep=sleep
    )


def _iter_raw_chunks(resp: httpx.Response, chunk_size: int) -> Iterator[bytes]:
    if resp.is_stream_consumed:
        if resp.content:
            yield resp.content
        return
    yield from resp.iter_raw(chunk_size=chunk_size)


def _fetch_range_chunk(
    client: httpx.Client,
    url: str,
    *,
    total: int,
    start: int,
    end: int,
    etag: str | None,
    timeout_seconds: float,
    failure_policy: FailurePolicy,
    sleep: Callable[[float], None],
) -> bytes:
    expected_len = end - start + 1
    req_headers: dict[str, str] = {
        "Range": f"bytes={start}-{end}",
        "Accept-Encoding": "identity",
    }
    if etag:
        req_headers["If-Range"] = etag

    def fetch() -> bytes:
        with client.stream("GET", url, headers=req_headers, timeout=timeout_seconds) as resp:
            _check_http_response(resp, unavailable_detail="transfer_range_unavailable")
            if resp.status_code != 206:
                raise ProviderError(
                    "semantic",
                    f"transfer_range_unexpected_status_{resp.status_code}",
                    {"status": resp.status_code},
                )
            if resp.headers.get("Content-Range", "").lower() != f"bytes {start}-{end}/{total}":
                raise ProviderError("semantic", "transfer_range_position_mismatch")
            if etag and resp.headers.get("ETag") != etag:
                raise ProviderError("semantic", "transfer_range_version_mismatch")
            if resp.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise ProviderError("semantic", "transfer_range_encoding_mismatch")
            buf = bytearray()
            for part in _iter_raw_chunks(resp, DEFAULT_STREAM_READ_BYTES):
                buf.extend(part)
                if len(buf) > expected_len:
                    raise ProviderError(
                        "semantic",
                        "transfer_range_length_mismatch",
                        {"expected": expected_len, "actual": len(buf)},
                    )
            if len(buf) != expected_len:
                raise ProviderError(
                    "semantic",
                    "transfer_range_length_mismatch",
                    {"expected": expected_len, "actual": len(buf)},
                )
            return bytes(buf)

    return _retry_transport(
        fetch, error_prefix="transfer_range_error", failure_policy=failure_policy, sleep=sleep
    )


def _stream_full_get(
    client: httpx.Client,
    url: str,
    *,
    out: BinaryIO,
    expected_byte_count: int | None,
    timeout_seconds: float,
    failure_policy: FailurePolicy,
    sleep: Callable[[float], None],
) -> tuple[int, str]:
    def fetch() -> tuple[int, str]:
        out.seek(0)
        out.truncate(0)
        attempt_md5 = hashlib.md5()
        written = 0
        with client.stream(
            "GET", url, headers={"Accept-Encoding": "identity"}, timeout=timeout_seconds
        ) as resp:
            _check_http_response(resp, unavailable_detail="transfer_stream_unavailable")
            if resp.status_code != 200 or resp.headers.get("Content-Range"):
                raise ProviderError(
                    "rejected",
                    f"transfer_http_status_{resp.status_code}",
                    {"status": resp.status_code},
                )
            for chunk in _iter_raw_chunks(resp, DEFAULT_STREAM_READ_BYTES):
                written += len(chunk)
                if expected_byte_count is not None and written > expected_byte_count:
                    raise ProviderError(
                        "semantic",
                        "transfer_source_size_drifted",
                        {"expected": expected_byte_count, "actual": written},
                    )
                out.write(chunk)
                attempt_md5.update(chunk)
        return written, attempt_md5.hexdigest()

    return _retry_transport(
        fetch, error_prefix="transfer_stream_error", failure_policy=failure_policy, sleep=sleep
    )
