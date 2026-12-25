"""Metadata-only FASTQ input inspection over ``os.stat`` and ``ObjectStorePort.head`` (ADR 0002)."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from pathlib import Path

from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import FastqInput, split_s3_uri
from traceome.domain.ports import ObjectStorePort

_GZIP_SUFFIXES = (".gz", ".bgz")


def _media_type(location: str) -> str:
    return "application/gzip" if location.endswith(_GZIP_SUFFIXES) else "text/plain"


def inspect_fastq_input(
    location: str,
    storage: ObjectStorePort | None = None,
    *,
    stat_provider: Callable[[str], os.stat_result] = os.stat,
) -> FastqInput:
    """Observe the identity of a local path or ``s3://bucket/key`` FASTQ without reading bytes."""
    cleaned = location.strip()
    if cleaned.startswith("s3://"):
        try:
            bucket, key = split_s3_uri(cleaned)
        except ValueError:
            raise ProviderError("rejected", "fastq_input_uri_invalid") from None
        if storage is None:
            raise ProviderError("rejected", "fastq_input_storage_unavailable")
        head = storage.head(bucket, key)
        if head is None:
            raise ProviderError("rejected", "fastq_input_missing", {"location": cleaned})
        if head.byte_count <= 0:
            raise ProviderError("rejected", "fastq_input_empty", {"location": cleaned})
        return FastqInput(
            location=cleaned,
            byte_count=head.byte_count,
            crc32c=head.full_crc32c or head.crc32c,
            etag=head.etag,
            media_type=_media_type(key),
        )
    if "://" in cleaned:
        raise ProviderError("rejected", "fastq_input_scheme_unsupported")
    real = str(Path(cleaned).expanduser().resolve())
    try:
        observed = stat_provider(real)
    except (FileNotFoundError, NotADirectoryError):
        raise ProviderError("rejected", "fastq_input_missing", {"location": cleaned}) from None
    except OSError as exc:
        raise ProviderError(
            "rejected",
            "fastq_input_unreadable",
            {"location": cleaned, "error_type": type(exc).__name__},
        ) from None
    if not stat.S_ISREG(observed.st_mode):
        raise ProviderError("rejected", "fastq_input_not_regular", {"location": cleaned})
    if observed.st_size <= 0:
        raise ProviderError("rejected", "fastq_input_empty", {"location": cleaned})
    return FastqInput(
        location=real,
        byte_count=observed.st_size,
        mtime_ns=observed.st_mtime_ns,
        media_type=_media_type(real),
    )
