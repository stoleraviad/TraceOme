"""Nebius S3 ``ObjectStorePort`` adapter with hardware CRC32C and write-once safety."""

from __future__ import annotations

import base64
import os
import struct
import time
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import boto3  # type: ignore[import-untyped]
from botocore.config import Config  # type: ignore[import-untyped]
from botocore.exceptions import BotoCoreError, ClientError  # type: ignore[import-untyped]

from traceome.adapters.checksums import (
    LocalFileFingerprint,
    crc32c_composite_base64,
    crc32c_raw,
    crc32c_update,
    fingerprint_local_file,
    read_verified_file_bytes,
)
from traceome.adapters.nebius.buckets import (
    MPU_LIFECYCLE_RULE_ID,
    STAGED_INPUT_EXPIRY_RULE_ID,
    desired_lifecycle_rules,
)
from traceome.adapters.nebius.buckets import ensure_bucket as _ensure_bucket
from traceome.adapters.nebius.cli import S3_ADDRESSING_STYLE, NebiusCli, NebiusConfig
from traceome.adapters.policies import ARTIFACT_IO_POLICY, S3_POLICY, S3Policy
from traceome.adapters.retry import call_with_retries
from traceome.domain.contracts import crc32c_base64, sha256_bytes
from traceome.domain.faults import HTTP_STATUS_FAULTS, ProviderCode, ProviderError
from traceome.domain.ports import BucketReceipt, ObjectReceipt
from traceome.observability import traced_span

_S3_MAX_PARTS = 10_000
_CONFLICT_CODES = frozenset({"PreconditionFailed", "KeyAlreadyExists", "412"})
_NOT_FOUND_CODES = frozenset({"404", "NoSuchKey", "NotFound"})
_ACCESS_CODES = frozenset({"403", "AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch"})

__all__ = [
    "MPU_LIFECYCLE_RULE_ID",
    "NebiusObjectStore",
    "S3Requests",
    "STAGED_INPUT_EXPIRY_RULE_ID",
    "crc32c_base64",
    "crc32c_composite_base64",
    "crc32c_raw",
    "crc32c_update",
    "create_nebius_s3_client",
]


def create_nebius_s3_client(config: NebiusConfig) -> Any:
    """Construct a configured ``boto3`` S3 client targeting Nebius Object Storage."""
    return boto3.client(
        "s3",
        endpoint_url=config.s3_endpoint_url,
        region_name=config.region,
        aws_access_key_id=config.s3_access_key_id,
        aws_secret_access_key=config.s3_secret_value(),
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": S3_ADDRESSING_STYLE},
            retries={"total_max_attempts": 1},
        ),
    )


def _with_body(resp: Mapping[str, Any]) -> dict[str, Any]:
    """A ``get_object`` response with its body read, so the transfer happens inside the call's
    retries and span (ADR 0007), not after the span already said ``ok``."""
    return {**resp, "Body": bytes(resp["Body"].read())}


class S3Requests:
    """Retry and observe individual requests without granting a storage operation."""

    def __init__(
        self,
        *,
        config: NebiusConfig,
        s3_client: Any | None = None,
        policy: S3Policy = S3_POLICY,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._s3 = s3_client if s3_client is not None else create_nebius_s3_client(config)
        self._owns_client = s3_client is None
        self._policy = policy
        self._sleep = sleep

    def close(self) -> None:
        if self._owns_client:
            self._owns_client = False
            self._s3.close()

    def _call_s3(
        self,
        operation: str,
        fn: Callable[[], Any],
        *,
        bucket: str,
        key: str | None = None,
        sent: int | None = None,
        expected_missing: bool = False,
    ) -> Any:
        """Export the operation, byte counts and outcome without resource names."""
        with traced_span(
            "traceome.adapters.nebius.s3",
            **{
                "s3.operation": operation,
                "s3.bytes_sent": sent,
            },
        ) as span:
            try:
                resp = self._call_s3_retrying(operation, fn)
            except ProviderError as exc:
                span.set(**{"s3.outcome": exc.detail or exc.fault_class})
                if expected_missing and exc.code == ProviderCode.OBJECT_MISSING:
                    span.set(**{"traceome.probe": "miss"})
                    return None
                raise
            body = resp.get("Body") if isinstance(resp, Mapping) else None
            span.set(
                **{
                    "s3.outcome": "ok",
                    "s3.bytes_received": len(body) if isinstance(body, bytes) else None,
                }
            )
            return resp

    def _call_s3_retrying(self, operation: str, fn: Callable[[], Any]) -> Any:
        def attempt_once(_attempt: int) -> Any:
            try:
                return fn()
            except ClientError as exc:
                error_info = exc.response.get("Error", {})
                code = str(error_info.get("Code") or "")
                status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code == "NoSuchBucket":
                    raise ProviderError(
                        "rejected", "bucket_missing", {"operation": operation}
                    ) from None
                if code == "NoSuchUpload":
                    raise ProviderError(
                        "rejected", ProviderCode.UPLOAD_NOT_FOUND, {"operation": operation}
                    ) from None
                if code in _NOT_FOUND_CODES or status == 404:
                    raise ProviderError(
                        "rejected", ProviderCode.OBJECT_MISSING, {"operation": operation}
                    ) from None
                if code in _CONFLICT_CODES or status == 412:
                    raise ProviderError(
                        "rejected", ProviderCode.OBJECT_CONTENT_CONFLICT, {"operation": operation}
                    ) from None
                if code in _ACCESS_CODES or status == 403:
                    raise ProviderError(
                        "rejected", "storage_access_refused", {"operation": operation}
                    ) from None
                fault = HTTP_STATUS_FAULTS.get(status) if isinstance(status, int) else None
                if fault is not None:
                    raise ProviderError(
                        "transient",
                        "storage_transfer_incomplete",
                        {"operation": operation, "status": status},
                        source_down=True,
                        fault=fault,
                    ) from None
                raise ProviderError(
                    "rejected",
                    "storage_request_rejected",
                    {"operation": operation, "code": code},
                ) from None
            except BotoCoreError as exc:
                raise ProviderError(
                    "transient",
                    "storage_transport_error",
                    {"operation": operation, "error_type": type(exc).__name__},
                    source_down=True,
                ) from None

        return call_with_retries(
            attempt_once, policy=self._policy.failure_policy, sleep=self._sleep
        )

    def _list_pages(self, bucket: str, prefix: str, **options: str) -> Iterator[Mapping[str, Any]]:
        seen: set[str] = set()
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix, **options}
            if token is not None:
                kwargs["ContinuationToken"] = token
            resp = self._call_s3(
                "list_objects_v2",
                lambda kw=kwargs: self._s3.list_objects_v2(**kw),
                bucket=bucket,
                key=prefix,
            )
            if not isinstance(resp, Mapping) or not isinstance(resp.get("IsTruncated"), bool):
                raise ProviderError("semantic", "invalid_continuation", {"bucket": bucket})
            if not resp["IsTruncated"]:
                if "NextContinuationToken" in resp:
                    raise ProviderError("semantic", "invalid_continuation", {"bucket": bucket})
                yield resp
                return
            token = resp.get("NextContinuationToken")
            if not isinstance(token, str) or not token or token != token.strip() or token in seen:
                raise ProviderError("semantic", "invalid_continuation", {"bucket": bucket})
            seen.add(token)
            yield resp


class NebiusObjectStore(S3Requests):
    """Write-once object transfers and bucket setup for live runs."""

    def __init__(
        self,
        *,
        config: NebiusConfig,
        s3_client: Any | None = None,
        cli: NebiusCli | None = None,
        policy: S3Policy = S3_POLICY,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(config=config, s3_client=s3_client, policy=policy, sleep=sleep)
        self._cli = cli or NebiusCli(config)

    def ensure_bucket(self, name: str) -> BucketReceipt:
        """Look up ``name`` and reuse if active, or create once + ensure MPU lifecycle (ADR 0017)."""
        return _ensure_bucket(
            name,
            cli=self._cli,
            config=self._config,
            policy=self._policy,
            ensure_lifecycle=self._ensure_lifecycle_rules,
        )

    def head(self, bucket: str, key: str) -> ObjectReceipt | None:
        """Return object metadata and checksums, or ``None`` if the object is absent."""
        resp = self._call_s3(
            "head_object",
            lambda: self._s3.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED"),
            bucket=bucket,
            key=key,
            expected_missing=True,
        )
        if resp is None:
            return None
        return _receipt_from_head(bucket, key, resp, reused=False)

    def _reconcile_write(
        self,
        error: ProviderError,
        bucket: str,
        key: str,
        expected_size: int,
        *,
        crc32c: str | None,
        sha256: str | None,
        composite_crc32c: str | None = None,
        multipart: bool = False,
    ) -> ObjectReceipt:
        """Resolve an uncertain write only when the destination proves the same content."""
        uncertain = error.fault_class in {"transient", "exhausted"} or (
            multipart and error.code in {ProviderCode.OBJECT_MISSING, ProviderCode.UPLOAD_NOT_FOUND}
        )
        if error.code != ProviderCode.OBJECT_CONTENT_CONFLICT and not uncertain:
            raise error
        receipt = self.head(bucket, key)
        if receipt is None:
            raise error
        return _reuse_or_conflict(
            receipt, expected_size, crc32c=crc32c, composite_crc32c=composite_crc32c, sha256=sha256
        )

    def put_bytes(
        self,
        bucket: str,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> ObjectReceipt:
        """Write immutable bytes once with CRC32C + SHA-256 and reuse exact matches."""
        crc32c = crc32c_base64(data)
        digest = sha256_bytes(data)
        existing = self.head(bucket, key)
        if existing is not None:
            return _reuse_or_conflict(existing, len(data), crc32c=crc32c, sha256=digest)

        try:
            resp = self._call_s3(
                "put_object",
                lambda: self._s3.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=data,
                    ContentType=content_type,
                    ChecksumAlgorithm="CRC32C",
                    ChecksumCRC32C=crc32c,
                    IfNoneMatch="*",
                    Metadata={"checksum-sha256": digest, "checksum-crc32c-full": crc32c},
                ),
                bucket=bucket,
                key=key,
                sent=len(data),
            )
        except ProviderError as exc:
            return self._reconcile_write(exc, bucket, key, len(data), crc32c=crc32c, sha256=digest)

        etag = _clean_etag(resp.get("ETag"))
        return ObjectReceipt(
            bucket=bucket,
            key=key,
            byte_count=len(data),
            crc32c=resp.get("ChecksumCRC32C") or crc32c,
            full_crc32c=crc32c,
            sha256=digest,
            etag=etag,
            reused=False,
        )

    def put_file(
        self,
        bucket: str,
        key: str,
        path: str,
        *,
        expected_byte_count: int | None = None,
        expected_crc32c: str | None = None,
        expected_sha256: str | None = None,
    ) -> ObjectReceipt:
        """Stream a local file write-once with hardware CRC32C and composite multipart reuse."""
        fp = fingerprint_local_file(
            path,
            multipart_threshold=self._policy.multipart_threshold,
            part_size=self._policy.part_size,
            compute_sha256=expected_sha256 is not None,
        )
        if expected_byte_count is not None and fp.size != expected_byte_count:
            raise ProviderError("semantic", "source_identity_mismatch", {"reason": "byte_count"})
        if expected_crc32c is not None and fp.whole_crc32c != expected_crc32c:
            raise ProviderError("semantic", "source_identity_mismatch", {"reason": "crc32c"})
        if expected_sha256 is not None and fp.sha256 != expected_sha256:
            raise ProviderError("semantic", "source_identity_mismatch", {"reason": "sha256"})

        existing = self.head(bucket, key)
        if existing is not None:
            return _reuse_or_conflict(
                existing,
                fp.size,
                crc32c=fp.whole_crc32c,
                composite_crc32c=fp.composite_crc32c,
                sha256=fp.sha256,
            )

        if fp.size <= self._policy.multipart_threshold:
            data = read_verified_file_bytes(path, fp)
            return self.put_bytes(bucket, key, data)

        with traced_span(
            "traceome.adapters.nebius.s3_put_file",
            byte_count=fp.size,
        ):
            return self._multipart_upload_file(bucket, key, path, fp=fp)

    def get_file(
        self,
        bucket: str,
        key: str,
        path: str,
        *,
        expected_byte_count: int | None = None,
        expected_crc32c: str | None = None,
        expected_etag: str | None = None,
    ) -> ObjectReceipt:
        """Stream an object to ``path`` with transfer-edge byte-count and CRC32C verification."""
        meta = self.head(bucket, key)
        if meta is None:
            raise ProviderError("rejected", ProviderCode.OBJECT_MISSING, {"key": key})
        meta.require_identity(etag=expected_etag, crc32c=None)
        if meta.byte_count <= 0:
            raise ProviderError("semantic", "object_empty", {"key": key})
        if expected_byte_count is not None and meta.byte_count != expected_byte_count:
            raise ProviderError(
                "semantic",
                "object_size_mismatch",
                {"key": key, "expected": expected_byte_count, "actual": meta.byte_count},
            )
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        chunk_bytes = ARTIFACT_IO_POLICY.worker_stream_chunk_bytes
        head_is_composite_only = bool(
            meta.full_crc32c is None and meta.crc32c is not None and "-" in meta.crc32c
        )
        expected_is_composite = bool(expected_crc32c is not None and "-" in expected_crc32c)
        if expected_is_composite and not (meta.crc32c is not None and "-" in meta.crc32c):
            raise ProviderError(
                "semantic",
                "object_crc32c_mismatch",
                {"key": key, "reason": "expected_composite_missing"},
            )
        multipart = head_is_composite_only or expected_is_composite
        with (
            traced_span(
                "traceome.adapters.nebius.s3_get_file",
                byte_count=meta.byte_count,
            ),
            NamedTemporaryFile(dir=dest.parent, delete_on_close=False) as handle,
        ):
            whole_crc, composite, written = self._stream_download(
                meta,
                handle.write,
                multipart=multipart,
                chunk_bytes=chunk_bytes,
            )
            if written != meta.byte_count:
                raise ProviderError(
                    "semantic",
                    "object_size_mismatch",
                    {"key": key, "expected": meta.byte_count, "actual": written},
                )
            if (
                (multipart and composite != meta.crc32c)
                or (meta.full_crc32c and whole_crc != meta.full_crc32c)
                or (
                    expected_crc32c is not None
                    and expected_crc32c != (composite if expected_is_composite else whole_crc)
                )
            ):
                raise ProviderError("semantic", "object_crc32c_mismatch", {"key": key})
            handle.close()
            os.replace(handle.name, dest)
        return meta.validated_copy(update={"full_crc32c": whole_crc})

    def _stream_download(
        self,
        meta: ObjectReceipt,
        write: Callable[[bytes], int],
        *,
        multipart: bool,
        chunk_bytes: int,
    ) -> tuple[str, str | None, int]:
        """Hash each part and the whole object as bytes reach the staged file."""
        count = 1
        if multipart:
            suffix = (meta.crc32c or "").rsplit("-", 1)[-1]
            if not suffix.isdecimal() or len(suffix) > 5 or not 1 <= int(suffix) <= _S3_MAX_PARTS:
                raise ProviderError("semantic", "object_crc32c_mismatch", {"key": meta.key})
            count = int(suffix)
        running = 0
        written = 0
        parts: list[bytes] = []
        for number in range(1, count + 1):
            args: dict[str, Any] = {
                "Bucket": meta.bucket,
                "Key": meta.key,
                "ChecksumMode": "ENABLED",
            }
            if meta.etag:
                args["IfMatch"] = f'"{meta.etag}"'
            if multipart:
                args["PartNumber"] = number
            resp = self._call_s3(
                "get_object_part" if multipart else "get_object",
                lambda request=args: self._s3.get_object(**request),
                bucket=meta.bucket,
                key=meta.key,
            )
            body = resp["Body"]
            part = 0
            try:
                while chunk := body.read(chunk_bytes):
                    written += len(chunk)
                    if written > meta.byte_count:
                        raise ProviderError(
                            "semantic",
                            "object_size_mismatch",
                            {"key": meta.key, "expected": meta.byte_count, "actual": written},
                        )
                    write(chunk)
                    running = crc32c_update(running, chunk)
                    if multipart:
                        part = crc32c_update(part, chunk)
            except BotoCoreError as exc:
                raise ProviderError(
                    "transient",
                    "storage_transport_error",
                    {"operation": "get_object", "error_type": type(exc).__name__},
                    source_down=True,
                ) from None
            finally:
                body.close()
            raw = struct.pack(">I", part if multipart else running)
            stated = resp.get("ChecksumCRC32C")
            if (
                isinstance(stated, str)
                and stated
                and "-" not in stated
                and base64.b64encode(raw).decode("ascii") != stated
            ):
                raise ProviderError("semantic", "object_crc32c_mismatch", {"key": meta.key})
            if multipart:
                parts.append(raw)
        whole = base64.b64encode(struct.pack(">I", running)).decode("ascii")
        return whole, crc32c_composite_base64(parts) if multipart else None, written

    def copy_object(
        self,
        source_bucket: str,
        source_key: str,
        dest_bucket: str,
        dest_key: str,
        *,
        expected_etag: str | None = None,
        expected_crc32c: str | None = None,
    ) -> ObjectReceipt:
        """Copy an existing object write-once (multipart copy above 5 GiB S3 limit)."""
        source = self.head(source_bucket, source_key)
        if source is None:
            raise ProviderError("rejected", ProviderCode.OBJECT_MISSING, {"key": source_key})
        source.require_identity(etag=expected_etag, crc32c=expected_crc32c)
        if not source.etag and (expected_etag or expected_crc32c):
            raise ProviderError("semantic", "source_copy_requires_version")
        is_composite = bool(source.crc32c and "-" in source.crc32c)
        full_crc = source.full_crc32c or (None if is_composite else source.crc32c)
        composite_crc = source.crc32c if is_composite else None

        existing = self.head(dest_bucket, dest_key)
        if existing is not None:
            return _reuse_or_conflict(
                existing,
                source.byte_count,
                crc32c=full_crc,
                composite_crc32c=composite_crc,
                sha256=source.sha256,
            )

        if source.byte_count > self._policy.copy_multipart_threshold:
            return self._multipart_copy_object(
                source_bucket=source_bucket,
                source_key=source_key,
                dest_bucket=dest_bucket,
                dest_key=dest_key,
                source=source,
                full_crc=full_crc,
                composite_crc=composite_crc,
            )

        try:
            resp = self._call_s3(
                "copy_object",
                lambda: self._s3.copy_object(
                    Bucket=dest_bucket,
                    Key=dest_key,
                    CopySource={"Bucket": source_bucket, "Key": source_key},
                    **({"CopySourceIfMatch": f'"{source.etag}"'} if source.etag else {}),
                    ChecksumAlgorithm="CRC32C",
                    IfNoneMatch="*",
                ),
                bucket=dest_bucket,
                key=dest_key,
            )
        except ProviderError as exc:
            return self._reconcile_write(
                exc,
                dest_bucket,
                dest_key,
                source.byte_count,
                crc32c=full_crc,
                composite_crc32c=composite_crc,
                sha256=source.sha256,
            )

        copy_result = resp.get("CopyObjectResult", {}) if isinstance(resp, Mapping) else {}
        return _copy_receipt(dest_bucket, dest_key, source, full_crc, copy_result)

    def _multipart_copy_object(
        self,
        *,
        source_bucket: str,
        source_key: str,
        dest_bucket: str,
        dest_key: str,
        source: ObjectReceipt,
        full_crc: str | None,
        composite_crc: str | None,
    ) -> ObjectReceipt:
        metadata: dict[str, str] = {}
        if full_crc is not None:
            metadata["checksum-crc32c-full"] = full_crc
        if source.sha256 is not None:
            metadata["checksum-sha256"] = source.sha256
        created = self._call_s3(
            "create_multipart_upload",
            lambda: self._s3.create_multipart_upload(
                Bucket=dest_bucket,
                Key=dest_key,
                ChecksumAlgorithm="CRC32C",
                Metadata=metadata,
            ),
            bucket=dest_bucket,
            key=dest_key,
        )
        upload_id = str(created.get("UploadId") or "").strip()
        if not upload_id:
            raise ProviderError("semantic", "multipart_copy_missing_id", {"key": dest_key})

        completed_parts: list[dict[str, Any]] = []
        part_num = 1
        offset = 0
        while offset < source.byte_count:
            end = min(offset + self._policy.copy_part_size - 1, source.byte_count - 1)
            byte_range = f"bytes={offset}-{end}"
            part_resp = self._call_s3(
                "upload_part_copy",
                lambda n=part_num, r=byte_range: self._s3.upload_part_copy(
                    Bucket=dest_bucket,
                    Key=dest_key,
                    UploadId=upload_id,
                    PartNumber=n,
                    CopySource={"Bucket": source_bucket, "Key": source_key},
                    **({"CopySourceIfMatch": f'"{source.etag}"'} if source.etag else {}),
                    CopySourceRange=r,
                ),
                bucket=dest_bucket,
                key=dest_key,
            )
            copy_part = (
                part_resp.get("CopyPartResult", {}) if isinstance(part_resp, Mapping) else {}
            )
            part_entry: dict[str, Any] = {
                "PartNumber": part_num,
                "ETag": copy_part.get("ETag") or "",
            }
            part_crc = copy_part.get("ChecksumCRC32C")
            if isinstance(part_crc, str) and part_crc:
                part_entry["ChecksumCRC32C"] = part_crc
            completed_parts.append(part_entry)
            part_num += 1
            offset = end + 1

        try:
            finished = self._call_s3(
                "complete_multipart_upload",
                lambda: self._s3.complete_multipart_upload(
                    Bucket=dest_bucket,
                    Key=dest_key,
                    UploadId=upload_id,
                    MultipartUpload={"Parts": completed_parts},
                    IfNoneMatch="*",
                ),
                bucket=dest_bucket,
                key=dest_key,
            )
        except ProviderError as exc:
            return self._reconcile_write(
                exc,
                dest_bucket,
                dest_key,
                source.byte_count,
                crc32c=full_crc,
                composite_crc32c=composite_crc,
                sha256=source.sha256,
                multipart=True,
            )

        return _copy_receipt(dest_bucket, dest_key, source, full_crc, finished)

    def read_small(
        self,
        bucket: str,
        key: str,
        *,
        max_bytes: int | None = None,
    ) -> bytes:
        """Read a small object up to ``max_bytes`` and verify CRC32C when present."""
        effective_max = self._policy.small_read_max_bytes if max_bytes is None else max_bytes
        meta = self.head(bucket, key)
        if meta is None:
            raise ProviderError("rejected", ProviderCode.OBJECT_MISSING, {"key": key})
        if meta.byte_count > effective_max:
            raise ProviderError(
                "rejected",
                ProviderCode.OBJECT_EXCEEDS_READ_SMALL_LIMIT,
                {"byte_count": meta.byte_count, "max_bytes": effective_max},
            )
        resp = self._call_s3(
            "get_object",
            lambda: _with_body(self._s3.get_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")),
            bucket=bucket,
            key=key,
        )
        data: bytes = resp["Body"]
        if len(data) != meta.byte_count:
            raise ProviderError("semantic", "object_size_mismatch", {"key": key})
        stated_crc = resp.get("ChecksumCRC32C") or meta.crc32c
        if stated_crc and "-" not in stated_crc and crc32c_base64(data) != stated_crc:
            raise ProviderError("semantic", "object_crc32c_mismatch", {"key": key})
        return data

    def list_folders(self, bucket: str, prefix: str) -> tuple[str, ...]:
        return tuple(
            item["Prefix"].rstrip("/")
            for page in self._list_pages(bucket, prefix, Delimiter="/")
            for item in page.get("CommonPrefixes", ())
        )

    def _ensure_lifecycle_rules(self, bucket: str) -> None:
        """Merge TraceOme lifecycle rules by ID and preserve unrelated operator rules."""
        desired_rules = desired_lifecycle_rules(self._policy)
        current = self._call_s3(
            "get_bucket_lifecycle_configuration",
            lambda: self._s3.get_bucket_lifecycle_configuration(Bucket=bucket),
            bucket=bucket,
            expected_missing=True,
        )
        raw_rules = current.get("Rules", []) if isinstance(current, Mapping) else []
        existing_rules = [dict(r) for r in raw_rules if isinstance(r, Mapping)]
        desired_ids = {rule["ID"] for rule in desired_rules}
        current_ours = sorted(
            (r for r in existing_rules if r.get("ID") in desired_ids),
            key=lambda r: str(r.get("ID")),
        )
        if current_ours == sorted(desired_rules, key=lambda r: str(r["ID"])):
            return
        merged = [r for r in existing_rules if r.get("ID") not in desired_ids]
        merged.extend(desired_rules)
        self._call_s3(
            "put_bucket_lifecycle_configuration",
            lambda: self._s3.put_bucket_lifecycle_configuration(
                Bucket=bucket, LifecycleConfiguration={"Rules": merged}
            ),
            bucket=bucket,
        )

    def _multipart_upload_file(
        self,
        bucket: str,
        key: str,
        path: str,
        *,
        fp: LocalFileFingerprint,
    ) -> ObjectReceipt:
        metadata: dict[str, str] = {"checksum-crc32c-full": fp.whole_crc32c}
        if fp.sha256:
            metadata["checksum-sha256"] = fp.sha256
        init = self._call_s3(
            "create_multipart_upload",
            lambda: self._s3.create_multipart_upload(
                Bucket=bucket,
                Key=key,
                ChecksumAlgorithm="CRC32C",
                Metadata=metadata,
            ),
            bucket=bucket,
            key=key,
        )
        upload_id = init["UploadId"]
        parts: list[dict[str, Any]] = []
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
            for part_num, part_crc in enumerate(fp.part_crc32c_b64s, start=1):
                chunk = handle.read(self._policy.part_size)
                if not chunk or crc32c_base64(chunk) != part_crc:
                    raise ProviderError("semantic", "local_source_modified_during_upload")
                uploaded = self._call_s3(
                    "upload_part",
                    lambda n=part_num, b=chunk, c=part_crc: self._s3.upload_part(
                        Bucket=bucket,
                        Key=key,
                        UploadId=upload_id,
                        PartNumber=n,
                        Body=b,
                        ChecksumAlgorithm="CRC32C",
                        ChecksumCRC32C=c,
                    ),
                    bucket=bucket,
                    key=key,
                    sent=len(chunk),
                )
                parts.append(
                    {
                        "PartNumber": part_num,
                        "ETag": uploaded["ETag"],
                        "ChecksumCRC32C": uploaded.get("ChecksumCRC32C") or part_crc,
                    }
                )
            if handle.read(1):
                raise ProviderError("semantic", "local_source_modified_during_upload")

        try:
            completed = self._call_s3(
                "complete_multipart_upload",
                lambda: self._s3.complete_multipart_upload(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    MultipartUpload={"Parts": parts},
                    IfNoneMatch="*",
                ),
                bucket=bucket,
                key=key,
            )
        except ProviderError as exc:
            return self._reconcile_write(
                exc,
                bucket,
                key,
                fp.size,
                crc32c=fp.whole_crc32c,
                composite_crc32c=fp.composite_crc32c,
                sha256=fp.sha256,
                multipart=True,
            )

        return ObjectReceipt(
            bucket=bucket,
            key=key,
            byte_count=fp.size,
            crc32c=completed.get("ChecksumCRC32C") or fp.composite_crc32c,
            full_crc32c=fp.whole_crc32c,
            sha256=fp.sha256,
            etag=_clean_etag(completed.get("ETag")),
            reused=False,
        )


def _copy_receipt(
    bucket: str, key: str, source: ObjectReceipt, full_crc: str | None, result: object
) -> ObjectReceipt:
    """Only a whole-object checksum survives a change of multipart boundaries."""
    if not isinstance(result, Mapping):
        raise ProviderError("semantic", "copy_identity_invalid")
    crc = result.get("ChecksumCRC32C")
    etag = _clean_etag(result.get("ETag"))
    if crc is not None and (not isinstance(crc, str) or not crc):
        raise ProviderError("semantic", "copy_identity_invalid")
    copied_full = crc if crc and "-" not in crc else None
    if copied_full and full_crc and copied_full != full_crc:
        raise ProviderError("semantic", "copy_identity_mismatch")
    if not (crc or full_crc or etag):
        raise ProviderError("semantic", "copy_identity_missing")
    return ObjectReceipt(
        bucket=bucket,
        key=key,
        byte_count=source.byte_count,
        crc32c=crc or full_crc,
        full_crc32c=full_crc or copied_full,
        sha256=source.sha256,
        etag=etag,
    )


def _clean_etag(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().strip('"')
    return cleaned or None


def _receipt_from_head(
    bucket: str,
    key: str,
    resp: Mapping[str, Any],
    *,
    reused: bool,
) -> ObjectReceipt:
    size = resp.get("ContentLength")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ProviderError("semantic", "object_identity_invalid")
    raw_metadata = resp.get("Metadata", {}) if isinstance(resp.get("Metadata"), Mapping) else {}
    # External constraint: S3 metadata keys are case-insensitive (e.g. Checksum-Sha256).
    metadata = {str(name).lower(): value for name, value in raw_metadata.items()}
    raw_sha = metadata.get("checksum-sha256")
    sha = (
        raw_sha
        if isinstance(raw_sha, str)
        and len(raw_sha) == 64
        and all(c in "0123456789abcdef" for c in raw_sha)
        else None
    )
    crc = resp.get("ChecksumCRC32C")
    raw_full_crc = metadata.get("checksum-crc32c-full")
    full_crc = (
        raw_full_crc
        if isinstance(raw_full_crc, str) and raw_full_crc
        else (crc if isinstance(crc, str) and crc and "-" not in crc else None)
    )
    return ObjectReceipt(
        bucket=bucket,
        key=key,
        byte_count=size,
        crc32c=crc if isinstance(crc, str) and crc else full_crc,
        full_crc32c=full_crc,
        sha256=sha,
        source_digest=sha256_bytes(str(metadata["source"]).encode())
        if metadata.get("source")
        else None,
        server_checksum=_server_checksum(resp),
        etag=_clean_etag(resp.get("ETag")),
        last_modified=_last_modified(resp),
        reused=reused,
    )


def _last_modified(resp: Mapping[str, Any]) -> datetime | None:
    value = resp.get("LastModified")
    return value if isinstance(value, datetime) and value.tzinfo is not None else None


def _server_checksum(resp: Mapping[str, Any]) -> str | None:
    """The store's own full-object CRC64NVME or CRC32 from a HEAD, as ``<algorithm>:<base64>``.

    Only a ``FULL_OBJECT`` value is a checksum of the whole object; a composite one is not.
    """
    if resp.get("ChecksumType") != "FULL_OBJECT":
        return None
    for field, algorithm in (("ChecksumCRC64NVME", "crc64nvme"), ("ChecksumCRC32", "crc32")):
        value = resp.get(field)
        if isinstance(value, str) and value:
            return f"{algorithm}:{value}"
    return None


def _reuse_or_conflict(
    existing: ObjectReceipt,
    expected_size: int,
    *,
    crc32c: str | None = None,
    composite_crc32c: str | None = None,
    sha256: str | None = None,
) -> ObjectReceipt:
    checksum = existing.crc32c
    composite = checksum is not None and "-" in checksum
    comparable = (
        (existing.full_crc32c, crc32c),
        (existing.sha256, sha256),
        (checksum if not composite else None, crc32c),
    )
    checks = [actual == expected for actual, expected in comparable if actual and expected]
    # External constraint: S3 composite checksums depend on the part boundaries.
    if (
        composite
        and checksum
        and composite_crc32c
        and checksum.rsplit("-", 1)[-1] == composite_crc32c.rsplit("-", 1)[-1]
    ):
        checks.append(checksum == composite_crc32c)
    if existing.byte_count != expected_size or not checks or not all(checks):
        raise ProviderError("rejected", ProviderCode.OBJECT_CONTENT_CONFLICT, {"key": existing.key})
    return existing.validated_copy(update={"reused": True})
