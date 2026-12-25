"""The only live adapters that can remove staged objects or cancel jobs."""

from collections.abc import Mapping
from datetime import UTC, datetime

from traceome.adapters.nebius.cli import NebiusCli
from traceome.adapters.nebius.jobs import _normalize_status, _timestamp, project_jobs
from traceome.adapters.nebius.storage import S3Requests
from traceome.domain.contracts import is_one_line
from traceome.domain.faults import ProviderError
from traceome.domain.ports import JobSummary, ObjectSummary


class NebiusObjectReaper(S3Requests):
    def list_objects(self, bucket: str, prefix: str) -> tuple[ObjectSummary, ...]:
        """Page through objects under the selected prefix."""
        out: list[ObjectSummary] = []
        for resp in self._list_pages(bucket, prefix):
            contents = resp.get("Contents", []) if isinstance(resp, Mapping) else []
            for item in contents:
                if not isinstance(item, Mapping):
                    continue
                key = item.get("Key")
                if not isinstance(key, str) or not key or key.strip() != key:
                    continue
                size = item.get("Size")
                if type(size) is not int or size < 0:
                    raise ProviderError("semantic", "invalid_object_size")
                lm = item.get("LastModified")
                last_mod: datetime | None = None
                if isinstance(lm, datetime):
                    last_mod = lm if lm.tzinfo is not None else lm.replace(tzinfo=UTC)
                out.append(
                    ObjectSummary(
                        bucket=bucket,
                        key=key,
                        byte_count=size,
                        last_modified=last_mod,
                    )
                )
        return tuple(out)

    def delete_object(self, bucket: str, key: str) -> None:
        """Delete the named object."""
        self._call_s3(
            "delete_object",
            lambda: self._s3.delete_object(Bucket=bucket, Key=key),
            bucket=bucket,
            key=key,
        )


class NebiusJobReaper:
    def __init__(self, cli: NebiusCli) -> None:
        self._cli = cli

    def list_jobs(self) -> tuple[JobSummary, ...]:
        """List compute jobs in the configured project."""
        out: list[JobSummary] = []
        for item in project_jobs(self._cli):
            meta = item.get("metadata")
            status_block = item.get("status")
            if not isinstance(meta, Mapping):
                continue
            job_id = meta.get("id")
            name = meta.get("name")
            if (
                not isinstance(job_id, str)
                or not is_one_line(job_id)
                or not isinstance(name, str)
                or not is_one_line(name)
            ):
                continue
            raw_state = (
                status_block.get("state") or status_block.get("phase")
                if isinstance(status_block, Mapping)
                else None
            )
            raw_labels = meta.get("labels")
            labels = (
                tuple(
                    sorted(
                        (k, v)
                        for k, v in raw_labels.items()
                        if isinstance(k, str)
                        and is_one_line(k)
                        and isinstance(v, str)
                        and is_one_line(v)
                    )
                )
                if isinstance(raw_labels, Mapping)
                else ()
            )
            created_raw = _timestamp(meta, "created_at")
            created_at: datetime | None = None
            if created_raw is not None:
                try:
                    parsed = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
                    created_at = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
                except ValueError:
                    created_at = None
            out.append(
                JobSummary(
                    job_id=job_id,
                    name=name,
                    status=_normalize_status(raw_state),
                    created_at=created_at,
                    labels=labels,
                )
            )
        return tuple(out)

    def cancel_job(self, job_id: str) -> None:
        """Request cancellation for the selected job."""
        if not job_id or job_id != job_id.strip():
            raise ProviderError("rejected", "empty_job_id")
        self._cli.mutate_json(("ai", "job", "cancel", "--id", job_id))
