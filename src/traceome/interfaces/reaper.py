"""Preview aged resources and apply explicit job cancellations and staged input expiry."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Final, Protocol, runtime_checkable

from pydantic import Field, StrictInt

from traceome.adapters.nebius.cli import NebiusCli, NebiusConfig
from traceome.adapters.nebius.jobs import SPEC_DIGEST_LABEL
from traceome.adapters.nebius.reaper import NebiusJobReaper, NebiusObjectReaper
from traceome.adapters.policies import S3_POLICY
from traceome.domain.contracts import OneLine, StrictFrozenContract
from traceome.domain.ports import (
    JobSummary,
    ObjectSummary,
    is_job_spec_digest,
)
from traceome.domain.vocab import JobStatus
from traceome.settings import Settings


@runtime_checkable
class StagedObjectReapPort(Protocol):
    """List and delete expired staged objects."""

    def list_objects(self, bucket: str, prefix: str) -> tuple[ObjectSummary, ...]:
        """List objects in ``bucket`` whose key starts with ``prefix``."""
        ...

    def delete_object(self, bucket: str, key: str) -> None:
        """Delete one object from ``bucket``."""
        ...


@runtime_checkable
class ComputeJobReapPort(Protocol):
    """List jobs and cancel selected jobs."""

    def list_jobs(self) -> tuple[JobSummary, ...]:
        """List compute jobs visible in the configured project."""
        ...

    def cancel_job(self, job_id: str) -> None:
        """Cancel one non-terminal compute job by ID."""
        ...


PROTECTED_S3_PREFIXES: Final[tuple[str, ...]] = (
    "adopted/",
    "stage2-reuse/",
    "inputs/",
    "635-reuse-records/",
    "prepared-references/",
    "runs/",
)
"""These prefixes store durable outputs outside the lifetime of a run."""

ACTIVE_JOB_STATUSES: Final[frozenset[JobStatus]] = frozenset({"queued", "running"})
DEFAULT_MAX_STAGED_AGE_DAYS: Final[int] = S3_POLICY.staged_input_expiry_days
DEFAULT_MAX_JOB_AGE_HOURS: Final[int] = 24


def is_reapable_staged_key(
    key: str, *, staged_input_prefix: str = S3_POLICY.staged_input_prefix
) -> bool:
    """Return True iff ``key`` is strictly inside ``staged_input_prefix`` and not protected."""
    if (
        not staged_input_prefix
        or not staged_input_prefix.endswith("/")
        or staged_input_prefix == "/"
    ):
        return False
    if any(key.startswith(protected) for protected in PROTECTED_S3_PREFIXES):
        return False
    if ".." in key.split("/"):
        return False
    return key.startswith(staged_input_prefix) and len(key) > len(staged_input_prefix)


def is_traceome_managed_job(job: JobSummary) -> bool:
    """Accept only one label in the format emitted at submission."""
    digests = [value for key, value in job.labels if key == SPEC_DIGEST_LABEL]
    return len(digests) == 1 and is_job_spec_digest(digests[0])


class ReapPlan(StrictFrozenContract):
    """Deterministic set of stale staged objects and active jobs above the age cutoff."""

    bucket: OneLine | None = None
    staged_input_prefix: OneLine = S3_POLICY.staged_input_prefix
    max_staged_age_days: StrictInt = Field(default=DEFAULT_MAX_STAGED_AGE_DAYS, ge=1)
    max_job_age_hours: StrictInt = Field(default=DEFAULT_MAX_JOB_AGE_HOURS, ge=1)
    stale_objects: tuple[ObjectSummary, ...] = ()
    stale_jobs: tuple[JobSummary, ...] = ()
    skipped_protected_objects: StrictInt = Field(default=0, ge=0)
    skipped_unlabelled_jobs: StrictInt = Field(default=0, ge=0)


class ReapReport(StrictFrozenContract):
    """Outcome of a dry-run or applied cloud TTL reap."""

    applied: bool
    plan: ReapPlan
    deleted_object_keys: tuple[OneLine, ...] = ()
    cancelled_job_ids: tuple[OneLine, ...] = ()


def plan_reap(
    *,
    bucket: str | None,
    objects: Sequence[ObjectSummary],
    jobs: Sequence[JobSummary],
    now: datetime | None = None,
    staged_input_prefix: str = S3_POLICY.staged_input_prefix,
    max_staged_age_days: int = DEFAULT_MAX_STAGED_AGE_DAYS,
    max_job_age_hours: int = DEFAULT_MAX_JOB_AGE_HOURS,
) -> ReapPlan:
    """Purely select stale ``staged-inputs/`` objects and orphaned ``traceome-spec`` active jobs."""
    if max_staged_age_days < 1:
        raise ValueError("max_staged_age_days must be >= 1")
    if max_job_age_hours < 1:
        raise ValueError("max_job_age_hours must be >= 1")
    current_time = now if now is not None else datetime.now(UTC)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=UTC)

    object_cutoff = current_time - timedelta(days=max_staged_age_days)
    job_cutoff = current_time - timedelta(hours=max_job_age_hours)

    stale_objects: list[ObjectSummary] = []
    skipped_protected = 0
    for obj in objects:
        if obj.bucket != bucket or not is_reapable_staged_key(
            obj.key, staged_input_prefix=staged_input_prefix
        ):
            skipped_protected += 1
            continue
        if obj.last_modified is not None and obj.last_modified <= object_cutoff:
            stale_objects.append(obj)

    stale_jobs: list[JobSummary] = []
    skipped_unlabelled = 0
    for job in jobs:
        if not is_traceome_managed_job(job):
            skipped_unlabelled += 1
            continue
        if job.status not in ACTIVE_JOB_STATUSES:
            continue
        if job.created_at is not None and job.created_at <= job_cutoff:
            stale_jobs.append(job)

    return ReapPlan(
        bucket=bucket,
        staged_input_prefix=staged_input_prefix,
        max_staged_age_days=max_staged_age_days,
        max_job_age_hours=max_job_age_hours,
        stale_objects=tuple(stale_objects),
        stale_jobs=tuple(stale_jobs),
        skipped_protected_objects=skipped_protected,
        skipped_unlabelled_jobs=skipped_unlabelled,
    )


def live_reap_ports(settings: Settings) -> tuple[StagedObjectReapPort, ComputeJobReapPort]:
    config = NebiusConfig.from_settings(settings)
    return NebiusObjectReaper(config=config), NebiusJobReaper(NebiusCli(config))


def execute_reap(
    *,
    bucket: str | None = None,
    storage: StagedObjectReapPort | None = None,
    compute: ComputeJobReapPort | None = None,
    apply: bool = False,
    cancel_job_ids: Sequence[str] = (),
    now: datetime | None = None,
    staged_input_prefix: str = S3_POLICY.staged_input_prefix,
    max_staged_age_days: int = DEFAULT_MAX_STAGED_AGE_DAYS,
    max_job_age_hours: int = DEFAULT_MAX_JOB_AGE_HOURS,
) -> ReapReport:
    """Inspect cloud resources and optionally delete stale staged objects / cancel selected jobs."""
    if not staged_input_prefix.endswith("/") or staged_input_prefix == "/":
        raise ValueError("staged_input_prefix must be a non-root prefix ending in '/'")
    if any(staged_input_prefix.startswith(p) for p in PROTECTED_S3_PREFIXES):
        raise ValueError(f"refusing to reap protected prefix {staged_input_prefix!r}")

    objects: tuple[ObjectSummary, ...] = ()
    if bucket is not None and storage is not None:
        objects = storage.list_objects(bucket, staged_input_prefix)

    jobs: tuple[JobSummary, ...] = ()
    if compute is not None:
        jobs = compute.list_jobs()

    plan = plan_reap(
        bucket=bucket,
        objects=objects,
        jobs=jobs,
        now=now,
        staged_input_prefix=staged_input_prefix,
        max_staged_age_days=max_staged_age_days,
        max_job_age_hours=max_job_age_hours,
    )

    deleted: list[str] = []
    cancelled: list[str] = []
    if apply:
        selected = set(cancel_job_ids)
        candidates = {j.job_id: j for j in plan.stale_jobs if j.job_id in selected}
        if selected != set(candidates):
            raise ValueError(
                "A selected job is absent, unmanaged, inactive or below the age cutoff"
            )
        if storage is not None:
            for obj in plan.stale_objects:
                if obj.bucket != bucket or not is_reapable_staged_key(
                    obj.key, staged_input_prefix=staged_input_prefix
                ):
                    raise ValueError(f"refusing to delete protected key {obj.key!r}")
                storage.delete_object(obj.bucket, obj.key)
                deleted.append(obj.key)
        if compute is not None:
            for job in candidates.values():
                current = [item for item in compute.list_jobs() if item.job_id == job.job_id]
                if current != [job]:
                    raise ValueError(f"Job {job.job_id} changed after inspection")
                compute.cancel_job(job.job_id)
                cancelled.append(job.job_id)

    return ReapReport(
        applied=apply,
        plan=plan,
        deleted_object_keys=tuple(deleted),
        cancelled_job_ids=tuple(cancelled),
    )
