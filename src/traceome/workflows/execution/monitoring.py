"""Poll Stage 2 worker jobs, parse provider timing/failures and open execution reviews."""

import logging
import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import JsonValue, ValidationError

from traceome.domain.contracts import canonical_json_digest
from traceome.domain.execution import (
    JobTiming,
    MalformedFailure,
    RecordedFailure,
    WorkerFailure,
    WorkerOperation,
)
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import StagePausedForReview, StageStopped
from traceome.domain.ports import JobObservation, JourneyStore
from traceome.domain.review import ReviewProjection
from traceome.domain.review_subjects import ExecutionConflictSubject
from traceome.domain.vocab import JOB_FAILURE_LABELS, GpuCapacity
from traceome.engine.review import ReviewEngine, new_review_request
from traceome.workflows.execution.job_failure import JobFailure, classify_job_failure
from traceome.workflows.execution.models import ExecutionDeps, WorkerFailureReceipt
from traceome.workflows.execution_receipts import (
    SOURCE_DRIFTED_EVENT,
    TERMINAL_JOB_STATUSES,
    RecordedDrift,
)
from traceome.workflows.fault_review import FaultOptions, route_stage_fault

logger = logging.getLogger(__name__)

EXECUTION_FAULT_OPTIONS = FaultOptions(
    change="replan",
    change_consequence=(
        "Return to Gate 1. Check for a running job before approving a new plan to avoid duplicate charges."
    ),
    retry_consequence="Resume execution. If a job was submitted, check the same job.",
    abort_consequence="Stop monitoring. A remote job may keep running and incurring charges.",
)


def parse_provider_time(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.strip().replace("Z", "+00:00")
    # External constraint: Nebius emits nanosecond RFC 3339; Python parses at most microseconds.
    cleaned = re.sub(r"(\.\d{6})\d+", r"\1", cleaned)
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def job_timing(obs: JobObservation) -> JobTiming:
    """Keep provider timestamps and derive durations only for ordered intervals."""
    created = parse_provider_time(obs.created_at)
    started = parse_provider_time(obs.started_at)
    finished = parse_provider_time(obs.finished_at)
    return JobTiming(
        created_at=obs.created_at,
        started_at=obs.started_at,
        finished_at=obs.finished_at,
        queue_seconds=round((started - created).total_seconds(), 3)
        if created and started and started >= created
        else None,
        run_seconds=round((finished - started).total_seconds(), 3)
        if started and finished and finished >= started
        else None,
    )


def retry_suffix(reviews: ReviewProjection, *, operation: str) -> str:
    """Only a researcher retry of a confirmed terminal failure creates a new attempt."""
    retries = sum(
        1
        for receipt in reviews.receipts_for_stage("execution")
        if receipt.decision.action == "retry"
        and receipt.destination == "retry"
        and isinstance(
            subject := reviews.request_for(receipt.request_event_id).typed_subject,
            ExecutionConflictSubject,
        )
        and subject.operation == operation
        and subject.status in ("failed", "cancelled")
    )
    return f"-retry{retries}" if retries else ""


def notify_heartbeat(deps: ExecutionDeps, obs: JobObservation) -> None:
    """Hand one poll observation to the optional progress observer; it can never break Stage 2."""
    if deps.on_heartbeat is None:
        return
    try:
        deps.on_heartbeat(obs)
    # Fault boundary: An observer failure must never interrupt paid work.
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Stage 2 heartbeat observer failed for job %s (%s)", obs.job_id, type(exc).__name__
        )


def poll_until_terminal(
    deps: ExecutionDeps,
    initial: JobObservation,
    *,
    operation: str,
    job_timeout_seconds: int | None,
) -> JobObservation:
    """Poll the original job until it finishes or its approved polling window expires."""
    obs = initial
    max_checks = deps.policy.effective_max_poll_checks(job_timeout_seconds)
    checks = 0
    while obs.status in {"queued", "running"} and checks < max_checks:
        checks += 1
        logger.info(
            "Stage 2 heartbeat: op=%s job=%s (%s) status=%s check=%d/%d",
            operation,
            obs.name,
            obs.job_id,
            obs.status,
            checks,
            max_checks,
        )
        if deps.policy.poll_interval_seconds > 0:
            deps.sleep(deps.policy.poll_interval_seconds)
        current = deps.compute.observe(obs.job_id, log_tail_lines=deps.policy.log_tail_lines)
        if (current.job_id, current.name) != (obs.job_id, obs.name):
            raise ProviderError("semantic", "job_observation_mismatch")
        obs = current
        notify_heartbeat(deps, obs)
    return obs


def read_failure_pointer(deps: ExecutionDeps, *, failure_key: str) -> WorkerFailure | None:
    head = deps.storage.head(deps.bucket, failure_key)
    if head is None:
        return None
    location = f"s3://{deps.bucket}/{failure_key}"
    checksum = head.crc32c or head.full_crc32c
    try:
        failure = WorkerFailureReceipt.model_validate_json(
            deps.storage.read_small(deps.bucket, failure_key)
        )
    except (ValidationError, ProviderError):
        return MalformedFailure(location=location, byte_count=head.byte_count, crc32c=checksum)
    return RecordedFailure(
        location=location,
        byte_count=head.byte_count,
        crc32c=checksum,
        status=failure.status,
        step=failure.step,
        exit_code=failure.exit_code,
        logs=tuple(item.pointer() for item in failure.logs),
        source_drift=failure.source_drift,
    )


def job_failure(
    deps: ExecutionDeps, obs: JobObservation, *, capacity: GpuCapacity, failure_key: str
) -> JobFailure | None:
    """Classify a job that ended without success (``None`` while it runs or once it succeeded)."""
    if obs.status not in TERMINAL_JOB_STATUSES or obs.status == "succeeded":
        return None
    pointer = read_failure_pointer(deps, failure_key=failure_key)
    status = pointer.status if isinstance(pointer, RecordedFailure) else None
    reason = classify_job_failure(obs, status, capacity=capacity)
    return JobFailure(reason, pointer)


def open_job_review(
    journey: JourneyStore,
    *,
    obs: JobObservation,
    operation: WorkerOperation,
    parent_ids: Sequence[str],
    failure: JobFailure | None = None,
) -> StagePausedForReview:
    """Offer a new attempt only after a confirmed terminal failure."""
    engine = ReviewEngine(journey)
    basis = canonical_json_digest(
        {
            "stage": "execution",
            "operation": operation,
            "job_id": obs.job_id,
            "job_name": obs.name,
            "status": obs.status,
            "exit_code": obs.exit_code,
        }
    )
    if obs.status not in TERMINAL_JOB_STATUSES:
        req = new_review_request(
            request_id=str(uuid.uuid4()),
            kind="execution",
            stage="execution",
            reason=f"Stage 2 {operation} job {obs.name} ({obs.job_id}) is still {obs.status!r} "
            "after polling window elapsed.",
            basis_digest=basis,
            actions={
                "continue": (
                    "stage",
                    "Check the same job again. It may still be running and incurring charges.",
                ),
                "abort": (
                    "stop",
                    "Stop monitoring. This does not cancel the remote job or its charges.",
                ),
            },
            subject=ExecutionConflictSubject.model_validate(
                {
                    "operation": operation,
                    "job_id": obs.job_id,
                    "job_name": obs.name,
                    "status": obs.status,
                    "log_tail": obs.log_tail,
                }
            ),
        )
    else:
        worker = failure.worker if failure is not None else None
        failed_step = worker.step if isinstance(worker, RecordedFailure) else None
        facts = [f"status={obs.status!r}", f"exit_code={obs.exit_code}"]
        if failed_step is not None:
            facts.append(f"step={failed_step!r}")
        if obs.state_code is not None:
            facts.append(f"provider code {obs.state_code!r}")
        why = f": {JOB_FAILURE_LABELS[failure.reason]}" if failure is not None else ""
        said = f' The provider says: "{obs.detail}"' if obs.detail is not None else ""
        drift = worker.source_drift if isinstance(worker, RecordedFailure) else None
        conflict: dict[str, JsonValue] | None = None
        drift_text = ""
        if drift is not None:
            conflict = {"kind": "source_drifted", **drift.model_dump(mode="json")}
            drift_ev = journey.append(
                SOURCE_DRIFTED_EVENT,
                RecordedDrift(
                    operation=operation, job_id=obs.job_id, **drift.model_dump()
                ).model_dump(mode="json"),
                parent_ids=parent_ids,
            )
            parent_ids = (drift_ev.event_id,)
            drift_text = (
                f" Conflict: reference source {drift.url} drifted — publisher MD5 "
                f"{drift.expected_md5} but fetched {drift.actual_md5} on "
                f"{drift.attempts} attempts."
            )
        req = new_review_request(
            request_id=str(uuid.uuid4()),
            kind="execution",
            stage="execution",
            reason=f"Stage 2 {operation} job {obs.name} ({obs.job_id}) did not succeed{why} "
            f"({', '.join(facts)}).{said}{drift_text}",
            basis_digest=basis,
            actions={
                "retry": (
                    "retry",
                    "Submit a new attempt for this confirmed failure "
                    "(same approved plan, so the same GPU capacity).",
                ),
                "replan": (
                    "stage",
                    "Return to Stage 1 planning for updated Gate 1 approval (e.g. amend "
                    "execution_choices.gpu_capacity to on_demand after a spot interruption, or "
                    "switch from a failed prebuilt index pull to a CPU BWA-index build job).",
                ),
                "abort": ("stop", "Stop run cleanly without deleting remote artifacts."),
            },
            subject=ExecutionConflictSubject.model_validate(
                {
                    "operation": operation,
                    "job_id": obs.job_id,
                    "job_name": obs.name,
                    "status": obs.status,
                    "exit_code": obs.exit_code,
                    "state_code": obs.state_code,
                    "failure_reason": failure.reason if failure is not None else None,
                    "interrupted": failure is not None and failure.reason == "preempted",
                    "log_tail": obs.log_tail,
                    "worker_failure": worker.model_dump(mode="json") if worker else None,
                    "conflict": conflict,
                }
            ),
        )
    engine.request_review(req, parent_ids=parent_ids)
    return StagePausedForReview(review_request=req)


def route_provider_error(
    journey: JourneyStore,
    *,
    step: str,
    operation: str,
    exc: ProviderError,
    parent_ids: Sequence[str],
) -> StagePausedForReview | StageStopped:
    return route_stage_fault(
        journey,
        EXECUTION_FAULT_OPTIONS,
        stage="execution",
        step=step,
        fault_class=exc.fault_class,
        reason=f"Stage 2 {step} provider error ({exc.fault_class}): {exc.detail}",
        detail=exc.detail,
        parent_ids=parent_ids,
        subject={
            "operation": operation,
            "evidence": {key: str(value) for key, value in exc.evidence.items()},
        },
    )
