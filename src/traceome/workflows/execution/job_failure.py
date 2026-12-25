"""Interpret provider and worker evidence for a failed execution attempt."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from traceome.domain.execution import WorkerFailure, WorkerFailureStatus
from traceome.domain.ports import JobObservation
from traceome.domain.vocab import GpuCapacity, JobFailureReason


@dataclass(frozen=True, slots=True)
class JobFailure:
    """One failed job: its closed reason and the pointer to what the worker left behind."""

    reason: JobFailureReason
    worker: WorkerFailure | None


@dataclass(frozen=True, slots=True)
class JobFailureFacts:
    """What the rules read: the provider's code and message (case-folded), who ended the job, the
    status on the worker's failure receipt (``None`` when it left none), and whether the job ran on
    spot or was cancelled."""

    code: str
    detail: str
    in_container: bool
    worker: WorkerFailureStatus | None
    spot: bool
    cancelled: bool


# External constraint: Nebius names these states only in ``status.state_details.code``, and an image
# pull failure has no code of its own: it is ``StartFailed`` plus a sentence about the image.
JOB_FAILURE_RULES: Final[tuple[tuple[JobFailureReason, Callable[[JobFailureFacts], bool]], ...]] = (
    (
        "preempted",
        lambda f: (
            f.code == "preempted" or (f.worker == "interrupted" and f.spot and not f.cancelled)
        ),
    ),
    (
        "image_pull_failed",
        lambda f: f.code == "startfailed" and ("pull" in f.detail or "image" in f.detail),
    ),
    ("start_failed", lambda f: f.code == "startfailed"),
    ("stopped", lambda f: f.worker == "interrupted" or f.cancelled),
    (
        "container_failed",
        lambda f: f.in_container or f.code == "containerfailed" or f.worker == "failed",
    ),
)


def classify_job_failure(
    obs: JobObservation, worker: WorkerFailureStatus | None, *, capacity: GpuCapacity
) -> JobFailureReason:
    """Why a job that ended without success failed."""
    facts = JobFailureFacts(
        code=(obs.state_code or "").casefold(),
        detail=(obs.detail or "").casefold(),
        in_container=obs.failure_origin == "container",
        worker=worker,
        spot=capacity == "preemptible",
        cancelled=obs.status == "cancelled",
    )
    for reason, matches in JOB_FAILURE_RULES:
        if matches(facts):
            return reason
    return "provider_failed"
