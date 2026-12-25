"""Completed execution steps shared by the retry path and the Journey feed."""

from collections.abc import Iterable
from typing import ClassVar, Literal, Self

from pydantic import Field, StrictBool, StrictInt, model_validator

from traceome.domain.contracts import (
    JsonTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
)
from traceome.domain.events import JourneyEvent
from traceome.domain.execution import (
    EXECUTION_JOB_OBSERVED_EVENT,
    EXECUTION_JOB_REQUESTED_EVENT,
    EXECUTION_JOB_SUBMITTED_EVENT,
    ExecutionJobObservedPayload,
    ExecutionJobRequestedPayload,
    ExecutionJobSubmittedPayload,
    JobTiming,
    LogPointers,
    SourceDrift,
    WorkerOperation,
    WorkerToolVersions,
)
from traceome.domain.faults import ProviderError
from traceome.domain.ports import SecretSelectorCheck
from traceome.domain.provenance import ArtifactLineRecord, ArtifactLineRecords, crc_check
from traceome.domain.vocab import ArtifactAction

EXECUTION_PREFLIGHT_VERIFIED_EVENT = "ExecutionPreflightVerified"
PREPARED_REFERENCE_REUSED_EVENT = "PreparedReferenceReused"
FASTQ_INPUTS_STAGED_EVENT = "FastqInputsStaged"
SOURCE_DRIFTED_EVENT = "SourceDrifted"


TERMINAL_JOB_STATUSES = frozenset({"succeeded", "failed", "cancelled"})

type JobRecord = ExecutionJobObservedPayload | ExecutionJobSubmittedPayload


class JobHistory:
    """Separate unacknowledged requests, provider jobs and observations at one cutoff."""

    def __init__(self, events: Iterable[JourneyEvent]) -> None:
        self.pending: dict[str, ExecutionJobRequestedPayload] = {}
        self.latest: dict[str, JobRecord] = {}
        self.by_name: dict[str, ExecutionJobSubmittedPayload] = {}
        self.submission_ids: dict[str, str] = {}
        for event in events:
            if event.event_type == EXECUTION_JOB_REQUESTED_EVENT:
                request = ExecutionJobRequestedPayload.model_validate(event.payload)
                if request.job_name in self.pending or request.job_name in self.by_name:
                    raise ValueError("Repeated job request")
                self.pending[request.job_name] = request
            elif event.event_type == EXECUTION_JOB_SUBMITTED_EVENT:
                job = ExecutionJobSubmittedPayload.model_validate(event.payload)
                self.record_submission(job)
                self.submission_ids[event.event_id] = job.job_id
            elif event.event_type == EXECUTION_JOB_OBSERVED_EVENT:
                self.record_observation(ExecutionJobObservedPayload.model_validate(event.payload))

    def record_observation(self, obs: ExecutionJobObservedPayload) -> None:
        """A terminal receipt may gain missing timing data but cannot change status or charges."""
        prior = self.latest.get(obs.job_id)
        named = self.by_name.get(obs.job_name)
        if (
            (named and named.job_id != obs.job_id)
            or obs.job_name in self.pending
            or (prior and (obs.job_name, obs.operation) != (prior.job_name, prior.operation))
        ):
            raise ValueError("Job observation differs from its recorded identity")
        if prior and prior.status in TERMINAL_JOB_STATUSES:
            timing = prior.timing
            if obs.status != prior.status or (
                timing
                and any(
                    getattr(timing, key) is not None and getattr(obs, key) != getattr(timing, key)
                    for key in JobTiming.model_fields
                )
            ):
                raise ValueError("Job observation contradicts a terminal result")
        self.latest[obs.job_id] = obs

    def record_submission(self, job: ExecutionJobSubmittedPayload) -> None:
        """Bind one provider ID to one named attempt before accepting a charge."""
        if self.by_name.get(job.job_name) == job:
            return
        if job.job_id in self.latest or job.job_name in self.by_name:
            raise ValueError("Submission reuses a recorded job identity")
        pending = self.pending.get(job.job_name)
        if pending and not job.matches(pending):
            raise ValueError("Submission differs from the recorded job request")
        self.pending.pop(job.job_name, None)
        self.latest[job.job_id] = self.by_name[job.job_name] = job

    def request_digest(self, name: str) -> str | None:
        job = self.by_name.get(name) or self.pending.get(name)
        return job.request_digest if job else None

    def needs_status(self, name: str) -> bool:
        """A completed worker upload cannot confirm the provider state or billed duration."""
        job = self.by_name.get(name)
        if job is None:
            return name in self.pending
        latest = self.latest[job.job_id]
        return latest.status not in TERMINAL_JOB_STATUSES

    def completed_job(self, name: str) -> JobRecord:
        job = self.by_name.get(name)
        if not job:
            raise ProviderError("semantic", "receipt_has_no_recorded_submission")
        latest = self.latest[job.job_id]
        if latest.status != "succeeded":
            raise ProviderError("semantic", "worker_receipt_job_mismatch")
        return latest


class RecordedDrift(SourceDrift):
    operation: WorkerOperation
    job_id: OneLine


class SelectorReceipt(SecretSelectorCheck):
    env: OneLine


class ExecutionPreflight(StrictFrozenContract):
    event_type: ClassVar[str] = EXECUTION_PREFLIGHT_VERIFIED_EVENT
    worker_image: OneLine
    tool_versions: WorkerToolVersions
    secret_selectors: JsonTuple[SelectorReceipt]


class PreparedReferenceReused(StrictFrozenContract):
    event_type: ClassVar[str] = PREPARED_REFERENCE_REUSED_EVENT
    reference_genome: OneLine
    receipt_key: OneLine
    object_count: StrictInt = Field(gt=0)
    artifact_lines: ArtifactLineRecords

    @model_validator(mode="after")
    def _verify_lines(self) -> Self:
        if self.object_count != len(self.artifact_lines) or any(
            (line.action, line.check, line.actor) != ("reused", "receipt_trusted", "host")
            for line in self.artifact_lines
        ):
            raise ValueError("Reference reuse must account for each verified object")
        return self


TransferMode = Literal["uploaded", "in_place", "copied"]
TransferModes = JsonTuple[TransferMode]
_TRANSFER_ACTION: dict[TransferMode, ArtifactAction] = {
    "uploaded": "created",
    "in_place": "staged_in_place",
    "copied": "copied",
}


def staging_lines(objects: LogPointers, modes: TransferModes | None) -> ArtifactLineRecords:
    return tuple(
        ArtifactLineRecord(
            location=item.location,
            action=_TRANSFER_ACTION[mode] if mode is not None else "reused",
            check=crc_check(item.crc32c),
            actor="worker",
            byte_count=item.byte_count,
            crc32c=item.crc32c,
        )
        for item, mode in zip(
            objects, modes if modes is not None else (None,) * len(objects), strict=True
        )
    )


class FastqInputsStaged(StrictFrozenContract):
    event_type: ClassVar[str] = FASTQ_INPUTS_STAGED_EVENT
    receipt_key: OneLine
    objects: LogPointers = Field(min_length=1)
    sources: OneLineTuple
    modes: TransferModes | None
    reused: StrictBool
    artifact_lines: ArtifactLineRecords

    @model_validator(mode="after")
    def _verify_transfer(self) -> Self:
        if (
            len(self.objects) != len(self.sources)
            or self.reused != (self.modes is None)
            or self.artifact_lines != staging_lines(self.objects, self.modes)
        ):
            raise ValueError("Staged inputs differ from the recorded transfer")
        return self


type ExecutionStep = ExecutionPreflight | PreparedReferenceReused | FastqInputsStaged


def recorded_steps(events: Iterable[JourneyEvent]) -> list[ExecutionStep]:
    """Check saved receipts before the execution stage can contact a provider."""
    steps: list[ExecutionStep] = []
    for event in events:
        if event.event_type == EXECUTION_PREFLIGHT_VERIFIED_EVENT:
            steps.append(ExecutionPreflight.model_validate(event.payload))
        elif event.event_type == PREPARED_REFERENCE_REUSED_EVENT:
            steps.append(PreparedReferenceReused.model_validate(event.payload))
        elif event.event_type == FASTQ_INPUTS_STAGED_EVENT:
            steps.append(FastqInputsStaged.model_validate(event.payload))
    return steps
