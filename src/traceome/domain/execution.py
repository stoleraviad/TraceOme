"""Values fixed by the execution proposal and shared with reviews and receipts."""

from typing import Annotated, Final, Literal

from pydantic import (
    AfterValidator,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from traceome.domain.contracts import (
    Crc32cChecksum,
    Digest,
    JsonTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.immutable import read_only_json
from traceome.domain.index_source import (
    BuildFromFasta,
    IndexSource,
    PrebuiltGalaxyManifest,
    ReusePreparedS3Index,
)
from traceome.domain.vocab import GpuCapacity, JobFailureReason, JobStatus, ReferenceSourceKind


class OutputOptions(StrictFrozenContract):
    """One set of file choices for estimates, approved plans, reuse and worker requests."""

    emit_gvcf: Literal[True] = True
    duplicate_metrics: StrictBool = True
    logfile: StrictBool = True
    bammetrics: StrictBool = True
    collectmultiplemetrics: StrictBool = True
    bam_download: StrictBool = False

    @field_validator("emit_gvcf", mode="before")
    @classmethod
    def _gvcf_required(cls, value: object) -> Literal[True]:
        if value is not True:
            raise ValueError("Every execution must produce a gVCF")
        return True


OPTIONAL_OUTPUTS = frozenset(OutputOptions.model_fields) - {"emit_gvcf"}


class ExecutionParameters(OutputOptions):
    """Output choices and compute settings bound at plan approval."""

    h100_disk_gib: StrictInt = Field(ge=50)
    cpu_disk_gib: StrictInt = Field(ge=50)
    h100_estimated_minutes: StrictInt = Field(ge=1)
    gpu_timeout_seconds: StrictInt | None = Field(default=14_400, ge=300, le=604800)
    cpu_timeout_seconds: StrictInt | None = Field(default=14_400, ge=300, le=604800)
    gpu_hardware: OneLine = "h100:1"
    cpu_hardware: OneLine = "amd:16"
    gpu_capacity: GpuCapacity
    """Capacity comes from the approved plan. Reading a plan must never choose a default."""


class ReferenceSelection(StrictFrozenContract):
    """Verified reference: the planner's ``ReferenceChoice`` + metadata copied by code (S4)."""

    accession: OneLine
    assembly_name: OneLine
    paired_accession: OneLine | None = None
    """NCBI's GCA_ ↔ GCF_ twin of ``accession``, copied from the observed record."""
    organism_name: OneLine
    taxon_id: StrictInt = Field(ge=1)
    reference_bases: StrictInt = Field(ge=1)
    index_source: IndexSource = BuildFromFasta(rationale="Build from the selected NCBI FASTA.")
    companion_fasta_url: OneLine | None = None
    companion_md5: OneLine | None = None
    source: ReferenceSourceKind = "ncbi_datasets"
    fallback_from: ReferenceSourceKind | None = None
    attempts: StrictInt = Field(default=1, ge=1)
    rationale: Text

    @property
    def galaxy(self) -> PrebuiltGalaxyManifest | None:
        if isinstance(self.index_source, ReusePreparedS3Index):
            return self.index_source.galaxy
        return self.index_source if isinstance(self.index_source, PrebuiltGalaxyManifest) else None


class CostRate(StrictFrozenContract):
    """A quoted hourly rate with its source and observation time."""

    hardware: OneLine
    capacity: GpuCapacity
    usd_cents_per_hour: StrictInt = Field(ge=0)
    source: OneLine
    """The provider call that returned it, or ``policy price table`` when no live rate was read."""
    pulled_at: OneLine | None = None
    """UTC time of the live pull; ``None`` for a policy table rate."""


class CostLine(StrictFrozenContract):
    """One compute job of the Gate 1 cost estimate (integer cents; never a quote)."""

    job: Literal["gpu_parabricks", "cpu_reference_prep"]
    hardware: OneLine
    estimated_minutes: StrictInt = Field(ge=0)
    usd_cents_per_hour: StrictInt = Field(ge=0)
    usd_cents: StrictInt = Field(ge=0)
    capacity: GpuCapacity = "on_demand"
    rate_source: OneLine = "policy price table"
    pulled_at: OneLine | None = None


class CostEstimate(StrictFrozenContract):
    """Gate 1 compute cost, explicitly labelled ``"estimate"`` (price table × estimated minutes)."""

    label: Literal["estimate"] = "estimate"
    currency: Literal["USD"] = "USD"
    lines: JsonTuple[CostLine] = ()
    total_usd_cents: StrictInt = Field(ge=0)
    display: OneLine
    reuses_stage2_outputs: StrictBool = False
    gpu_rates: JsonTuple[CostRate] = ()
    """Both GPU capacities' rates, side by side, so the researcher can amend ``gpu_capacity``."""
    price_problem: Text | None = None
    """Why live rates were not used (e.g. the pull failed); ``None`` when they were."""
    note: Text


WORKER_CONTRACT_VERSION = 3
STAGE2_REUSE_PREFIX = f"stage2-reuse/v{WORKER_CONTRACT_VERSION}"
ADOPTED_PREFIX = f"adopted/v{WORKER_CONTRACT_VERSION}"


def reuse_pointer_key(reuse_key: str) -> str:
    return f"{STAGE2_REUSE_PREFIX}/{reuse_key}.json"


class BioNebOrigin(StrictFrozenContract):
    sample: OneLine
    manifest_sha256: Digest


class Stage2ReusePointer(StrictFrozenContract):
    """Gate 1 binds the exact receipt and its origin. Execution rechecks both before reuse."""

    reuse_key: Digest
    receipt_digest: Digest
    bioneb: BioNebOrigin | None = Field(default=None, exclude_if=lambda value: value is None)
    run_id: Uuid
    plan_id: Uuid
    reference_genome: OneLine
    bucket: OneLine
    receipt_key: OneLine
    output_prefix: OneLine
    image: OneLine

    def require_match(self, key: str | None, reference: str) -> None:
        """The same receipt must match the offer, approval and verification."""
        if key is None:
            raise ValueError("reuse_source requires stage2_reuse_key")
        if self.reuse_key != key or self.reference_genome != reference:
            raise ValueError("Reuse source disagrees with the approved inputs")

    @property
    def adopted(self) -> bool:
        run = self.output_prefix.partition("/")[0]
        return not self.bioneb and self.receipt_key == f"{ADOPTED_PREFIX}/{run}/receipt.json"

    @property
    def label(self) -> str:
        if self.bioneb:
            return f"BioNeb {self.output_prefix.split('/')[0]} (sample {self.bioneb.sample})"
        return self.run_id


WorkerOperation = Literal[
    "runtime_smoke",
    "pull_reference",
    "prepare_reference",
    "consume_prepared_reference",
]
"""Supported deterministic worker container operations (CPU puller/indexer + GPU Parabricks)."""


class WorkerToolVersions(StrictFrozenContract):
    """Pinned toolchain baked into the worker image (E4); feeds ``prepared_reference_prefix``."""

    parabricks: OneLine
    bwa: OneLine
    samtools: OneLine


class SourceDrift(StrictFrozenContract):
    """S4: a public reference source whose publisher MD5 disagreed on the first fetch AND on the
    one re-fetch (a real drift, recorded as a conflict — never silently accepted)."""

    url: OneLine
    expected_md5: OneLine
    actual_md5: OneLine
    attempts: StrictInt = Field(default=2, ge=2)


WorkerFailureStatus = Literal["failed", "interrupted"]
"""How the worker ended: a step failed, or it received SIGTERM (a spot preemption or another outside stop)."""


class LogPointer(StrictFrozenContract):
    role: OneLine
    location: OneLine
    byte_count: StrictInt | None = Field(ge=0)
    crc32c: Crc32cChecksum | None


LogPointers = JsonTuple[LogPointer]


class FailurePointer(StrictFrozenContract):
    """Reference a failure receipt without copying its stderr or log contents into a Journey."""

    location: OneLine
    byte_count: StrictInt = Field(ge=0)
    crc32c: Crc32cChecksum | None


class MalformedFailure(FailurePointer):
    malformed: Literal[True] = True


class RecordedFailure(FailurePointer):
    status: WorkerFailureStatus
    step: OneLine
    exit_code: StrictInt | None
    logs: LogPointers
    source_drift: SourceDrift | None = Field(default=None, exclude_if=lambda v: v is None)


WorkerFailure = RecordedFailure | MalformedFailure


class JobTiming(StrictFrozenContract):
    created_at: OneLine | None
    started_at: OneLine | None
    finished_at: OneLine | None
    queue_seconds: float | None = Field(ge=0, allow_inf_nan=False)
    run_seconds: float | None = Field(ge=0, allow_inf_nan=False)


class ExecutionSummary(StrictFrozenContract):
    """Describe the actual receipt and outputs, including the source of cross-run reuse."""

    bucket: OneLine
    receipt_key: OneLine
    reused_from_run_id: Uuid | None
    bioneb_origin: OneLine | None
    job_id: OneLine
    gpu_hardware: OneLine
    gpu_timeout_seconds: StrictInt | None = Field(ge=300, le=604800)
    h100_disk_gib: StrictInt = Field(ge=50)
    bam_download: StrictBool
    elapsed_seconds: StrictInt = Field(ge=0)
    output_roles: OneLineTuple = Field(min_length=1)
    image: OneLine
    tool_versions: WorkerToolVersions
    logs: LogPointers
    timing: JobTiming | None

    @model_validator(mode="after")
    def _origin(self) -> "ExecutionSummary":
        if self.bioneb_origin and not self.reused_from_run_id:
            raise ValueError("An adopted receipt must name its source run")
        if len(set(self.output_roles)) != len(self.output_roles):
            raise ValueError("Each output role must be unique")
        return self


EXECUTION_JOB_REQUESTED_EVENT = "ExecutionJobRequested"
EXECUTION_JOB_SUBMITTED_EVENT = "ExecutionJobSubmitted"
EXECUTION_JOB_OBSERVED_EVENT = "ExecutionJobObserved"


class ExecutionJobRequestedPayload(StrictFrozenContract):
    """The approved worker request and provider spec before a possible charge."""

    operation: WorkerOperation
    job_name: OneLine
    request_digest: Digest
    spec_digest: OneLine


class ExecutionJobSubmittedPayload(StrictFrozenContract):
    request_digest: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    spec_digest: OneLine | None = Field(default=None, exclude_if=lambda v: v is None)
    timing: JobTiming | None = Field(default=None, exclude_if=lambda v: v is None)
    operation: WorkerOperation
    job_id: OneLine
    job_name: OneLine
    status: JobStatus
    reused: StrictBool
    disk_size: OneLine
    timeout_seconds: StrictInt | None = Field(ge=300)
    capacity: GpuCapacity
    image: OneLine
    secret_selectors: Annotated[dict[OneLine, OneLine], AfterValidator(read_only_json)]

    def matches(self, request: ExecutionJobRequestedPayload) -> bool:
        """Recovery and cost projections must identify the same submitted work."""
        return (
            self.operation == request.operation
            and self.job_name == request.job_name
            and self.request_digest == request.request_digest
            and self.spec_digest == request.spec_digest
        )


class ExecutionJobObservedPayload(JobTiming):
    operation: WorkerOperation
    job_id: OneLine
    job_name: OneLine
    status: JobStatus
    exit_code: StrictInt | None
    state_code: OneLine | None
    detail: Text | None
    failure_reason: JobFailureReason | None
    worker_failure: WorkerFailure | None

    @property
    def timing(self) -> JobTiming:
        """Preserve a recorded duration even when the provider omitted individual timestamps."""
        return JobTiming.model_validate(self.model_dump(include=set(JobTiming.model_fields)))

    @model_validator(mode="after")
    def _failure(self) -> "ExecutionJobObservedPayload":
        if (self.status in {"failed", "cancelled"}) != (self.failure_reason is not None):
            raise ValueError("Only failed or cancelled jobs require a failure reason")
        if self.worker_failure and self.failure_reason is None:
            raise ValueError("A worker failure requires a failed job")
        return self


class JobActual(StrictFrozenContract):
    """One compute job as the provider reported it, priced at the rate its plan was approved at."""

    operation: OneLine
    job_id: OneLine
    status: OneLine
    hardware: OneLine
    capacity: OneLine
    """Capacity at submission, then the estimate, otherwise unknown."""
    failure_reason: JobFailureReason | None = None
    """Failed attempts still contribute to the cost."""
    queue_seconds: float | None = None
    run_seconds: float | None = None
    usd_cents_per_hour: StrictInt | None = Field(default=None, ge=0)
    rate_source: OneLine | None = None
    usd_cents: StrictInt | None = Field(default=None, ge=0)
    """``None`` when the provider gave no run window or the approved estimate had no rate."""


class TokenActual(StrictFrozenContract):
    """Model usage summed over every recorded run of one agent role."""

    role: OneLine
    runs: StrictInt = Field(ge=0)
    requests: StrictInt = Field(ge=0)
    unmeasured_requests: StrictInt = Field(ge=0, default=0)
    scripted_requests: StrictInt = Field(ge=0, default=0)
    failed_requests: StrictInt = Field(ge=0, default=0)
    input_tokens: StrictInt = Field(ge=0)
    output_tokens: StrictInt = Field(ge=0)


class RunActuals(StrictFrozenContract):
    """What the run actually used, beside what Gate 1 estimated (a projection, never stored)."""

    label: Literal["actual"] = "actual"
    currency: Literal["USD"] = "USD"
    jobs: JsonTuple[JobActual] = ()
    compute_usd_cents: StrictInt = Field(default=0, ge=0)
    unpriced_job_ids: JsonTuple[OneLine] = ()
    unconfirmed_job_names: OneLineTuple = ()
    estimate: CostEstimate | None = None
    tokens: JsonTuple[TokenActual] = ()
    input_tokens: StrictInt = Field(default=0, ge=0)
    output_tokens: StrictInt = Field(default=0, ge=0)
    note: Text

    @property
    def partial_compute(self) -> bool:
        return bool(self.unconfirmed_job_names or self.unpriced_job_ids)

    @property
    def unmeasured_requests(self) -> int:
        return sum(t.unmeasured_requests for t in self.tokens)

    @property
    def scripted_requests(self) -> int:
        return sum(t.scripted_requests for t in self.tokens)

    @property
    def failed_requests(self) -> int:
        return sum(t.failed_requests for t in self.tokens)


ACTUALS_NOTE: Final = (
    "Actual (estimated): provider-reported container run time x the hourly rate recorded on the "
    "Gate 1 estimate each job was approved under (spot or on-demand); excludes queueing, storage "
    "and egress, and is not the invoice. Tokens are counts only (no price table)."
)
