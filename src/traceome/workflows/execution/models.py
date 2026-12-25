"""Define execution dependencies and the wire contract with the Parabricks worker."""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    Field,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)

from traceome.domain.contracts import (
    Crc32cChecksum,
    Digest,
    FullCrc32cChecksum,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    ServerChecksum,
    StrictFrozenContract,
    canonical_json_digest,
)
from traceome.domain.execution import (
    LogPointer,
    OutputOptions,
    SourceDrift,
    Stage2ReusePointer,
    WorkerFailureStatus,
    WorkerOperation,
    WorkerToolVersions,
)
from traceome.domain.handoffs import FastqInputs
from traceome.domain.ports import (
    ComputeJobPort,
    JobObservation,
    ObjectStorePort,
    SecretSelectorPort,
)
from traceome.domain.provenance import crc_check
from traceome.workflows.policies import EXECUTION_ESTIMATOR_POLICY, ExecutionEstimatorPolicy

WORKER_REQUEST_SCHEMA = "traceome.parabricks-worker-request/3"
WORKER_RECEIPT_SCHEMA = "traceome.parabricks-worker-receipt/3"
WORKER_FAILURE_SCHEMA = "traceome.parabricks-worker-failure/1"
FASTQ_STAGING_SCHEMA = "traceome.fastq-staging-receipt/1"

WORKER_IMAGE_ENV = "TRACEOME_WORKER_IMAGE"
"""Plain (non-secret) env var through which Stage 2 tells the worker which image it runs as."""

MAX_FAILURE_TAIL_LINES = EXECUTION_ESTIMATOR_POLICY.worker_failure_tail_lines


WORKER_TOOL_VERSIONS = WorkerToolVersions(parabricks="4.8.0-1", bwa="0.7.17-6", samtools="1.13-4")

TOOL_VERSION_ENV: Mapping[str, str] = MappingProxyType(
    {
        "parabricks": "TRACEOME_PARABRICKS_VERSION",
        "bwa": "TRACEOME_BWA_VERSION",
        "samtools": "TRACEOME_SAMTOOLS_VERSION",
    }
)

PREPARED_REF_ROLE_PREFIX = "prepared_ref:"
FASTA_ROLE = "prepared_ref:fasta"
LOG_ROLE_PREFIX = "log:"

# External constraint: Parabricks fq2bam requires uncompressed FASTA, .fai, and 5-file BWA index.
REFERENCE_INDEX_SUFFIXES: Mapping[str, str] = MappingProxyType(
    {
        ".fai": "prepared_ref:fai",
        ".amb": "prepared_ref:amb",
        ".ann": "prepared_ref:ann",
        ".bwt": "prepared_ref:bwt",
        ".pac": "prepared_ref:pac",
        ".sa": "prepared_ref:sa",
    }
)


@dataclass(frozen=True, slots=True)
class OutputContract:
    """Required and optional output roles and filenames for one worker operation."""

    required: frozenset[str] = frozenset()
    optional: frozenset[str] = frozenset()
    optional_prefixes: tuple[str, ...] = ()
    file_templates: Mapping[str, str] = MappingProxyType({})
    """``{role: filename_template}`` (``{stem}`` formatted with ``WorkerRequest.output_stem``)."""

    def declares(self, role: str) -> bool:
        """Return whether ``role`` is a declared (required or optional) output role."""
        return (
            role in self.required
            or role in self.optional
            or any(role.startswith(prefix) for prefix in self.optional_prefixes)
        )

    def missing(self, roles: frozenset[str] | set[str]) -> tuple[str, ...]:
        """Return required roles absent from ``roles`` (sorted)."""
        return tuple(sorted(self.required - set(roles)))

    def files(self, stem: str = "sample") -> dict[str, str]:
        """Render ``{role: filename}`` for this operation's declared output files."""
        return {role: template.format(stem=stem) for role, template in self.file_templates.items()}


_REFERENCE_CONTRACT = OutputContract(
    required=frozenset({FASTA_ROLE, *REFERENCE_INDEX_SUFFIXES.values()}),
)

OUTPUT_CONTRACT: Mapping[WorkerOperation, OutputContract] = MappingProxyType(
    {
        "runtime_smoke": OutputContract(),
        "pull_reference": _REFERENCE_CONTRACT,
        "prepare_reference": _REFERENCE_CONTRACT,
        "consume_prepared_reference": OutputContract(
            required=frozenset({"gvcf", "gvcf_index"}),
            optional=frozenset(
                {"duplicate_metrics", "bammetrics", "fq2bam_log", "haplotypecaller_log", "bam"}
            ),
            optional_prefixes=("qc_metrics:",),
            file_templates=MappingProxyType(
                {
                    "gvcf": "{stem}.g.vcf.gz",
                    "gvcf_index": "{stem}.g.vcf.gz.tbi",
                    "bam": "{stem}.bam",
                    "duplicate_metrics": "duplicate_metrics.txt",
                    "bammetrics": "bammetrics.txt",
                    "fq2bam_log": "fq2bam.log",
                    "haplotypecaller_log": "haplotypecaller.log",
                }
            ),
        ),
    }
)
"""Worker uploads and host verification share this contract."""


class WorkerObjectSpec(StrictFrozenContract):
    """One S3 object input or expected output named in a worker request or receipt."""

    role: OneLine
    bucket: OneLine
    key: OneLine
    byte_count: StrictInt | None = Field(default=None, ge=0)
    crc32c: Crc32cChecksum | None = None
    etag: OneLine | None = Field(default=None, exclude_if=lambda value: value is None)
    sha256: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    """Recorded SHA-256 for adopted outputs without CRC32C."""
    server_checksum: ServerChecksum | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    """The store checksum recorded alongside SHA-256 at adoption."""

    @model_validator(mode="after")
    def _fastq_identity(self) -> "WorkerObjectSpec":
        if self.role.startswith("fastq") and not (self.byte_count and (self.crc32c or self.etag)):
            raise ValueError("A FASTQ needs its size and a verified CRC32C or ETag")
        return self

    @property
    def location(self) -> str:
        """``s3://bucket/key`` locator for Journey pointers."""
        return f"s3://{self.bucket}/{self.key}"

    def pointer(self) -> LogPointer:
        return LogPointer(
            role=self.role, location=self.location, byte_count=self.byte_count, crc32c=self.crc32c
        )


class WorkerDownloadSpec(StrictFrozenContract):
    """One public HTTP/mirror file pulled by the CPU worker via ``worker_transfer``."""

    filename: OneLine
    urls: NonEmptyTuple[OneLine]
    expected_byte_count: StrictInt | None = Field(default=None, ge=0)
    expected_md5: OneLine | None = None


def _reject_dotdot(value: str) -> str:
    if ".." in value:
        raise ValueError("output_stem must not contain '..'")
    return value


OutputStem = Annotated[
    StrictStr,
    StringConstraints(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"),
    AfterValidator(_reject_dotdot),
]
"""Safe run-scoped filename stem for worker outputs (e.g. ``<sample>_<run8>_<YYYYMMDD>``)."""


class VerifiedWorkerInput(StrictFrozenContract):
    """C5: one S3 input the worker streamed and verified before running (ADR 0002)."""

    key: OneLine
    byte_count: StrictInt = Field(gt=0)
    crc32c_full: FullCrc32cChecksum
    etag: OneLine | None = Field(default=None, exclude_if=lambda v: v is None)


WorkerObjectTuple = JsonTuple[WorkerObjectSpec]


class WorkerRequest(OutputOptions):
    """One attempt's inputs, output choices, locations and failure receipt."""

    schema_version: Literal["traceome.parabricks-worker-request/3"] = WORKER_REQUEST_SCHEMA
    operation: WorkerOperation
    run_id: OneLine
    plan_id: OneLine
    reference_genome: OneLine
    bucket: OneLine
    output_prefix: OneLine
    output_stem: OutputStem = "sample"
    receipt_key: OneLine
    failure_receipt_key: OneLine
    log_prefix: OneLine
    inputs: WorkerObjectTuple = ()
    downloads: JsonTuple[WorkerDownloadSpec] = ()
    prepared_reference_prefix: OneLine | None = None
    reuse_key: Digest | None = None

    @property
    def digest(self) -> str:
        return canonical_json_digest(self.model_dump(mode="json"))

    def requested_files(self) -> dict[str, str]:
        """Bind requested outputs to this run's file names."""
        files = OUTPUT_CONTRACT[self.operation].files(self.output_stem)
        enabled = {
            "duplicate_metrics": self.duplicate_metrics,
            "bammetrics": self.bammetrics,
            "fq2bam_log": self.logfile,
            "haplotypecaller_log": self.logfile,
            "bam": self.bam_download,
        }
        return {role: name for role, name in files.items() if enabled.get(role, True)}

    def missing(self, roles: set[str]) -> tuple[str, ...]:
        wanted = OUTPUT_CONTRACT[self.operation].required | set(self.requested_files())
        if (
            self.operation == "consume_prepared_reference"
            and self.collectmultiplemetrics
            and not any(r.startswith("qc_metrics:") for r in roles)
        ):
            wanted = wanted | {"qc_metrics"}
        return tuple(sorted(wanted - roles))


class WorkerReceipt(StrictFrozenContract):
    """Secret-free success receipt with transfer-edge CRC32C, step logs and toolchain (E1/E4)."""

    schema_version: Literal["traceome.parabricks-worker-receipt/3"] = WORKER_RECEIPT_SCHEMA
    status: Literal["succeeded"] = "succeeded"
    operation: WorkerOperation
    run_id: OneLine
    plan_id: OneLine
    reference_genome: OneLine
    outputs: WorkerObjectTuple
    inputs_verified: JsonTuple[VerifiedWorkerInput] = ()
    request_digest: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    logs: WorkerObjectTuple = ()
    image: OneLine
    tool_versions: WorkerToolVersions
    worker_sha256: Digest | None = None
    elapsed_seconds: StrictInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_outputs_against_contract(self) -> "WorkerReceipt":
        contract = OUTPUT_CONTRACT[self.operation]
        roles = [item.role for item in self.outputs]
        if len(set(roles)) != len(roles):
            raise ValueError("WorkerReceipt output roles must be unique")
        if len({item.location for item in self.outputs}) != len(roles):
            raise ValueError("A worker output object cannot prove two roles")
        undeclared = sorted(role for role in roles if not contract.declares(role))
        if undeclared:
            raise ValueError(f"WorkerReceipt lists undeclared output roles: {undeclared}")
        missing = contract.missing(set(roles))
        if missing:
            raise ValueError(f"WorkerReceipt is missing required output roles: {list(missing)}")
        if self.operation in {"prepare_reference", "pull_reference"}:
            locations = {item.role: item.location for item in self.outputs}
            fasta = locations[FASTA_ROLE]
            if any(
                locations[role] != fasta + suffix
                for suffix, role in REFERENCE_INDEX_SUFFIXES.items()
            ):
                raise ValueError("Reference index roles must match the prepared FASTA")
        if any(not item.role.startswith(LOG_ROLE_PREFIX) for item in self.logs):
            raise ValueError("WorkerReceipt.logs roles must start with 'log:'")
        return self

    @property
    def digest(self) -> str:
        return canonical_json_digest(self.model_dump(mode="json"))

    def verify_request(self, request: WorkerRequest) -> None:
        """Reconcile the saved request with each input the worker consumed and each output it owes."""
        if self.request_digest != request.digest or (
            self.run_id,
            self.plan_id,
            self.operation,
            self.reference_genome,
        ) != (request.run_id, request.plan_id, request.operation, request.reference_genome):
            raise ValueError("request_mismatch")
        if len(self.inputs_verified) != len(request.inputs):
            raise ValueError("input_count_mismatch")
        for proof, item in zip(self.inputs_verified, request.inputs, strict=True):
            if (
                proof.key != item.key
                or proof.byte_count != item.byte_count
                or (item.etag and proof.etag != item.etag)
                or (crc_check(item.crc32c) == "crc32c_full" and proof.crc32c_full != item.crc32c)
            ):
                raise ValueError("input_mismatch")
        roles = {item.role: item for item in self.outputs}
        if request.missing(set(roles)):
            raise ValueError("requested_outputs_missing")
        if self.operation == "consume_prepared_reference":
            files = request.requested_files()
            for role, item in roles.items():
                name = files.get(role)
                if request.collectmultiplemetrics and role.startswith("qc_metrics:"):
                    filename = role.removeprefix("qc_metrics:")
                    if filename and "/" not in filename and filename not in {".", ".."}:
                        name = f"qc_metrics/{filename}"
                if name is None or item.key != f"{request.output_prefix.strip('/')}/{name}":
                    raise ValueError("output_role_mismatch")


class WorkerFailureReceipt(StrictFrozenContract):
    """E1: secret-checked receipt a crashed worker writes before exiting non-zero.

    ``stderr_tail`` holds at most ``MAX_FAILURE_TAIL_LINES`` lines and has every secret value
    present in the worker environment redacted. Stage 2 records only S3 ref + CRC32C pointers.
    """

    schema_version: Literal["traceome.parabricks-worker-failure/1"] = WORKER_FAILURE_SCHEMA
    status: WorkerFailureStatus = "failed"
    operation: WorkerOperation
    run_id: OneLine
    plan_id: OneLine
    reference_genome: OneLine
    step: OneLine
    exit_code: StrictInt | None = None
    stderr_tail: StrictStr = ""
    logs: WorkerObjectTuple = ()
    image: OneLine
    tool_versions: WorkerToolVersions
    worker_sha256: OneLine | None = None
    elapsed_seconds: StrictInt = Field(default=0, ge=0)
    source_drift: SourceDrift | None = None

    @model_validator(mode="after")
    def _validate_tail_bound(self) -> "WorkerFailureReceipt":
        if len(self.stderr_tail.splitlines()) > MAX_FAILURE_TAIL_LINES:
            raise ValueError(f"stderr_tail exceeds {MAX_FAILURE_TAIL_LINES} lines")
        return self


class FastqStagingReceipt(StrictFrozenContract):
    """C2 upload-branch receipt: which researcher FASTQs became which run S3 objects."""

    schema_version: Literal["traceome.fastq-staging-receipt/1"] = FASTQ_STAGING_SCHEMA
    run_id: OneLine
    sources: FastqInputs
    objects: WorkerObjectTuple

    @model_validator(mode="after")
    def _match_sources(self) -> "FastqStagingReceipt":
        if len(self.sources) != len(self.objects) or not self.objects:
            raise ValueError("FastqStagingReceipt needs exactly one object per source FASTQ")
        for idx, (source, item) in enumerate(zip(self.sources, self.objects, strict=True)):
            if item.role != f"fastq_{idx}" or item.byte_count != source.byte_count:
                raise ValueError("Staged FASTQ order or size differs from the approved inputs")
            if item.location == source.location:
                if (item.crc32c, item.etag) != (source.crc32c, source.etag):
                    raise ValueError("An in-place FASTQ must retain its approved identity")
            elif crc_check(source.crc32c) == "crc32c_full" and item.crc32c != source.crc32c:
                raise ValueError("Staged FASTQ must retain the approved whole-object CRC32C")
        return self


@dataclass(frozen=True, slots=True)
class ExecutionDeps:
    """Least-privilege ports & config injected into Stage 2 (ZERO LLM, ZERO bio APIs)."""

    compute: ComputeJobPort
    storage: ObjectStorePort
    secrets: SecretSelectorPort
    bucket: str
    worker_image: str
    read_legacy: Callable[[Stage2ReusePointer], WorkerReceipt] | None = None
    expected_worker_sha256: str | None = None
    local_worker_sha256: str | None = None
    env: tuple[tuple[str, str], ...] = ()
    secret_env: tuple[tuple[str, str], ...] = ()
    allow_unpinned_image: bool = False
    policy: ExecutionEstimatorPolicy = EXECUTION_ESTIMATOR_POLICY
    sleep: Callable[[float], None] = time.sleep
    on_heartbeat: Callable[[JobObservation], None] | None = None
    """Progress observer for CLI and SSE."""
