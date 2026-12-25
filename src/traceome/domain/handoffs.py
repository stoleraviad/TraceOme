"""Define the inputs and recorded outcomes of the four stages."""

import re
from collections.abc import Iterable
from typing import Annotated, Final, Literal, Self

from pydantic import AfterValidator, Field, StrictInt, model_validator

from traceome.domain.contracts import (
    ArtifactProof,
    BucketName,
    Crc32cChecksum,
    Digest,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.events import (
    ArtifactRefTuple,
    EventPointer,
    JourneyEvent,
    UtcTimestamp,
)
from traceome.domain.execution import (
    ExecutionParameters,
    ExecutionSummary,
    ReferenceSelection,
    Stage2ReusePointer,
)
from traceome.domain.faults import Fault
from traceome.domain.grounding import COORDINATE_RE, HGVS_RE, RSID_RE, CitedTuple
from traceome.domain.lineage import FollowUpOrigin
from traceome.domain.observations import InvestigationFindings, require_alternatives, same_allele
from traceome.domain.provenance import ArtifactLineRecords
from traceome.domain.report import ReportSections, report_basis_digest
from traceome.domain.review import ReviewReceipt, ReviewRequest
from traceome.domain.vocab import RunMode, TargetSource

FastqLocationKind = Literal["local", "s3"]
"""Where a researcher FASTQ lives: an absolute local path or an ``s3://bucket/key`` object."""


def split_s3_uri(location: str) -> tuple[str, str]:
    """Split ``s3://bucket/key`` into ``(bucket, key)`` or raise ``ValueError``."""
    if not location.startswith("s3://"):
        raise ValueError(f"not an s3:// URI: {location!r}")
    bucket, sep, key = location.removeprefix("s3://").partition("/")
    if not bucket or not sep or not key or key.endswith("/"):
        raise ValueError(f"invalid s3:// object URI: {location!r}")
    return bucket, key


class FastqInput(StrictFrozenContract):
    """One researcher FASTQ named by location plus the identity observed at intake (C1, ADR 0002).

    FASTQs are never copied into the local CAS. Intake records ``stat`` identity for a local
    path (``byte_count`` + ``mtime_ns``) or ``HEAD`` identity for an S3 object (``byte_count`` +
    ``crc32c``/``etag``); Stage 2 compares it once at the upload/copy transfer edge.
    """

    location: OneLine
    byte_count: StrictInt = Field(gt=0)
    mtime_ns: StrictInt | None = Field(default=None, ge=0)
    crc32c: Crc32cChecksum | None = None
    etag: OneLine | None = None
    media_type: OneLine = "application/gzip"

    @property
    def kind(self) -> FastqLocationKind:
        """``"s3"`` for ``s3://`` URIs, otherwise ``"local"``."""
        return "s3" if self.location.startswith("s3://") else "local"

    @property
    def basename(self) -> str:
        """Final path/key component (used for deterministic staged object keys)."""
        return self.location.rstrip("/").rsplit("/", 1)[-1]

    @model_validator(mode="after")
    def _validate_identity_for_kind(self) -> "FastqInput":
        if self.kind == "s3":
            split_s3_uri(self.location)
            if self.crc32c is None and self.etag is None:
                raise ValueError("an s3:// FastqInput requires its HEAD crc32c or etag identity")
            if self.mtime_ns is not None:
                raise ValueError("an s3:// FastqInput carries no local mtime_ns")
        else:
            if "://" in self.location or not self.location.startswith("/"):
                raise ValueError("a local FastqInput location must be an absolute path")
            if self.mtime_ns is None:
                raise ValueError("a local FastqInput requires its stat mtime_ns identity")
        return self


def distinct_fastqs(inputs: tuple[FastqInput, ...]) -> tuple[FastqInput, ...]:
    """Inspectors resolve locations. Two separate files may contain identical reads."""
    if len({item.location for item in inputs}) != len(inputs):
        raise ValueError("fastq_inputs must not repeat a location")
    return inputs


FastqInputs = Annotated[NonEmptyTuple[FastqInput], AfterValidator(distinct_fastqs)]


_GENE_HINT_RE = re.compile(r"^(?P<gene>[A-Za-z][A-Za-z0-9-]{0,29})(?:\s+(?P<change>\S*[0-9]\S*))?$")
TARGET_HINT_SHAPES = (
    "a coordinate 'contig:pos' or 'contig:pos REF>ALT' (pos >= 1, alleles A/C/G/T/N), "
    "an rsID ('rs' + digits), or a gene symbol optionally followed by one change token "
    "(e.g. 'BRAF V600E', 'BRCA1 c.68_69delAG')"
)
"""Supported forms of an SNV hint."""


def target_hint_problem(hint: str) -> str | None:
    """Check the hint syntax and allele shape. Investigation verifies the stated site."""
    cleaned = " ".join(hint.split())
    coord = COORDINATE_RE.fullmatch(cleaned)
    if coord is not None:
        if int(coord.group("pos").replace(",", "")) < 1:
            return f"{cleaned!r}: a position must be >= 1"
        if same_allele(coord["ref"], coord["alt"]):
            return f"{cleaned!r}: REF and ALT must differ"
        return None
    if ":" in cleaned:
        return f"{cleaned!r} is not a coordinate of the form 'contig:pos [REF>ALT]' (A/C/G/T/N)"
    if RSID_RE.fullmatch(cleaned) is not None:
        return None
    if re.match(r"^rs[0-9]", cleaned, re.IGNORECASE):
        return f"{cleaned!r} is not an rsID ('rs' followed by digits only)"
    if _GENE_HINT_RE.fullmatch(cleaned) is not None:
        return None
    return f"{cleaned!r} is not a target hint; expected {TARGET_HINT_SHAPES}"


def _check_target_hint(hint: str) -> str:
    problem = target_hint_problem(hint)
    if problem is not None:
        raise ValueError(problem)
    return hint


TargetHint = Annotated[OneLine, AfterValidator(_check_target_hint)]
"""A researcher SNV hint in one of the closed ``TARGET_HINT_SHAPES``."""

TargetHintTuple = JsonTuple[TargetHint]


ReviewCheckpoint = Annotated[Text, Field(max_length=1024)]
"""A researcher's explicit request to review findings before the report is prepared."""


class RunRequest(StrictFrozenContract):
    """Initial researcher submission entering Stage 1 (Planning).

    ``fastq_inputs`` name researcher FASTQs in place (local path or ``s3://``) with their
    intake identity; ``paper_artifacts`` are small CAS artifacts whose ``journey_id`` need not
    match ``run_id`` (forked or reused Runs may reference a prior Journey's papers).
    """

    run_id: Uuid
    sample_id: OneLine
    fastq_inputs: FastqInputs
    paper_artifacts: ArtifactRefTuple = ()
    target_hints: TargetHintTuple = ()
    research_question: Text
    review_checkpoint: ReviewCheckpoint | None = None
    requested_by: OneLine
    requested_at: UtcTimestamp
    origin: FollowUpOrigin | None = Field(default=None, exclude_if=lambda v: v is None)


class TargetSite(StrictFrozenContract):
    """One candidate variant or genomic target site carried into Stage 3 (Investigation)."""

    label: OneLine
    source: TargetSource
    stated_assembly: OneLine | None
    contig: OneLine | None = None
    position: StrictInt | None = Field(default=None, ge=1)
    ref: OneLine | None = None
    alt: OneLine | None = None
    gene: OneLine | None = None
    change: OneLine | None = None
    citations: CitedTuple = ()

    def _names_paper_subject(self) -> bool:
        """An editable label must identify the structured subject or one source identifier."""
        if RSID_RE.fullmatch(self.label) or HGVS_RE.fullmatch(self.label):
            return True
        match = _GENE_HINT_RE.fullmatch(self.label)
        if not match:
            return False
        if self.gene:
            return match["gene"] == self.gene and match["change"] in (None, self.change)
        return self.position is None and self.label == self.citations[0].value

    @model_validator(mode="after")
    def _validate_target_invariants(self) -> "TargetSite":
        if self.position is not None and self.contig is None:
            raise ValueError("a genomic position requires a contig")
        if (self.ref is not None or self.alt is not None) and self.position is None:
            raise ValueError("ref/alt alleles require a genomic position and contig")
        require_alternatives(self.ref, self.alt)
        label = COORDINATE_RE.fullmatch(self.label.strip())
        if label and (
            label["contig"] != self.contig
            or int(label["pos"].replace(",", "")) != self.position
            or (
                label["ref"]
                and (label["ref"].upper(), label["alt"].upper())
                != ((self.ref or "").upper(), (self.alt or "").upper())
            )
        ):
            raise ValueError("coordinate label disagrees with the proposed site")
        if self.change is not None and self.gene is None:
            raise ValueError("a variant change requires a gene")
        if self.source == "paper_discovered":
            if not self.citations:
                raise ValueError("a paper_discovered target must carry at least one Cited span")
            for token in (self.gene, self.change, self.contig, self.ref, self.alt):
                if token and len(token.split()) != 1:
                    raise ValueError("Each gene, change, contig and allele must be a single token")
            if not label and not self._names_paper_subject():
                raise ValueError(
                    "Use the matching coordinate, gene, gene and change, rsID or HGVS name as the paper label."
                )
        return self


TargetSiteTuple = JsonTuple[TargetSite]


def parse_target_hint(hint: str, *, stated_assembly: str | None = None) -> TargetSite:
    """Parse one researcher target hint (``chr17:43094464 G>A``, ``rs1234``, gene [change]).

    Raises ``ValueError`` for a hint outside ``TARGET_HINT_SHAPES``: a malformed hint is refused,
    never kept as a silent label-only target. A gene or rsID hint stays label-only (Stage 3 places
    or marks it ``unresolved_target``).
    """
    cleaned = " ".join(_check_target_hint(hint).split())
    match = COORDINATE_RE.fullmatch(cleaned)
    if match is not None:
        return TargetSite(
            label=cleaned,
            source="user_request",
            stated_assembly=stated_assembly,
            contig=match.group("contig"),
            position=int(match.group("pos").replace(",", "")),
            ref=match.group("ref").upper() if match.group("ref") else None,
            alt=match.group("alt").upper() if match.group("alt") else None,
        )
    return TargetSite(
        label=cleaned,
        source="user_request",
        stated_assembly=stated_assembly,
    )


class TargetList(StrictFrozenContract):
    """Canonical Stage 1 milestone listing candidate SNVs/genes for Stage 3 (Investigation)."""

    target_list_id: Uuid
    run_id: Uuid
    targets: TargetSiteTuple
    basis_digest: Digest
    supersedes_event_id: Uuid | None = None


class RunAssembly(StrictFrozenContract):
    """The NCBI assembly approved at planning and its paired accession, if recorded."""

    accession: OneLine
    paired_accession: OneLine | None = None
    assembly_name: OneLine | None = None

    @property
    def accessions(self) -> frozenset[str]:
        """The run accession and its paired accession (strict placement accepts either)."""
        return frozenset(a for a in (self.accession, self.paired_accession) if a)

    @property
    def label(self) -> str:
        """Human label, e.g. ``GRCh38.p14 (GCF_000001405.40)``."""
        return f"{self.assembly_name} ({self.accession})" if self.assembly_name else self.accession


class ApprovedExecutionPlan(StrictFrozenContract):
    """Canonical Stage 1 milestone authorizing Stage 2 (Execution) via exact HITL binding."""

    plan_id: Uuid
    run_id: Uuid
    reference_genome: OneLine
    pipeline_name: OneLine
    parameters: ExecutionParameters
    reference_selection: ReferenceSelection
    fastq_inputs: FastqInputs
    plan_digest: Digest
    approval_receipt: ReviewReceipt
    run_assembly: RunAssembly
    supersedes_event_id: Uuid | None = None
    stage2_reuse_key: Digest | None = None
    """Stage 2 can publish a verified reuse pointer only at this key."""
    reuse_source: Stage2ReusePointer | None = None
    """The approved source and receipt are part of the plan digest."""

    @model_validator(mode="after")
    def _verify_exact_approval_binding(self) -> "ApprovedExecutionPlan":
        if self.run_assembly.accession != self.reference_genome:
            raise ValueError("run_assembly.accession must equal reference_genome")
        if (
            self.reference_selection.accession != self.reference_genome
            or self.run_assembly.paired_accession != self.reference_selection.paired_accession
            or self.run_assembly.assembly_name not in (None, self.reference_selection.assembly_name)
        ):
            raise ValueError("Reference selection disagrees with the approved assembly")
        if self.approval_receipt.decision.action != "approve":
            raise ValueError("ApprovedExecutionPlan requires an 'approve' ReviewReceipt")
        if self.approval_receipt.decision.basis_digest != self.plan_digest:
            raise ValueError("approval_receipt basis_digest does not match plan_digest")
        if self.reuse_source is not None:
            self.reuse_source.require_match(self.stage2_reuse_key, self.reference_genome)
        return self


class VerifiedExecutionOutputs(StrictFrozenContract):
    """Bind each output role to its proof and preserve the exact reference used."""

    run_id: Uuid
    plan_id: Uuid
    plan_digest: Digest
    reference_genome: OneLine
    run_assembly: RunAssembly
    outputs: NonEmptyTuple[ArtifactProof]
    execution_summary: ExecutionSummary
    supersedes_event_id: Uuid | None = None
    artifact_lines: ArtifactLineRecords = ()
    """One card line per output (and per freshly prepared reference object): ADR 0007."""

    @model_validator(mode="after")
    def _run_assembly_is_the_reference(self) -> "VerifiedExecutionOutputs":
        if self.run_assembly.accession != self.reference_genome:
            raise ValueError("run_assembly.accession must equal reference_genome")
        if len(self.execution_summary.output_roles) != len(self.outputs):
            raise ValueError("Each execution output role needs its own proof")
        if len({p.location for p in self.outputs}) != len(self.outputs):
            raise ValueError("Execution roles require distinct objects")
        return self

    def proof(self, role: str) -> ArtifactProof | None:
        return next(
            (
                proof
                for key, proof in zip(
                    self.execution_summary.output_roles, self.outputs, strict=True
                )
                if key == role
            ),
            None,
        )


class InvestigationOutcome(StrictFrozenContract):
    """Canonical Stage 3 milestone passed to Stage 4 (Reporting)."""

    run_id: Uuid
    target_list_id: Uuid
    reference_genome: OneLine
    findings: InvestigationFindings
    citations: CitedTuple = ()
    evidence_pointers: NonEmptyTuple[EventPointer]
    basis_digest: Digest
    approval_receipt: ReviewReceipt | None
    supersedes_event_id: Uuid | None = None

    @model_validator(mode="after")
    def _verify_optional_receipt_binding(self) -> "InvestigationOutcome":
        if self.approval_receipt is not None:
            if self.approval_receipt.decision.action != "approve":
                raise ValueError("InvestigationOutcome approval_receipt requires 'approve'")
            if self.approval_receipt.decision.basis_digest != self.basis_digest:
                raise ValueError("approval_receipt basis_digest does not match investigation basis")
        return self


class GroundedReport(StrictFrozenContract):
    """Canonical Stage 4 milestone: deterministic facts bound to exact HITL Gate 3 approval.

    ``basis_digest`` is the digest of exactly what is published (``report_basis_digest``), so an
    approval can never cover a page other than the one it names (ADR 0005).
    """

    report_id: Uuid
    run_id: Uuid
    basis_digest: Digest
    evidence_pointers: NonEmptyTuple[EventPointer]
    citations: CitedTuple = ()
    sections: ReportSections
    approval_receipt: ReviewReceipt
    supersedes_event_id: Uuid | None = None

    @model_validator(mode="after")
    def _verify_report_approval_binding(self) -> "GroundedReport":
        if self.basis_digest != report_basis_digest(
            self.sections, self.evidence_pointers, self.citations
        ):
            raise ValueError("basis_digest does not cover the published sections")
        if self.approval_receipt.decision.action != "approve":
            raise ValueError("GroundedReport requires an 'approve' ReviewReceipt")
        if self.approval_receipt.decision.basis_digest != self.basis_digest:
            raise ValueError("approval_receipt basis_digest does not match report basis_digest")
        return self


class StageCompleted[HandoffT](StrictFrozenContract):
    """Stage finished and published its milestone handoff to the Journey."""

    kind: Literal["completed"] = "completed"
    handoff: HandoffT


class StagePausedForReview(StrictFrozenContract):
    """Stage paused awaiting a human decision on an exact ``ReviewRequest``."""

    kind: Literal["paused_for_review"] = "paused_for_review"
    review_request: ReviewRequest


class StageStopped(StrictFrozenContract):
    """Stage halted on a classified ``Fault``."""

    kind: Literal["stopped"] = "stopped"
    fault: Fault


type StageOutcome[HandoffT] = Annotated[
    StageCompleted[HandoffT] | StagePausedForReview | StageStopped,
    Field(discriminator="kind"),
]
"""Generic discriminated 3-way outcome returned by every workflow stage to the Coordinator."""

BucketMode = Literal["same_as_fastq", "configured_bucket"]

SCENARIO_NAME_RE: Final = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
"""A demo scenario name: the stem of its ``demo_data/<name>.json`` file."""

ScenarioName = Annotated[str, Field(pattern=f"^{SCENARIO_NAME_RE.pattern}$")]

RUN_CONFIGURED_EVENT: Final = "RunConfigured"
"""Recorded right after ``RunRequested``: the mode and bucket every later call rebuilds from."""


class RunConfiguration(StrictFrozenContract):
    """Payload of ``RunConfigured``: how this run is wired, fixed for its whole life."""

    mode: RunMode
    intent_digest: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    bucket: BucketName | None
    bucket_mode: BucketMode
    reuse_bucket: BucketName | None = None
    scenario: ScenarioName | None = None
    """The demo scenario a ``demo`` run replays (required there); ``None`` for a ``live`` run."""
    s3_access_key_id_secret_selector: OneLine | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    """Nebius SecretStash selector name only."""
    s3_secret_access_key_secret_selector: OneLine | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    """Nebius SecretStash selector name only."""

    @classmethod
    def find(cls, events: Iterable[JourneyEvent]) -> Self | None:
        """The first replay position precedes configuration."""
        for event in events:
            if event.event_type == RUN_CONFIGURED_EVENT:
                return cls.model_validate(event.payload)
        return None

    @model_validator(mode="after")
    def _scenario_iff_demo(self) -> "RunConfiguration":
        if (self.mode == "demo") != (self.scenario is not None):
            raise ValueError("a demo run names its scenario and a live run names none")
        if self.mode == "demo" and (
            self.s3_access_key_id_secret_selector is not None
            or self.s3_secret_access_key_secret_selector is not None
        ):
            raise ValueError("a demo run records no cloud secret selectors")
        return self
