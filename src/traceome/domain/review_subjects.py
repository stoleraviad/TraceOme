"""The seven subjects a researcher can review, shared by writers, replay and both clients."""

from collections import Counter
from typing import Literal, Self, get_args

from pydantic import Field, StrictInt, model_validator

from traceome.domain.agent import AgentUsageSummary, DigestLine, ResearcherQuestion
from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_json_digest,
)
from traceome.domain.events import ArtifactReference
from traceome.domain.execution import (
    CostEstimate,
    ExecutionParameters,
    RecordedFailure,
    SourceDrift,
    Stage2ReusePointer,
    WorkerFailure,
    WorkerOperation,
)
from traceome.domain.immutable import ReadOnlyJsonObject
from traceome.domain.index_source import IndexRoute, IndexSource
from traceome.domain.observations import DifferenceTuple, FindingTuple, TableSummary
from traceome.domain.provenance import AgentNote, FactReferences
from traceome.domain.publication import ReportBoundary
from traceome.domain.reference import PendingReference
from traceome.domain.report import (
    ExplanatorySynthesis,
    ReportPreferences,
    ReportRow,
    ReportThresholds,
    RunMetadata,
)
from traceome.domain.request_scope import RequestScope, TargetProvenance
from traceome.domain.steering import Consultations, ReviewItem
from traceome.domain.vocab import (
    AGENT_STAGES,
    FaultClass,
    JobFailureReason,
    JobStatus,
    PauseCause,
    ReferenceSourceKind,
    ReviewKind,
    UnusableVerdict,
)


class Gate1Subject(StrictFrozenContract):
    execution_edit: Literal["merge", "replace"] = Field(
        default="replace", exclude_if=lambda v: v == "replace"
    )
    scope: RequestScope
    targets: JsonTuple[TargetProvenance]
    review_checkpoint: Text | None
    plan_id: Uuid
    reference_genome: OneLine
    assembly_name: OneLine
    reference_source: ReferenceSourceKind
    fallback_from: ReferenceSourceKind | None
    companion_fasta_url: OneLine | None
    index_source: IndexSource
    index_routes: JsonTuple[IndexRoute]
    projected_work: Text
    reuses_stage2_outputs: bool
    reuse_source: Stage2ReusePointer | None
    declined_reuse_source: Stage2ReusePointer | None
    cost_estimate: CostEstimate
    target_count: StrictInt = Field(ge=0)
    target_labels: OneLineTuple
    parameters: ExecutionParameters
    proposal_revision: StrictInt = Field(ge=1)
    replanned: OneLineTuple | None

    @model_validator(mode="after")
    def _proposal(self) -> Self:
        if self.reuse_source is not None and self.declined_reuse_source is not None:
            raise ValueError("reuse_source and declined_reuse_source are mutually exclusive")
        if self.reuse_source is not None and not self.reuses_stage2_outputs:
            raise ValueError("A selected reuse source requires reuse")
        if self.target_count != len(self.targets) or self.target_count != len(self.target_labels):
            raise ValueError("The items and labels must match the selection count")
        if (self.proposal_revision == 1) != (self.replanned is None):
            raise ValueError("Only a revised proposal lists what changed")
        return self

    @property
    def cost_display(self) -> str:
        return self.cost_estimate.display


class UnverifiedTargetItem(StrictFrozenContract):
    target_id: OneLine
    label: OneLine
    stated_assembly: OneLine | None
    note: Text | None


class UnverifiedGroupItem(StrictFrozenContract):
    verdict: UnusableVerdict
    differences: DifferenceTuple
    targets: NonEmptyTuple[UnverifiedTargetItem]


class AmbiguousRowItem(StrictFrozenContract):
    """The record can contain several alternate alleles. Show each one."""

    target_id: OneLine
    label: OneLine
    contig: OneLine | None
    position: StrictInt | None = Field(ge=1)
    expected_ref: OneLine | None
    record_alts: OneLineTuple
    observed_ref: OneLine | None
    observed_alt: OneLine | None
    genotype: OneLine | None
    depth: StrictInt | None = Field(ge=0)
    genotype_quality: StrictInt | None = Field(ge=0)


ReviewInitiator = Literal["researcher", "agent", "policy"]


class Gate2Subject(StrictFrozenContract):
    basis_digest: Digest
    items: JsonTuple[ReviewItem]
    table_event_id: Uuid
    consultations: Consultations
    earlier_questions: StrictInt = Field(ge=0)
    review_checkpoint: Text | None
    checkpoint_event_id: Uuid | None
    initiators: NonEmptyTuple[ReviewInitiator]
    agent_request_event_id: Uuid | None = Field(default=None, exclude_if=lambda v: v is None)
    policy_reasons: OneLineTuple
    flagged_count: StrictInt = Field(ge=0)
    flagged_targets: OneLineTuple
    historical_draft_event_id: Uuid | None
    allele_anomaly_targets: OneLineTuple
    ambiguous_finding_targets: OneLineTuple
    ambiguous_finding_rows: JsonTuple[AmbiguousRowItem]
    no_coverage_targets: OneLineTuple
    gate2_trigger_targets: OneLineTuple
    unverified_groups: JsonTuple[UnverifiedGroupItem]
    table_summary: TableSummary
    findings: FindingTuple
    comparisons: FactReferences = ()
    investigation_summary: AgentNote | None
    agent_rerun: bool

    @model_validator(mode="after")
    def _reviewed_rows(self) -> Self:
        if (self.review_checkpoint is None) != (self.checkpoint_event_id is None):
            raise ValueError("A checkpoint needs its request event")
        if bool(self.policy_reasons) != ("policy" in self.initiators):
            raise ValueError("A policy review needs its reasons")
        if self.agent_request_event_id and "agent" not in self.initiators:
            raise ValueError("A review requested by Astra needs the agent initiator")
        ids = set(self.all_target_ids)
        if (
            len(ids) != len(self.items)
            or Counter(item.status for item in self.items) != self.table_summary.status_counts
        ):
            raise ValueError("The table summary must account for each reviewed item once")
        if self.flagged_count != len(self.flagged_targets):
            raise ValueError("The flag count must match the flagged items")
        for selected in (self.flagged_targets, self.gate2_trigger_targets):
            if len(set(selected)) != len(selected) or not set(selected) <= ids:
                raise ValueError("Flags and policy triggers must identify distinct reviewed items")
        for status, targets in (
            ("ambiguous_finding", self.ambiguous_finding_targets),
            ("different_allele_or_anomaly", self.allele_anomaly_targets),
            ("no_coverage", self.no_coverage_targets),
        ):
            if targets != tuple(item.target_id for item in self.items if item.status == status):
                raise ValueError(f"{status} targets disagree with the reviewed items")
        if (
            tuple(row.target_id for row in self.ambiguous_finding_rows)
            != self.ambiguous_finding_targets
        ):
            raise ValueError("The ambiguous findings must match the reviewed items")
        grouped = Counter(
            (t.target_id, t.label, g.verdict) for g in self.unverified_groups for t in g.targets
        )
        if grouped != Counter(
            (r.target_id, r.label, r.verdict) for r in self.items if r.verdict != "verified"
        ):
            raise ValueError("Unverified groups must match the reviewed items")
        return self

    @property
    def all_target_ids(self) -> tuple[str, ...]:
        return tuple(item.target_id for item in self.items)


class ReviewedPublication(StrictFrozenContract):
    """Required Gate 3 commitments. Facts only is an explicit pair of nulls."""

    report_id: Uuid
    basis_digest: Digest
    explanatory_synthesis: ExplanatorySynthesis | None
    synthesis_digest: Digest | None

    @model_validator(mode="after")
    def _exact_explanation(self) -> Self:
        text = self.explanatory_synthesis
        if text is not None and (
            text.report_id != self.report_id or text.basis_digest != self.basis_digest
        ):
            raise ValueError("Explanation belongs to a different report")
        digest = canonical_json_digest(text.model_dump(mode="json")) if text else None
        if digest != self.synthesis_digest:
            raise ValueError("Explanation does not match its reviewed digest")
        return self


class Gate3Subject(ReviewedPublication):
    format_version: StrictInt = Field(default=0, ge=0, exclude_if=lambda v: v == 0)
    run_metadata: RunMetadata | None = Field(default=None, exclude_if=lambda v: v is None)
    thresholds: ReportThresholds | None = Field(default=None, exclude_if=lambda v: v is None)
    boundary: ReportBoundary
    findings: FindingTuple
    comparisons: FactReferences = ()
    items: JsonTuple[ReportRow]
    preferences: ReportPreferences
    reference_genome: OneLine
    entry_count: StrictInt = Field(ge=0)
    excluded_count: StrictInt = Field(ge=0)
    thresholds_amended: bool
    synthesis_skipped_reason: Text | None
    grounded_report_markdown_artifact: ArtifactReference
    entries_artifact: ArtifactReference
    journey_log_artifact: ArtifactReference

    @model_validator(mode="after")
    def _draft(self) -> Self:
        if (
            self.grounded_report_markdown_artifact.media_type,
            self.entries_artifact.media_type,
            self.journey_log_artifact.media_type,
        ) != ("text/markdown", "application/json", "application/json"):
            raise ValueError("The draft requires a Markdown document and JSON entries and log")
        if self.has_synthesis == (self.synthesis_skipped_reason is not None):
            raise ValueError("Only a facts-only review needs a reason for skipping synthesis")
        if (self.run_metadata is None) != (self.thresholds is None):
            raise ValueError("Run context and reviewed limits must be shown together")
        if self.run_metadata and self.run_metadata.reference_genome != self.reference_genome:
            raise ValueError("The review and run must refer to the same reference genome")
        if self.thresholds and self.thresholds.amended != self.thresholds_amended:
            raise ValueError("The review must show the recorded threshold changes")
        if self.preferences.comparison and not self.run_metadata:
            raise ValueError("A comparison needs the reviewed sample, question and limits")
        if self.entry_count + self.excluded_count != len(self.items):
            raise ValueError("The report must account for each reviewed item")
        return self

    @property
    def has_synthesis(self) -> bool:
        return self.explanatory_synthesis is not None

    @property
    def markdown_artifact_id(self) -> str:
        return self.grounded_report_markdown_artifact.artifact_id


class AgentPauseSubject(StrictFrozenContract):
    role: OneLine
    cause: PauseCause
    run_event_id: Uuid
    usage: AgentUsageSummary
    continue_count: StrictInt = Field(ge=0)
    journey_digest: JsonTuple[DigestLine] = ()
    omitted_digest_lines: StrictInt = Field(default=0, ge=0)
    question: ResearcherQuestion | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _question_iff_question_cause(self) -> Self:
        if (self.cause == "question") != (self.question is not None):
            raise ValueError("question must be set if and only if cause is 'question'")
        return self


class AmendmentFieldError(StrictFrozenContract):
    field: OneLine
    message: Text
    error_type: OneLine


class AmendmentValidationSubject(StrictFrozenContract):
    step: Literal["amendment_validation"]
    fault_class: Literal["rejected"]
    gate: Literal["Gate 1", "Gate 2", "Gate 3"]
    detail: Text
    field_errors: NonEmptyTuple[AmendmentFieldError]


class ExecutionConflictItem(SourceDrift):
    kind: Literal["source_drifted"]


class ExecutionConflictSubject(StrictFrozenContract):
    operation: WorkerOperation
    job_id: OneLine
    job_name: OneLine
    status: JobStatus
    log_tail: str
    exit_code: StrictInt | None = None
    state_code: OneLine | None = None
    failure_reason: JobFailureReason | None = None
    interrupted: bool = False
    worker_failure: WorkerFailure | None = None
    conflict: ExecutionConflictItem | None = None

    @model_validator(mode="after")
    def _failure(self) -> Self:
        if self.interrupted != (self.failure_reason == "preempted"):
            raise ValueError("Only provider preemption indicates interruption")
        if self.status == "succeeded" or (
            self.status in ("queued", "running") and (self.worker_failure or self.failure_reason)
        ):
            raise ValueError("Only an unfinished or failed job needs review")
        drift = (
            self.worker_failure.source_drift
            if isinstance(self.worker_failure, RecordedFailure)
            else None
        )
        conflict = self.conflict.model_dump(exclude={"kind"}) if self.conflict else None
        if conflict != (drift.model_dump() if drift else None):
            raise ValueError("The source conflict must match the worker receipt")
        return self


class FaultSubject(StrictFrozenContract):
    step: OneLine
    fault_class: FaultClass
    detail: Text
    original_class: FaultClass | None = Field(default=None, exclude_if=lambda v: v is None)
    operation: OneLine | None = Field(default=None, exclude_if=lambda v: v is None)
    evidence: ReadOnlyJsonObject | None = Field(default=None, exclude_if=lambda v: v is None)
    pending_reference: PendingReference | None = Field(default=None, exclude_if=lambda v: v is None)


ReviewSubject = (
    Gate1Subject
    | Gate2Subject
    | Gate3Subject
    | AgentPauseSubject
    | AmendmentValidationSubject
    | ExecutionConflictSubject
    | FaultSubject
)
_SUBJECTS: dict[ReviewKind, type[ReviewSubject]] = {
    "gate1": Gate1Subject,
    "gate2": Gate2Subject,
    "gate3": Gate3Subject,
    "agent_work": AgentPauseSubject,
    "amendment_validation": AmendmentValidationSubject,
    "execution": ExecutionConflictSubject,
    "fault": FaultSubject,
}
if set(_SUBJECTS) != set(get_args(ReviewKind)):
    raise RuntimeError("Every review kind must declare its subject")


_GATE_STAGES = {
    "gate1": "planning",
    "gate2": "investigation",
    "gate3": "reporting",
    "execution": "execution",
}


def review_subject(kind: ReviewKind, stage: str, value: object) -> ReviewSubject:
    parsed = _SUBJECTS[kind].model_validate(value)
    expected = _GATE_STAGES.get(kind)
    if isinstance(parsed, AgentPauseSubject):
        expected = AGENT_STAGES.get(parsed.role)
        if expected is None:
            raise ValueError("Unknown workflow agent role")
    if isinstance(parsed, AmendmentValidationSubject):
        expected = {"Gate 1": "planning", "Gate 2": "investigation", "Gate 3": "reporting"}[
            parsed.gate
        ]
    if expected is not None and stage != expected:
        raise ValueError(f"{kind} belongs to the {expected} stage")
    return parsed
