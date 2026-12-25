"""Bind report sections, evidence and decisions to a publication digest."""

from typing import Annotated, Final, Literal, Self, get_args

from pydantic import AfterValidator, Field, StrictBool, StrictInt, model_validator

from traceome.domain.comparison import ReviewedComparison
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
from traceome.domain.events import ArtifactReference, EventPointer
from traceome.domain.execution import ExecutionSummary
from traceome.domain.faults import Fault
from traceome.domain.grounding import Cited, CitedTuple
from traceome.domain.observations import (
    DifferenceTuple,
    FindingTuple,
    ObservationThresholds,
    ObservedTargetRow,
    ReplacedClaim,
    TargetEvidence,
    UnreportedTarget,
)
from traceome.domain.provenance import ArtifactCard, FactReferences
from traceome.domain.request_scope import PaperCoverageTuple
from traceome.domain.steering import ReviewItem
from traceome.domain.vocab import (
    FLAGGED_SECTION,
    UNUSABLE_VERDICTS,
    ClaimVerdict,
    FeedLevel,
    FeedPhase,
    GpuCapacity,
    ReportBlock,
    ReviewAction,
    ReviewKind,
    RowKey,
    RunMode,
    RunPathStageStatus,
    SectionKey,
    StageName,
)


class ReportEntryFact(ReviewItem, TargetEvidence):
    """One report row: ``VariantCard ⨝ ObservedTargetRow ⨝ section``, joined by ``claim_id``.

    ``verdict`` and ``differences`` are copied from the card, never re-derived; ``asserted_by``
    names who stated the target (``researcher``, ``database`` or paper ``P1``…); ``approved_by``
    holds the decision event ids of its ``researcher_approved`` checks; ``claim`` is the fixed
    sentence for ``status``.
    """

    section: SectionKey
    citations: CitedTuple = ()
    earlier_claims: JsonTuple[ReplacedClaim] = ()
    differences: DifferenceTuple = ()
    note: Text | None = None
    """The recorded resolution note on this row. Agent comments stay in the investigation."""
    check_notes: JsonTuple[Text] = ()
    claim: Text
    asserted_by: NonEmptyTuple[OneLine]
    approved_by: JsonTuple[Uuid] = ()
    review_event_id: Uuid | None = None
    """The Gate 2 decision that accepted the investigation, when one was asked."""
    translation_note: Text | None = None

    @model_validator(mode="after")
    def _entry(self) -> Self:
        if self.section not in (self.status, FLAGGED_SECTION):
            raise ValueError("A report entry belongs to its status group or the flagged group")
        if self.verdict != "verified" and (
            self.record_kind != "none" or self.record_alts or self.has_file_data
        ):
            raise ValueError("An unverified target cannot report call data")
        return self

    @property
    def block(self) -> ReportBlock:
        if self.section == FLAGGED_SECTION:
            return "flagged"
        return "verified" if self.verdict == "verified" else "not_verified"


class ReportGroup(StrictFrozenContract):
    """One report group: verified rows by status, unverified rows by ``(verdict, differences)``,
    or the flagged rows."""

    block: ReportBlock
    section: SectionKey
    differences: DifferenceTuple = ()
    caption: Text
    """Code-written (ADR 0007): the fixed claim sentence plus the rows' recorded facts."""
    target_ids: NonEmptyTuple[OneLine]

    @model_validator(mode="after")
    def _group(self) -> Self:
        block = (
            "flagged"
            if self.section == FLAGGED_SECTION
            else ("not_verified" if self.section in UNUSABLE_VERDICTS else "verified")
        )
        if self.block != block or (self.differences and self.block != "not_verified"):
            raise ValueError("Group block, section and differences disagree")
        if len(set(self.target_ids)) != len(self.target_ids):
            raise ValueError("Each item can occur only once in a report group")
        return self

    @property
    def name(self) -> str:
        """The group's display name and explainer handle, e.g. ``unresolvable: assembly_differs``."""
        return (
            f"{self.section}: {', '.join(self.differences)}" if self.differences else self.section
        )


class ExplanationStatus(StrictFrozenContract):
    status: RowKey
    row_count: StrictInt = Field(ge=1)
    exceptions: StrictInt = Field(ge=0)
    detailed: StrictInt = Field(ge=0)


class ExplanationSummary(StrictFrozenContract):
    row_count: StrictInt = Field(ge=0)
    exception_count: StrictInt = Field(ge=0)
    omitted_count: StrictInt = Field(ge=0)
    statuses: JsonTuple[ExplanationStatus]

    @model_validator(mode="after")
    def _complete_counts(self) -> "ExplanationSummary":
        if (
            len({s.status for s in self.statuses}) != len(self.statuses)
            or any(not s.detailed <= s.exceptions <= s.row_count for s in self.statuses)
            or sum(s.row_count for s in self.statuses) != self.row_count
            or sum(s.exceptions for s in self.statuses) != self.exception_count
            or sum(s.exceptions - s.detailed for s in self.statuses) != self.omitted_count
        ):
            raise ValueError("The explanation coverage counts disagree")
        return self


class ExplanationCoverage(StrictFrozenContract):
    """The exact report selection and output used for optional highlights."""

    run_event_id: Uuid
    output_digest: Digest
    summary: ExplanationSummary
    detail_target_ids: OneLineTuple

    @model_validator(mode="after")
    def _scope(self) -> "ExplanationCoverage":
        detailed = set(self.detail_target_ids)
        if (
            len(detailed) != len(self.detail_target_ids)
            or len(detailed) != self.summary.exception_count - self.summary.omitted_count
        ):
            raise ValueError("Explanation detail must account for each supplied exception once")
        return self


class ReportRow(ReviewItem):
    """One selectable row with a fingerprint independent of its display number."""

    evidence_digest: Digest


class ReportPreference(StrictFrozenContract):
    claim_id: Digest
    label: OneLine
    original_target_id: OneLine
    target_id: OneLine | None
    action: Literal["exclude", "restore"]
    state: Literal["excluded", "restored", "absent", "changed", "expired"]
    evidence_digest: Digest
    request_event_id: Uuid
    decision_event_id: Uuid
    decided_by: OneLine
    reason: Text | None

    @model_validator(mode="after")
    def _choice(self) -> Self:
        if self.state in ("excluded", "restored") and (self.state == "excluded") != (
            self.action == "exclude"
        ):
            raise ValueError("The active report preference must match its action")
        if self.state != "expired" and (self.state == "absent") != (self.target_id is None):
            raise ValueError("A current report item requires a target id")
        return self


class ReportPreferences(StrictFrozenContract):
    previous_report_id: Uuid | None
    investigation_changed: StrictBool
    include_synthesis: StrictBool
    synthesis_decision_event_id: Uuid | None
    synthesis_decided_by: OneLine | None
    synthesis_reason: Text | None
    items: JsonTuple[ReportPreference]
    comparison: ReviewedComparison | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def _choices(self) -> Self:
        if self.investigation_changed and self.previous_report_id is None:
            raise ValueError("A change requires a previous report")
        if (self.synthesis_decision_event_id is None) != (self.synthesis_decided_by is None) or (
            self.synthesis_reason is not None and self.synthesis_decision_event_id is None
        ):
            raise ValueError("The explanation choice requires a decision and a reviewer")
        if len({item.claim_id for item in self.items}) != len(self.items):
            raise ValueError("Only one current report preference can apply to a claim")
        return self


class ExcludedTargetRecord(StrictFrozenContract):
    """Audit record of one target dropped by the researcher at Gate 3 via ``amend``."""

    target_id: OneLine
    label: OneLine | None = None
    reason: Text


class PaperQuote(StrictFrozenContract):
    """One verbatim paper line and the report rows it asserts."""

    value: OneLine
    quote: Text
    target_ids: OneLineTuple = ()


class PaperSource(StrictFrozenContract):
    """One paper (``P1``…) whose verbatim quotes asserted report targets."""

    paper: OneLine
    label: OneLine
    source_event_id: OneLine
    quotes: JsonTuple[PaperQuote] = ()


class JourneyLogLine(StrictFrozenContract):
    """One line of the Key Decision Flow / log appendix (payloads as pointers only)."""

    seq: StrictInt = Field(ge=1)
    event_id: Uuid
    event_type: OneLine
    phase: FeedPhase
    level: FeedLevel
    title: OneLine
    details: OneLineTuple = ()
    artifact_ids: OneLineTuple = ()


class RunMetadata(StrictFrozenContract):
    run_id: Uuid
    paper_coverage: PaperCoverageTuple = Field(default=(), exclude_if=lambda v: not v)
    research_question: Text
    sample_id: OneLine
    file_sample: OneLine | None = Field(default=None, exclude_if=lambda value: value is None)
    reference_genome: OneLine
    assembly_label: OneLine
    target_list_id: Uuid
    investigation_basis_digest: Digest


class ReportThresholds(ObservationThresholds):
    default_minimum_depth: StrictInt = Field(ge=1)
    default_minimum_genotype_quality: StrictInt = Field(ge=1)
    amended: StrictBool

    @model_validator(mode="after")
    def _amended(self) -> Self:
        changed = (self.minimum_depth, self.minimum_genotype_quality) != (
            self.default_minimum_depth,
            self.default_minimum_genotype_quality,
        )
        if changed != self.amended:
            raise ValueError("The amended indicator must match the recorded thresholds")
        return self


REPORT_FORMAT = 1


class ReportSections(StrictFrozenContract):
    """Everything a ``GroundedReport`` publishes, in one typed model with one digest."""

    format_version: StrictInt = Field(default=0, ge=0, exclude_if=lambda v: v == 0)
    run_metadata: RunMetadata
    thresholds: ReportThresholds
    execution_provenance: ExecutionSummary
    findings: FindingTuple = ()
    comparisons: FactReferences = ()
    table_artifact_ref: ArtifactReference
    entries_digest: Digest
    entry_count: StrictInt = Field(ge=0)
    entries: JsonTuple[ReportEntryFact] = ()
    """An inline preview (capped); the full list is the entries artifact, bound by its digest."""
    entries_truncated: StrictBool = False
    preferences: ReportPreferences | None = None
    excluded_targets: JsonTuple[ExcludedTargetRecord] = ()
    unreported: JsonTuple[UnreportedTarget] = ()
    groups: JsonTuple[ReportGroup] = ()
    papers: JsonTuple[PaperSource] = ()
    key_decision_flow: JsonTuple[JourneyLogLine] = ()
    artifacts: JsonTuple[ArtifactCard] = ()
    """Every trusted object's card: how it was made or moved and which check gated it (ADR 0007)."""
    journey_log_count: StrictInt = Field(ge=0)
    journey_log_digest: Digest
    entries_artifact_ref: ArtifactReference | None = None
    journey_log_artifact_ref: ArtifactReference | None = None

    @property
    def comparison(self) -> ReviewedComparison | None:
        return self.preferences.comparison if self.preferences else None

    @model_validator(mode="after")
    def _sections(self) -> Self:
        if len(self.entries) > self.entry_count or self.entries_truncated != (
            len(self.entries) < self.entry_count
        ):
            raise ValueError("Entry preview and truncation must agree with the report count")
        if (self.entries_artifact_ref is None) != (self.journey_log_artifact_ref is None):
            raise ValueError("The entries and log are frozen together")
        groups = {target: group for group in self.groups for target in group.target_ids}
        if (comparison := self.comparison) and comparison.result:
            if comparison.reviewed_minima != self.thresholds.minima:
                raise ValueError("An active comparison requires its original reviewed minima")
            scoped = set(comparison.result.target_ids)
            if not scoped.issubset(groups) or (
                comparison.plan.target_ids == "all" and scoped != set(groups)
            ):
                raise ValueError("A report comparison can only refer to its included items")
        if len({ref.path for ref in self.comparisons}) != len(self.comparisons):
            raise ValueError("Each comparison must refer to one distinct check.")
        if len({f.key for f in self.findings}) != len(self.findings) or any(
            target not in groups for f in self.findings for target in f.target_ids
        ):
            raise ValueError("Findings need distinct keys and evidence from included items")
        if (
            len(groups) != self.entry_count
            or sum(len(group.target_ids) for group in self.groups) != self.entry_count
        ):
            raise ValueError("Groups must account for every report item once")
        if len({entry.target_id for entry in self.entries}) != len(self.entries):
            raise ValueError("The preview must contain distinct rows")
        for entry in self.entries:
            group = groups.get(entry.target_id)
            if (
                group is None
                or group.section != entry.section
                or (group.block == "not_verified" and group.differences != entry.differences)
            ):
                raise ValueError("A preview entry does not match its report group")
        excluded = {r.target_id for r in self.excluded_targets}
        if len(excluded) != len(self.excluded_targets) or excluded.intersection(groups):
            raise ValueError("Excluded items cannot occur in any report group or repeat")
        if (
            self.preferences
            and {i.target_id for i in self.preferences.items if i.state == "excluded"} != excluded
        ):
            raise ValueError("Exclusions must match the active report preferences")
        if any(line.seq > self.journey_log_count for line in self.key_decision_flow):
            raise ValueError("The decision flow extends beyond the log")
        return self


class RunPathStage(StrictFrozenContract):
    """One node of the graph-style Run Path: a stage, where it stands and a few compact facts.

    ``bullets`` are short code-written lines (``"48 targets"``), never per-target rows or log lines.
    """

    stage: StageName
    label: OneLine
    status: RunPathStageStatus
    bullets: OneLineTuple = ()
    decision_count: StrictInt = Field(ge=0)
    """How many reviews of this stage the researcher answered."""


def _four_stages_in_order(path: tuple[RunPathStage, ...]) -> tuple[RunPathStage, ...]:
    if tuple(node.stage for node in path) != get_args(StageName):
        raise ValueError(f"a Run Path names the stages {get_args(StageName)} once, in order")
    return path


RunPath = Annotated[JsonTuple[RunPathStage], AfterValidator(_four_stages_in_order)]
"""The four stages in order (``planning`` → ``reporting``): one shape for every run."""


class AnsweredReview(StrictFrozenContract):
    """One review the researcher answered, as its receipt recorded it."""

    stage: StageName
    kind: ReviewKind
    action: ReviewAction
    decided_by: OneLine
    reason: Text | None = None
    request_event_id: Uuid
    decision_event_id: Uuid


class StopReason(StrictFrozenContract):
    """Why and where a run ended: the recorded ``Fault`` and, for an abort, who aborted and why."""

    stage: StageName
    """The stage the run was in when it ended (the first one not completed)."""
    fault: Fault
    abort: AnsweredReview | None = None

    @model_validator(mode="after")
    def _abort_is_an_abort(self) -> "StopReason":
        if self.abort is not None and self.abort.action != "abort":
            raise ValueError("abort must be the researcher's abort decision")
        return self


class StoppedRunMetadata(StrictFrozenContract):
    run_id: Uuid
    paper_coverage: PaperCoverageTuple | None = ()
    mode: RunMode
    sample_id: OneLine
    research_question: Text
    requested_by: OneLine
    requested_at: OneLine


class StoppedPlanSummary(StrictFrozenContract):
    """The approved Gate 1 plan and target list (present only when Stage 1 completed)."""

    reference_genome: OneLine
    run_assembly: OneLine
    pipeline_name: OneLine
    gpu_capacity: GpuCapacity | None = None
    reuse_source_run_id: Uuid | None = None
    target_count: StrictInt = Field(ge=0)
    target_labels: OneLineTuple = ()


class StoppedExecutionSummary(StrictFrozenContract):
    """The verified Stage 2 outputs (present only when Stage 2 completed)."""

    reference_genome: OneLine
    output_count: StrictInt = Field(ge=0)
    execution_provenance: ExecutionSummary


class VerdictCount(StrictFrozenContract):
    verdict: ClaimVerdict
    count: StrictInt = Field(ge=1)


class PartialEvidence(StrictFrozenContract):
    """Verified measurements, investigation removals and unapproved publication choices."""

    approval: Literal["partial_unapproved"] = "partial_unapproved"
    claim_count: StrictInt = Field(ge=0)
    verdict_counts: JsonTuple[VerdictCount] = ()
    table_artifact_ref: ArtifactReference | None = None
    rows: JsonTuple[ObservedTargetRow] = ()
    file_sample: OneLine | None = None
    thresholds: ObservationThresholds | None = None
    comparison: ReviewedComparison | None = None
    draft_exclusions: JsonTuple[ReportPreference] = ()
    unreported: JsonTuple[UnreportedTarget] = ()
    notice: Text | None = None

    @model_validator(mode="after")
    def _partial(self) -> Self:
        if (self.table_artifact_ref is None) != (self.thresholds is None):
            raise ValueError("The observed limits belong to a specific table")
        if self.table_artifact_ref is None and (self.rows or self.file_sample or self.comparison):
            raise ValueError("Partial measurements require the recorded observation table")
        rows = {r.target_id: r.claim_id for r in self.rows}
        excluded = {item.target_id for item in self.draft_exclusions}
        if len(excluded) != len(self.draft_exclusions) or any(
            item.state != "excluded"
            or not item.target_id
            or rows.get(item.target_id) != item.claim_id
            for item in self.draft_exclusions
        ):
            raise ValueError("Each draft exclusion must identify its recorded observation")
        if set(rows.values()).intersection(item.claim_id for item in self.unreported):
            raise ValueError("A removed claim cannot also be a current observation")
        if self.comparison and (result := self.comparison.result):
            if self.comparison.reviewed_minima != self.thresholds:
                raise ValueError("A saved comparison requires the same observation limits")
            included = tuple(r.target_id for r in self.rows if r.target_id not in excluded)
            if self.comparison.plan.scope(included) != result.target_ids:
                raise ValueError("The partial comparison must refer to the saved rows")
        return self


class StoppedReportSections(StrictFrozenContract):
    """Evidence available at the terminal event, including gaps for unfinished stages."""

    run_metadata: StoppedRunMetadata
    stop: StopReason
    answered_reviews: JsonTuple[AnsweredReview] = ()
    plan: StoppedPlanSummary | None = None
    papers: JsonTuple[PaperSource] = ()
    execution: StoppedExecutionSummary | None = None
    evidence: PartialEvidence | None = None
    key_decision_flow: JsonTuple[JourneyLogLine] = ()

    @model_validator(mode="after")
    def _only_completed_stages(self) -> "StoppedReportSections":
        planned = self.stop.stage != "planning"
        executed = self.stop.stage in ("investigation", "reporting")
        if (self.plan is not None) != planned:
            raise ValueError("the approved plan is shown iff the run stopped after Stage 1")
        if (self.execution is not None) != executed:
            raise ValueError("the verified outputs are shown iff the run stopped after Stage 2")
        if self.evidence and self.evidence.comparison and self.stop.stage != "reporting":
            raise ValueError("Only a reporting draft can have a saved comparison")
        if self.papers and not planned:
            raise ValueError("paper quotes come from the approved target list (Stage 1)")
        return self


POINTER_FIELDS: Final[frozenset[str]] = frozenset(
    {"entries_artifact_ref", "journey_log_artifact_ref"}
)
"""The only published fields outside the digest: artifact pointers minted per freeze."""


def report_basis_digest(
    sections: ReportSections,
    evidence_pointers: tuple[EventPointer, ...],
    citations: tuple[Cited, ...],
) -> str:
    """The one digest of a report's published content (sections, pointers and citations)."""
    return canonical_json_digest(
        {
            "sections": sections.model_dump(mode="json", exclude=set(POINTER_FIELDS)),
            "evidence_pointers": [p.model_dump(mode="json") for p in evidence_pointers],
            "citations": [c.model_dump(mode="json") for c in citations],
        }
    )


class ExplanatorySynthesis(StrictFrozenContract):
    """A short selection of complete facts bound to one reviewed report."""

    report_id: Uuid
    basis_digest: Digest
    narrative: Text
    disclaimer: OneLine
    coverage: ExplanationCoverage | None = None
    references: FactReferences = Field(default=(), exclude_if=lambda refs: not refs)

    @staticmethod
    def selected_text(references: FactReferences) -> str:
        return "\n".join(f"• {ref.value}" for ref in references) or "No highlights selected."

    @model_validator(mode="after")
    def _supported_highlights(self) -> Self:
        if self.coverage is None:
            if self.references:
                raise ValueError("Selected references require a recorded writer")
        elif self.narrative != self.selected_text(self.references):
            raise ValueError("Highlights must reproduce the selected facts in order")
        return self
