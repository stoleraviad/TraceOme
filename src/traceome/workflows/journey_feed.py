"""Project a Journey into the same ordered feed for replay and live updates."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated

from pydantic import (
    AfterValidator,
    AliasPath,
    Field,
    StrictInt,
)

from traceome.domain.activity import GATE_LABELS, FeedItem, JourneyFeed, agent_note_line
from traceome.domain.agent_records import (
    AGENT_EVENT_TYPES,
    AgentRunFinishedPayload,
    AgentRunStartedPayload,
    AttemptCursor,
    ModelRetryScheduledPayload,
    ToolCallRecordedPayload,
    advance_agent,
)
from traceome.domain.contracts import (
    StrictFrozenContract,
    Text,
    canonical_json,
)
from traceome.domain.events import EventRevision, JourneyEvent
from traceome.domain.evidence import (
    CHECK_BATCH_RAN_EVENT,
    CLAIM_RECORDED_EVENT,
    CheckBatch,
    ClaimRecordedPayload,
)
from traceome.domain.execution import (
    EXECUTION_JOB_OBSERVED_EVENT,
    EXECUTION_JOB_REQUESTED_EVENT,
    EXECUTION_JOB_SUBMITTED_EVENT,
    ExecutionJobObservedPayload,
    ExecutionJobRequestedPayload,
    ExecutionJobSubmittedPayload,
    RecordedFailure,
)
from traceome.domain.faults import Fault
from traceome.domain.handoffs import (
    RUN_CONFIGURED_EVENT,
    ApprovedExecutionPlan,
    RunConfiguration,
    RunRequest,
    TargetList,
    VerifiedExecutionOutputs,
)
from traceome.domain.immutable import ReadOnlyDict
from traceome.domain.observations import (
    GVCF_INDEX_DOWNLOADED_EVENT,
    GVCF_OBSERVATION_TABLE_EVENT,
    INVESTIGATION_DRAFT_BUILT_EVENT,
    GvcfIndexDownloadedPayload,
    GvcfObservationTablePayload,
)
from traceome.domain.proposal import (
    CompiledProposal,
    InputsInspected,
    PaperTargetsFact,
    ReferenceSelectedFact,
)
from traceome.domain.provenance import ArtifactLineRecords
from traceome.domain.review import (
    REVIEW_DECISION_RECORDED_EVENT,
    REVIEW_REQUESTED_EVENT,
    ReviewProjection,
    ReviewRequest,
    apply_review_event,
)
from traceome.domain.review_subjects import (
    AgentPauseSubject,
    AmendmentValidationSubject,
    ExecutionConflictSubject,
    Gate1Subject,
    Gate2Subject,
)
from traceome.domain.vocab import (
    JOB_FAILURE_LABELS,
    AgentStage,
    FeedLevel,
    FeedPhase,
    ReviewKind,
)
from traceome.workflows.evidence import (
    GATE2_NOT_REQUIRED_EVENT,
    Gate2Skip,
    InvestigationDraft,
)
from traceome.workflows.execution_receipts import (
    EXECUTION_PREFLIGHT_VERIFIED_EVENT,
    FASTQ_INPUTS_STAGED_EVENT,
    PREPARED_REFERENCE_REUSED_EVENT,
    SOURCE_DRIFTED_EVENT,
    ExecutionPreflight,
    FastqInputsStaged,
    PreparedReferenceReused,
    RecordedDrift,
)
from traceome.workflows.papers import PAPER_TEXT_EXTRACTED_EVENT, PaperTextExtractedPayload

_STATIC: dict[str, tuple[FeedPhase | None, FeedLevel]] = {
    "RunRequested": ("request", "key"),
    RUN_CONFIGURED_EVENT: ("request", "quiet"),
    "RunStopped": (None, "key"),
    "InputsInspected": ("planning", "quiet"),
    PAPER_TEXT_EXTRACTED_EVENT: ("planning", "step"),
    "PaperTargetsExtracted": ("planning", "step"),
    "ReferenceSelected": ("planning", "step"),
    "ExecutionProposalCompiled": ("planning", "step"),
    "ExecutionPlanApproved": ("planning", "key"),
    "TargetListPublished": ("planning", "key"),
    EXECUTION_PREFLIGHT_VERIFIED_EVENT: ("execution", "quiet"),
    FASTQ_INPUTS_STAGED_EVENT: ("execution", "step"),
    EXECUTION_JOB_REQUESTED_EVENT: ("execution", "quiet"),
    EXECUTION_JOB_SUBMITTED_EVENT: ("execution", "step"),
    EXECUTION_JOB_OBSERVED_EVENT: ("execution", "step"),
    PREPARED_REFERENCE_REUSED_EVENT: ("execution", "step"),
    "ExecutionOutputsVerified": ("execution", "key"),
    SOURCE_DRIFTED_EVENT: ("execution", "key"),
    CLAIM_RECORDED_EVENT: ("investigation", "step"),
    CHECK_BATCH_RAN_EVENT: ("investigation", "step"),
    GVCF_INDEX_DOWNLOADED_EVENT: ("investigation", "step"),
    GVCF_OBSERVATION_TABLE_EVENT: ("investigation", "step"),
    INVESTIGATION_DRAFT_BUILT_EVENT: ("investigation", "step"),
    GATE2_NOT_REQUIRED_EVENT: ("investigation", "key"),
    "InvestigationOutcomeRecorded": ("investigation", "key"),
    "ReportBasisFrozen": ("reporting", "step"),
    "ExplanatorySynthesisDrafted": ("reporting", "step"),
    "ExplanatorySynthesisSkipped": ("reporting", "step"),
    "GroundedReportPublished": ("reporting", "key"),
    "ExplanatorySynthesisPublished": ("reporting", "key"),
}
CLASSIFIED_EVENT_TYPES = frozenset(
    {
        *_STATIC,
        *AGENT_EVENT_TYPES,
        REVIEW_REQUESTED_EVENT,
        REVIEW_DECISION_RECORDED_EVENT,
    }
)
"""Every event type the feed classifies explicitly (anything else is ``noise``)."""


_TARGET_ID_PREVIEW = 3
TOOL_ARGUMENTS = frozenset(
    {
        "accession",
        "check",
        "contig",
        "flank_bases",
        "gene",
        "group",
        "id",
        "include_all_flanking",
        "limit",
        "max_chars",
        "max_dp",
        "max_gq",
        "min_dp",
        "min_gq",
        "offset",
        "page_size",
        "paper_index",
        "pmcid",
        "position",
        "query",
        "rsid",
        "sort_by",
        "spdi",
        "start_char",
        "status",
        "statuses",
        "target_id",
        "target_ids",
        "taxon_id",
        "text_grep",
    }
)


class _SkippedExplanation(StrictFrozenContract):
    reason: Text


class _ReportCount(StrictFrozenContract):
    entry_count: StrictInt = Field(validation_alias=AliasPath("sections", "entry_count"), ge=0)


def _tool_title(step: ToolCallRecordedPayload, *, include_arguments: bool) -> str:
    flags = [
        flag
        for flag in (
            "empty" if step.empty else None,
            f"stuck: {step.stuck}" if step.stuck else None,
            step.fault_class,
            step.error_type,
        )
        if flag
    ]
    suffix = f" ({', '.join(flags)})" if flags else ""
    prefix = f"{step.role}: {step.tool_name}"
    outcome = " → refused" if step.refusal_reason else f" → {step.status}{suffix}"
    if not include_arguments:
        return prefix + outcome
    parts: list[str] = []
    for key in sorted(step.args.keys() & TOOL_ARGUMENTS):
        value = step.args[key]
        if (
            key in ("target_ids", "group")
            and isinstance(value, list)
            and len(value) > _TARGET_ID_PREVIEW
        ):
            preview = value[:_TARGET_ID_PREVIEW]
            parts.append(
                f"{key}={len(value)} IDs (first {len(preview)}: {canonical_json(preview)})"
            )
        else:
            parts.append(f"{key}={canonical_json(value)}")
    arguments = f"({', '.join(parts)})" if parts else ""
    return prefix + arguments + outcome


def _line(value: object) -> str:
    return " ".join(str(value).splitlines()).strip() or "—"


def _check_lines(lines: ArtifactLineRecords) -> list[str]:
    return [
        f"{line.location.rsplit('/', 1)[-1]}: {line.action}, {line.check} by {line.actor}"
        for line in lines
    ]


def _agent_phase(stage: AgentStage, fallback: FeedPhase) -> FeedPhase:
    return fallback if stage == "agent" else stage


@dataclass(frozen=True, slots=True)
class _Classified:
    phase: FeedPhase
    level: FeedLevel
    title: str
    details: Sequence[str] = ()
    needs_you: bool = False
    you: bool = False
    review_kind: ReviewKind | None = None


class _Projector:
    """Single left-to-right pass; phase of an unlabelled event inherits from what came before."""

    def __init__(self, state: "FeedCursorState", *, include_agent_context: bool) -> None:
        self.include_agent_context = include_agent_context
        self.phase: FeedPhase = state.phase
        self.attempts = dict(state.attempts)
        self.reviews = state.reviews
        self.superseded_by = dict(state.superseded_by)

    def item(self, seq: int, event: JourneyEvent) -> FeedItem:
        activity = advance_agent(self.attempts, event)
        if isinstance(activity, AgentRunStartedPayload):
            cls = self._on_agent_started(activity)
        elif activity is not None:
            phase = _agent_phase(self.attempts[activity.run_event_id].stage, self.phase)
            if isinstance(activity, AgentRunFinishedPayload):
                cls = self._on_agent_finished(activity, phase)
            elif isinstance(activity, ToolCallRecordedPayload):
                cls = _Classified(
                    phase,
                    "step",
                    _tool_title(activity, include_arguments=self.include_agent_context),
                    [_line(v) for v in (activity.refusal_reason, activity.stuck_reason) if v],
                )
            elif isinstance(activity, ModelRetryScheduledPayload):
                cls = _Classified(
                    phase,
                    "quiet",
                    f"{activity.role}: {_line(activity.message)}; trying again after attempt {activity.attempt}",
                    [],
                )
            else:
                cls = _Classified(
                    phase, "noise", f"{activity.role}: model turn {activity.request_number}", []
                )
        elif event.event_type == REVIEW_REQUESTED_EVENT:
            self.reviews = apply_review_event(self.reviews, event)
            cls = self._on_review_requested(self.reviews.requests[-1].request)
        elif event.event_type == REVIEW_DECISION_RECORDED_EVENT:
            self.reviews = apply_review_event(self.reviews, event)
            cls = self._on_review_decision()
        elif event.event_type in _STATIC:
            static_phase, level = _STATIC[event.event_type]
            title, details = self._describe(event)
            cls = _Classified(static_phase or self.phase, level, title, details)
        else:
            cls = _Classified(self.phase, "noise", event.event_type)
        self.phase = cls.phase
        revision = EventRevision.model_validate(event.payload, extra="ignore")
        if revision.supersedes_event_id:
            self.superseded_by.setdefault(revision.supersedes_event_id, event.event_id)
        stale_reason = _line(revision.stale_reason) if revision.stale_reason else None
        details = [*cls.details, f"Re-derived because {stale_reason}" if stale_reason else ""]
        return FeedItem(
            seq=seq,
            event_id=event.event_id,
            event_type=event.event_type,
            occurred_at=event.occurred_at,
            phase=cls.phase,
            level=cls.level,
            title=_line(cls.title),
            details=tuple(_line(d) for d in details if d),
            needs_you=cls.needs_you,
            you=cls.you,
            review_kind=cls.review_kind,
            supersedes_event_id=revision.supersedes_event_id,
            stale_reason=stale_reason,
        )

    def _on_review_requested(self, request: ReviewRequest) -> _Classified:
        subject = request.typed_subject
        details: list[str] = []
        if isinstance(subject, AgentPauseSubject):
            details.append(
                f"{subject.role} paused ({subject.cause}), continue #{subject.continue_count} so far"
            )
        elif isinstance(subject, Gate1Subject):
            if subject.cost_estimate is not None:
                details.append(f"Compute cost {subject.cost_estimate.display}")
            if subject.replanned is not None:
                details.append(f"Re-planned: {', '.join(subject.replanned) or 'proposal only'}")
        elif isinstance(subject, Gate2Subject):
            for group in subject.unverified_groups:
                for item in group.targets:
                    details.append(
                        f"{group.verdict.capitalize()} {item.target_id}: {item.note or ''}"
                    )
        elif isinstance(subject, ExecutionConflictSubject):
            if conflict := subject.conflict:
                details.append(f"Conflict: {conflict.kind} at {conflict.url}")
        elif isinstance(subject, AmendmentValidationSubject):
            details.extend(f"{err.field}: {err.message}" for err in subject.field_errors)
        if self.include_agent_context:
            details.extend(agent_note_line(note.role, note.text) for note in request.agent_notes)
        details.append("Waiting for you")
        return _Classified(
            request.stage,
            "key",
            f"{GATE_LABELS[request.kind].capitalize()}: {request.reason}",
            details,
            needs_you=True,
            review_kind=request.kind,
        )

    def _on_review_decision(self) -> _Classified:
        receipt = self.reviews.receipts[-1]
        request = self.reviews.request_for(receipt.request_event_id)
        decision = receipt.decision
        if decision.action == "continue" and isinstance(
            subject := request.typed_subject, AgentPauseSubject
        ):
            title = f"You continued {subject.role} (continue #{subject.continue_count + 1})"
        else:
            title = f"You chose {decision.action} at {GATE_LABELS[request.kind]}"
        details: list[str] = []
        if decision.amendments:
            details.append(f"Amended: {', '.join(sorted(decision.amendments))}")
        if decision.reason:
            details.append(f"Your words: {_line(decision.reason)}")
        return _Classified(
            request.stage,
            "key",
            title,
            details,
            you=True,
            review_kind=request.kind,
        )

    def _on_agent_started(self, start: AgentRunStartedPayload) -> _Classified:
        role = start.role
        phase = _agent_phase(start.stage, self.phase)
        title = (
            f"{role} continued (continue #{start.continue_count})"
            if start.continue_count
            else f"{role} started"
        )
        details = (
            [f"Researcher instruction: {_line(start.instruction)}"] if start.instruction else []
        )
        if start.retry_of:
            details.append(
                f"The earlier attempt ended without a saved result. Attempt {start.retry_of}"
            )
            return _Classified(phase, "key", f"{role} started a retry", details)
        return _Classified(phase, "quiet", title, details)

    def _on_agent_finished(self, finish: AgentRunFinishedPayload, phase: FeedPhase) -> _Classified:
        role = finish.role
        details = (
            [f"after {finish.continue_count} researcher-approved continue(s)"]
            if finish.continue_count
            else []
        )
        if finish.outcome == "completed":
            return _Classified(phase, "step", f"{role} finished", details)
        if pause := finish.pause:
            if self.include_agent_context:
                details.extend(agent_note_line(n.role, n.text) for n in pause.agent_notes)
            return _Classified(
                phase, "step", f"{role} paused ({pause.cause}): {pause.reason}", details
            )
        why = _line(finish.stop.fault.detail) if finish.stop else "agent run interrupted"
        return _Classified(phase, "key", f"{role} {finish.outcome}: {why}", details)

    def _describe(self, event: JourneyEvent) -> tuple[str, list[str]]:
        et = event.event_type
        if et == "RunRequested":
            request = RunRequest.model_validate(event.payload)
            return f"You asked: {request.research_question}", [
                f"Sample {request.sample_id}",
                f"Target hints: {', '.join(request.target_hints)}" if request.target_hints else "",
            ]
        if et == "RunStopped":
            fault = Fault.model_validate(event.payload)
            return f"Run stopped at {fault.stage}/{fault.step}", [
                f"{fault.fault_class}: {fault.detail}"
            ]
        if et == RUN_CONFIGURED_EVENT:
            config = RunConfiguration.model_validate(event.payload)
            scenario = f" ({config.scenario})" if config.scenario else ""
            return f"Run configured: {config.mode} mode{scenario}", [
                f"Bucket {config.bucket} ({config.bucket_mode})" if config.bucket else ""
            ]
        if et == "InputsInspected":
            inputs = InputsInspected.model_validate(event.payload)
            return (
                f"Inspected {inputs.fastq_count} FASTQ file(s), {inputs.paper_count} paper(s)",
                [],
            )
        if et == PAPER_TEXT_EXTRACTED_EVENT:
            extraction = PaperTextExtractedPayload.from_event(event)
            return f"Extracted text from paper {extraction.paper_index}", [
                f"PMCID {extraction.pmcid}" if extraction.pmcid else ""
            ]
        if et == "PaperTargetsExtracted":
            paper = PaperTargetsFact.model_validate(event.payload)
            return f"Paper reader extracted {paper.target_count} target(s)", [
                f"Stated assembly: {paper.stated_assembly or 'none'}",
                f"Told rejected: {', '.join(paper.rejected_targets)}"
                if paper.rejected_targets
                else "",
            ]
        if et == "ReferenceSelected":
            reference = ReferenceSelectedFact.model_validate(event.payload)
            return (
                f"Reference planner selected {reference.accession} ({reference.assembly_name})",
                [
                    f"Told rejected: {', '.join(reference.rejected_accessions)}"
                    if reference.rejected_accessions
                    else "",
                ],
            )
        if et == "ExecutionProposalCompiled":
            proposal = CompiledProposal.model_validate(event.payload)
            return f"Compiled Gate 1 proposal on {proposal.reference_genome}", [
                f"{len(proposal.targets)} target(s)",
                f"Compute cost {proposal.cost_estimate.display}" if proposal.cost_estimate else "",
            ]
        if et == "ExecutionPlanApproved":
            plan = ApprovedExecutionPlan.model_validate(event.payload)
            return f"Execution plan approved on {plan.reference_genome}", []
        if et == "TargetListPublished":
            targets = TargetList.model_validate(event.payload)
            return f"Target list published ({len(targets.targets)} target(s))", []
        if et == EXECUTION_JOB_REQUESTED_EVENT:
            attempt = ExecutionJobRequestedPayload.model_validate(event.payload)
            return f"Requested {attempt.operation} job {attempt.job_name}", []
        if et == EXECUTION_JOB_SUBMITTED_EVENT:
            submitted = ExecutionJobSubmittedPayload.model_validate(event.payload)
            return f"Submitted {submitted.operation} job {submitted.job_name}", [
                "Reused an existing job" if submitted.reused else ""
            ]
        if et == EXECUTION_PREFLIGHT_VERIFIED_EVENT:
            preflight = ExecutionPreflight.model_validate(event.payload)
            return (
                f"Cloud preflight passed ({len(preflight.secret_selectors)} secret selector(s) found)",
                [f"Worker image {preflight.worker_image}"],
            )
        if et == FASTQ_INPUTS_STAGED_EVENT:
            staged = FastqInputsStaged.model_validate(event.payload)
            return f"Staged {len(staged.objects)} FASTQ input(s) in object storage", [
                "Reused earlier staging (no re-upload)" if staged.reused else "",
                *_check_lines(staged.artifact_lines),
            ]
        if et == EXECUTION_JOB_OBSERVED_EVENT:
            job = ExecutionJobObservedPayload.model_validate(event.payload)
            failure = job.worker_failure
            return f"{job.operation} job {job.status}", [
                f"Failed: {JOB_FAILURE_LABELS[job.failure_reason]}" if job.failure_reason else "",
                f"Failed at step {failure.step}" if isinstance(failure, RecordedFailure) else "",
                f"Ran {job.run_seconds}s" if job.run_seconds is not None else "",
            ]
        if et == PREPARED_REFERENCE_REUSED_EVENT:
            PreparedReferenceReused.model_validate(event.payload)
            return "Reused the prepared reference (no CPU job)", []
        if et == "ExecutionOutputsVerified":
            verified = VerifiedExecutionOutputs.model_validate(event.payload)
            count = len(verified.outputs)
            summary = verified.execution_summary
            if legacy := summary.bioneb_origin:
                return f"Reused verified BioNeb outputs from {legacy} ({count} artifacts)", [
                    f"Re-verified {summary.receipt_key} (no CPU or GPU job)"
                ]
            if origin := summary.reused_from_run_id:
                return f"Reused run {origin}'s verified Stage 2 outputs ({count} artifact(s))", [
                    f"Re-verified receipt {summary.receipt_key} (no CPU or GPU job)"
                ]
            versions = summary.tool_versions.model_dump()
            return f"Stage 2 outputs verified ({count} artifact(s))", [
                "Tool versions: " + ", ".join(f"{k} {v}" for k, v in sorted(versions.items())),
                f"GPU job ran {summary.elapsed_seconds}s on {summary.gpu_hardware}",
            ]
        if et == SOURCE_DRIFTED_EVENT:
            drift = RecordedDrift.model_validate(event.payload)
            return f"Conflict: reference source drifted ({drift.operation})", [
                f"{drift.url}: publisher MD5 {drift.expected_md5}, fetched "
                f"{drift.actual_md5} on {drift.attempts} attempts"
            ]
        if et == CLAIM_RECORDED_EVENT:
            claims = ClaimRecordedPayload.model_validate(event.payload).claims
            return f"Recorded {len(claims)} claim(s)", []
        if et == CHECK_BATCH_RAN_EVENT:
            batch = CheckBatch.model_validate(event.payload)
            counts = Counter(a.outcome for a in batch.answers)
            return f"Checked {len(batch.answers)} claim(s) with {batch.method}", [
                ", ".join(f"{n} {outcome}" for outcome, n in sorted(counts.items()))
            ]
        if et == GVCF_INDEX_DOWNLOADED_EVENT:
            receipt = GvcfIndexDownloadedPayload.model_validate(event.payload)
            return "Read the gVCF index once into the run folder", _check_lines(
                receipt.artifact_lines
            )
        if et == GVCF_OBSERVATION_TABLE_EVENT:
            rows = GvcfObservationTablePayload.model_validate(event.payload)
            return f"gVCF observation table built ({rows.total_targets} target(s))", [
                f"{rows.observed_targets} looked up, {rows.reused_rows} reused, "
                f"{rows.reclassified_rows} reclassified in memory"
            ]
        if et == INVESTIGATION_DRAFT_BUILT_EVENT:
            carried = not InvestigationDraft.model_validate(event.payload).agent_rerun
            return "Investigation draft built", [
                "Agent grouping carried forward (no row status changed)" if carried else ""
            ]
        if et == GATE2_NOT_REQUIRED_EVENT:
            Gate2Skip.model_validate(event.payload)
            return "Gate 2 not asked: no exceptions and policy does not require it", []
        if et == "InvestigationOutcomeRecorded":
            return "Investigation outcome recorded", []
        if et == "ReportBasisFrozen":
            count = _ReportCount.model_validate(event.payload, extra="ignore").entry_count
            return f"Report basis frozen ({count} entries)", []
        if et == "ExplanatorySynthesisDrafted":
            return "Explanatory synthesis drafted", []
        if et == "ExplanatorySynthesisSkipped":
            skip = _SkippedExplanation.model_validate(event.payload, extra="ignore")
            return f"Explanatory synthesis skipped: {skip.reason}", []
        if et == "GroundedReportPublished":
            return "Approved report facts recorded", []
        if et == "ExplanatorySynthesisPublished":
            return "Explanatory synthesis published", []
        raise ValueError(f"Missing Journey description for {et}")


class FeedCursorState(StrictFrozenContract):
    """Serializable pure cursor state for incremental ``JourneyFeed`` advancement."""

    phase: FeedPhase = "request"
    reviews: ReviewProjection = ReviewProjection()
    attempts: Annotated[dict[str, AttemptCursor], AfterValidator(ReadOnlyDict)] = Field(
        default_factory=ReadOnlyDict
    )
    superseded_by: Annotated[dict[str, str], AfterValidator(ReadOnlyDict)] = Field(
        default_factory=ReadOnlyDict
    )


@dataclass(frozen=True, slots=True)
class FeedUpdate:
    changed_at: int
    answered: bool
    successor: str | None

    def apply(self, item: FeedItem) -> FeedItem:
        updates: dict[str, object] = {}
        if self.answered and item.needs_you:
            updates["needs_you"] = False
            if item.details and item.details[-1] == "Waiting for you":
                updates["details"] = (*item.details[:-1], "Answered")
        if self.successor and item.superseded_by_event_id is None:
            updates["superseded_by_event_id"] = self.successor
        if not updates:
            return item
        return item.validated_copy(update={**updates, "changed_at": self.changed_at})


@dataclass(frozen=True, slots=True)
class FeedAdvanceResult:
    state: FeedCursorState
    new_items: tuple[FeedItem, ...]
    updates: Mapping[str, FeedUpdate]


def advance_journey_feed(
    state: FeedCursorState,
    start_seq: int,
    new_events: Iterable[JourneyEvent],
    *,
    include_agent_context: bool = True,
) -> FeedAdvanceResult:
    """Advance ``state`` incrementally over ``new_events`` starting at 1-based ``start_seq``.

    Reuses ``_Projector`` (the single feed classification owner) without replaying prior events,
    and returns both the newly emitted ``FeedItem``s and the IDs of any earlier items retroactively
    affected (answered ``ReviewRequested`` items and newly superseded items).
    """
    projector = _Projector(state, include_agent_context=include_agent_context)
    items = tuple(projector.item(seq, ev) for seq, ev in enumerate(new_events, start=start_seq))
    seqs = {item.event_id: item.seq for item in items}
    answers = {
        receipt.request_event_id: seqs[receipt.decision_event_id]
        for receipt in projector.reviews.receipts[len(state.reviews.receipts) :]
    }
    replacements = {
        prior: successor
        for prior, successor in projector.superseded_by.items()
        if prior not in state.superseded_by
    }
    changes = {
        prior: FeedUpdate(
            max(answers.get(prior, 0), seqs[replacements[prior]] if prior in replacements else 0),
            prior in answers,
            replacements.get(prior),
        )
        for prior in answers.keys() | replacements.keys()
    }
    return FeedAdvanceResult(
        state=FeedCursorState(
            phase=projector.phase,
            reviews=projector.reviews,
            attempts=projector.attempts,
            superseded_by=projector.superseded_by,
        ),
        new_items=tuple(
            changes[item.event_id].apply(item) if item.event_id in changes else item
            for item in items
        ),
        updates={prior: change for prior, change in changes.items() if prior not in seqs},
    )


def build_journey_feed(
    events: Sequence[JourneyEvent], *, include_agent_context: bool = True
) -> JourneyFeed:
    """Keep agent notes and tool arguments in the Journey, outside report evidence."""
    result = advance_journey_feed(
        FeedCursorState(), 1, events, include_agent_context=include_agent_context
    )
    return JourneyFeed(items=result.new_items)


__all__ = [
    "CLASSIFIED_EVENT_TYPES",
    "FeedAdvanceResult",
    "FeedCursorState",
    "FeedItem",
    "GATE_LABELS",
    "agent_note_line",
    "advance_journey_feed",
    "FeedUpdate",
    "JourneyFeed",
    "ReviewKind",
    "TOOL_ARGUMENTS",
    "build_journey_feed",
]
