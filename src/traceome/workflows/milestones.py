"""Fold a Journey prefix into the stage outcomes and active reviews."""

from collections.abc import Sequence

from pydantic import Field

from traceome.domain.contracts import StrictFrozenContract, Uuid
from traceome.domain.events import EventRevision, JourneyEvent, UuidTuple
from traceome.domain.faults import Fault
from traceome.domain.handoffs import (
    ApprovedExecutionPlan,
    GroundedReport,
    InvestigationOutcome,
    RunRequest,
    TargetList,
    VerifiedExecutionOutputs,
)
from traceome.domain.ports import JourneyStore
from traceome.domain.report import ExplanatorySynthesis
from traceome.domain.review import (
    REVIEW_DECISION_RECORDED_EVENT,
    REVIEW_REQUESTED_EVENT,
    PendingReview,
    ReviewProjection,
    ReviewReceipt,
    ReviewRequest,
    apply_review_event,
    standing_approval,
)
from traceome.domain.review_subjects import Gate3Subject, ReviewedPublication
from traceome.domain.vocab import ReviewKind

RUN_REQUESTED_EVENT = "RunRequested"
EXECUTION_PLAN_APPROVED_EVENT = "ExecutionPlanApproved"
TARGET_LIST_PUBLISHED_EVENT = "TargetListPublished"
EXECUTION_OUTPUTS_VERIFIED_EVENT = "ExecutionOutputsVerified"
INVESTIGATION_OUTCOME_RECORDED_EVENT = "InvestigationOutcomeRecorded"
GROUNDED_REPORT_PUBLISHED_EVENT = "GroundedReportPublished"
EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT = "ExplanatorySynthesisPublished"
RUN_STOPPED_EVENT = "RunStopped"
"""The run ended (abort or a hard stop); its payload is the ``Fault``. Nothing may follow it."""

PAPER_TARGETS_EXTRACTED_EVENT = "PaperTargetsExtracted"
REFERENCE_SELECTED_EVENT = "ReferenceSelected"
EXECUTION_PROPOSAL_COMPILED_EVENT = "ExecutionProposalCompiled"

AGENT_FACT_EVENT_TYPES: frozenset[str] = frozenset(
    {
        PAPER_TARGETS_EXTRACTED_EVENT,
        REFERENCE_SELECTED_EVENT,
        EXECUTION_PROPOSAL_COMPILED_EVENT,
    }
)

MILESTONE_EVENT_TYPES: frozenset[str] = frozenset(
    {
        RUN_REQUESTED_EVENT,
        EXECUTION_PLAN_APPROVED_EVENT,
        TARGET_LIST_PUBLISHED_EVENT,
        EXECUTION_OUTPUTS_VERIFIED_EVENT,
        INVESTIGATION_OUTCOME_RECORDED_EVENT,
        GROUNDED_REPORT_PUBLISHED_EVENT,
        EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
        RUN_STOPPED_EVENT,
        REVIEW_REQUESTED_EVENT,
        REVIEW_DECISION_RECORDED_EVENT,
    }
)


class RunMilestones(StrictFrozenContract):
    """Immutable projected state of active (non-superseded, causally valid) run milestones."""

    run_request: RunRequest | None = None
    run_request_event_id: Uuid | None = None

    approved_plan: ApprovedExecutionPlan | None = None
    approved_plan_event_id: Uuid | None = None

    target_list: TargetList | None = None
    target_list_event_id: Uuid | None = None

    verified_outputs: VerifiedExecutionOutputs | None = None
    verified_outputs_event_id: Uuid | None = None

    investigation_outcome: InvestigationOutcome | None = None
    investigation_outcome_event_id: Uuid | None = None

    grounded_report: GroundedReport | None = None
    grounded_report_event_id: Uuid | None = None

    explanatory_synthesis: ExplanatorySynthesis | None = None
    explanatory_synthesis_event_id: Uuid | None = None

    paper_targets_event_id: Uuid | None = None
    reference_selected_event_id: Uuid | None = None
    execution_proposal_event_id: Uuid | None = None

    reviews: ReviewProjection = Field(default_factory=ReviewProjection)
    aborted_receipt: ReviewReceipt | None = None
    stopped_fault: Fault | None = None
    stopped_event_id: Uuid | None = None
    superseded_event_ids: UuidTuple = ()
    seen_event_ids: UuidTuple = ()

    @property
    def stop(self) -> Fault | None:
        """Why the run ended: its recorded ``RunStopped`` fault, else a researcher abort not yet
        recorded as one (``aborted_fault``); ``None`` while the run can still advance."""
        if self.stopped_fault is not None:
            return self.stopped_fault
        if self.aborted_receipt is not None:
            return aborted_fault(self.aborted_receipt)
        return None

    @property
    def stop_anchor(self) -> str | None:
        """A researcher's abort closes the evidence, even before the stop marker is saved."""
        return (
            self.aborted_receipt.decision_event_id
            if self.aborted_receipt
            else self.stopped_event_id
        )

    @property
    def published_report(self) -> GroundedReport | None:
        """Only a complete, reviewed publication is terminal across all read surfaces."""
        report = self.grounded_report
        if report is None:
            return None
        approved = self.reviewed_publication(report)
        return report if self.explanatory_synthesis == approved.explanatory_synthesis else None

    def reviewed_publication(self, report: GroundedReport) -> ReviewedPublication:
        request = _require_recorded_receipt(
            self, report.approval_receipt, label="GroundedReport", gate="gate3"
        )
        selection = Gate3Subject.model_validate(request.subject)
        if selection.report_id != report.report_id or selection.basis_digest != report.basis_digest:
            raise ValueError("Gate 3 did not approve this report")
        return selection

    @property
    def first_pending_review(self) -> PendingReview | None:
        """Return the earliest unanswered ``PendingReview``, or ``None``."""
        for pending in self.reviews.requests:
            if pending.pending:
                return pending
        return None


def aborted_fault(receipt: ReviewReceipt) -> Fault:
    """The stop a researcher's ``abort`` decision means (one wording for every caller)."""
    return Fault(
        stage="coordinator",
        step="aborted",
        fault_class="rejected",
        original_class="rejected",
        route="stop",
        detail=(
            f"run aborted by researcher {receipt.decision.decided_by} "
            f"at review {receipt.request_event_id}"
        ),
        invariant_id=None,
    )


_DOWNSTREAM_FIELDS: tuple[tuple[str, str], ...] = (
    ("approved_plan", "approved_plan_event_id"),
    ("verified_outputs", "verified_outputs_event_id"),
    ("investigation_outcome", "investigation_outcome_event_id"),
    ("grounded_report", "grounded_report_event_id"),
    ("explanatory_synthesis", "explanatory_synthesis_event_id"),
)


def _invalidate(
    from_field: str,
    *,
    keep_lineage: frozenset[str] = frozenset(),
) -> dict[str, object]:
    """Build a ``model_copy`` update dict clearing ``from_field`` and all downstream milestones.

    Fields named in ``keep_lineage`` retain their ``*_event_id`` pointer so the next
    superseding milestone preserves the append-only causal chain.
    """
    updates: dict[str, object] = {}
    clearing = False
    for value_field, id_field in _DOWNSTREAM_FIELDS:
        if value_field == from_field:
            clearing = True
        if clearing:
            updates[value_field] = None
            if value_field not in keep_lineage:
                updates[id_field] = None
    return updates


def _record_superseded(
    state: RunMilestones,
    supersedes_event_id: str | None,
    previous_event_id: str | None,
) -> tuple[str, ...]:
    if previous_event_id is not None and supersedes_event_id is None:
        raise ValueError(
            f"cannot replace active milestone {previous_event_id} without setting supersedes_event_id"
        )
    if supersedes_event_id is None:
        return state.superseded_event_ids
    if supersedes_event_id not in state.seen_event_ids:
        raise ValueError(
            f"supersedes_event_id {supersedes_event_id} does not reference a prior milestone event"
        )
    if previous_event_id is not None and supersedes_event_id != previous_event_id:
        raise ValueError(
            f"supersedes_event_id {supersedes_event_id} must match active milestone {previous_event_id}"
        )
    if supersedes_event_id in state.superseded_event_ids:
        raise ValueError(f"milestone {supersedes_event_id} was already superseded")
    return (*state.superseded_event_ids, supersedes_event_id)


def _require_recorded_receipt(
    state: RunMilestones,
    receipt: ReviewReceipt,
    *,
    label: str,
    gate: ReviewKind,
) -> ReviewRequest:
    if receipt not in state.reviews.receipts:
        raise ValueError(
            f"{label} approval_receipt ({receipt.decision_event_id}) is not recorded in this Journey"
        )
    request = state.reviews.request_for(receipt.request_event_id)
    stage = {"gate1": "planning", "gate2": "investigation", "gate3": "reporting"}[gate]
    if request.kind != gate or request.stage != stage:
        raise ValueError(f"{label} requires a {gate} approval for {stage}")
    active = standing_approval(
        state.reviews.receipts_for_stage(stage),
        since_event_ids={r.decision_event_id for r in state.reviews.receipts},
        basis_digest=request.basis_digest,
    )
    if active != receipt:
        raise ValueError(f"{label} approval no longer stands")
    return request


def _apply_review(state: RunMilestones, event: JourneyEvent) -> RunMilestones:
    reviews = apply_review_event(state.reviews, event)
    updates: dict[str, object] = {"reviews": reviews}
    if event.event_type == REVIEW_REQUESTED_EVENT:
        return state.model_copy(update=updates)
    receipt = reviews.receipts[-1]
    replan = reviews.replan_target(receipt)
    if receipt.decision.action == "abort" and receipt.destination == "stop":
        updates["aborted_receipt"] = receipt
    elif replan == "planning":
        updates.update(
            _invalidate(
                "approved_plan",
                keep_lineage=frozenset({"approved_plan", "verified_outputs"}),
            )
        )
    elif replan == "investigation":
        updates.update(
            _invalidate(
                "investigation_outcome",
                keep_lineage=frozenset({"investigation_outcome"}),
            )
        )

    return state.model_copy(update=updates)


_FACT_POINTER_FIELDS: dict[str, str] = {
    PAPER_TARGETS_EXTRACTED_EVENT: "paper_targets_event_id",
    REFERENCE_SELECTED_EVENT: "reference_selected_event_id",
    EXECUTION_PROPOSAL_COMPILED_EVENT: "execution_proposal_event_id",
}


def _apply_agent_fact(state: RunMilestones, event: JourneyEvent) -> RunMilestones:
    """Chain one Stage 1 agent fact: a repeat must supersede exactly the latest fact of its type."""
    pointer_field = _FACT_POINTER_FIELDS[event.event_type]
    revision = EventRevision.model_validate(event.payload, extra="ignore")
    previous = getattr(state, pointer_field)
    superseded = _record_superseded(state, revision.supersedes_event_id, previous)
    return state.model_copy(
        update={
            pointer_field: event.event_id,
            "superseded_event_ids": superseded,
            "seen_event_ids": (*state.seen_event_ids, event.event_id),
        }
    )


def apply_milestone_event(state: RunMilestones, event: JourneyEvent) -> RunMilestones:
    """Pure functional reducer advancing ``state`` by one ``JourneyEvent``."""
    event_type = event.event_type
    if event_type == "Bookmark" and not event.artifact_references:
        return state
    if state.stopped_fault is not None:
        raise ValueError(
            f"{event_type} cannot follow RunStopped ({state.stopped_event_id}): the run has ended"
        )
    if state.aborted_receipt is not None and (
        event_type != RUN_STOPPED_EVENT
        or event.parent_ids != (state.aborted_receipt.decision_event_id,)
        or Fault.model_validate(event.payload) != state.stop
    ):
        raise ValueError("Only the matching stop can follow a researcher abort")
    if event_type not in AGENT_FACT_EVENT_TYPES and event_type not in MILESTONE_EVENT_TYPES:
        return state
    if event_type in AGENT_FACT_EVENT_TYPES:
        return _apply_agent_fact(state, event)

    if event_type in {REVIEW_REQUESTED_EVENT, REVIEW_DECISION_RECORDED_EVENT}:
        return _apply_review(state, event)

    if event_type == RUN_REQUESTED_EVENT:
        if state.run_request is not None:
            raise ValueError("RunRequested may only be recorded once per Journey")
        req = RunRequest.model_validate(event.payload)
        return state.model_copy(
            update={
                "run_request": req,
                "run_request_event_id": event.event_id,
                "seen_event_ids": (*state.seen_event_ids, event.event_id),
            }
        )

    if state.run_request is None:
        raise ValueError(f"{event_type} requires RunRequested to be recorded first")

    if event_type == RUN_STOPPED_EVENT:
        return state.model_copy(
            update={
                "stopped_fault": Fault.model_validate(event.payload),
                "stopped_event_id": event.event_id,
                "seen_event_ids": (*state.seen_event_ids, event.event_id),
            }
        )

    if event_type == EXECUTION_PLAN_APPROVED_EVENT:
        plan = ApprovedExecutionPlan.model_validate(event.payload)
        if plan.run_id != state.run_request.run_id:
            raise ValueError("ApprovedExecutionPlan run_id does not match RunRequest.run_id")
        _require_recorded_receipt(
            state, plan.approval_receipt, label="ApprovedExecutionPlan", gate="gate1"
        )
        superseded = _record_superseded(
            state, plan.supersedes_event_id, state.approved_plan_event_id
        )
        updates: dict[str, object] = {
            "approved_plan": plan,
            "approved_plan_event_id": event.event_id,
            "target_list": None,
            **_invalidate(
                "investigation_outcome", keep_lineage=frozenset({"investigation_outcome"})
            ),
            "superseded_event_ids": superseded,
            "seen_event_ids": (*state.seen_event_ids, event.event_id),
        }
        if state.verified_outputs is not None and (
            state.verified_outputs.plan_digest != plan.plan_digest
            or state.verified_outputs.reference_genome != plan.reference_genome
        ):
            updates.update(
                _invalidate("verified_outputs", keep_lineage=frozenset({"verified_outputs"}))
            )
        return state.model_copy(update=updates)

    if event_type == TARGET_LIST_PUBLISHED_EVENT:
        target_list = TargetList.model_validate(event.payload)
        if target_list.run_id != state.run_request.run_id:
            raise ValueError("TargetList run_id does not match RunRequest.run_id")
        superseded = _record_superseded(
            state, target_list.supersedes_event_id, state.target_list_event_id
        )
        updates = {
            "target_list": target_list,
            "target_list_event_id": event.event_id,
            "superseded_event_ids": superseded,
            "seen_event_ids": (*state.seen_event_ids, event.event_id),
        }
        if (
            state.investigation_outcome is not None
            and state.investigation_outcome.target_list_id != target_list.target_list_id
        ):
            updates.update(_invalidate("investigation_outcome"))
        return state.model_copy(update=updates)

    if event_type == EXECUTION_OUTPUTS_VERIFIED_EVENT:
        if state.approved_plan is None:
            raise ValueError("ExecutionOutputsVerified requires an active ApprovedExecutionPlan")
        outputs = VerifiedExecutionOutputs.model_validate(event.payload)
        if outputs.run_id != state.run_request.run_id:
            raise ValueError("VerifiedExecutionOutputs run_id does not match RunRequest.run_id")
        if (
            outputs.plan_id != state.approved_plan.plan_id
            or outputs.plan_digest != state.approved_plan.plan_digest
            or outputs.reference_genome != state.approved_plan.reference_genome
        ):
            raise ValueError(
                "VerifiedExecutionOutputs must match active ApprovedExecutionPlan identity and reference"
            )
        superseded = _record_superseded(
            state, outputs.supersedes_event_id, state.verified_outputs_event_id
        )
        return state.model_copy(
            update={
                "verified_outputs": outputs,
                "verified_outputs_event_id": event.event_id,
                **_invalidate("investigation_outcome"),
                "superseded_event_ids": superseded,
                "seen_event_ids": (*state.seen_event_ids, event.event_id),
            }
        )

    if event_type == INVESTIGATION_OUTCOME_RECORDED_EVENT:
        if state.verified_outputs is None or state.target_list is None:
            raise ValueError(
                "InvestigationOutcomeRecorded requires active VerifiedExecutionOutputs and TargetList"
            )
        outcome = InvestigationOutcome.model_validate(event.payload)
        if outcome.run_id != state.run_request.run_id:
            raise ValueError("InvestigationOutcome run_id does not match RunRequest.run_id")
        if outcome.target_list_id != state.target_list.target_list_id:
            raise ValueError("InvestigationOutcome target_list_id does not match active TargetList")
        if outcome.reference_genome != state.verified_outputs.reference_genome:
            raise ValueError(
                "InvestigationOutcome reference_genome does not match VerifiedExecutionOutputs"
            )
        if outcome.approval_receipt is not None:
            _require_recorded_receipt(
                state, outcome.approval_receipt, label="InvestigationOutcome", gate="gate2"
            )
        superseded = _record_superseded(
            state, outcome.supersedes_event_id, state.investigation_outcome_event_id
        )
        return state.model_copy(
            update={
                "investigation_outcome": outcome,
                "investigation_outcome_event_id": event.event_id,
                **_invalidate("grounded_report"),
                "superseded_event_ids": superseded,
                "seen_event_ids": (*state.seen_event_ids, event.event_id),
            }
        )

    if event_type == GROUNDED_REPORT_PUBLISHED_EVENT:
        if state.investigation_outcome is None:
            raise ValueError("GroundedReportPublished requires an active InvestigationOutcome")
        report = GroundedReport.model_validate(event.payload)
        if report.run_id != state.run_request.run_id:
            raise ValueError("GroundedReport run_id does not match RunRequest.run_id")
        state.reviewed_publication(report)
        superseded = _record_superseded(
            state, report.supersedes_event_id, state.grounded_report_event_id
        )
        return state.model_copy(
            update={
                "grounded_report": report,
                "grounded_report_event_id": event.event_id,
                **_invalidate("explanatory_synthesis"),
                "superseded_event_ids": superseded,
                "seen_event_ids": (*state.seen_event_ids, event.event_id),
            }
        )

    if event_type == EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT:
        if state.grounded_report is None:
            raise ValueError("ExplanatorySynthesisPublished requires an active GroundedReport")
        synthesis = ExplanatorySynthesis.model_validate(event.payload)
        if (
            synthesis.report_id != state.grounded_report.report_id
            or synthesis.basis_digest != state.grounded_report.basis_digest
        ):
            raise ValueError(
                "ExplanatorySynthesis must match active GroundedReport report_id and basis_digest"
            )
        if state.explanatory_synthesis is not None:
            raise ValueError("This report already has a published explanation")
        approved = state.reviewed_publication(state.grounded_report)
        if approved.explanatory_synthesis != synthesis:
            raise ValueError("Gate 3 did not approve this explanation")
        return state.model_copy(
            update={
                "explanatory_synthesis": synthesis,
                "explanatory_synthesis_event_id": event.event_id,
                "seen_event_ids": (*state.seen_event_ids, event.event_id),
            }
        )

    raise ValueError(f"unhandled milestone event type: {event_type}")  # pragma: no cover


def project_milestones(events: Sequence[JourneyEvent]) -> RunMilestones:
    """Fold ``events`` from scratch into an immutable ``RunMilestones`` projection."""
    state = RunMilestones()
    for event in events:
        state = apply_milestone_event(state, event)
    return state


class MilestoneEventValidator:
    """Write-time ``EventValidator`` enforcing milestone & causal lineage before append."""

    def __init__(self) -> None:
        self._checkpoint: tuple[int, JourneyEvent | None, RunMilestones] = (
            0,
            None,
            RunMilestones(),
        )

    def project(self, events: Sequence[JourneyEvent]) -> RunMilestones:
        """Only reuse a fold for the same immutable events admitted by this store."""
        start, last, state = self._checkpoint
        if start > len(events) or (start and events[start - 1] is not last):
            start, state = 0, RunMilestones()
        for event in events[start:]:
            state = apply_milestone_event(state, event)
        self._checkpoint = len(events), events[-1] if events else None, state
        return state

    def validate_append(self, prefix: Sequence[JourneyEvent], candidate: JourneyEvent) -> None:
        state = apply_milestone_event(self.project(prefix), candidate)
        self._checkpoint = len(prefix) + 1, candidate, state


class MilestoneProjectionCursor:
    """Read through the same incremental fold used for admission."""

    def __init__(self, store: JourneyStore, *, fold: MilestoneEventValidator | None = None) -> None:
        self._store = store
        self._fold = fold or MilestoneEventValidator()

    def current(self) -> RunMilestones:
        return self._fold.project(self._store.events())
