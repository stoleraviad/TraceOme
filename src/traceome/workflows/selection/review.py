"""Verify the reviewed target selection separately from reusable execution inputs."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from traceome.domain.agent_records import AcceptedOutput, AgentRun, project_agent_runs
from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import EventPointer, JourneyEvent
from traceome.domain.evidence import CHECK_BATCH_RAN_EVENT, CheckBatch, Claim
from traceome.domain.execution import ReferenceSelection
from traceome.domain.faults import ObservationSourceError
from traceome.domain.handoffs import RunRequest, TargetSite
from traceome.domain.item_trace import TraceSelection
from traceome.domain.observations import (
    GVCF_OBSERVATION_TABLE_EVENT,
    GvcfObservationTablePayload,
    InvestigationTable,
    ReplacedClaim,
    UnreportedTarget,
)
from traceome.domain.proposal import CompiledProposal, PaperTargetsFact, ReferenceSelectedFact
from traceome.domain.reference import AssemblySummary
from traceome.domain.request_scope import RequestScope, TargetProvenance
from traceome.domain.review import REVIEW_REQUESTED_EVENT, ReviewReceipt, ReviewRequest
from traceome.domain.review_subjects import Gate1Subject
from traceome.domain.steering import label_key
from traceome.workflows.amendments import AmendmentInvalid, rejected_amendments
from traceome.workflows.milestones import (
    EXECUTION_PROPOSAL_COMPILED_EVENT,
    PAPER_TARGETS_EXTRACTED_EVENT,
    REFERENCE_SELECTED_EVENT,
    RunMilestones,
    project_milestones,
)
from traceome.workflows.selection.edits import selection_for
from traceome.workflows.selection.plan import (
    ReviewTermsContext,
    approved_handoff,
    execution_plan_digest,
    execution_plan_id,
    review_terms,
    stage2_reuse_key,
)
from traceome.workflows.selection.scope import (
    PlanningDecision,
    ReadingSource,
    compare_scope,
    planning_notes,
    planning_readings,
    selecting_decision,
    selection_identity,
    target_provenance,
)


def _verify_selection_amendment(
    state: RunMilestones,
    prefix: Mapping[str, JourneyEvent],
    scope: RequestScope,
    labels: tuple[str, ...],
) -> None:
    rejected = rejected_amendments(prefix.values(), state.reviews, "planning")
    positions = {uid: index for index, uid in enumerate(prefix)}
    requests = state.reviews.requests_by_event
    try:
        selected = selecting_decision(
            [
                PlanningDecision.read(receipt, positions, requests)
                for receipt in state.reviews.receipts_for_stage("planning")
                if receipt.decision_event_id in prefix and receipt.decision_event_id not in rejected
            ]
        )
    except AmendmentInvalid as exc:
        raise ObservationSourceError("Invalid selection amendment") from exc
    if scope.last_selection_event_id != (selected.receipt.decision_event_id if selected else None):
        raise ObservationSourceError("Missing or superseded selection amendment")
    if selected is None or selected.targets is None:
        return
    keys = tuple(dict.fromkeys(label_key(item) for item in selected.targets))
    if keys != tuple(label_key(label) for label in labels):
        raise ObservationSourceError("The selection differs from the researcher's amendment")


def _check_reading(
    fact: PaperTargetsFact | ReferenceSelectedFact,
    accepted: AcceptedOutput,
    plan: ReferenceSelection,
) -> None:
    recorded = fact.model_dump(mode="json")
    if isinstance(fact, PaperTargetsFact):
        fields = ("rationale", "question_parts", "stated_assembly")
        if accepted.state != {
            k: recorded[k] for k in ("targets", "coverage")
        } or fact.inputs_digest.get("paper_artifacts") != canonical_json_digest(
            list(fact.paper_artifact_ids)
        ):
            raise ObservationSourceError("The plan differs from the accepted paper evidence")
    else:
        fields = ("rationale", "question_parts", "accession")
        selected = AssemblySummary.model_validate(accepted.state).selection(
            reference_bases=fact.reference_bases,
            fasta_url=fact.companion_fasta_url,
            md5=fact.companion_md5,
            rationale=fact.rationale,
        )
        if (
            selected != fact.selection()
            or selected.validated_copy(update={"index_source": plan.index_source}) != plan
        ):
            raise ObservationSourceError("The plan uses a different reference")
    if not isinstance(accepted.output, dict) or any(
        k not in accepted.output or accepted.output[k] != recorded[k] for k in fields
    ):
        raise ObservationSourceError("The plan differs from the agent's accepted reading")


def _readings(
    prefix: Sequence[JourneyEvent],
    positions: Mapping[str, int],
    proposal: JourneyEvent,
    contract: CompiledProposal,
    runs: Mapping[str, AgentRun] | None,
    intake: RunRequest,
) -> tuple[ReadingSource, ...]:
    """Bind Gate 1 to the completed attempts and facts recorded before this proposal."""

    def last(kind: str) -> JourneyEvent | None:
        return next((e for e in reversed(prefix) if e.event_type == kind), None)

    reference = last(REFERENCE_SELECTED_EVENT)
    try:
        readings = planning_readings(last(PAPER_TARGETS_EXTRACTED_EVENT), reference)
        notes = planning_notes(readings)
    except ValueError as exc:
        raise ObservationSourceError("Incomplete planning evidence for the selection") from exc
    if notes != contract.review_request.agent_notes or (
        reference and reference.event_id not in proposal.parent_ids
    ):
        raise ObservationSourceError("The plan does not identify the original planning notes")
    if runs is None:
        runs = project_agent_runs(prefix)
    request = canonical_json_digest(intake.model_dump(mode="json"))
    for reading in readings:
        run = runs.get(reading.run_id)
        if (
            not run
            or not run.finish
            or not run.result
            or not run.result.accepted
            or run.inputs.stage != "planning"
            or run.inputs.role != reading.role
            or positions.get(run.finish.event_id, len(prefix)) >= positions[reading.event.event_id]
        ):
            raise ObservationSourceError("Missing planning evidence before the selection")
        sources = {k: v for k, v in (run.inputs.sources or {}).items() if k != "revision"}
        if sources != {**reading.fact.inputs_digest, "request": request}:
            raise ObservationSourceError("The plan describes different inputs")
        _check_reading(reading.fact, run.result.accepted, contract.reference_selection)
    return readings


def _verify_plan(
    proposal: CompiledProposal,
    intake: RunRequest,
    prefix: Sequence[JourneyEvent],
    *,
    shown: Gate1Subject,
    scope: RequestScope,
    revision: int,
    targets: tuple[TargetProvenance, ...],
) -> None:
    review = proposal.review_request
    reference, parameters = proposal.reference_selection, proposal.parameters
    cost, source = proposal.cost_estimate, proposal.reuse_source
    digest = execution_plan_digest(
        request=intake,
        reference=reference,
        parameters=parameters,
        pipeline_name=proposal.pipeline_name,
        reuse_source=source,
    )
    key = stage2_reuse_key(intake.fastq_inputs, reference, parameters)
    if (
        not cost
        or proposal.run_id != intake.run_id
        or proposal.fastq_inputs != intake.fastq_inputs
        or proposal.reference_genome != reference.accession
        or proposal.plan_digest != digest
        or review.basis_digest != digest
        or proposal.plan_id != execution_plan_id(digest)
        or proposal.stage2_reuse_key != key
        or (source and source.reuse_key != key)
    ):
        raise ObservationSourceError("The plan differs from its recorded inputs")
    prior = project_milestones(prefix).verified_outputs
    already_verified = (
        prior is not None
        and prior.plan_digest == digest
        and prior.reference_genome == reference.accession
    )
    checked = proposal.checked_indexes
    if shown.targets and all(t.claim_id is None for t in shown.targets):
        targets = tuple(
            t.validated_copy(
                update={"claim_id": None, "proposed_site": None, "assembly_quote": None}
            )
            for t in targets
        )
    terms = review_terms(
        reference,
        parameters,
        cost,
        ReviewTermsContext(
            plan_id=proposal.plan_id,
            scope=scope,
            checkpoint=intake.review_checkpoint,
            targets=targets,
            revision=revision,
            index_routes=tuple(r.kind for r in checked.routes) if checked else (),
            declined_source=checked.declined_source if checked else None,
            replanned=proposal.replanned,
            reuse_source=source,
            lookup_note=proposal.lookup_note,
        ),
        execution_edit=shown.execution_edit,
    )
    if (
        cost.reuses_stage2_outputs != (already_verified or source is not None)
        or review.reason != terms.reason
        or review.consequences.get("approve") != terms.approval
        or shown != terms.subject
    ):
        raise ObservationSourceError("The selection review differs from the recorded plan terms")


def published_selection(
    events: Sequence[JourneyEvent],
    state: RunMilestones,
    *,
    runs: Mapping[str, AgentRun] | None = None,
) -> TraceSelection:
    """Verify the active approval against its recorded proposal, request, and selected items."""
    plan = state.approved_plan
    if not plan:
        raise ObservationSourceError("Missing plan for the selection")
    request_event_id = plan.approval_receipt.request_event_id
    try:
        return reviewed_selection(events, state, request_event_id, published=True, runs=runs)
    except ValidationError as exc:
        raise ObservationSourceError("Malformed plan or selection in the review") from exc


def reviewed_selection(
    events: Sequence[JourneyEvent],
    state: RunMilestones,
    request_event_id: str,
    *,
    published: bool = False,
    runs: Mapping[str, AgentRun] | None = None,
) -> TraceSelection:
    """Resolve one question to its exact proposed sites, source readings and intake words."""
    positions = {e.event_id: i for i, e in enumerate(events)}
    asked, compiled = (
        positions.get(request_event_id),
        positions.get(state.execution_proposal_event_id or ""),
    )
    intake = state.run_request
    if (
        intake is None
        or asked is None
        or compiled is None
        or compiled >= asked
        or state.run_request_event_id not in positions
    ):
        raise ObservationSourceError("Missing proposal for the selection")
    question, proposal = events[asked], events[compiled]
    request = ReviewRequest.model_validate(question.payload)
    shown = Gate1Subject.model_validate(request.subject)
    scope = shown.scope
    contract = CompiledProposal.model_validate(proposal.payload)
    if (
        question.event_type != REVIEW_REQUESTED_EVENT
        or question.parent_ids != (proposal.event_id,)
        or proposal.event_type != EXECUTION_PROPOSAL_COMPILED_EVENT
        or request.kind != "gate1"
        or request.stage != "planning"
        or contract.review_request != request
    ):
        raise ObservationSourceError("The selection review differs from the proposal")
    prefix = events[:compiled]
    revision = 1 + sum(e.event_type == EXECUTION_PROPOSAL_COMPILED_EVENT for e in prefix)
    targets = contract.targets
    labels = tuple(t.label for t in targets)
    identity = selection_identity(intake.run_id, request.basis_digest, targets, revision)
    _verify_selection_amendment(state, {e.event_id: e for e in prefix}, scope, labels)
    expected_scope = compare_scope(
        intake,
        targets,
        request_event_id=state.run_request_event_id,
        last_selection_event_id=scope.last_selection_event_id,
        readings=_readings(prefix, positions, proposal, contract, runs, intake),
    )
    if (
        identity.request_id != request.request_id
        or identity.targets_basis_digest != contract.targets_basis_digest
        or identity.target_list_id != contract.target_list_id
    ):
        raise ObservationSourceError("The selection does not match the recorded question and items")
    _verify_plan(
        contract,
        intake,
        prefix,
        shown=shown,
        scope=expected_scope,
        revision=revision,
        targets=target_provenance(targets, scope=expected_scope),
    )
    if published:
        selected, plan = state.target_list, state.approved_plan
        if not selected or not plan:
            raise ObservationSourceError("Missing approved selection")
        if plan != approved_handoff(contract, plan.approval_receipt, plan.supersedes_event_id):
            raise ObservationSourceError("The approved plan differs from the review")
        parents = (proposal.event_id, plan.approval_receipt.decision_event_id)
        if (
            selected.target_list_id != identity.target_list_id
            or selected.basis_digest != identity.targets_basis_digest
            or selected.targets != targets
            or plan.approval_receipt.request_event_id != request_event_id
            or any(
                key not in positions or events[positions[key]].parent_ids != parents
                for key in (state.approved_plan_event_id, state.target_list_event_id)
            )
        ):
            raise ObservationSourceError("Published selection differs from the approved proposal")
    return TraceSelection(
        proposal=EventPointer.at(proposal),
        revision=revision,
        request_event_id=request_event_id,
        selection_digest=identity.targets_basis_digest,
        target_count=len(labels),
        scope=scope,
    )


@dataclass(frozen=True, slots=True)
class VerifiedSelection:
    proposal: TraceSelection
    earlier_claims: Mapping[str, tuple[ReplacedClaim, ...]]
    unreported: tuple[UnreportedTarget, ...]
    targets: Mapping[str, TargetSite]
    edited_after_table: bool


def verify_inclusion_receipts(
    events: Sequence[JourneyEvent],
    state: RunMilestones,
    *,
    runs: Mapping[str, AgentRun],
    table_for: Callable[[str], tuple[str, InvestigationTable] | None],
) -> VerifiedSelection:
    """Apply checked edits through the requested table or the terminal decision."""
    plan, targets = state.approved_plan, state.target_list
    if plan is None or targets is None or state.target_list_event_id is None:
        raise ObservationSourceError("Missing plan or selection for inclusion checks")
    positions = {e.event_id: i for i, e in enumerate(events)}
    selected = positions.get(state.target_list_event_id)
    plan_decision_id = plan.approval_receipt.decision_event_id
    if selected is None or positions.get(plan_decision_id, selected) >= selected:
        raise ObservationSourceError("Missing approval before the initial inclusion")
    selection = published_selection(events, state, runs=runs)
    rejected = rejected_amendments(events, state.reviews, "investigation")
    amendments = {
        r.decision_event_id: r
        for r in state.reviews.receipts_for_stage("investigation")
        if r.decision.action == "amend"
        and r.decision_event_id not in rejected
        and positions.get(r.decision_event_id, -1) > selected
    }
    current = {Claim.of(site).claim_id: site for site in targets.targets}
    earlier: dict[str, tuple[ReplacedClaim, ...]] = {}
    removed: dict[str, UnreportedTarget] = {}
    expected: dict[str, tuple[str, str | None]] = dict.fromkeys(current, (plan_decision_id, None))
    missing = set(current)
    pending: list[ReviewReceipt] = []
    edited_after_table = False
    for event in events[selected + 1 :]:
        if event.event_id in amendments:
            pending.append(amendments[event.event_id])
            continue
        batch = None
        closing = event.event_id == state.stop_anchor
        try:
            if event.event_type == GVCF_OBSERVATION_TABLE_EVENT:
                table_receipt = GvcfObservationTablePayload.model_validate(event.payload)
                if table_receipt.target_list_id != targets.target_list_id:
                    continue
            elif event.event_type == CHECK_BATCH_RAN_EVENT:
                batch = CheckBatch.model_validate(event.payload)
                if batch.method != "researcher_approved":
                    continue
            elif not closing:
                continue
        except ValidationError as exc:
            raise ObservationSourceError("Malformed table or inclusion check") from exc

        for receipt in pending:
            decision = receipt.decision_event_id
            original = table_for(receipt.request_event_id)
            try:
                change = selection_for(
                    receipt,
                    original[1] if original else None,
                    labels={} if original else {cid: t.label for cid, t in current.items()},
                ).apply_to(current, plan.reference_genome)
            except ValueError as exc:
                raise ObservationSourceError("Invalid inclusion or removal amendment") from exc
            edited_after_table = True
            previous = earlier
            earlier = {
                cid: chain
                for cid, chain in previous.items()
                if cid in change.targets and cid not in change.added
            }
            for old, new in change.replaced_by.items():
                site = current[old]
                earlier[new] = (
                    *previous.get(old, ()),
                    ReplacedClaim(
                        claim_id=old,
                        label=site.label,
                        decision_event_id=decision,
                        citations=site.citations,
                    ),
                )
            removed.update(change.unreported(current, decision))
            current = change.targets
            for cid, reason in change.removed.items():
                expected[cid] = (decision, reason)
            for cid in change.added:
                expected[cid] = (decision, None)
            missing.update(change.added, change.removed)
        pending.clear()

        if closing:
            if missing.difference(current):
                raise ObservationSourceError("Missing removal receipt before the stop")
            break
        if batch is None:
            if missing:
                raise ObservationSourceError(
                    "Missing inclusion or removal receipt before the table"
                )
            edited_after_table = False
            continue
        for check in batch.answers:
            if expected.get(check.claim_id) != (check.evidence_event_id, check.removed):
                if check.removed:
                    raise ObservationSourceError(
                        "Recorded removal differs from the researcher's selection"
                    )
                raise ObservationSourceError(
                    "This decision does not support the recorded inclusion"
                )
            if check.removed is None and check.outcome != "pass":
                raise ObservationSourceError("A recorded inclusion requires a passing check")
            missing.discard(check.claim_id)
    unreported = (item for cid, item in removed.items() if cid not in current)
    return VerifiedSelection(
        proposal=selection,
        earlier_claims=earlier,
        unreported=tuple(sorted(unreported, key=lambda u: u.label.casefold())),
        targets=current,
        edited_after_table=edited_after_table,
    )
