"""Prepare findings and optional highlights, then publish the approved draft."""

import uuid
from dataclasses import replace

from traceome.agents.outcomes import AgentCompleted
from traceome.agents.runtime import run_agent_loop
from traceome.domain.agent_records import Paused
from traceome.domain.brief import BriefItem, PacketCut
from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import ArtifactReference, EventPointerUnresolved, JourneyEvent
from traceome.domain.faults import Fault
from traceome.domain.handoffs import (
    GroundedReport,
    InvestigationOutcome,
    StageCompleted,
    StageOutcome,
    StagePausedForReview,
    StageStopped,
)
from traceome.domain.ports import ArtifactStore, JourneyStore
from traceome.domain.provenance import AgentNote
from traceome.domain.report import ExplanatorySynthesis, ReportRow
from traceome.domain.review import project_reviews, standing_approval
from traceome.engine.review import ReviewEngine, new_review_request
from traceome.workflows.agent_loop import work_checkpoint
from traceome.workflows.amendments import AmendmentInvalid, Gate3Amendment, amendable_fields
from traceome.workflows.briefing import MAX_ITEMS, make_brief
from traceome.workflows.coordinator import ReportingHandoff, ReportingStageRunner
from traceome.workflows.evidence import ObservationSourceError
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.fault_review import FaultOptions, open_amendment_validation_review
from traceome.workflows.milestones import (
    EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
    GROUNDED_REPORT_PUBLISHED_EVENT,
    project_milestones,
)
from traceome.workflows.reporting.agents import (
    build_report_explainer_agent,
    build_report_explainer_prompt,
    format_explainer_user_prompt,
)
from traceome.workflows.reporting.basis import (
    CONSERVATION_INVARIANT,
    ReportConservationError,
    freeze_report_basis,
    serialize_entries_json,
    serialize_journey_log_json,
)
from traceome.workflows.reporting.markdown import render_grounded_report_markdown
from traceome.workflows.reporting.models import (
    PreparedReportBasis,
    ReportingDeps,
    ReportReviewDraft,
)
from traceome.workflows.reporting.packet import packet_for_report
from traceome.workflows.reporting.preferences import ReportReviews, exclusions
from traceome.workflows.reporting.reader import (
    REPORT_BASIS_FROZEN_EVENT,
    SYNTHESIS_DRAFTED_EVENT,
    SYNTHESIS_SKIPPED_EVENT,
    build_gate3_subject,
    checking_report,
    draft_invalidated_after,
    latest_frozen_basis,
    read_draft,
    saved_choice,
    verify_approval,
)

REPORTING_AMENDABLE_FIELDS: tuple[str, ...] = amendable_fields(Gate3Amendment)
REPORTING_FAULT_OPTIONS = FaultOptions(
    change="amend",
    change_consequence=(
        "Revise the items, comparison or explanation setting, then review the new draft."
    ),
    retry_consequence="Retry Stage 4 reporting.",
    amendable_fields=REPORTING_AMENDABLE_FIELDS,
)


async def _draft_synthesis(
    prepared: PreparedReportBasis,
    journey: JourneyStore,
    deps: ReportingDeps,
    *,
    parent_event_id: str,
) -> tuple[ExplanatorySynthesis | None, str | None, str | None, tuple[AgentNote, ...]]:
    """Request highlights for the frozen selection. Keep the table if the writer fails."""
    basis = prepared.basis
    if not basis.synthesis_requested:
        return None, None, "facts_only_requested", ()

    if not prepared.all_entries:
        synthesis = ExplanatorySynthesis(
            report_id=basis.report_id,
            basis_digest=basis.basis_digest,
            narrative=(
                f"No published target observation entries remain for run {basis.run_id} "
                f"on {basis.reference_genome}."
            ),
            disclaimer=deps.policy.mandatory_disclaimer,
        )
        return synthesis, None, None, ()

    packet = packet_for_report(prepared, policy=deps.policy)
    events = journey.events()
    checkpoint = work_checkpoint(
        project_reviews(events),
        {
            "basis_event_id": parent_event_id,
            "basis": basis.basis_digest,
            "detail_selection": packet.selection_digest,
            "memory": canonical_json_digest(
                {
                    "entries": basis.sections.entries_digest,
                    "table": basis.sections.table_artifact_ref.artifact_id,
                }
            ),
        },
        capture=lambda value: packet.record(value, basis),
    )
    cuts = (
        (
            PacketCut(
                field="exception details",
                omitted_count=packet.omitted_exceptions,
                why="The explanation packet contains a subset of exception rows",
                read_with="Complete report entries",
            ),
        )
        if packet.omitted_exceptions
        else ()
    )
    brief = make_brief(
        events,
        "report_explainer",
        checkpoint,
        evidence_ids=(parent_event_id, *(p.source_event_id for p in basis.evidence_pointers)),
        extra_cuts=cuts,
        item_count=len(packet.exceptions),
        items=tuple(
            BriefItem(
                label=r.label,
                claim_id=r.claim_id,
                target_id=r.target_id,
                verdict=r.verdict,
                status=r.status,
            )
            for r in packet.exceptions[:MAX_ITEMS]
        ),
    )
    outcome = await run_agent_loop(
        build_report_explainer_agent(),
        checkpoint=checkpoint,
        brief=brief,
        prompt=build_report_explainer_prompt(
            reference_genome=basis.reference_genome, packet=packet
        ),
        user_prompt=format_explainer_user_prompt(packet, policy=deps.policy, brief=brief),
        deps=packet,
        journey=journey,
        stage="reporting",
        model=deps.model,
        parent_ids=(parent_event_id,),
        artifacts=deps.artifacts,
    )
    if not isinstance(outcome, AgentCompleted):
        reason = outcome.reason if isinstance(outcome, Paused) else outcome.fault.detail
        return None, outcome.run_event_id, str(reason), ()

    synthesis, notes = packet.explain(
        outcome.output, basis, outcome.run_event_id, deps.policy.mandatory_disclaimer, outcome.state
    )
    return synthesis, outcome.run_event_id, None, notes


def _store_bundle(
    prepared: PreparedReportBasis, artifacts: ArtifactStore, event_id: str
) -> tuple[PreparedReportBasis, tuple[ArtifactReference, ...]]:
    """Add the per-freeze pointers only after the store returns receipts for the exact bytes."""
    basis = prepared.basis

    def retain(data: bytes, media_type: str) -> ArtifactReference:
        ref = artifacts.put_bytes(
            data, media_type=media_type, journey_id=basis.run_id, source_event_id=event_id
        )
        if (
            ref.journey_id != basis.run_id
            or ref.source_event_id != event_id
            or ref.media_type != media_type
            or not ref.matches_bytes(data)
        ):
            raise ReportConservationError("Report artifact receipt does not match the draft")
        return ref

    entries = retain(serialize_entries_json(prepared.all_entries), "application/json")
    log = retain(serialize_journey_log_json(prepared.journey_log), "application/json")
    sections = basis.sections.validated_copy(
        update={"entries_artifact_ref": entries, "journey_log_artifact_ref": log}
    )
    anchored = basis.validated_copy(update={"sections": sections})
    markdown = render_grounded_report_markdown(
        anchored, entries=prepared.all_entries, journey_log=prepared.journey_log
    )
    document = retain(markdown.encode("utf-8"), "text/markdown")
    return replace(prepared, basis=anchored), (entries, log, document)


def _integrity_stop(step: str, detail: str) -> StageStopped:
    return StageStopped(
        fault=Fault(
            stage="reporting",
            step=step,
            fault_class="invariant",
            original_class="invariant",
            route="stop",
            detail=detail,
            invariant_id=CONSERVATION_INVARIANT,
        )
    )


async def run_reporting(
    outcome: InvestigationOutcome,
    journey: JourneyStore,
    deps: ReportingDeps,
) -> StageOutcome[ReportingHandoff]:
    """Execute Stage 4 (Reporting): freeze basis, optionally draft prose, pause at Gate 3, publish."""
    events = journey.events()
    milestones = project_milestones(events)

    try:
        with checking_report():
            latest_frozen = latest_frozen_basis(events)
    except ReportConservationError:
        return _integrity_stop("verify_draft", "The saved report basis is missing or inconsistent.")

    pending_stage4 = milestones.reviews.pending_for_stage("reporting")
    if pending_stage4:
        return StagePausedForReview(review_request=pending_stage4[0].request)

    reviews = ReportReviews.from_history(events, milestones)

    if latest_frozen is not None:
        basis, basis_event_id = latest_frozen
        basis_idx = next(idx for idx, ev in enumerate(events) if ev.event_id == basis_event_id)
        post_basis_ids = {ev.event_id for ev in events[basis_idx + 1 :]}
        approval_receipt = standing_approval(
            reviews.receipts, since_event_ids=post_basis_ids, basis_digest=basis.basis_digest
        )
        inv_basis_match = (
            basis.investigation_basis_digest == outcome.basis_digest
            and basis.reference_genome == outcome.reference_genome
            and basis.investigation_digest == canonical_json_digest(outcome.model_dump(mode="json"))
            and (
                milestones.investigation_outcome_event_id is None
                or milestones.investigation_outcome_event_id
                in {p.source_event_id for p in basis.evidence_pointers}
            )
        )
        revised = draft_invalidated_after(
            basis_idx,
            events,
            reviews.receipts,
            actions=frozenset({"approve", "amend", "reject", "replan", "continue", "abort"}),
            ignore=approval_receipt,
        )
        if inv_basis_match and not revised:
            frozen = events[basis_idx]
            if approval_receipt is None:
                try:
                    with checking_report():
                        history = InvestigationHistory.read(events, deps.artifacts)
                        checked = read_draft(frozen, history)
                        prepared, rows = checked.prepared, checked.rows
                        saved = saved_choice(frozen, history, checked)
                except ReportConservationError:
                    return _integrity_stop(
                        "verify_draft", "The saved report draft could not be verified."
                    )
                if saved is not None:
                    previous_choice, draft = saved
                    ReviewEngine(journey).ensure_review(
                        draft.review, parent_ids=(previous_choice.event_id,)
                    )
                    return StagePausedForReview(review_request=draft.review)
                return await _request_report_review(frozen, prepared, rows, journey, deps)

            try:
                report = GroundedReport(
                    report_id=basis.report_id,
                    run_id=basis.run_id,
                    basis_digest=basis.basis_digest,
                    evidence_pointers=basis.evidence_pointers,
                    citations=basis.citations,
                    sections=basis.sections,
                    approval_receipt=approval_receipt,
                    supersedes_event_id=milestones.grounded_report.supersedes_event_id
                    if milestones.grounded_report
                    else None,
                )
                reviewed = verify_approval(milestones, events, deps.artifacts, report, frozen)
            except ValueError:
                return _integrity_stop(
                    "verify_approval",
                    "The approved report or its evidence has changed or is incomplete.",
                )
            synthesis = reviewed.explanatory_synthesis

            report_event_id = milestones.grounded_report_event_id
            if milestones.grounded_report is None:
                report_event_id = journey.append(
                    GROUNDED_REPORT_PUBLISHED_EVENT,
                    report.model_dump(mode="json"),
                    parent_ids=(basis_event_id, approval_receipt.decision_event_id),
                ).event_id
            if synthesis is not None and milestones.explanatory_synthesis is None:
                assert report_event_id is not None
                journey.append(
                    EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
                    synthesis.model_dump(mode="json"),
                    parent_ids=(report_event_id,),
                )
            return StageCompleted(
                handoff=ReportingHandoff(grounded_report=report, explanatory_synthesis=synthesis)
            )

    head = journey.head()
    head_parents = (head.event_id,) if head is not None else ()
    previous = latest_frozen[0] if latest_frozen else None
    try:
        history = InvestigationHistory.read(events, deps.artifacts)
        table = history.table(outcome.findings.table_artifact_ref.source_event_id)
        rows, prefs = reviews.select(
            table,
            default_synthesis=deps.include_synthesis,
            previous=previous,
            investigation_digest=canonical_json_digest(outcome.model_dump(mode="json")),
        )
        freeze_event_id = str(uuid.uuid4())
        initial = freeze_report_basis(
            outcome,
            milestones,
            history,
            excluded_targets=exclusions(prefs),
            preferences=prefs,
            synthesis_requested=prefs.include_synthesis,
            defaults=deps.investigation_defaults,
        )
        prepared, references = _store_bundle(initial, deps.artifacts, freeze_event_id)
    except AmendmentInvalid as invalid:
        return open_amendment_validation_review(
            journey=journey,
            stage="reporting",
            model=Gate3Amendment,
            error=invalid,
            parent_ids=(reviews.receipts[-1].decision_event_id,),
            amend_consequence=(
                "Correct the selected items, comparison or explanation setting and review the next draft."
            ),
        )

    except (EventPointerUnresolved, ReportConservationError, ObservationSourceError) as exc:
        return _integrity_stop("freeze_basis", str(exc))

    frozen_ev = journey.append(
        REPORT_BASIS_FROZEN_EVENT,
        prepared.basis.model_dump(mode="json"),
        parent_ids=head_parents,
        artifact_references=references,
        event_id=freeze_event_id,
    )

    return await _request_report_review(frozen_ev, prepared, rows, journey, deps)


async def _request_report_review(
    frozen_ev: JourneyEvent,
    prepared: PreparedReportBasis,
    rows: tuple[ReportRow, ...],
    journey: JourneyStore,
    deps: ReportingDeps,
) -> StagePausedForReview:
    review_engine = ReviewEngine(journey)
    basis = prepared.basis
    synthesis, run_event_id, skip_reason, explainer_notes = await _draft_synthesis(
        prepared,
        journey,
        deps,
        parent_event_id=frozen_ev.event_id,
    )

    prefs = basis.sections.preferences
    if prefs is None or prefs.include_synthesis != basis.synthesis_requested:
        raise ValueError("Missing report preference record")
    gate3_id = str(uuid.uuid5(uuid.UUID(frozen_ev.event_id), "gate3"))
    gate3 = new_review_request(
        request_id=gate3_id,
        kind="gate3",
        stage="reporting",
        reason=f"Approve GroundedReport ({basis.report_id}) covering "
        f"{basis.entry_count} target(s)"
        + (f" ({len(basis.excluded_targets)} excluded)" if basis.excluded_targets else "")
        + f" on {basis.reference_genome}"
        + (" with agent-selected highlights." if synthesis is not None else " (facts-only mode)."),
        basis_digest=basis.basis_digest,
        actions={
            "approve": (
                "stage",
                "Publishes this report and any selected highlights.",
            ),
            "amend": (
                "stage",
                "Change the comparison, included items or highlights. "
                "Nothing is published until the next draft is approved.",
            ),
            "replan": (
                "stage",
                "Returns to Stage 3 Investigation (reusing Stage 2 gVCF) for deeper checks.",
            ),
            "abort": ("stop", "Stops run cleanly without publishing a final report."),
        },
        amendable_fields=REPORTING_AMENDABLE_FIELDS,
        subject=build_gate3_subject(
            basis,
            frozen=frozen_ev,
            events=journey.events(),
            rows=rows,
            preferences=prefs,
            synthesis=synthesis,
            skip_reason=skip_reason,
        ),
        agent_notes=explainer_notes,
    )
    choice = ReportReviewDraft(basis_event_id=frozen_ev.event_id, review=gate3, reason=skip_reason)
    saved_event = journey.append(
        SYNTHESIS_DRAFTED_EVENT if synthesis is not None else SYNTHESIS_SKIPPED_EVENT,
        choice.model_dump(mode="json"),
        parent_ids=(frozen_ev.event_id, run_event_id)
        if run_event_id is not None
        else (frozen_ev.event_id,),
    )
    review_engine.ensure_review(gate3, parent_ids=(saved_event.event_id,))
    return StagePausedForReview(review_request=gate3)


def make_reporting_runner(deps: ReportingDeps) -> ReportingStageRunner:
    """Bind ``deps`` into a narrow ``ReportingStageRunner`` callable for ``Coordinator``."""

    async def _runner(
        outcome: InvestigationOutcome,
        journey: JourneyStore,
    ) -> StageOutcome[ReportingHandoff]:
        return await run_reporting(outcome, journey, deps)

    return _runner
