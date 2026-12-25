"""Reconstruct a review or report from an ordered Journey snapshot, independent of the feed."""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from traceome.domain.brief import BriefAttempt
from traceome.domain.events import (
    EventPointer,
    JourneyEvent,
)
from traceome.domain.evidence import (
    Claim,
    EvidenceIndex,
)
from traceome.domain.handoffs import TargetList
from traceome.domain.item_trace import (
    Disposition,
    ItemTrace,
    QuestionChange,
    QuestionHistory,
    TraceAppearance,
    TraceChange,
    TraceCheck,
    TracedItem,
    TraceExecution,
    TracePause,
    TraceQuestion,
    TraceReview,
    TraceRevision,
    TraceScope,
    response_status,
)
from traceome.domain.observations import InvestigationTable
from traceome.domain.report import ReportPreference
from traceome.domain.steering import ItemConsultation, QuestionOrigin
from traceome.workflows.amendments import rejected_amendments
from traceome.workflows.evidence import InvestigationDraft
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.investigation import (
    repeat_at_pause,
)
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.read_models.brief_log import brief_attempts
from traceome.workflows.reporting import check_conservation, read_reviewed_report
from traceome.workflows.selection import QuestionRound, selection_for


class TraceUnavailable(ValueError):
    """The requested review, report or claim is outside this snapshot's active scope."""


@dataclass(frozen=True, slots=True)
class _Scope:
    kind: TraceScope
    anchor_id: str
    basis_digest: str
    excluded: frozenset[str] = frozenset()
    preferences: tuple[ReportPreference, ...] = ()


def _execution(
    milestones: RunMilestones, by_id: Mapping[str, JourneyEvent], table: InvestigationTable
) -> TraceExecution:
    plan, outputs = milestones.approved_plan, milestones.verified_outputs
    if (
        plan is None
        or outputs is None
        or milestones.approved_plan_event_id is None
        or milestones.verified_outputs_event_id is None
        or outputs.plan_digest != plan.plan_digest
        or outputs.plan_id != plan.plan_id
        or outputs.reference_genome != table.reference_genome
        or not any(
            r.request_event_id == plan.approval_receipt.request_event_id
            and r.request.kind == "gate1"
            for r in milestones.reviews.requests
        )
    ):
        raise ValueError("Missing approved execution plan for this table")
    used = [proof for proof in outputs.outputs if proof.location == table.vcf_uri]
    if len(used) != 1:
        raise ValueError("Table does not identify one verified execution output")
    return TraceExecution(
        plan=EventPointer.at(by_id[milestones.approved_plan_event_id]),
        plan_decision_id=plan.approval_receipt.decision_event_id,
        plan_digest=plan.plan_digest,
        pipeline=plan.pipeline_name,
        outputs=EventPointer.at(by_id[milestones.verified_outputs_event_id]),
        observation_input=used[0].identity,
        reused_from_run_id=plan.reuse_source.run_id if plan.reuse_source else None,
    )


def _active_scope(
    milestones: RunMilestones,
    history: InvestigationHistory,
    current: JourneyEvent | None,
    draft: InvestigationDraft | None,
) -> _Scope:
    events = history.by_id
    report = milestones.published_report
    if report is None:
        pending = [r for r in milestones.reviews.requests if r.pending]
        if len(pending) != 1:
            raise TraceUnavailable("No active investigation review or report")
        review = pending[0]
        request = review.request
        if request.kind == "agent_work" and request.stage == "investigation":
            return _Scope("agent_work", review.request_event_id, request.basis_digest)
        if request.kind not in {"gate2", "gate3"}:
            raise TraceUnavailable("No active investigation review or report")
        if request.kind == "gate2":
            if current is None or draft is None:
                raise ValueError("Review has no saved investigation")
            if (
                events[review.request_event_id].parent_ids != (current.event_id,)
                or request != draft.review
            ):
                raise ValueError("Active review does not match the investigation draft")
            return _Scope("gate2", review.request_event_id, request.basis_digest)
    if current is None or draft is None:
        raise TraceUnavailable("No active investigation draft")
    bundle = read_reviewed_report(milestones, history)
    history.reuse_checked_tables(bundle.tables)
    basis = bundle.prepared.basis
    anchor = report.report_id if report else bundle.request_event_id
    outcome = milestones.investigation_outcome
    sources = {p.source_event_id for p in basis.evidence_pointers}
    if (
        outcome is None
        or milestones.investigation_outcome_event_id not in sources
        or current.event_id not in sources
        or outcome.basis_digest != draft.basis_digest
        or outcome.findings != draft.findings
        or basis.investigation_basis_digest != draft.basis_digest
        or basis.sections.table_artifact_ref != draft.findings.table_artifact_ref
    ):
        raise ValueError("Report does not trace to the active investigation")
    return _Scope(
        "published" if report else "gate3",
        anchor,
        basis.basis_digest,
        frozenset(item.target_id for item in basis.excluded_targets),
        basis.sections.preferences.items if basis.sections.preferences else (),
    )


def _consultation_history(
    attempts: Mapping[str, BriefAttempt], draft: InvestigationDraft, table: InvestigationTable
) -> dict[str, ItemConsultation]:
    replies = draft.consultations
    if not replies:
        return {}
    attempt = attempts.get(draft.agent_run_event_id)
    if attempt is None or attempt.brief.questions != tuple(c.question for c in replies):
        raise ValueError("Missing record of item reconsideration")
    current = {r.claim_id: r for r in table.rows}
    for consultation in replies:
        q = consultation.question
        if current[q.claim_id].target_id != q.target_id or current[q.claim_id].label != q.label:
            raise ValueError("Question changed identity between tables")
    return {r.question.claim_id: r for r in replies}


def _reviews(
    history: InvestigationHistory,
    milestones: RunMilestones,
    evidence: EvidenceIndex,
    checks: Mapping[str, list[TraceCheck]],
) -> tuple[TraceReview, ...]:
    receipts = {r.request_event_id: r for r in milestones.reviews.receipts}
    answers = {r.decision_event_id: r for r in receipts.values()}
    changes: dict[str, list[TraceChange]] = defaultdict(list)
    for trail in checks.values():
        for check in trail:
            answer = check.answer
            if answer.removed is None:
                continue
            decision_id = answer.evidence_event_id
            if (
                decision_id is None
                or decision_id not in answers
                or answers[decision_id].decision.action != "amend"
            ):
                raise ValueError("Removal has no matching amendment")
            changes[decision_id].append(
                TraceChange(
                    claim_id=answer.claim_id,
                    label=evidence.card(answer.claim_id).stated.label,
                    reason=answer.removed,
                    at=check.at,
                )
            )
    result: list[TraceReview] = []
    for review in milestones.reviews.requests:
        if review.request.kind == "gate2":
            history.for_review(review.request_event_id)
        receipt = receipts.get(review.request_event_id)
        removed = tuple(changes[receipt.decision_event_id]) if receipt else ()
        if (
            review.request.kind in {"gate1", "gate2", "gate3"}
            or review.request.stage == "investigation"
        ):
            result.append(
                TraceReview(
                    kind=review.request.kind,
                    request_event_id=review.request_event_id,
                    basis_digest=review.request.basis_digest,
                    reason=review.request.reason,
                    requested_at=history.by_id[review.request_event_id].occurred_at,
                    agent_notes=review.request.agent_notes,
                    receipt=receipt,
                    changes=tuple(sorted(removed, key=lambda x: x.at.index)),
                )
            )
    return tuple(result)


def _check_paused_table(
    table: InvestigationTable, targets: TargetList, evidence: EvidenceIndex
) -> None:
    """A pause has an input selection, but the agent has not submitted a grouping."""
    present = {row.claim_id for row in table.rows}
    required = present | {Claim.of(site).claim_id for site in targets.targets}
    if not required.issubset(evidence.claim_ids()):
        raise ValueError("Missing recorded claim before investigation pause")
    for cid in evidence.claim_ids():
        decision = evidence.answer("researcher_approved", cid)
        if not decision or not decision.evidence_event_id:
            if cid in required:
                raise ValueError("Missing item decision before investigation pause")
            continue
        if (decision.outcome == "pass") != (cid in present) or (
            cid not in present and not decision.removed
        ):
            raise ValueError("Agent pause disagrees with the selected items")
    for row in table.rows:
        if not evidence.card(row.claim_id).matches_row(row):
            raise ValueError("Paused observation differs from its recorded claim")


def build_item_trace(
    milestones: RunMilestones,
    history: InvestigationHistory,
    *,
    anchor_id: str | None = None,
    claim_id: str | None = None,
) -> ItemTrace:
    """Pin to a pending request event or published report. Never guess from a row number."""
    events = history.events
    request, targets = milestones.run_request, milestones.target_list
    if request is None or targets is None or milestones.run_request_event_id is None:
        raise TraceUnavailable("No active investigation")
    by_id = history.by_id
    records = history.drafts(targets.target_list_id)
    pauses = {
        r.request_event_id
        for r in milestones.reviews.requests
        if r.request.kind == "agent_work" and r.request.stage == "investigation"
    }
    timeline: list[tuple[int, JourneyEvent, InvestigationDraft | None]] = []
    latest: InvestigationDraft | None = None
    active: JourneyEvent | None = None
    for index, event in enumerate(events):
        if (record := records.get(event.event_id)) is not None:
            active, latest = record.event, record.draft
            timeline.append((index, event, latest))
        elif event.event_id in pauses:
            timeline.append((index, event, None))
    scope = _active_scope(milestones, history, active, latest)
    if anchor_id is not None and scope.anchor_id != anchor_id:
        raise TraceUnavailable("This view is no longer active")
    attempts = (
        brief_attempts(events, history.runs, milestones.reviews)
        if any(draft and draft.consultations for _, _, draft in timeline)
        else {}
    )
    through = 0
    evidence = EvidenceIndex()
    checks: dict[str, list[TraceCheck]] = defaultdict(list)
    execution: TraceExecution | None = None
    versions: dict[str, list[TraceAppearance]] = defaultdict(list)
    revisions: list[TraceRevision] = []
    current: dict[str, str] = {}
    paused: dict[str, list[TracePause]] = defaultdict(list)
    for index, event, draft in timeline:
        if draft is not None:
            table_id, table = draft.table_event_id, records[event.event_id].table
        else:
            table_id = history.pause(event).table.event_id
            table = history.table(table_id)
            if table.target_list_id != targets.target_list_id:
                if event.event_id == scope.anchor_id:
                    raise ValueError("Agent pause belongs to another selection")
                continue
        cutoff = history.positions[table_id] + 1
        if not through <= cutoff <= index:
            raise ValueError("Investigation tables are outside the draft history")
        for entry in events[through:cutoff]:
            for method, answer, pointer in evidence.apply(entry):
                checks[answer.claim_id].append(TraceCheck(method=method, answer=answer, at=pointer))
        through = cutoff
        current = {row.claim_id: row.target_id for row in table.rows}
        execution = _execution(milestones, by_id, table)
        if draft is None:
            _check_paused_table(table, targets, evidence)
            repeats = repeat_at_pause(history.pause(event).run, current)
            for row in table.rows:
                versions.setdefault(row.claim_id, [])
                paused[row.claim_id].append(
                    TracePause(
                        seq=index + 1,
                        request_event_id=event.event_id,
                        agent_run_event_id=event.parent_ids[0],
                        table=by_id[table_id].artifact_references[0],
                        recorded_at=event.occurred_at,
                        observation=row,
                        blocked_repeat=repeats.get(row.claim_id),
                    )
                )
            continue
        check_conservation(draft.findings, table, target_list=targets, index=evidence)
        previous = draft.carried_from_draft_event_id
        record = records[event.event_id]
        finished = record.completion.event_id if record.completion else None
        replies = _consultation_history(attempts, draft, table) if finished else {}
        revisions.append(
            TraceRevision(
                draft_event_id=event.event_id,
                basis_digest=draft.basis_digest,
                table=draft.findings.table_artifact_ref,
                recorded_at=event.occurred_at,
                carried_from_draft_event_id=previous,
                findings=draft.findings.results,
                agent_summary=draft.findings.summary if previous is None else None,
                agent_finished_event_id=finished,
            )
        )
        flagged = draft.findings.flagged
        inspections = {note.target_id: note.notes for note in draft.findings.deep_dive_notes}
        for row in table.rows:
            if not evidence.has_claim(row.claim_id):
                raise ValueError("Missing recorded claim")
            versions[row.claim_id].append(
                TraceAppearance(
                    seq=index + 1,
                    draft_event_id=event.event_id,
                    observation=row,
                    flagged=row.target_id in flagged,
                    flag=flagged.get(row.target_id) if previous is None else None,
                    flag_event_id=record.flag_events.get(row.target_id),
                    consultation=replies.get(row.claim_id),
                    inspection_notes=inspections.get(row.target_id, ()) if previous is None else (),
                )
            )
    if execution is None:
        raise ValueError("Missing observation source")
    selection = history.selection(milestones, through=events[through - 1].event_id).proposal
    reviews = _reviews(history, milestones, evidence, checks)
    removals = {change.claim_id for review in reviews for change in review.changes}
    for review in reviews:
        for change in review.changes:
            versions.setdefault(change.claim_id, [])
    if claim_id is not None and claim_id not in versions:
        raise TraceUnavailable("Unknown claim for this investigation")
    if versions.keys() - current.keys() - removals:
        raise ValueError("Missing removal receipt")
    at_gate1 = {Claim.of(site).claim_id for site in targets.targets}
    items = tuple(
        TracedItem(
            card=evidence.card(cid),
            checks=tuple(checks[cid]),
            current_target_id=current.get(cid),
            included_at_gate1=cid in at_gate1,
            versions=tuple(appearances),
            pauses=tuple(paused[cid]),
            excluded_from_report=current.get(cid) in scope.excluded,
        )
        for cid, appearances in versions.items()
    )
    return ItemTrace(
        execution=execution,
        selection=selection,
        run_id=request.run_id,
        through=EventPointer.at(events[-1]),
        event_count=len(events),
        scope=scope.kind,
        anchor_id=scope.anchor_id,
        basis_digest=scope.basis_digest,
        research_question=request.research_question,
        review_checkpoint=request.review_checkpoint,
        requested_by=request.requested_by,
        origin=request.origin,
        request_event_id=milestones.run_request_event_id,
        reviews=reviews,
        revisions=tuple(revisions),
        question_history=build_question_history(
            history,
            milestones,
            revisions=revisions,
            items=items,
            preferences=scope.preferences,
            scope=scope.kind,
            claim_id=claim_id,
        ),
        items=tuple(i for i in items if claim_id is None or i.card.claim_id == claim_id),
    )


def _asked(history: InvestigationHistory, state: RunMilestones) -> Iterator[QuestionOrigin]:
    rejected = rejected_amendments(history.by_id.values(), state.reviews, "investigation")
    for receipt in state.reviews.receipts_for_stage("investigation"):
        if (
            receipt.decision.action != "amend"
            or not receipt.decision.amendments.get("reconsider")
            or receipt.decision_event_id in rejected
        ):
            continue
        original = history.for_review(receipt.request_event_id)
        if original is None:
            raise ValueError("Missing original table for a recorded question")
        table_id, table = original
        if not state.target_list or table.target_list_id != state.target_list.target_list_id:
            continue
        edit = selection_for(receipt, table, labels={})
        batch = QuestionRound()
        edit.bind_questions(receipt, table_id=table_id, questions=batch, already_presented=False)
        for question in batch.pending.values():
            yield question.origin()


def _disposition(item: TracedItem, scope: TraceScope) -> Disposition:
    if item.current_target_id is None:
        return "removed"
    if scope == "published":
        return "excluded_at_publication" if item.excluded_from_report else "published"
    if scope == "gate3":
        return "excluded_from_draft" if item.excluded_from_report else "in_draft"
    return "active"


def _changes(items: Sequence[TracedItem], decisions: set[str]) -> Iterator[QuestionChange]:
    for item in items:
        for check in item.checks:
            answer = check.answer
            decision = answer.evidence_event_id
            if (
                check.method == "researcher_approved"
                and decision is not None
                and decision in decisions
                and (answer.removed or answer.outcome == "pass")
            ):
                yield QuestionChange(
                    decision_event_id=decision,
                    label=item.card.stated.label,
                    claim_id=item.card.claim_id,
                    effect=answer.removed or "included",
                    at=check.at,
                )


def build_question_history(
    history: InvestigationHistory,
    state: RunMilestones,
    *,
    revisions: Sequence[TraceRevision],
    items: Sequence[TracedItem],
    preferences: Sequence[ReportPreference],
    scope: TraceScope,
    claim_id: str | None,
) -> QuestionHistory:
    """Resolve and check the entire selection before applying a reader's claim filter."""
    by_claim = {i.card.claim_id: i for i in items}
    finished = {r.draft_event_id: r.agent_finished_event_id for r in revisions}
    responses: dict[tuple[str, str], TraceAppearance] = {}
    for item in items:
        for version in item.versions:
            if version.consultation:
                q = version.consultation.question
                key = (q.decision_event_id, item.card.claim_id)
                if key in responses:
                    raise ValueError("Multiple drafts claim the same item response")
                responses[key] = version
    edits = {p.claim_id: p for p in preferences if p.state in ("excluded", "restored")}
    questions: list[TraceQuestion] = []
    for asked in _asked(history, state):
        item = by_claim[asked.claim_id]
        version = responses.pop((asked.decision_event_id, asked.claim_id), None)
        response = version.consultation if version else None
        if response and response.question.origin() != asked:
            raise ValueError("Consultation differs from the recorded question")
        if claim_id is not None and claim_id != asked.claim_id:
            continue
        edit = edits.get(asked.claim_id)
        if edit and (
            edit.target_id != item.current_target_id
            or (edit.state == "excluded") != item.excluded_from_report
        ):
            raise ValueError("Report choice differs from the current item")
        reply = response.reply if response else None
        questions.append(
            TraceQuestion(
                asked=asked,
                reply_status=response_status(reply, completed=response is not None),
                response_target_id=response.question.target_id if response else None,
                draft_event_id=version.draft_event_id if version else None,
                agent_finished_event_id=finished[version.draft_event_id] if version else None,
                reply=reply,
                current_target_id=item.current_target_id,
                disposition=_disposition(item, scope),
                report_decision_id=edit.decision_event_id if edit else None,
            )
        )
    if responses:
        raise ValueError("No accepted question decision for the recorded reply")
    report = state.published_report
    decisions = {q.asked.decision_event_id for q in questions}
    return QuestionHistory(
        claim_id=claim_id,
        questions=tuple(questions),
        changes=tuple(_changes(items, decisions)) if decisions else (),
        report_edits=tuple(p for p in edits.values() if claim_id is None or p.claim_id == claim_id),
        approval_decision_id=report.approval_receipt.decision_event_id if report else None,
    )
