"""A researcher can reopen one question without changing the evidence or its identity."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import JsonValue
from pydantic_ai.messages import ModelResponse, ToolCallPart
from tests.support.investigation import trace_from_events

from traceome.domain.review_subjects import Gate2Subject
from traceome.interfaces.commands import RunStatusView, SubmitReviewCommand
from traceome.interfaces.service import RunService
from traceome.settings import Settings

QUESTION = "Why was this included? State the limits of the evidence."
COMMENT = "T-0002 was second when I asked."


@pytest.fixture
def service(tmp_path: Path) -> Iterator[RunService]:
    instance = RunService(Settings(data_dir=tmp_path))
    try:
        yield instance
    finally:
        instance.close()


def answer(
    service: RunService,
    status: RunStatusView,
    payload: dict[str, JsonValue] | None = None,
    *,
    reason: str | None = None,
) -> RunStatusView:
    assert status.pending_review
    return service.submit_review(
        SubmitReviewCommand(
            run_id=status.run_id,
            request_event_id=status.pending_review.request_event_id,
            action="amend" if payload else "approve",
            decided_by="Researcher A",
            reason=reason,
            payload=payload or {},
        )
    )


def start(service: RunService) -> RunStatusView:
    pending = answer(service, service.start_run(service.demo_command()))
    assert pending.pending_review and pending.pending_review.kind == "gate2"
    return pending


def test_in_one_amendment_drop_a_and_ask_about_b(service: RunService) -> None:
    original = start(service)
    assert original.pending_review
    run_id = original.run_id
    first = service.get_item_trace(run_id)
    b = first.items[1].card.claim_id
    c = first.items[2].card.claim_id
    revised = answer(
        service,
        original,
        {"drop_targets": ["T-0001"], "reconsider": {"T-0002": QUESTION}},
        reason=COMMENT,
    )
    assert revised.pending_review and revised.pending_review.kind == "gate2"
    subject = Gate2Subject.model_validate(revised.pending_review.subject)
    assert "researcher" in subject.initiators and not subject.review_checkpoint
    assert subject.items[0].claim_id == b
    (consultation,) = subject.consultations
    ask = consultation.question
    assert ask.claim_id == b and ask.label == subject.items[0].label
    assert ask.original_target_id == "T-0002" and ask.target_id == "T-0001"
    assert ask.text == QUESTION and ask.asked_by == "Researcher A"
    assert ask.request_event_id == original.pending_review.request_event_id
    assert ask.decision_event_id == revised.milestones.reviews.receipts[-1].decision_event_id
    original_subject = Gate2Subject.model_validate(original.pending_review.subject)
    assert ask.table_event_id == original_subject.table_event_id != subject.table_event_id
    assert consultation.reply and "unresolved" in consultation.reply.text
    log = service.get_agent_briefs(run_id)
    before, after = [a for a in log.attempts if a.role == "investigation_agent"]
    assert not before.brief.questions
    assert after.brief.questions == (ask,)
    assert COMMENT not in after.brief.model_dump_json()
    trace = service.get_item_trace(run_id, claim_id=b)
    assert trace.items[0].versions[-1].consultation == consultation
    assert trace.reviews[-2].receipt and trace.reviews[-2].receipt.decision.reason == COMMENT
    assert not service.get_item_trace(run_id, claim_id=c).items[0].versions[-1].consultation
    tables = [e for e in service.read_events(run_id) if e.event_type == "GvcfObservationTableBuilt"]
    assert tables[-1].payload["observed_targets"] == 0
    assert tables[-1].payload["reused_rows"] == 48
    report_review = answer(service, revised)
    final = answer(service, report_review)
    assert final.state == "completed"
    assert service.get_item_trace(run_id, claim_id=b).items == trace.items


def test_question_beyond_preview_is_included_and_reasking_is_new_work(
    service: RunService, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = start(service)
    run_id = original.run_id
    first = service.get_item_trace(run_id)
    label = first.items[20].card.stated.label
    b = first.items[20].card.claim_id
    second = answer(service, original, {"reconsider": {label: QUESTION}})
    third = answer(service, second, {"reconsider": {"T-0021": QUESTION}})
    assert third.pending_review and third.pending_review.kind == "gate2"
    log = service.get_agent_briefs(run_id)
    _, earlier, latest = [a for a in log.attempts if a.role == "investigation_agent"]
    assert latest.brief.questions[0].claim_id == b
    assert (
        latest.brief.questions[0].decision_event_id != earlier.brief.questions[0].decision_event_id
    )
    assert b in {i.claim_id for i in latest.brief.items}
    assert len(latest.brief.items) == 12
    assert (
        len([e for e in service.read_events(run_id) if e.event_type == "GvcfObservationTableBuilt"])
        == 1
    )
    assert earlier.brief.through_count < latest.brief.through_count
    assert not latest.brief.prior_notes
    from traceome.domain import agent_records as records
    from traceome.domain.events import JourneyEvent

    advance = records.advance_agent
    starts: list[str] = []

    def count_attempts(
        states: dict[str, records.AttemptCursor], event: JourneyEvent
    ) -> records.AgentActivity | None:
        if event.event_type == "AgentRunStarted":
            starts.append(event.event_id)
        return advance(states, event)

    monkeypatch.setattr(records, "advance_agent", count_attempts)
    index = service.get_item_trace(run_id, claim_id=b).question_index()
    assert starts == [attempt.agent_run_event_id for attempt in log.attempts]
    first_ask, second_ask = index.questions
    assert first_ask.asked == earlier.brief.questions[0].origin()
    assert second_ask.asked == latest.brief.questions[0].origin()
    assert first_ask.draft_event_id != second_ask.draft_event_id
    assert not index.changes


def test_conflicting_steering_is_atomic_and_correctable(service: RunService) -> None:
    original = start(service)
    assert original.pending_review
    label = service.get_item_trace(original.run_id).items[0].card.stated.label
    invalid = answer(
        service, original, {"drop_targets": ["T-0001"], "reconsider": {label: QUESTION}}
    )
    assert invalid.pending_review and invalid.pending_review.kind == "amendment_validation"
    assert "reconsider" in invalid.pending_review.reason
    corrected = answer(service, invalid, {"reconsider": {"T-0001": QUESTION, "T-0002": "Why?"}})
    assert corrected.pending_review and corrected.pending_review.kind == "gate2"
    subject = Gate2Subject.model_validate(corrected.pending_review.subject)
    assert len(subject.items) == 49
    corrected_index = service.get_item_trace(original.run_id).question_index()
    assert not corrected_index.changes
    assert len(corrected_index.questions) == 2
    assert {q.asked.request_event_id for q in corrected_index.questions} == {
        invalid.pending_review.request_event_id
    }
    assert [q.question.original_target_id for q in subject.consultations] == ["T-0001", "T-0002"]


def test_displayed_ids_select_the_same_item_for_questions_and_edits(service: RunService) -> None:
    original = start(service)
    named = answer(service, original, {"target_hints": ["T-0001"]})
    assert named.pending_review and named.pending_review.kind == "gate2"
    before = Gate2Subject.model_validate(named.pending_review.subject)
    first, last = before.items[0], before.items[-1]
    assert first.target_id == last.label == "T-0001" and first.label != last.label
    asked = answer(service, named, {"reconsider": {"T-0001": QUESTION}})
    assert asked.pending_review and asked.pending_review.kind == "gate2"
    (consultation,) = Gate2Subject.model_validate(asked.pending_review.subject).consultations
    assert consultation.question.claim_id == first.claim_id
    revised = answer(service, asked, {"drop_targets": ["T-0001"]})
    assert revised.pending_review and revised.pending_review.kind == "gate2"
    remaining = Gate2Subject.model_validate(revised.pending_review.subject).items
    assert first.claim_id not in {row.claim_id for row in remaining}
    assert remaining[-1].claim_id == last.claim_id
    (removed,) = service.get_item_trace(original.run_id).question_index().questions
    assert removed.asked.claim_id == first.claim_id
    assert removed.disposition == "removed" and removed.current_target_id is None
    assert removed.response_target_id == "T-0001"


def _select_support(step: int, target: str) -> ModelResponse:
    from traceome.workflows.evidence import ReplyChoices

    if step == 1:
        return ModelResponse(parts=[ToolCallPart("load_capability", {"id": "reply_evidence"})])
    if step == 2:
        return ModelResponse(parts=[ToolCallPart("read_reply_evidence", {"target_id": target})])
    assert step == 3
    selection = {
        "target_id": target,
        "resolution": "complete",
        "parts": {k: k == "support" for k in ReplyChoices.model_fields},
    }
    return ModelResponse(
        parts=[ToolCallPart("final_result", {"summary": [], "replies": [selection]})]
    )


def test_asking_is_a_review_obligation_even_on_clean_rows(
    service: RunService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any

    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    calls = 0

    def request_once(messages: list[Any], info: Any) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls > 1:
            return _select_support(calls - 1, "T-0002")
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "summary": [{"group": "all", "check": "outcome"}],
                        "review_reason": {"group": "all", "check": "record"}
                        if calls == 1
                        else None,
                    },
                )
            ]
        )

    monkeypatch.setattr(
        "traceome.interfaces.demo.investigation_model", lambda _: FunctionModel(request_once)
    )
    labels = service.demo_command().target_hints[:3]
    first = answer(service, service.start_run(service.demo_command(target_hints=labels)))
    assert first.pending_review and first.pending_review.kind == "gate2"
    assert Gate2Subject.model_validate(first.pending_review.subject).initiators == ("agent",)
    second = answer(service, first, {"reconsider": {"T-0002": QUESTION}})
    assert second.pending_review and second.pending_review.kind == "gate2"
    reviewed = Gate2Subject.model_validate(second.pending_review.subject)
    assert reviewed.initiators == ("researcher",) and not reviewed.flagged_targets
    third = answer(service, second, {"drop_targets": ["T-0001"]}, reason=COMMENT)
    assert third.pending_review and third.pending_review.kind == "gate2"
    now = Gate2Subject.model_validate(third.pending_review.subject)
    assert now.earlier_questions == 1 and not now.consultations
    assert now.initiators == ("researcher",) and calls == 4
    trace = service.get_item_trace(first.run_id, claim_id=reviewed.items[1].claim_id)
    assert trace.items[0].current_target_id == "T-0001"
    assert trace.items[0].versions[-2].consultation == reviewed.consultations[0]
    assert trace.items[0].versions[-1].consultation is None
    (question,) = trace.question_index().questions
    assert question.response_target_id == "T-0002" and question.current_target_id == "T-0001"
    assert question.agent_finished_event_id == trace.revisions[-2].agent_finished_event_id
    report = answer(service, third)
    assert report.pending_review and report.pending_review.kind == "gate3" and calls == 4


def test_adding_one_item_and_asking_about_another_keeps_both_origins(service: RunService) -> None:
    base, added = service.demo_command().target_hints[:3], service.demo_command().target_hints[3]
    cmd = service.demo_command(target_hints=base, review_checkpoint="Check my selection.")
    first = answer(service, service.start_run(cmd))
    second = answer(service, first, {"reconsider": {"T-0002": QUESTION}, "target_hints": [added]})
    assert second.pending_review and second.pending_review.kind == "gate2"
    review = Gate2Subject.model_validate(second.pending_review.subject)
    assert len(review.items) == 4 and review.items[3].label == added
    receipt = second.milestones.reviews.receipts[-1]
    assert review.consultations[0].question.decision_event_id == receipt.decision_event_id
    trace = service.get_item_trace(first.run_id)
    extra = next(i for i in trace.items if i.card.claim_id == review.items[3].claim_id)
    assert not extra.included_at_gate1 and trace.items[0].included_at_gate1
    assert len(extra.versions) == 1 and extra.versions[0].consultation is None
    assert any(c.evidence_event_id == receipt.decision_event_id for c in extra.card.checks)
    tables = [
        e for e in service.read_events(first.run_id) if e.event_type == "GvcfObservationTableBuilt"
    ]
    assert tables[-1].payload["observed_targets"] == 1 and tables[-1].payload["reused_rows"] == 3


def test_an_agent_pause_can_receive_an_item_amendment_before_the_first_draft(
    service: RunService, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import Any

    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    calls = 0

    def pause_once(messages: list[Any], info: Any) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "report_stuck",
                        {"found_so_far": "I checked the rows.", "blocker": "Which item?"},
                    )
                ]
            )
        return _select_support(calls - 1, "T-0001")

    monkeypatch.setattr(
        "traceome.interfaces.demo.investigation_model", lambda _: FunctionModel(pause_once)
    )
    labels = service.demo_command().target_hints[:3]
    paused = answer(service, service.start_run(service.demo_command(target_hints=labels)))
    assert paused.pending_review and paused.pending_review.kind == "agent_work"
    start_trace = service.get_item_trace(paused.run_id)
    assert start_trace.anchor_id == paused.pending_review.request_event_id
    assert start_trace.scope == "agent_work" and start_trace.revisions == ()
    first, second, _ = start_trace.items
    assert first.current_target_id == "T-0001" and not first.versions
    (pause,) = first.pauses
    assert pause.request_event_id == start_trace.anchor_id
    assert start_trace.reviews[-1].agent_notes
    assert any("Which item?" in note.text for note in start_trace.reviews[-1].agent_notes)
    with pytest.raises(ValueError, match="only once"):
        first.validated_copy(update={"pauses": (pause, pause)})
    with pytest.raises(ValueError, match="beyond the Journey"):
        start_trace.validated_copy(update={"event_count": pause.seq - 1})
    assert (
        pause.observation.target_id == "T-0001"
        and pause.observation.claim_id == first.card.claim_id
    )
    status = answer(
        service, paused, {"drop_targets": ["T-0001"], "reconsider": {"T-0002": QUESTION}}
    )
    assert status.pending_review and status.pending_review.kind == "gate2"
    subject = Gate2Subject.model_validate(status.pending_review.subject)
    question = subject.consultations[0].question
    assert (question.original_target_id, question.target_id) == ("T-0002", "T-0001")
    assert question.table_event_id != subject.table_event_id
    history = service.get_item_trace(status.run_id, claim_id=question.claim_id)
    assert history.items[0].versions[0].consultation == subject.consultations[0]
    assert len(history.revisions) == 1 and calls == 4
    assert second.pauses == history.items[0].pauses
    removed = service.get_item_trace(status.run_id, claim_id=first.card.claim_id)
    assert not removed.items[0].versions and removed.items[0].current_target_id is None
    assert removed.items[0].pauses == (pause,)
    assert removed.reviews[-2].changes[0].claim_id == first.card.claim_id
    assert type(removed).model_validate_json(removed.model_dump_json()) == removed
    assert len(service.get_item_trace(status.run_id).items) == 3
    with pytest.raises(ValueError, match="no longer active"):
        service.get_item_trace(status.run_id, anchor_id=start_trace.anchor_id)


def test_inclusion_requires_the_right_claim_and_a_new_decision_after_removal(
    tmp_path: Path,
) -> None:
    from traceome.engine.store import LocalFileStore
    from traceome.workflows.evidence.receipts import InvestigationHistory
    from traceome.workflows.milestones import project_milestones
    from traceome.workflows.reporting.basis import freeze_report_basis

    service = RunService(Settings(data_dir=tmp_path, store_backend="file"))
    try:
        hints = service.demo_command().target_hints
        cmd = service.demo_command(target_hints=hints[:2], review_checkpoint="Check edits.")
        reviewed = answer(service, service.start_run(cmd))
        first = answer(service, reviewed, {"target_hints": [hints[2]]})
        second = answer(service, first, {"target_hints": [hints[3]]})
        removed = answer(service, second, {"drop_targets": [hints[3]]})
        back = answer(service, removed, {"target_hints": [hints[3]]})
        trace = service.get_item_trace(back.run_id)
        new = next(i for i in trace.items if i.card.stated.label == hints[3])
        checks = [c for c in new.checks if c.method == "researcher_approved"]
        approved = checks[-1]
        assert checks[-2].answer.removed == "dropped_at_gate2"
        assert (
            approved.answer.evidence_event_id
            == back.milestones.reviews.receipts[-1].decision_event_id
        )
        report = answer(service, back)
        assert report.pending_review and report.pending_review.kind == "gate3"
        events = list(service.read_events(back.run_id))
        store = LocalFileStore(
            service.runs_dir / back.run_id, journey_id=back.run_id, snapshot=True
        )
    finally:
        service.close()
    at_review = next(i for i, e in enumerate(events) if e.event_id == trace.anchor_id)
    pos = next(i for i, e in enumerate(events) if e.event_id == approved.at.event_id)
    original = events[pos]
    for unrelated in (
        first.milestones.reviews.receipts[-1].decision_event_id,
        second.milestones.reviews.receipts[-1].decision_event_id,
        trace.execution.plan_decision_id,
        trace.request_event_id,
    ):
        payload = original.model_dump(mode="json")["payload"]
        payload["answers"][approved.at.index]["evidence_event_id"] = unrelated
        events[pos] = original.validated_copy(update={"payload": payload})
        with pytest.raises(ValueError, match="inclusion"):
            trace_from_events(events[: at_review + 1], store)
        state = project_milestones(events)
        assert state.investigation_outcome
        with pytest.raises(ValueError, match="inclusion"):
            freeze_report_basis(
                state.investigation_outcome, state, InvestigationHistory.read(events, store)
            )

    events[pos] = original
    added_by = first.milestones.reviews.receipts[-1].decision_event_id
    pos = next(i for i, event in enumerate(events) if event.event_id == added_by)
    amendment = events[pos]
    payload = amendment.model_dump(mode="json")["payload"]
    payload["decision"]["amendments"]["target_hints"].append(hints[4])
    events[pos] = amendment.validated_copy(update={"payload": payload})
    state = project_milestones(events)
    assert state.investigation_outcome
    with pytest.raises(ValueError, match="inclusion"):
        freeze_report_basis(
            state.investigation_outcome, state, InvestigationHistory.read(events, store)
        )
    with pytest.raises(ValueError, match="inclusion"):
        trace_from_events(events[: at_review + 1], store)

    events[pos] = amendment
    removal = checks[-2]
    pos = next(i for i, event in enumerate(events) if event.event_id == removal.at.event_id)
    payload = events[pos].model_dump(mode="json")["payload"]
    payload["answers"][removal.at.index]["evidence_event_id"] = first.milestones.reviews.receipts[
        -1
    ].decision_event_id
    events[pos] = events[pos].validated_copy(update={"payload": payload})
    state = project_milestones(events)
    assert state.investigation_outcome
    with pytest.raises(ValueError, match="removal"):
        freeze_report_basis(
            state.investigation_outcome, state, InvestigationHistory.read(events, store)
        )


@pytest.mark.parametrize(
    ("labels", "drop", "moves"),
    [
        (("Kite", "Moss", "Quartz"), "T-0001", True),
        (("Moss", "Quartz", "Kite"), "T-0003", False),
        (("Quartz", "Moss", "Kite"), "T-0001", True),
        (("Moss", "Kite", "Quartz"), "T-0003", False),
    ],
)
def test_question_history_uses_the_original_selection_and_explicit_edits(
    service: RunService, labels: tuple[str, ...], drop: str, moves: bool
) -> None:
    command = service.demo_command(target_hints=labels, review_checkpoint="Review this selection.")
    original = answer(service, service.start_run(command))
    assert original.pending_review and original.pending_review.kind == "gate2"
    shown = Gate2Subject.model_validate(original.pending_review.subject)
    claim_id = shown.items[1].claim_id
    asked = answer(
        service,
        original,
        {"reconsider": {"T-0002": QUESTION}, "drop_targets": [drop], "target_hints": ["Fern"]},
        reason="I might remove the second item in a future review.",
    )
    decision = asked.milestones.reviews.receipts[-1]
    run_id = asked.run_id
    trace = service.get_item_trace(run_id)
    index = trace.question_index()
    (q,) = index.questions
    assert q.asked.claim_id == claim_id and q.asked.label == labels[1]
    assert q.asked.text == QUESTION and q.asked.asked_by == "Researcher A"
    assert q.asked.decision_event_id == decision.decision_event_id
    assert q.asked.table_event_id == shown.table_event_id
    assert q.asked.request_event_id == original.pending_review.request_event_id
    assert q.asked.original_target_id == "T-0002"
    assert q.disposition == "active" and q.report_decision_id is None
    assert q.response_target_id == q.current_target_id == ("T-0001" if moves else "T-0002")
    assert q.reply_status == "unresolved" and q.reply is not None
    assert q.agent_finished_event_id == trace.revisions[-1].agent_finished_event_id
    assert q.draft_event_id == trace.revisions[-1].draft_event_id
    assert {(c.label, c.effect) for c in index.changes} == {
        ("Fern", "included"),
        (labels[0 if moves else 2], "dropped_at_gate2"),
    }
    assert all(c.decision_event_id == decision.decision_event_id for c in index.changes)
    assert not index.report_edits and index.approval_decision_id is None
    draft = answer(service, asked)
    edited = answer(service, draft, {"excluded_target_ids": ["T-0002"], "include_synthesis": False})
    receipt_id = edited.milestones.reviews.receipts[-1].decision_event_id
    (proposal,) = service.get_item_trace(run_id).question_index().questions
    assert proposal.disposition == ("in_draft" if moves else "excluded_from_draft")
    published = answer(service, edited)
    final = service.get_item_trace(run_id).question_index()
    assert final.scope == "published" and final.run_id == run_id
    assert final.approval_decision_id == published.milestones.reviews.receipts[-1].decision_event_id
    (report_edit,) = final.report_edits
    assert report_edit.target_id == "T-0002" and report_edit.decision_event_id == receipt_id
    (now,) = final.questions
    assert now.asked == q.asked and now.current_target_id == q.response_target_id
    assert now.disposition == ("published" if moves else "excluded_at_publication")
    assert now.report_decision_id == (None if moves else receipt_id)
    assert (report_edit.claim_id == claim_id) is not moves
    assert final.changes == index.changes
    assert service.get_item_trace(run_id, claim_id=claim_id).question_index().questions == (now,)
    other = service.get_item_trace(run_id, claim_id=shown.items[0].claim_id).question_index()
    assert other.claim_id == shown.items[0].claim_id and not other.questions and not other.changes


def test_pending_question_needs_a_completed_response_to_claim_an_answer(
    service: RunService, monkeypatch: pytest.MonkeyPatch
) -> None:
    from io import StringIO
    from typing import Any

    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from traceome.interfaces.cli import render_questions

    calls = 0
    reply = "DP 21 "

    def pause_before_reply(messages: list[Any], info: Any) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "report_stuck",
                        {
                            "found_so_far": "I have the question.",
                            "blocker": "Please confirm the request.",
                        },
                    )
                ]
            )
        result: dict[str, Any] = {"summary": [{"group": "all", "check": "outcome"}]}
        if calls > 2:
            return _select_support(calls - 2, "T-0001")
        return ModelResponse(parts=[ToolCallPart("final_result", result)])

    monkeypatch.setattr(
        "traceome.interfaces.demo.investigation_model", lambda _: FunctionModel(pause_before_reply)
    )
    labels = service.demo_command().target_hints[:2]
    command = service.demo_command(target_hints=labels, review_checkpoint="Review the selection.")
    first = answer(service, service.start_run(command))
    assert first.pending_review and first.pending_review.kind == "gate2"
    paused = answer(
        service, first, {"drop_targets": ["T-0001"], "reconsider": {"T-0002": QUESTION}}
    )
    assert paused.pending_review and paused.pending_review.kind == "agent_work"
    index = service.get_item_trace(paused.run_id).question_index()
    (waiting,) = index.questions
    assert waiting.reply_status == "unconfirmed" and waiting.reply is None
    assert waiting.asked.label == labels[1] and waiting.asked.original_target_id == "T-0002"
    assert waiting.response_target_id is None and waiting.current_target_id == "T-0001"
    assert waiting.draft_event_id is None and waiting.agent_finished_event_id is None
    with pytest.raises(ValueError, match="completion"):
        waiting.validated_copy(update={"reply_status": "no_recorded_reply"})
    rendered = StringIO()
    render_questions(index, rendered)
    assert "No completed response has been confirmed" in rendered.getvalue()
    resumed = service.submit_review(
        SubmitReviewCommand(
            run_id=paused.run_id,
            request_event_id=paused.pending_review.request_event_id,
            action="continue",
            decided_by="Researcher A",
            reason="Please continue.",
        )
    )
    assert resumed.pending_review and resumed.pending_review.kind == "gate2"
    history = service.get_item_trace(paused.run_id)
    (completed,) = history.question_index().questions
    assert completed.asked == waiting.asked
    assert completed.reply_status == "answered" and completed.response_target_id == "T-0001"
    assert completed.agent_finished_event_id == history.revisions[-1].agent_finished_event_id
    assert completed.reply and completed.reply.text.startswith(reply)
    assert history.revisions[-1].agent_summary
    assert completed.reply.run_event_id == history.revisions[-1].agent_summary.run_event_id
    with pytest.raises(ValueError, match="attributed"):
        completed.validated_copy(update={"reply": None})
    rendered = StringIO()
    render_questions(history.question_index(), rendered)
    assert f"Agent note (investigation_agent) · {reply}" in rendered.getvalue()
    assert completed.asked.decision_event_id in rendered.getvalue()


def test_an_evidence_reply_survives_renumbering_a_pause_and_reopening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace
    from typing import Any

    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from traceome.engine.store import LocalFileStore
    from traceome.workflows.evidence import ObservationSourceError, ReplyChoices
    from traceome.workflows.evidence.receipts import InvestigationHistory, verify_saved_replies

    selection = {
        "target_id": "T-0001",
        "parts": {k: k in {"record", "support"} for k in ReplyChoices.model_fields},
        "resolution": "complete",
    }
    result = {"summary": [], "replies": [selection]}
    calls = iter(
        [
            ("final_result", {"summary": []}),
            ("final_result", result),
            ("load_capability", {"id": "reply_evidence"}),
            ("read_reply_evidence", {"target_id": "T-0001"}),
            (
                "report_stuck",
                {"found_so_far": "I opened the record.", "blocker": "Please confirm the request."},
            ),
            ("final_result", {"summary": []}),
            ("final_result", result),
        ]
    )
    seen: list[str] = []

    def model(messages: list[Any], info: Any) -> ModelResponse:
        name, args = next(calls)
        seen.append(name)
        if len(seen) == 1:
            assert "reply_evidence" not in str(info.output_tools)
            assert "EvidenceReply" in str(info.output_tools)
        if len(seen) == 3:
            assert "read_reply_evidence" in str(messages[-1])
        if name == "read_reply_evidence":
            return ModelResponse(
                parts=[ToolCallPart(name, args), ToolCallPart("final_result", result)]
            )
        if len(seen) == 5:
            assert "before selecting parts" in str(messages[-1])
        if len(seen) == 7:
            assert "T-0001" in str(messages[-1])
        return ModelResponse(parts=[ToolCallPart(name, args)])

    monkeypatch.setattr(
        "traceome.interfaces.demo.investigation_model", lambda _: FunctionModel(model)
    )
    settings = Settings(data_dir=tmp_path, store_backend="file")
    service = RunService(settings)
    try:
        labels = service.demo_command().target_hints[:2]
        start = service.demo_command(target_hints=labels, review_checkpoint="Review the selection.")
        first = answer(service, service.start_run(start))
        assert first.pending_review and first.pending_review.kind == "gate2"
        paused = answer(
            service,
            first,
            {"drop_targets": ["T-0001"], "reconsider": {"T-0002": "Which record and support?"}},
        )
        assert paused.pending_review and paused.pending_review.kind == "agent_work"
        assert len(seen) == 5
        resumed = service.submit_review(
            SubmitReviewCommand(
                run_id=paused.run_id,
                request_event_id=paused.pending_review.request_event_id,
                action="continue",
                decided_by="Researcher A",
                reason="Please continue.",
            )
        )
        assert resumed.pending_review and resumed.pending_review.kind == "gate2"
        assert len(seen) == 7
        (consultation,) = Gate2Subject.model_validate(resumed.pending_review.subject).consultations
        assert consultation.question.original_target_id == "T-0002"
        assert consultation.question.target_id == "T-0001"
        reply = consultation.reply
        assert reply and reply.text == " ".join(r.value for r in reply.references)
        assert [r.path for r in reply.references] == ["T-0001.reply.record", "T-0001.reply.support"]
        report = answer(service, resumed)
        assert report.pending_review and report.pending_review.kind == "gate3"
    finally:
        service.close()

    service = RunService(settings)
    try:
        (entry,) = service.get_item_trace(first.run_id).question_index().questions
        assert entry.reply == reply
        store = LocalFileStore(
            service.runs_dir / first.run_id, journey_id=first.run_id, snapshot=True
        )
        events = list(service.read_events(first.run_id))
    finally:
        service.close()
    index = next(
        i
        for i, e in enumerate(events)
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "read_reply_evidence"
    )
    receipt = events[index]
    altered = receipt.model_dump(mode="json")["payload"]
    altered["args"] = {"target_id": "T-0002"}
    events[index] = receipt.validated_copy(update={"payload": altered})
    with pytest.raises(ObservationSourceError, match="pause digest"):
        InvestigationHistory.read(events, store).for_review(resumed.pending_review.request_event_id)
    events[index] = receipt
    history = InvestigationHistory.read(events, store)
    run = history.runs[reply.run_event_id]
    assert run.result and run.result.accepted and run.inputs.sources
    table = history.table(run.inputs.sources["table_event_id"])
    accepted = run.result.accepted.validated_copy(update={"output": {"summary": []}})
    incomplete = replace(run, result=run.result.validated_copy(update={"accepted": accepted}))
    with pytest.raises(ObservationSourceError, match="Missing or unrequested"):
        verify_saved_replies(
            [*(history.runs[uid] for uid in run.inputs.chain), incomplete], table, store
        )
    original = store.get_bytes

    def wrong_page(ref: Any) -> bytes:
        return b"{}" if ref in receipt.artifact_references else original(ref)

    monkeypatch.setattr(store, "get_bytes", wrong_page)
    with pytest.raises(ObservationSourceError, match="reply evidence"):
        InvestigationHistory.read(events, store).for_review(resumed.pending_review.request_event_id)

    def missing_page(ref: Any) -> bytes:
        if ref in receipt.artifact_references:
            raise FileNotFoundError
        return original(ref)

    monkeypatch.setattr(store, "get_bytes", missing_page)
    with pytest.raises(ObservationSourceError, match="reply evidence"):
        InvestigationHistory.read(events, store).for_review(resumed.pending_review.request_event_id)


@pytest.mark.parametrize("wrong", ["T-0002", "T-9999"])
def test_reject_attribution_to_another_item_before_and_after_reopening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: str
) -> None:
    from typing import Any

    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from traceome.workflows.evidence import ReplyChoices

    bad = {"target_id": "T-0001", "text": wrong + " has DP {item.depth}."}
    answer_part = {
        "target_id": "T-0001",
        "parts": {k: k == "support" for k in ReplyChoices.model_fields},
        "resolution": "complete",
    }
    actions = iter(
        [
            ("final_result", {"summary": []}),
            ("final_result", {"summary": [], "replies": [bad]}),
            ("load_capability", {"id": "reply_evidence"}),
            ("read_reply_evidence", {"target_id": "T-0001"}),
            ("final_result", {"summary": [], "replies": [answer_part]}),
        ]
    )
    seen = []

    def respond(messages: list[Any], info: Any) -> ModelResponse:
        name, args = next(actions)
        seen.append(name)
        return ModelResponse(parts=[ToolCallPart(name, args)])

    monkeypatch.setattr(
        "traceome.interfaces.demo.investigation_model", lambda _: FunctionModel(respond)
    )
    settings = Settings(data_dir=tmp_path)
    service = RunService(settings)
    try:
        labels = service.demo_command().target_hints[:2]
        first = answer(
            service,
            service.start_run(
                service.demo_command(target_hints=labels, review_checkpoint="Review items.")
            ),
        )
        reviewed = answer(service, first, {"reconsider": {"T-0001": "Which DP is recorded?"}})
        assert reviewed.pending_review and reviewed.pending_review.kind == "gate2"
        (consultation,) = Gate2Subject.model_validate(reviewed.pending_review.subject).consultations
        assert len(seen) == 5 and consultation.reply
        assert "DP 13 " in consultation.reply.text and wrong not in consultation.reply.text
        assert [r.path for r in consultation.reply.references] == ["T-0001.reply.support"]
        assert answer(service, reviewed).pending_review
    finally:
        service.close()
    fresh = RunService(settings)
    try:
        (entry,) = fresh.get_item_trace(first.run_id).question_index().questions
        assert entry.reply_status == "answered" and entry.reply == consultation.reply
    finally:
        fresh.close()
