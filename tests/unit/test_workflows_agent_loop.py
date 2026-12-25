"""WS1: the workflow side of the one default loop — one review seam, continue vs amend."""

import asyncio
import re
from pathlib import Path
from typing import get_args

import pytest
from pydantic import BaseModel, JsonValue
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.support.agent_runs import start_data, turn_data

from traceome.agents.loop_agent import ASK_RESEARCHER, build_loop_agent
from traceome.agents.outcomes import (
    AgentStopped,
    AgentUsageSummary,
    Continuation,
    Paused,
    ResearcherQuestion,
)
from traceome.agents.prompts import render_prompt
from traceome.agents.runtime import run_agent_loop
from traceome.domain.agent_records import build_journey_digest
from traceome.domain.events import JourneyEvent
from traceome.domain.faults import Fault
from traceome.domain.handoffs import StagePausedForReview, StageStopped
from traceome.domain.review import ReviewDecision
from traceome.domain.review_subjects import AgentPauseSubject
from traceome.domain.vocab import PauseCause, ReviewAction, ToolCallStatus
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.interfaces.commands import PendingReviewView
from traceome.interfaces.web.view_models import parse_agent_pause_subject
from traceome.workflows.agent_loop import (
    loop_for,
    open_agent_review,
    pending_continuation,
    route_agent_outcome,
)
from traceome.workflows.fault_review import open_crash_review
from traceome.workflows.journey_feed import build_journey_feed
from traceome.workflows.planning import PLANNING_FAULT_OPTIONS
from traceome.workflows.reporting.basis import build_journey_log

WORKFLOWS = Path(__file__).resolve().parents[2] / "src" / "traceome" / "workflows"


class _Targets(BaseModel):
    labels: list[str]


def test_no_stage_keeps_its_own_loop_plumbing() -> None:
    forbidden = re.compile(
        r"def _to_runtime_limits|def _route_agent_non_completion|UsageLimits\(|GuardConfig\("
        r"|run_bounded_agent|agent_budget_for|model_settings|ModelSettings"
    )
    offenders = [
        str(path.relative_to(WORKFLOWS))
        for path in WORKFLOWS.rglob("*.py")
        if forbidden.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def _ask_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[
            ToolCallPart(
                ASK_RESEARCHER,
                {
                    "found_so_far": "Two variants are discussed.",
                    "conflict": "Either could be the studied one.",
                    "question": "Which variant do you mean?",
                },
            )
        ]
    )


def _paused_question(store: LocalFileStore) -> Paused:
    agent = build_loop_agent(
        loop=loop_for("paper_reader"),
        deps_type=type(None),
        output_type=_Targets,
        model=FunctionModel(_ask_model),
    )
    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=render_prompt("paper_reader", "Read."),
            user_prompt="Go",
            deps=None,
            journey=store,
            stage="planning",
        )
    )
    assert isinstance(outcome, Paused)
    return outcome


def _decide(store: LocalFileStore, action: ReviewAction, **kw: object) -> None:
    engine = ReviewEngine(store)
    pending = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action=action,
            decided_by="researcher@lab.org",
            **kw,  # type: ignore[arg-type]
        ),
    )


def test_open_agent_review_shows_question_and_continue_answers_it(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "j")
    paused = _paused_question(store)
    assert pending_continuation(store.events(), "paper_reader") is None

    out = open_agent_review(
        paused,
        journey=store,
        amendable_fields=("target_hints",),
        amend_consequence="Supply target hints.",
    )

    assert isinstance(out, StagePausedForReview)
    req = out.review_request
    assert req.stage == "planning"
    assert "Which variant do you mean?" not in req.reason
    assert req.subject["cause"] == "question"
    assert req.subject["question"]["question"] == "Which variant do you mean?"  # type: ignore[index]
    assert [(n.role, n.text) for n in req.agent_notes] == [
        ("paper_reader", "Two variants are discussed."),
        ("paper_reader", "Conflict: Either could be the studied one."),
        ("paper_reader", "Question: Which variant do you mean?"),
    ]
    assert "answer" in req.consequences["continue"].lower()
    assert pending_continuation(store.events(), "paper_reader") is None

    _decide(store, "continue", reason="The BRCA1 c.68_69delAG variant.")

    assert pending_continuation(store.events(), "paper_reader") == Continuation(
        paused_run_event_id=paused.run_event_id,
        instruction="The BRCA1 c.68_69delAG variant.",
    )
    assert pending_continuation(store.events(), "reference_planner") is None


def test_amend_starts_a_fresh_run_instead_of_a_continuation(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "j")
    paused = _paused_question(store)
    route_agent_outcome(
        paused,
        journey=store,
        amendable_fields=("target_hints",),
        amend_consequence="Supply target hints.",
    )

    _decide(store, "amend", amendments={"target_hints": ["rs80357713"]})

    assert pending_continuation(store.events(), "paper_reader") is None


@pytest.mark.parametrize("answer", ["retry", "amend"])
def test_a_later_answer_that_changes_the_stage_retires_the_continuation(
    tmp_path: Path, answer: ReviewAction
) -> None:
    store = LocalFileStore(tmp_path / "j")
    route_agent_outcome(
        _paused_question(store),
        journey=store,
        amendable_fields=("target_hints",),
        amend_consequence="Supply target hints.",
    )
    _decide(store, "continue", reason="The first one.")
    open_crash_review(
        store, PLANNING_FAULT_OPTIONS, stage="planning", error=RuntimeError("no agent run started")
    )
    _decide(store, answer, **({"amendments": {"targets": ["rs1"]}} if answer == "amend" else {}))

    continuation = pending_continuation(store.events(), "paper_reader")
    assert (continuation is not None) is (answer == "retry")


def test_route_agent_outcome_maps_stopped_to_stage_stopped(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "j")
    fault = Fault(
        stage="planning",
        step="paper_reader",
        fault_class="worker_failed",
        original_class="worker_failed",
        route="stop",
        detail="tool x failed",
        invariant_id=None,
    )
    stopped = AgentStopped(
        fault=fault,
        run_event_id="00000000-0000-4000-8000-000000000000",
        usage={"requests": 1},  # type: ignore[arg-type]
    )
    out = route_agent_outcome(
        stopped, journey=store, amendable_fields=("x",), amend_consequence="x"
    )
    assert out == StageStopped(fault=fault)
    with pytest.raises(TypeError):
        route_agent_outcome(
            object(),  # type: ignore[arg-type]
            journey=store,
            amendable_fields=("x",),
            amend_consequence="x",
        )


_DIAGNOSTICS: tuple[dict[str, JsonValue], ...] = (
    {"stuck": "pause", "stuck_reason": "why stuck"},
    {"note": "why\nconflicted"},
    {"detail": "why\nprovider"},
    {"error_type": "ValueError"},
)
"""Every diagnostic the runtime writes on ``ToolCallRecorded``."""


@pytest.mark.parametrize("extra_calls", [0, 60], ids=["whole-digest", "clipped-digest"])
@pytest.mark.parametrize("cause", get_args(PauseCause))
def test_every_pause_shape_reads_back_through_each_consumer(
    tmp_path: Path, cause: PauseCause, extra_calls: int
) -> None:
    store = LocalFileStore(tmp_path / "j")
    run_id = store.append("AgentRunStarted", start_data("paper_reader")).event_id

    request_number = 0
    parent = run_id

    def record(page: int, status: str, **extra: JsonValue) -> None:
        nonlocal parent, request_number
        request_number += 1
        turn = store.append(
            "ModelTurnRecorded",
            turn_data("paper_reader", run_id, request=request_number, tools=("read_window",)),
            parent_ids=(parent,),
        )
        if status == "blocked_repeat" and "stuck" not in extra:
            extra.update(stuck="warn", stuck_reason="Repeated call")
        event = store.append(
            "ToolCallRecorded",
            {
                "role": "paper_reader",
                "run_event_id": run_id,
                "request_number": request_number,
                "tool_name": "read_window",
                "args": {"page": page},
                "status": status,
                **extra,
            },
            parent_ids=(turn.event_id,),
        )
        parent = event.event_id

    for number in range(1, extra_calls + 1):
        record(number, "succeeded")
    for number, status in enumerate(get_args(ToolCallStatus), start=extra_calls + 1):
        if status == "asked_researcher":
            continue
        record(number, status)
        for diagnostic in _DIAGNOSTICS:
            record(number, status, **diagnostic)
    record(97, "succeeded", refusal_reason="item mismatch\ntry another")
    record(98, "succeeded", args={"query": "x" * 200})
    record(99, "succeeded", empty=True)
    record(99, "succeeded", empty=True)

    if cause == "question":
        request_number += 1
        turn = store.append(
            "ModelTurnRecorded",
            turn_data("paper_reader", run_id, request=request_number, tools=("ask_researcher",)),
            parent_ids=(parent,),
        )
        store.append(
            "ToolCallRecorded",
            {
                "role": "paper_reader",
                "run_event_id": run_id,
                "request_number": request_number,
                "tool_name": "ask_researcher",
                "status": "asked_researcher",
                "deferred_call_id": "ask",
                "args": {
                    "found_so_far": "Two builds.",
                    "conflict": "They differ.",
                    "question": "?",
                },
            },
            parent_ids=(turn.event_id,),
        )
    digest, omitted = build_journey_digest(store.events(), [run_id])
    assert {line.note is None for line in digest} == {True, False}
    last_read = -2 if cause == "question" else -1
    assert digest[last_read].times == 2 and (omitted > 0) is (extra_calls > 0)
    paused = Paused(
        role="paper_reader",
        stage="planning",
        cause=cause,
        reason="needs the researcher",
        run_event_id=run_id,
        usage=AgentUsageSummary(requests=3),
        continue_count=2,
        journey_digest=digest,
        omitted_digest_lines=omitted,
        question=(
            ResearcherQuestion(found_so_far="Two builds.", conflict="They differ.", question="?")
            if cause == "question"
            else None
        ),
    )
    open_agent_review(
        paused, journey=store, amendable_fields=("target_hints",), amend_consequence="Hint."
    )
    _decide(store, "continue", reason="Go on.")

    events = LocalFileStore(tmp_path / "j").events()
    request_event = next(e for e in events if e.event_type == "ReviewRequested")
    request = ReviewEngine(store).project().requests[0].request
    view = PendingReviewView(
        request_event_id=request_event.event_id,
        request_id=request.request_id,
        kind="agent_work",
        stage=request.stage,
        reason=request.reason,
        legal_actions=request.legal_actions,
        consequences=dict(request.consequences),
        subject=dict(request.subject),
    )
    panel = parse_agent_pause_subject(view)
    assert panel == AgentPauseSubject.model_validate(request_event.payload["subject"])
    assert (panel.role, panel.cause, panel.continue_count) == ("paper_reader", cause, 2)
    assert panel.journey_digest == digest
    assert panel.omitted_digest_lines == omitted
    assert panel.question == paused.question
    lines = [line.format_line() for line in panel.journey_digest]
    assert (
        lines[last_read]
        == f'#{request_number + last_read} read_window({{"page":99}}) -> succeeded (empty) (x2)'
    )
    assert lines[last_read - 1].endswith("…) -> succeeded")
    if cause == "question":
        assert "ask_researcher" in lines[-1] and "asked_researcher" in lines[-1]
    assert any(line.endswith(" -> blocked_repeat [pause] — why stuck") for line in lines)

    paused_detail = f"paper_reader paused ({cause}), continue #2 so far"
    feed = build_journey_feed(events)
    assert any(paused_detail in item.details for item in feed.items)
    assert any("why stuck" in item.details for item in feed.items)
    assert any(
        item.title.endswith(" → refused") and "item mismatch try another" in item.details
        for item in feed.items
    )
    assert any(line.endswith(" -> refused — item mismatch try another") for line in lines)
    decision_flow, _ = build_journey_log(events)
    assert any(paused_detail in line.details for line in decision_flow)
    assert any("continue #3" in line.title for line in decision_flow)


def test_interrupted_continuation_keeps_the_answer_on_restart(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "j")
    paused = _paused_question(store)
    end = store.events()[-1]
    open_agent_review(
        paused, journey=store, amendable_fields=("target_hints",), amend_consequence="Revise."
    )
    _decide(store, "continue", reason="Read the first one.")
    approved = pending_continuation(store.events(), "paper_reader")
    assert approved is not None
    start = store.append(
        "AgentRunStarted",
        start_data(
            "paper_reader", continued_from=paused.run_event_id, instruction=approved.instruction
        ),
        parent_ids=(end.event_id,),
    )
    store.append(
        "AgentRunFinished",
        {
            "role": "paper_reader",
            "run_event_id": start.event_id,
            "continue_count": 1,
            "outcome": "interrupted",
            "usage": {},
        },
        parent_ids=(start.event_id,),
    )
    assert pending_continuation(store.events(), "paper_reader") == approved


@pytest.mark.parametrize("damage", ["question", pytest.param("parent", marks=pytest.mark.tail)])
def test_cannot_resume_from_a_different_saved_pause(tmp_path: Path, damage: str) -> None:
    store = LocalFileStore(tmp_path / "j")
    paused = _paused_question(store)
    open_agent_review(
        paused,
        journey=store,
        amendable_fields=("target_hints",),
        amend_consequence="Supply target hints.",
    )
    _decide(store, "continue", reason="The first one.")
    events = list(store.events())
    index = next(i for i, event in enumerate(events) if event.event_type == "ReviewRequested")
    review = events[index].model_dump(mode="json")
    if damage == "question":
        review["payload"]["subject"]["question"]["question"] = "Which paper did you mean?"
    else:
        review["parent_ids"] = []
    events[index] = JourneyEvent.model_validate(review)
    with pytest.raises(ValueError, match="recorded pause"):
        pending_continuation(events, "paper_reader")
