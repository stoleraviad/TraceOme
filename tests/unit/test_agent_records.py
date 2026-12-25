"""The same recorded agent activity must have one interpretation on every replay."""

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError
from pydantic_ai.models.test import TestModel

from traceome.agents.loop_agent import build_loop_agent
from traceome.agents.loop_policy import LoopPolicy
from traceome.agents.outcomes import AgentCheckpoint
from traceome.agents.prompts import render_prompt
from traceome.agents.runtime import run_agent_loop
from traceome.domain.agent_records import AgentRecordError, project_agent_runs
from traceome.domain.events import JourneyEvent
from traceome.engine.store import LocalFileStore
from traceome.workflows.journey_feed import (
    FeedCursorState,
    advance_journey_feed,
    build_journey_feed,
)
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.read_models.run_actuals import compute_run_actuals


class _Result(BaseModel):
    text: str


@pytest.fixture
def attempt(tmp_path: Path) -> tuple[JourneyEvent, ...]:
    store = LocalFileStore(tmp_path / "run", journey_id=str(uuid4()))
    agent = build_loop_agent(
        loop=LoopPolicy().for_role("reference_planner"),
        deps_type=type(None),
        output_type=_Result,
        model=TestModel(),
    )
    asyncio.run(
        run_agent_loop(
            agent,
            prompt=render_prompt("reference_planner", "Decide."),
            user_prompt="Choose.",
            deps=None,
            journey=store,
            stage="planning",
            checkpoint=AgentCheckpoint(sources={"revision": "intake"}),
        )
    )
    return tuple(store.events())


@pytest.mark.parametrize(
    "problem",
    [
        "orphan",
        pytest.param("finish_before_turn", marks=pytest.mark.tail),
        pytest.param("duplicate", marks=pytest.mark.tail),
        pytest.param("crossed_role", marks=pytest.mark.tail),
        "changed_usage",
        pytest.param("changed_tool_total", marks=pytest.mark.tail),
        "continuation_count",
        pytest.param("foreign_parent", marks=pytest.mark.tail),
    ],
)
def test_replay_refuses_disconnected_attempt(
    attempt: tuple[JourneyEvent, ...], problem: str
) -> None:
    start, *turns, end = attempt
    terminal = end.model_dump(mode="json")["payload"]
    if problem == "crossed_role":
        turns[0] = turns[0].validated_copy(
            update={"payload": {**turns[0].payload, "role": "other"}}
        )
    elif problem == "changed_usage":
        terminal["usage"]["output_tokens"] += 1
    elif problem == "changed_tool_total":
        terminal["usage"]["tool_calls"] += 1
    elif problem == "continuation_count":
        terminal["continue_count"] += 1
    elif problem == "foreign_parent":
        end = end.validated_copy(update={"parent_ids": (str(uuid4()),)})
    end = end.validated_copy(update={"payload": terminal})
    events = [start, *turns, end]
    if problem == "orphan":
        events.pop(0)
    if problem == "finish_before_turn":
        events = [start, end, *turns]
    if problem == "duplicate":
        events.append(end.validated_copy(update={"event_id": str(uuid4())}))
    with pytest.raises(AgentRecordError):
        project_agent_runs(events)


def test_checkpoint_keeps_its_input_revision_when_the_next_request_is_prepared() -> None:
    sources = {"revision": "initial"}
    checkpoint = AgentCheckpoint(sources=sources)
    first = checkpoint.work_id("run", "planning", "reference_planner")
    sources["revision"] = "edited"
    assert checkpoint.work_id("run", "planning", "reference_planner") == first
    assert AgentCheckpoint(sources=sources).work_id("run", "planning", "reference_planner") != first


def test_every_prefix_keeps_an_unfinished_attempt_resumable(
    attempt: tuple[JourneyEvent, ...],
) -> None:
    checkpoint = AgentCheckpoint(sources={"revision": "intake"})
    start = attempt[0]
    for through in range(1, len(attempt)):
        result, retry = checkpoint.recover(
            project_agent_runs(attempt[:through]),
            work_id=checkpoint.work_id(start.journey_id, "planning", "reference_planner"),
            role="reference_planner",
            stage="planning",
            output_type=_Result,
        )
        assert result is None and retry == start.event_id


def test_attempt_cannot_be_retried_twice(attempt: tuple[JourneyEvent, ...]) -> None:
    start = attempt[0]
    retried = start.validated_copy(
        update={"event_id": str(uuid4()), "payload": {**start.payload, "retry_of": start.event_id}}
    )
    final = retried.validated_copy(update={"event_id": str(uuid4())})
    with pytest.raises(AgentRecordError, match="already been retried"):
        project_agent_runs((start, retried, final))


def test_interruption_during_turn_receipt_preserves_a_recoverable_prefix(tmp_path: Path) -> None:
    from tests.support.interruptions import cut_after

    store = LocalFileStore(tmp_path / "run")
    agent = build_loop_agent(
        loop=LoopPolicy().for_role("reference_planner"),
        deps_type=type(None),
        output_type=_Result,
        model=TestModel(),
    )
    checkpoint = AgentCheckpoint(sources={"revision": "intake"})

    def run() -> None:
        asyncio.run(
            run_agent_loop(
                agent,
                prompt=render_prompt("reference_planner", "Decide."),
                user_prompt="Choose.",
                deps=None,
                journey=store,
                stage="planning",
                checkpoint=checkpoint,
            )
        )

    with cut_after("file", "ModelTurnRecorded"):
        run()
    run()
    first, second = project_agent_runs(store.events()).values()
    assert second.inputs.retry_of == first.start.event_id
    assert second.result and second.result.accepted


def test_model_spend_survives_loss_of_finish(attempt: tuple[JourneyEvent, ...]) -> None:
    full = compute_run_actuals(attempt, milestones=RunMilestones())
    partial = compute_run_actuals(attempt[:-1], milestones=RunMilestones())
    assert partial.tokens == full.tokens
    assert partial.tokens[0].requests == 1


@pytest.mark.parametrize(
    "defect",
    [
        "orphan",
        pytest.param("crossed_parent", marks=pytest.mark.tail),
        pytest.param("changed_role", marks=pytest.mark.tail),
        "after_finish",
    ],
)
def test_incremental_feed_refuses_invalid_activity(
    attempt: tuple[JourneyEvent, ...], defect: str
) -> None:
    start, turn, end = attempt
    prefix = (start,)
    if defect == "orphan":
        prefix = ()
    elif defect == "crossed_parent":
        turn = turn.validated_copy(update={"parent_ids": (str(uuid4()),)})
    elif defect == "changed_role":
        turn = turn.validated_copy(update={"payload": {**turn.payload, "role": "other"}})
    elif defect == "after_finish":
        prefix = attempt
        turn = turn.validated_copy(update={"event_id": str(uuid4()), "parent_ids": (end.event_id,)})
    state = advance_journey_feed(FeedCursorState(), 1, prefix).state
    with pytest.raises(AgentRecordError):
        build_journey_feed((*prefix, turn))
    with pytest.raises(AgentRecordError):
        advance_journey_feed(state, len(prefix) + 1, (turn,))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("stage", "unknown"),
        ("role", "unknown"),
        pytest.param("stage", "reporting", marks=pytest.mark.tail),
    ],
)
def test_agent_stage_and_role_must_agree(
    attempt: tuple[JourneyEvent, ...], key: str, value: str
) -> None:
    start = attempt[0]
    changed = start.validated_copy(update={"payload": {**start.payload, key: value}})
    with pytest.raises(ValidationError, match=r"stage|role"):
        project_agent_runs([changed])


def _refuse_activity(prefix: tuple[JourneyEvent, ...], event: JourneyEvent, message: str) -> None:
    state = advance_journey_feed(FeedCursorState(), 1, prefix).state
    restored = FeedCursorState.model_validate_json(state.model_dump_json())
    with pytest.raises(AgentRecordError, match=message):
        project_agent_runs((*prefix, event))
    with pytest.raises(AgentRecordError, match=message):
        advance_journey_feed(restored, len(prefix) + 1, (event,))


def test_a_completed_attempt_has_at_least_one_turn(attempt: tuple[JourneyEvent, ...]) -> None:
    start, _, end = attempt
    finish = end.validated_copy(
        update={"parent_ids": (start.event_id,), "payload": {**end.payload, "usage": {}}}
    )
    _refuse_activity((start,), finish, "model turn")


def test_turns_are_consecutive_and_respect_the_request_limit(
    attempt: tuple[JourneyEvent, ...],
) -> None:
    start, turn, _ = attempt
    start = start.validated_copy(update={"payload": {**start.payload, "request_limit": 1}})
    jumped = turn.validated_copy(update={"payload": {**turn.payload, "request_number": 999}})
    _refuse_activity((start,), jumped, "request number")
    next_turn = turn.validated_copy(
        update={"event_id": str(uuid4()), "parent_ids": (turn.event_id,)}
    )
    _refuse_activity((start, turn), next_turn, "request number")
    over = next_turn.validated_copy(update={"payload": {**turn.payload, "request_number": 2}})
    _refuse_activity((start, turn), over, "request limit")


def test_each_tool_call_needs_a_matching_request_in_the_last_turn(
    attempt: tuple[JourneyEvent, ...],
) -> None:
    start, turn, end = attempt
    call = end.validated_copy(
        update={
            "event_type": "ToolCallRecorded",
            "payload": {
                "role": "reference_planner",
                "run_event_id": start.event_id,
                "tool_name": "look_up",
                "request_number": 1,
                "args": {},
                "status": "succeeded",
            },
        }
    )
    _refuse_activity(
        (start,), call.validated_copy(update={"parent_ids": (start.event_id,)}), "tool call"
    )
    _refuse_activity((start, turn), call, "tool call")
    turn = turn.validated_copy(
        update={"payload": {**turn.payload, "tool_call_names": ["look_up", "look_up"]}}
    )
    _refuse_activity(
        (start, turn),
        call.validated_copy(update={"payload": {**call.payload, "request_number": 2}}),
        "tool call",
    )
    second = call.validated_copy(update={"event_id": str(uuid4()), "parent_ids": (call.event_id,)})
    third = call.validated_copy(update={"event_id": str(uuid4()), "parent_ids": (second.event_id,)})
    _refuse_activity((start, turn, call, second), third, "tool call")


def test_retries_are_numbered_per_fault_in_one_request(attempt: tuple[JourneyEvent, ...]) -> None:
    start, turn, _ = attempt
    retry = turn.validated_copy(
        update={
            "event_type": "ModelRetryScheduled",
            "payload": {
                "role": "reference_planner",
                "run_event_id": start.event_id,
                "request_number": 1,
                "attempt": 1,
                "fault": "server_fault",
                "message": "Failed",
                "told_agent": None,
                "status_code": 503,
                "error_type": "ModelHTTPError",
                "delay_seconds": 1,
            },
        }
    )
    cut = retry.validated_copy(update={"payload": {**retry.payload, "fault": "cut_off"}})
    _refuse_activity((start,), cut, "cut off")
    second = retry.validated_copy(
        update={"event_id": str(uuid4()), "parent_ids": (retry.event_id,)}
    )
    _refuse_activity((start, retry), second, "retry attempt")
    skipped = turn.validated_copy(
        update={
            "event_id": str(uuid4()),
            "parent_ids": (retry.event_id,),
            "payload": {**turn.payload, "request_number": 2},
        }
    )
    _refuse_activity((start, retry), skipped, "request number")
