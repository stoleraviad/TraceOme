"""Offline tests for traceome.agents.runtime using Pydantic AI TestModel & FunctionModel."""

import asyncio
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, get_args

import httpx2
import pytest
from pydantic import BaseModel, SecretStr
from pydantic_ai import RunContext
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelTimeoutError,
)
from pydantic_ai.messages import FinishReason as PydanticAIFinishReason
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage

from traceome.adapters.llm import build_nebius_model
from traceome.agents.loop_agent import LoopAgent, build_loop_agent
from traceome.agents.loop_policy import LoopOverride, LoopPolicy, ToolLoopOverride
from traceome.agents.outcomes import (
    AgentCompleted,
    AgentOutcome,
    AgentStopped,
    Continuation,
    Paused,
)
from traceome.agents.prompts import render_prompt
from traceome.agents.runtime import run_agent_loop
from traceome.domain.agent_records import project_agent_runs
from traceome.domain.faults import FailurePolicy, InvariantViolation, ProviderError
from traceome.domain.vocab import FinishReason
from traceome.engine.store import LocalFileStore
from traceome.settings import Settings


class _Decision(BaseModel):
    choice: str


@dataclass(frozen=True)
class _RunDeps:
    server_run_id: str


_NONE_TYPE: type[Any] = type(None)


def _loop_agent(
    model: Model,
    *,
    role: str,
    deps_type: type[Any] = _NONE_TYPE,
    override: LoopOverride | None = None,
    tools: dict[str, ToolLoopOverride] | None = None,
) -> LoopAgent[Any, _Decision]:
    policy = LoopPolicy(roles={role: override} if override else {}, tools=tools or {})
    return build_loop_agent(
        loop=policy.for_role(role), deps_type=deps_type, output_type=_Decision, model=model
    )


def _make_store(tmp_path: Path) -> LocalFileStore:
    return LocalFileStore(tmp_path / "journey")


async def _noop_sleep(_seconds: float) -> None:
    return None


def test_run_agent_loop_records_four_semantic_events_and_parent_chain(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    seed = store.append("RunRequested", {"sample": "NA12878"})
    prompt = render_prompt("investigator", "Inspect {target}.", target="chr1:1234")
    seen_server_ids: list[str] = []

    agent = _loop_agent(TestModel(), role="investigation_agent", deps_type=_RunDeps)

    @agent.agent.tool
    def lookup_region(ctx: RunContext[_RunDeps], chrom: str) -> str:
        """Look up a genomic region without exposing server_run_id to the model."""
        seen_server_ids.append(ctx.deps.server_run_id)
        return f"region:{chrom}"

    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=prompt,
            user_prompt="Decide on chr1:1234",
            deps=_RunDeps(server_run_id="run-secret-42"),
            journey=store,
            stage="investigation",
            parent_ids=(seed.event_id,),
        )
    )

    assert isinstance(outcome, AgentCompleted)
    assert isinstance(outcome.output, _Decision)
    assert seen_server_ids == ["run-secret-42"]
    assert outcome.usage.requests >= 1
    assert outcome.usage.tool_calls == 1

    events = store.events()
    event_types = [ev.event_type for ev in events]
    assert event_types[0] == "RunRequested"
    assert event_types[1] == "AgentRunStarted"
    assert "ModelTurnRecorded" in event_types
    assert "ToolCallRecorded" in event_types
    assert event_types[-1] == "AgentRunFinished"

    started = events[1]
    assert started.parent_ids == (seed.event_id,)
    assert started.payload["prompt_rendered_sha256"] == prompt.rendered_sha256
    assert events[-1].payload["outcome"] == "completed"


def test_run_agent_loop_warns_then_pauses_on_repeat_without_burning_tool_retries(
    tmp_path: Path,
) -> None:
    """B1 + P2: an identical repeat is refused via ToolFailed (warning), the next one pauses."""
    store = _make_store(tmp_path)
    prompt = render_prompt("planner", "Plan the run.")
    tool_invocations = 0

    def looping_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart(tool_name="ping_tool", args={"name": "same"})],
        )

    agent = _loop_agent(FunctionModel(looping_model), role="looping_agent")

    @agent.agent.tool_plain
    def ping_tool(name: str) -> str:
        """Simple tool used to test repeat-call blocking."""
        nonlocal tool_invocations
        tool_invocations += 1
        return f"pong:{name}"

    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=prompt,
            user_prompt="Start",
            deps=None,
            journey=store,
        )
    )

    assert tool_invocations == 1
    assert isinstance(outcome, Paused)
    assert outcome.cause == "stuck"
    assert "repeated call" in outcome.reason

    tool_events = [ev for ev in store.events() if ev.event_type == "ToolCallRecorded"]
    assert [ev.payload["status"] for ev in tool_events] == [
        "succeeded",
        "blocked_repeat",
        "blocked_repeat",
    ]
    assert [ev.payload.get("stuck") for ev in tool_events] == [None, "warn", "pause"]
    assert store.events()[-1].payload["outcome"] == "paused_for_review"


def test_run_agent_loop_mutating_tool_advances_epoch_and_allows_reread(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    prompt = render_prompt("planner", "Update and re-read.")
    turn = 0
    reads = 0

    def sequence_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal turn
        turn += 1
        if turn == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="read_state", args={})])
        if turn == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="write_state", args={"v": "2"})])
        if turn == 3:
            return ModelResponse(parts=[ToolCallPart(tool_name="read_state", args={})])
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args={"choice": "updated"})]
        )

    agent = _loop_agent(
        FunctionModel(sequence_model),
        role="mutating_agent",
        override=LoopOverride(progress="state_epoch"),
        tools={"write_state": ToolLoopOverride(mutating=True)},
    )

    @agent.agent.tool_plain
    def read_state() -> str:
        """Read current state."""
        nonlocal reads
        reads += 1
        return f"read-{reads}"

    @agent.agent.tool_plain
    def write_state(v: str) -> str:
        """Mutate state."""
        return f"wrote-{v}"

    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=prompt,
            user_prompt="Go",
            deps=None,
            journey=store,
        )
    )

    assert isinstance(outcome, AgentCompleted)
    assert outcome.output.choice == "updated"
    assert reads == 1


def _run_with_broken_tool(tmp_path: Path, error: Exception) -> tuple[AgentOutcome[Any], Any]:
    """Run an agent whose only tool raises ``error``; it then answers with what the tool said."""
    store = _make_store(tmp_path)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1].parts[-1]
        if isinstance(last, ToolReturnPart):
            return ModelResponse(
                parts=[ToolCallPart("final_result", {"choice": str(last.content)})]
            )
        return ModelResponse(parts=[ToolCallPart("broken_tool", {"when": "2026-12-01"})])

    agent = _loop_agent(FunctionModel(model), role="broken_tool_agent")

    @agent.agent.tool_plain
    def broken_tool(when: date) -> str:
        """Raise the parametrized error; the date arg is recorded too, though it is not JSON."""
        raise error

    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=render_prompt("investigator", "Run tool."),
            user_prompt="Go",
            deps=None,
            journey=store,
        )
    )
    return outcome, store


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(RuntimeError("disk exploded"), id="unknown"),
        pytest.param(ProviderError("exhausted", "disk exploded"), id="exhausted"),
        pytest.param(ProviderError("rejected", "disk exploded"), id="rejected"),
    ],
)
def test_a_failed_tool_call_is_a_reply_the_agent_can_work_around(
    tmp_path: Path, error: Exception
) -> None:
    outcome, store = _run_with_broken_tool(tmp_path, error)

    assert isinstance(outcome, AgentCompleted)
    assert "disk exploded" in outcome.output.choice
    (call,) = [e.payload for e in store.events() if e.event_type == "ToolCallRecorded"]
    assert call["status"] in ("failed", "provider_failed")
    assert call["detail"] == "disk exploded"


def test_a_broken_invariant_in_a_tool_still_stops_the_run(tmp_path: Path) -> None:
    outcome, store = _run_with_broken_tool(tmp_path, InvariantViolation("ADR-0005", "rows differ"))

    assert isinstance(outcome, AgentStopped)
    assert (outcome.fault.fault_class, outcome.fault.invariant_id) == ("invariant", "ADR-0005")
    assert "rows differ" in outcome.fault.detail
    assert store.events()[-1].payload["outcome"] == "stopped"


@pytest.mark.parametrize(
    ("error", "fault", "waits"),
    [
        pytest.param(ModelHTTPError(503, "m"), "server_fault", [1.0, 2.0], id="http-503"),
        # A 408 is also a ModelTimeoutError, but it is the server's answer, not our time limit.
        pytest.param(
            ModelHTTPError.for_category(ModelTimeoutError, status_code=408, model_name="m"),
            "server_fault",
            [1.0, 2.0],
            id="http-408",
        ),
        pytest.param(
            ModelHTTPError(429, "m", retry_after=20.0),
            "rate_limited",
            [20.0, 20.0],
            id="http-429-says-when",
        ),
        pytest.param(
            ModelConnectionError("m", "reset"), "connection_failed", [1.0, 2.0], id="connection"
        ),
        pytest.param(
            ModelTimeoutError("m", "timed out", phase="connect"),
            "connection_failed",
            [1.0, 2.0],
            id="cannot-connect",
        ),
    ],
)
def test_run_agent_loop_auto_retries_transient_model_outage_via_failure_policy(
    tmp_path: Path, error: ModelAPIError, fault: str, waits: list[float]
) -> None:
    """A transient outage retries in place via FailurePolicy without pausing for HITL."""
    store = _make_store(tmp_path)
    prompt = render_prompt("planner", "Plan.")
    attempts = 0
    slept: list[float] = []

    async def record_sleep(seconds: float) -> None:
        slept.append(seconds)

    def flaky_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise error
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args={"choice": "recovered"})]
        )

    agent = _loop_agent(
        FunctionModel(flaky_model),
        role="flaky_agent",
        override=LoopOverride(failure_policy=FailurePolicy(retry_attempts=3, backoff_seconds=1.0)),
    )

    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=prompt,
            user_prompt="Go",
            deps=None,
            journey=store,
            sleep=record_sleep,
        )
    )

    assert isinstance(outcome, AgentCompleted)
    assert outcome.output.choice == "recovered"
    assert attempts == 3
    assert slept == waits

    retry_events = [ev for ev in store.events() if ev.event_type == "ModelRetryScheduled"]
    (record,) = project_agent_runs(store.events()).values()
    assert record.usage.requests == 1 and len(record.retries) == 2
    from traceome.workflows.milestones import RunMilestones
    from traceome.workflows.read_models.run_actuals import compute_run_actuals

    actuals = compute_run_actuals(store.events(), milestones=RunMilestones())
    assert actuals.failed_requests == 2 and actuals.scripted_requests == 1
    assert actuals.unmeasured_requests == 0
    assert len(retry_events) == 2
    assert [ev.payload["fault"] for ev in retry_events] == [fault] * 2
    assert all(ev.payload["message"] and not ev.payload["told_agent"] for ev in retry_events)


def test_a_silent_model_gets_one_more_attempt_that_says_why_then_the_researcher_is_asked(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    sent: list[str] = []

    def never_answers(request: httpx2.Request) -> httpx2.Response:
        limits = request.extensions["timeout"]
        assert (limits["read"], limits["connect"]) == (45.0, 5.0)
        sent.append(request.content.decode())
        raise httpx2.ReadTimeout("no reply", request=request)

    model = build_nebius_model(
        Settings(nebius_api_key=SecretStr("k"), default_model_timeout_seconds=45.0),
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(never_answers)),
    )
    agent = _loop_agent(model, role="slow_agent")
    prompt = render_prompt("slow_agent", "Go.")

    outcome = asyncio.run(
        run_agent_loop(
            agent, prompt=prompt, user_prompt="Go", deps=None, journey=store, sleep=_noop_sleep
        )
    )

    what = "the model sent no reply within 45 s"
    assert [what in body for body in sent] == [False, True]
    (retry,) = [e.payload for e in store.events() if e.event_type == "ModelRetryScheduled"]
    assert (retry["fault"], retry["message"]) == ("no_reply", what)
    assert isinstance(outcome, Paused)
    assert outcome.cause == "stuck"
    assert outcome.reason == f"{what}; gave up after 2 attempts"
    finished = store.events()[-1].payload
    assert Paused.model_validate(finished["pause"]).reason == outcome.reason
    assert finished["model_error"] == {
        "fault": "no_reply",
        "attempts": 2,
        "error_type": "ModelTimeoutError",
        "timeout_seconds": 45.0,
    }

    briefings: list[str] = []

    def answers(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        briefings.append(str(messages[-1]))
        return ModelResponse(parts=[ToolCallPart("final_result", {"choice": "ok"})])

    resumed = asyncio.run(
        run_agent_loop(
            agent,
            prompt=prompt,
            user_prompt="Go",
            deps=None,
            journey=store,
            model=FunctionModel(answers),
            continuation=Continuation(paused_run_event_id=outcome.run_event_id),
        )
    )
    assert isinstance(resumed, AgentCompleted)
    assert outcome.reason in briefings[0]


@pytest.mark.parametrize(
    ("error", "fault_class", "recorded"),
    [
        pytest.param(
            ModelHTTPError(401, "m"), "rejected", {"fault": "refused", "status_code": 401}, id="401"
        ),
        pytest.param(
            ModelHTTPError(429, "m", retry_after=120.0),
            "exhausted",
            {"fault": "rate_limited", "status_code": 429, "retry_after_seconds": 120.0},
            id="429-wait-too-long",
        ),
    ],
)
def test_run_agent_loop_routes_non_retryable_http_error_without_retrying(
    tmp_path: Path, error: ModelHTTPError, fault_class: str, recorded: dict[str, Any]
) -> None:
    """B3 regression: such an error maps via FailurePolicy and records AgentRunFinished."""
    store = _make_store(tmp_path)
    prompt = render_prompt("planner", "Plan.")
    attempts = 0

    def auth_error_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        raise error

    agent = _loop_agent(
        FunctionModel(auth_error_model),
        role="auth_err_agent",
        override=LoopOverride(
            failure_policy=FailurePolicy(rejected_route="stop", exhausted_route="stop")
        ),
    )

    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=prompt,
            user_prompt="Go",
            deps=None,
            journey=store,
            sleep=_noop_sleep,
        )
    )

    assert attempts == 1
    assert isinstance(outcome, AgentStopped)
    assert outcome.fault.fault_class == fault_class
    assert ("asked to wait 120 s" in outcome.fault.detail) == ("retry_after_seconds" in recorded)
    assert store.events()[-1].event_type == "AgentRunFinished"
    finished = store.events()[-1].payload
    assert finished["outcome"] == "stopped"
    assert finished["model_error"] == {
        "attempts": 1,
        "error_type": "ModelHTTPError",
        **recorded,
    }


def test_run_agent_loop_records_interrupted_on_cancellation(tmp_path: Path) -> None:
    """B3 regression: cancellation always writes AgentRunFinished(outcome='interrupted')."""
    store = _make_store(tmp_path)
    prompt = render_prompt("planner", "Plan.")

    async def cancelled_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise asyncio.CancelledError

    agent = _loop_agent(FunctionModel(cancelled_model), role="cancelled_agent")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            run_agent_loop(
                agent,
                prompt=prompt,
                user_prompt="Go",
                deps=None,
                journey=store,
            )
        )

    assert store.events()[-1].event_type == "AgentRunFinished"
    assert store.events()[-1].payload["outcome"] == "interrupted"


def test_run_agent_loop_pauses_cleanly_on_usage_limit_exceeded(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    prompt = render_prompt("planner", "Plan the run.")
    call_idx = 0

    def chatty_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_idx
        call_idx += 1
        return ModelResponse(
            parts=[ToolCallPart(tool_name="step_tool", args={"n": call_idx})],
        )

    agent = _loop_agent(
        FunctionModel(chatty_model),
        role="chatty_agent",
        override=LoopOverride(request_limit=1),
    )

    @agent.agent.tool_plain
    def step_tool(n: int) -> str:
        """Distinct tool calls so repeat guard doesn't fire before usage limit."""
        return f"ok:{n}"

    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=prompt,
            user_prompt="Start",
            deps=None,
            journey=store,
        )
    )

    assert isinstance(outcome, Paused)
    assert outcome.cause == "budget"
    assert store.events()[-1].payload["outcome"] == "paused_for_review"


def test_finish_reasons_are_the_ones_pydantic_ai_reports() -> None:
    assert get_args(FinishReason) == get_args(PydanticAIFinishReason)


@pytest.mark.parametrize(
    "part",
    [
        pytest.param(ThinkingPart("still thinking"), id="only-reasoning"),
        pytest.param(ToolCallPart("final_result", args='{"choice": "appr'), id="cut-tool-call"),
        pytest.param(ToolCallPart("final_result", args=""), id="cut-before-the-arguments"),
        pytest.param(TextPart("Row by row. First, the"), id="cut-text"),
    ],
)
def test_reply_cut_off_by_the_token_cap_pauses_as_truncated(
    tmp_path: Path, part: ThinkingPart | ToolCallPart | TextPart
) -> None:
    store = _make_store(tmp_path)

    def cut_off(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[part],
            finish_reason="length",
            usage=RequestUsage(input_tokens=10, output_tokens=64, output_reasoning_tokens=60),
        )

    outcome = asyncio.run(
        run_agent_loop(
            _loop_agent(TestModel(), role="reporter_agent"),
            prompt=render_prompt("reporter_agent", "Report."),
            user_prompt="Go",
            deps=None,
            journey=store,
            model=FunctionModel(cut_off, settings={"max_tokens": 64}),
            sleep=_noop_sleep,
        )
    )

    assert isinstance(outcome, Paused)
    (record,) = project_agent_runs(store.events()).values()
    assert record.usage.requests == 2 and len(record.retries) == 1
    assert outcome.cause == "truncated"
    assert "reply token cap (max_tokens=64)" in outcome.reason
    assert "output rules" not in outcome.reason
    turns = [e.payload for e in store.events() if e.event_type == "ModelTurnRecorded"]
    assert [(t["finish_reason"], t["reasoning_tokens"]) for t in turns] == [("length", 60)] * 2
    finished = store.events()[-1].payload
    assert (finished["outcome"], Paused.model_validate(finished["pause"]).cause) == (
        "paused_for_review",
        "truncated",
    )


@pytest.mark.parametrize(
    ("failure", "words"),
    [
        pytest.param(
            ModelResponse(parts=[TextPart("Row by row")], finish_reason="length"),
            "cut off by the reply token cap (max_tokens=64)",
            id="cut-off",
        ),
        pytest.param(RuntimeError("socket gone"), "(RuntimeError: socket gone)", id="unknown"),
        pytest.param(
            ModelAPIError("m", "raw body"), "unrecognised error (ModelAPIError)", id="no-raw-text"
        ),
    ],
)
def test_the_agent_is_told_why_its_model_call_failed_and_recovers(
    tmp_path: Path, failure: ModelResponse | Exception, words: str
) -> None:
    store = _make_store(tmp_path)
    seen: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(str(messages))
        if len(seen) == 1:
            if isinstance(failure, Exception):
                raise failure
            return failure
        if len(seen) == 2:
            raise ModelConnectionError("m", "reset")
        if len(seen) == 3:
            return ModelResponse(parts=[ToolCallPart("look", {})])
        return ModelResponse(parts=[ToolCallPart("final_result", {"choice": "ok"})])

    agent = _loop_agent(FunctionModel(model, settings={"max_tokens": 64}), role="told_agent")

    @agent.agent.tool_plain
    def look() -> str:
        """Look at something."""
        return "seen"

    outcome = asyncio.run(
        run_agent_loop(
            agent,
            prompt=render_prompt("told_agent", "Go."),
            user_prompt="Go",
            deps=None,
            journey=store,
            sleep=_noop_sleep,
        )
    )

    assert isinstance(outcome, AgentCompleted)
    assert [words in messages for messages in seen] == [False, True, True, False]
    retry, _ = [e.payload for e in store.events() if e.event_type == "ModelRetryScheduled"]
    assert words in str(retry["message"]) and str(retry["told_agent"]) in seen[1]
    assert "raw body" not in str(retry)


def test_a_missing_token_receipt_survives_projection_and_is_visible(tmp_path: Path) -> None:
    from traceome.interfaces.formatting import token_summary
    from traceome.workflows.milestones import RunMilestones
    from traceome.workflows.read_models.run_actuals import compute_run_actuals

    def missing(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart("final_result", {"choice": "done"})],
            usage=RequestUsage(unmeasured_requests=1),
        )

    store = _make_store(tmp_path)
    outcome = asyncio.run(
        run_agent_loop(
            _loop_agent(FunctionModel(missing), role="planner"),
            prompt=render_prompt("planner", "Plan."),
            user_prompt="Go",
            deps=None,
            journey=store,
        )
    )
    assert isinstance(outcome, AgentCompleted) and outcome.usage.unmeasured_requests == 1
    actuals = compute_run_actuals(store.events(), milestones=RunMilestones())
    assert actuals.unmeasured_requests == 1 and actuals.tokens[0].unmeasured_requests == 1
    assert "not reported" in token_summary(actuals) and "0 in / 0 out" not in token_summary(actuals)
