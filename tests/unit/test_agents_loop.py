"""WS1 proofs for the one default agent loop: sparse LoopPolicy, warn-then-pause progress guards,
voluntary StuckReport, unified Paused + code-built journey_digest, continue, and ask_researcher."""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from tests.support.agent_runs import finish_data, start_data

from traceome.agents.guards import ToolLedger
from traceome.agents.loop_agent import (
    ASK_RESEARCHER,
    LoopAgent,
    ToolRefusal,
    build_loop_agent,
)
from traceome.agents.loop_policy import LoopOverride, LoopPolicy, LoopSettings, ToolLoopOverride
from traceome.agents.outcomes import AgentCompleted, Continuation, Paused
from traceome.agents.prompts import render_prompt
from traceome.agents.runtime import run_agent_loop
from traceome.domain.agent_records import ToolCallRecordedPayload, build_journey_digest
from traceome.domain.faults import ProviderError
from traceome.domain.provenance import note_problem
from traceome.engine.store import LocalFileStore

PROMPT = render_prompt("worker", "Do the work.")


class _Answer(BaseModel):
    choice: str


def _store(tmp_path: Path) -> LocalFileStore:
    return LocalFileStore(tmp_path / "journey")


def _scripted(script: list[ModelResponse | None]) -> tuple[FunctionModel, list[list[ModelMessage]]]:
    """FunctionModel replaying ``script``; ``None`` entries repeat the previous response."""
    seen: list[list[ModelMessage]] = []
    state = {"i": 0, "last": None}

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        i = state["i"]
        state["i"] = i + 1
        step = script[min(i, len(script) - 1)]
        if step is None:
            step = state["last"]
        state["last"] = step
        assert isinstance(step, ModelResponse)
        return step

    return FunctionModel(fn), seen


def _call(tool: str, **args: Any) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name=tool, args=args)])


def _final(choice: str = "done") -> ModelResponse:
    return _call("final_result", choice=choice)


def _agent(
    model: FunctionModel,
    *,
    policy: LoopPolicy | None = None,
    role: str = "worker",
    results: dict[str, Any] | None = None,
) -> tuple[LoopAgent[None, _Answer], list[str]]:
    executed: list[str] = []
    loop = (policy or LoopPolicy()).for_role(role)
    agent = build_loop_agent(loop=loop, deps_type=type(None), output_type=_Answer, model=model)
    table = results or {}

    @agent.agent.tool_plain
    def lookup(key: str) -> Any:
        """Look up ``key``."""
        executed.append(key)
        value = table.get(key, f"value:{key}")
        if isinstance(value, Exception):
            raise value
        return value

    return agent, executed


def _run(agent: LoopAgent[None, _Answer], store: LocalFileStore, **kw: Any) -> Any:
    return asyncio.run(
        run_agent_loop(agent, prompt=PROMPT, user_prompt="Go", deps=None, journey=store, **kw)
    )


def _tool_events(store: LocalFileStore) -> list[dict[str, Any]]:
    return [dict(e.payload) for e in store.events() if e.event_type == "ToolCallRecorded"]


def test_loop_policy_resolves_global_then_sparse_role_then_sparse_tool() -> None:
    policy = LoopPolicy(
        default=LoopSettings(request_limit=40, empty_result_limit=3),
        roles={
            "reader": LoopOverride(request_limit=90, ask_researcher=True, total_tokens_limit=5_000)
        },
        tools={"poll": ToolLoopOverride(allow_repeat=True, empty_result_limit=0)},
    )
    reader = policy.for_role("reader")
    other = policy.for_role("other")

    assert (reader.settings.request_limit, reader.settings.ask_researcher) == (90, True)
    assert reader.settings.tool_calls_limit == LoopSettings().tool_calls_limit
    assert reader.settings.empty_result_limit == 3
    assert (other.settings.request_limit, other.settings.ask_researcher) == (40, False)
    assert reader.tool("undeclared").model_dump() == {
        "empty_result_limit": 3,
        "refusal_is_empty": False,
        "allow_repeat": False,
        "mutating": False,
    }
    assert reader.tool("poll").allow_repeat is True
    assert reader.tool("poll").empty_result_limit == 0
    assert reader.settings.usage_limits.request_limit == 90
    assert reader.settings.usage_limits.total_tokens_limit == 5_000
    assert other.settings.usage_limits.total_tokens_limit is None


def test_repeat_after_same_result_from_other_args_warns_then_pauses(tmp_path: Path) -> None:
    """Different args returning an already-seen result are no progress, so the repeat is caught."""
    store = _store(tmp_path)
    model, _ = _scripted(
        [_call("lookup", key="a"), _call("lookup", key="b"), _call("lookup", key="a"), None]
    )
    agent, executed = _agent(model, results={"a": "SAME", "b": "SAME"})

    outcome = _run(agent, store)

    assert isinstance(outcome, Paused)
    assert outcome.cause == "stuck"
    assert executed == ["a", "b"]
    statuses = [(e["status"], e.get("stuck")) for e in _tool_events(store)]
    assert statuses == [
        ("succeeded", None),
        ("succeeded", None),
        ("blocked_repeat", "warn"),
        ("blocked_repeat", "pause"),
    ]
    assert [e.get("progress") for e in _tool_events(store)[:2]] == [True, False]


def test_identical_call_after_progress_is_replayed_from_the_run_tool_cache(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, seen = _scripted(
        [_call("lookup", key="a"), _call("lookup", key="b"), _call("lookup", key="a"), _final()]
    )
    agent, executed = _agent(model, results={"a": "A", "b": "B"})

    outcome = _run(agent, store, artifacts=store)

    assert isinstance(outcome, AgentCompleted)
    assert executed == ["a", "b"]
    events = _tool_events(store)
    assert [e["status"] for e in events] == ["succeeded", "succeeded", "replayed"]
    assert events[2]["result_fingerprint"] == events[0]["result_fingerprint"]
    for saved in (events[0], events[2]):
        with pytest.raises(ValueError, match="result fingerprint"):
            ToolCallRecordedPayload.model_validate(
                {**saved, "result_fingerprint": events[1]["result_fingerprint"]}
            )
    replay = seen[3][-1].parts[0]
    assert isinstance(replay, ToolReturnPart) and replay.content["result"] == "A"  # type: ignore[index]


@pytest.mark.parametrize("resume", [False, True])
def test_tool_refusal_reaches_the_model_but_never_becomes_evidence(
    tmp_path: Path, resume: bool
) -> None:
    store = _store(tmp_path)
    refused = ToolRefusal(error="No more inspections for A. Continue with other items.")
    lookup = _call("lookup", key="a")
    pause = _call("report_stuck", found_so_far="B has a value.", blocker="A needs review.")
    model, seen = _scripted(
        [
            lookup,
            _call("lookup", key="b"),
            *([pause] if resume else []),
            _call("lookup", key="a"),
            _final(),
        ]
    )
    agent, executed = _agent(model, results={"a": refused, "b": "recorded value"})
    evidence: list[object] = []

    @agent.result_validator
    def collect(ctx: RunContext[None], output: _Answer) -> _Answer:
        ledger = ctx.validation_context
        assert isinstance(ledger, ToolLedger)
        evidence.extend(ledger.results("lookup"))
        return output

    outcome = _run(agent, store, artifacts=store)
    if resume:
        assert isinstance(outcome, Paused)
        first_line = outcome.journey_digest[0]
        assert first_line.status == "refused" and first_line.note == refused.error
        outcome = _run(
            agent,
            store,
            artifacts=store,
            continuation=Continuation(paused_run_event_id=outcome.run_event_id, instruction=None),
        )
    assert isinstance(outcome, AgentCompleted)
    assert executed == ["a", "b", "a"]
    assert evidence == ["recorded value"]
    reply = seen[1][-1].parts[0]
    assert isinstance(reply, ToolReturnPart) and reply.content == {"error": refused.error}
    first, second, third = _tool_events(store)
    assert first["refusal_reason"] == third["refusal_reason"] == refused.error
    assert not first["progress"] and not third["progress"]
    assert second["progress"] and "refusal_reason" not in second


def test_continue_rebuilds_the_tool_cache_from_the_paused_chain(tmp_path: Path) -> None:
    """A ``continue`` replays the paused run's results from their artifacts instead of re-running."""
    store = _store(tmp_path)
    model, _ = _oscillating_model()
    policy = LoopPolicy(default=LoopSettings(request_limit=8))
    # "b" returns JSON null: a real result that is persisted and replayed like any other.
    agent, executed = _agent(model, policy=policy, results={"a": "A", "b": None})

    first = _run(agent, store, artifacts=store)
    assert isinstance(first, Paused) and executed == ["a", "b"]
    nxt = _run(
        agent,
        store,
        artifacts=store,
        continuation=Continuation(paused_run_event_id=first.run_event_id, instruction=None),
    )
    assert isinstance(nxt, Paused) and nxt.cause == "stuck"
    assert executed == ["a", "b"]
    statuses = [e["status"] for e in _tool_events(store) if e["run_event_id"] == nxt.run_event_id]
    assert statuses[:2] == ["replayed", "replayed"]


def test_a_state_change_keeps_read_only_results_across_continue(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, _ = _scripted(
        [_call("lookup", key="a"), _call("bump"), _call("lookup", key="a"), _final()]
    )
    policy = LoopPolicy(
        default=LoopSettings(request_limit=2), tools={"bump": ToolLoopOverride(mutating=True)}
    )
    agent, executed = _agent(model, policy=policy)

    @agent.agent.tool_plain
    def bump() -> str:
        """Change the working state."""
        executed.append("bump")
        return "bumped"

    first = _run(agent, store, artifacts=store)
    assert isinstance(first, Paused) and executed == ["a", "bump"]
    resumed = _run(
        agent,
        store,
        artifacts=store,
        continuation=Continuation(paused_run_event_id=first.run_event_id, instruction=None),
    )
    assert isinstance(resumed, AgentCompleted)
    assert executed == ["a", "bump"]
    assert [e["status"] for e in _tool_events(store)] == ["succeeded", "succeeded", "replayed"]


def test_empty_result_streak_warns_then_pauses(tmp_path: Path) -> None:
    store = _store(tmp_path)
    keys = [f"k{i}" for i in range(6)]
    model, _ = _scripted([_call("lookup", key=k) for k in keys])
    agent, executed = _agent(model, results={k: [] for k in keys})

    outcome = _run(agent, store)

    assert isinstance(outcome, Paused)
    assert outcome.cause == "stuck"
    assert "empty tool results in a row" in outcome.reason
    assert executed == keys  # default limit 3: warn at the 3rd, pause at the 6th
    assert [e.get("stuck") for e in _tool_events(store)] == [
        None,
        None,
        "warn",
        None,
        None,
        "pause",
    ]


def test_tool_override_can_exempt_empty_results(tmp_path: Path) -> None:
    store = _store(tmp_path)
    keys = [f"k{i}" for i in range(5)]
    model, _ = _scripted([*(_call("lookup", key=k) for k in keys), _final()])
    agent, _ = _agent(
        model,
        policy=LoopPolicy(tools={"lookup": ToolLoopOverride(empty_result_limit=0)}),
        results={k: [] for k in keys},
    )

    assert isinstance(_run(agent, store), AgentCompleted)


def test_opt_in_state_epoch_progress_ignores_novel_results(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, _ = _scripted(
        [_call("lookup", key="a"), _call("lookup", key="a"), _call("lookup", key="a")]
    )
    counter = iter(range(100))
    policy = LoopPolicy(roles={"worker": LoopOverride(progress="state_epoch")})
    agent = build_loop_agent(
        loop=policy.for_role("worker"), deps_type=type(None), output_type=_Answer, model=model
    )

    @agent.agent.tool_plain
    def lookup(key: str) -> str:
        """Fresh value every time (novel result), but nothing mutates state."""
        return f"{key}:{next(counter)}"

    outcome = _run(agent, store)

    assert isinstance(outcome, Paused)
    assert [e["status"] for e in _tool_events(store)] == [
        "succeeded",
        "blocked_repeat",
        "blocked_repeat",
    ]


def test_agent_may_end_voluntarily_with_stuck_report(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, _ = _scripted(
        [
            _call("lookup", key="a"),
            _call("report_stuck", found_so_far="a has value", blocker="b is never published"),
        ]
    )
    agent, _ = _agent(model)
    validated: list[str] = []

    @agent.result_validator
    def must_not_see_stuck_report(ctx: RunContext[None], output: _Answer) -> _Answer:
        validated.append(output.choice)
        raise ModelRetry("never reached")

    outcome = _run(agent, store)

    assert isinstance(outcome, Paused)
    assert outcome.cause == "stuck"
    assert "b is never published" not in outcome.reason
    (note,) = outcome.agent_notes
    assert "b is never published" in note.text
    assert note.run_event_id == outcome.run_event_id
    assert outcome.question is None
    assert validated == []


@pytest.mark.parametrize(
    ("tool", "placeholder", "real"),
    [
        (
            "report_stuck",
            {"found_so_far": "a has value", "blocker": "None"},
            "b is never published",
        ),
        (
            ASK_RESEARCHER,
            {"found_so_far": "n/a", "conflict": "Two readings.", "question": "Which one?"},
            "The paper names two variants.",
        ),
    ],
)
def test_placeholder_pause_note_is_retried_never_shown(
    tmp_path: Path, tool: str, placeholder: dict[str, str], real: str
) -> None:
    fixed = {k: (real if note_problem(v) else v) for k, v in placeholder.items()}
    model, _ = _scripted([_call(tool, **placeholder), _call(tool, **fixed)])
    policy = LoopPolicy(roles={"reader": LoopOverride(ask_researcher=True)})
    agent, _ = _agent(model, policy=policy, role="reader")

    paused = _run(agent, _store(tmp_path))

    assert isinstance(paused, Paused)
    texts = " ".join(n.text for n in paused.agent_notes)
    assert real in texts
    assert all(note_problem(n.text) is None for n in paused.agent_notes)


def test_paused_carries_code_built_deterministic_journey_digest(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, _ = _scripted([_call("lookup", key="a"), _call("lookup", key="a"), None])
    agent, _ = _agent(model)

    outcome = _run(agent, store)

    assert isinstance(outcome, Paused)
    assert [(line.tool_name, line.status, line.times) for line in outcome.journey_digest] == [
        ("lookup", "succeeded", 1),
        ("lookup", "blocked_repeat [warn]", 1),
        ("lookup", "blocked_repeat [pause]", 1),
    ]
    assert outcome.journey_digest[0].args == '{"key":"a"}'
    rebuilt, omitted = build_journey_digest(store.events(), [outcome.run_event_id])
    assert rebuilt == outcome.journey_digest and omitted == 0
    assert build_journey_digest(store.events(), ["00000000-0000-4000-8000-000000000000"]) == (
        (),
        0,
    )
    tail, omitted = build_journey_digest(store.events(), [outcome.run_event_id], max_lines=1)
    assert omitted == 2 and len(tail) == 1
    finished = store.events()[-1]
    assert Paused.model_validate(finished.payload["pause"]) == outcome
    assert not {"cause", "reason", "question", "agent_notes"}.intersection(finished.payload)
    assert finished.payload["continue_count"] == 0


def test_paused_requires_question_iff_question_cause() -> None:
    with pytest.raises(ValueError, match="question"):
        Paused(
            role="r",
            stage="s",
            cause="question",
            reason="x",
            run_event_id="00000000-0000-4000-8000-000000000000",
            usage={"requests": 0},  # type: ignore[arg-type]
            continue_count=0,
        )


@pytest.mark.parametrize(
    ("settings", "spent"),
    [
        pytest.param(LoopSettings(request_limit=2), "requests 2/2", id="requests"),
        pytest.param(LoopSettings(total_tokens_limit=150), "/150)", id="tokens"),
    ],
)
def test_budget_fuse_pauses_with_budget_cause(
    tmp_path: Path, settings: LoopSettings, spent: str
) -> None:
    store = _store(tmp_path)
    model, _ = _scripted([_call("lookup", key=f"k{i}") for i in range(10)])
    agent, _ = _agent(model, policy=LoopPolicy(default=settings))

    outcome = _run(agent, store)

    assert isinstance(outcome, Paused) and outcome.cause == "budget"
    assert spent in outcome.reason
    started = store.events()[0].payload
    recorded = {"total_tokens_limit": 150} if settings.total_tokens_limit else {}
    assert {k: v for k, v in started.items() if k == "total_tokens_limit"} == recorded


def _oscillating_model() -> tuple[FunctionModel, list[list[ModelMessage]]]:
    """Alternates lookup(a) / lookup(b) forever: a genuinely stuck model."""
    seen: list[list[ModelMessage]] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        return _call("lookup", key="a" if (len(messages) // 2) % 2 == 0 else "b")

    return FunctionModel(fn), seen


def _run_progress(store: LocalFileStore, run_event_id: str) -> list[tuple[str, Any]]:
    return [
        (e["args"]["key"], e.get("progress"))
        for e in _tool_events(store)
        if e["run_event_id"] == run_event_id and e["status"] == "succeeded"
    ]


def test_continue_keeps_repeat_history_fresh_fuse_and_has_no_cap(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, seen = _oscillating_model()
    policy = LoopPolicy(default=LoopSettings(request_limit=8))
    agent, executed = _agent(model, policy=policy, results={"a": "A", "b": "B"})

    first = _run(agent, store)
    assert isinstance(first, Paused) and first.continue_count == 0
    assert _run_progress(store, first.run_event_id) == [("a", True), ("b", True)]

    paused = first
    for expected in range(1, 6):
        before = len(executed)
        nxt = _run(
            agent,
            store,
            continuation=Continuation(
                paused_run_event_id=paused.run_event_id, instruction="try once more"
            ),
        )
        assert isinstance(nxt, Paused)
        assert nxt.continue_count == expected
        assert nxt.cause == "stuck"
        assert nxt.usage.requests <= 8
        assert sorted(_run_progress(store, nxt.run_event_id)) == [("a", False), ("b", False)]
        assert len(executed) - before == 2
        paused = nxt

    briefing = [
        p.content
        for msgs in seen
        for m in msgs
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, str)
    ]
    assert any("[continue #1]" in b and "try once more" in b for b in briefing)
    starts = [e.payload for e in store.events() if e.event_type == "AgentRunStarted"]
    assert [s["continue_count"] for s in starts] == [0, 1, 2, 3, 4, 5]
    assert len(starts[-1]["chain"]) == 5  # type: ignore[arg-type]
    assert len(paused.journey_digest) > 4


_DOWN = ProviderError("exhausted", "ncbi_down")


@pytest.mark.parametrize(
    ("then", "settings", "cause", "unanswered"),
    [
        # The failed results of the last turn exist but were never sent to the model.
        pytest.param([("down", "down")] * 3, {}, "stuck", [], id="failed-turns"),
        pytest.param([("b", "c")], {"tool_calls_limit": 2}, "budget", ["b", "c"], id="tool-calls"),
        pytest.param(["cut-off"] * 4, {}, "truncated", ["final_result"], id="cut-off"),
        pytest.param(
            [("a",), ("b", "a")], {}, "stuck", ["b", "a"], id="repeat", marks=pytest.mark.tail
        ),
        pytest.param(["report"], {}, "stuck", [], id="stuck-report", marks=pytest.mark.tail),
        pytest.param(
            [("b",)], {"request_limit": 2}, "budget", [], id="requests", marks=pytest.mark.tail
        ),
        pytest.param(
            ["costly"],
            {"total_tokens_limit": 400},
            "budget",
            ["b"],
            id="tokens",
            marks=pytest.mark.tail,
        ),
        pytest.param(
            ["bad"] * 4, {}, "stuck", ["final_result"], id="output-rules", marks=pytest.mark.tail
        ),
    ],
)
def test_continue_resumes_the_saved_transcript_without_rerunning_tools(
    tmp_path: Path,
    then: list[Any],
    settings: dict[str, Any],
    cause: str,
    unanswered: list[str],
) -> None:

    def turn(step: Any) -> ModelResponse:
        if step == "report":
            return _call("report_stuck", found_so_far="a has value", blocker="b is never published")
        if step in ("bad", "cut-off"):
            reply = _call("final_result", wrong="field")
            reply.finish_reason = "length" if step == "cut-off" else None
            return reply
        if step == "costly":
            reply = _call("lookup", key="b")
            reply.usage = RequestUsage(input_tokens=400)
            return reply
        return ModelResponse(parts=[ToolCallPart("lookup", {"key": key}) for key in step])

    store = _store(tmp_path)
    model, _ = _scripted([turn(("a",)), *(turn(step) for step in then)])
    policy = LoopPolicy(default=LoopSettings(**settings))
    agent, executed = _agent(model, policy=policy, results={"down": _DOWN})
    paused = _run(agent, store, artifacts=store)
    assert isinstance(paused, Paused) and paused.cause == cause
    finished = store.events()[-1]
    assert finished.payload["transcript_ref"] == finished.artifact_references[0].model_dump(
        mode="json"
    )
    assert "transcript" not in finished.payload

    ran = list(executed)
    answer, seen = _scripted([_final()])
    resumed = _run(
        agent,
        store,
        artifacts=store,
        model=answer,
        continuation=Continuation(
            paused_run_event_id=paused.run_event_id, instruction="Use\nwhat you have."
        ),
    )

    assert isinstance(resumed, AgentCompleted)
    assert executed == ran
    (sent,) = seen
    calls = {
        p.tool_call_id: p.args_as_dict().get("key", p.tool_name)
        for m in sent
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    }
    results = [
        p
        for m in sent
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]
    assert sorted(calls) == sorted(r.tool_call_id for r in results)
    assert [calls[r.tool_call_id] for r in results if r.outcome == "interrupted"] == unanswered
    assert results[0].content == "value:a"
    assert sum(_DOWN.detail in str(r.content) for r in results) == executed.count("down")
    note = sent[-1].parts[-1]
    assert isinstance(note, UserPromptPart)
    assert paused.reason in str(note.content) and "Use\nwhat you have." in str(note.content)


def test_continue_of_a_pause_without_a_transcript_is_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    started = store.append("AgentRunStarted", start_data("worker", stage="agent"))
    incomplete = finish_data("worker", started.event_id, stage="agent", pause_reason="Review.")
    del incomplete["transcript"]
    store.append("AgentRunFinished", incomplete, parent_ids=(started.event_id,))
    agent, _ = _agent(_scripted([_final()])[0])

    with pytest.raises(ValueError, match="transcript"):
        _run(
            agent,
            store,
            artifacts=store,
            continuation=Continuation(paused_run_event_id=started.event_id),
        )
    assert len(store.events()) == 2


def test_fresh_run_after_amend_resets_repeat_history(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, _ = _oscillating_model()
    agent, _ = _agent(model, results={"a": "A", "b": "B"})

    first = _run(agent, store)
    assert isinstance(first, Paused)
    second = _run(agent, store)
    assert isinstance(second, Paused) and second.continue_count == 0
    assert _run_progress(store, second.run_event_id) == [("a", True), ("b", True)]


def test_continuation_for_another_stage_is_refused_before_starting(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, requests = _oscillating_model()
    agent, _ = _agent(model, role="reference_planner", results={"a": "A", "b": "B"})
    first = _run(agent, store)
    assert isinstance(first, Paused)
    before = store.events(), len(requests)
    with pytest.raises(ValueError):
        _run(
            agent,
            store,
            stage="planning",
            continuation=Continuation(paused_run_event_id=first.run_event_id),
        )
    assert (store.events(), len(requests)) == before


def test_continuation_must_name_a_paused_run_of_the_same_role(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model, _ = _scripted([_final()])
    agent, _ = _agent(model)
    done = _run(agent, store)
    assert isinstance(done, AgentCompleted)

    with pytest.raises(ValueError, match="did not pause"):
        _run(agent, store, continuation=Continuation(paused_run_event_id=done.run_event_id))


def test_ask_researcher_is_only_offered_to_opted_in_roles() -> None:
    policy = LoopPolicy(roles={"reader": LoopOverride(ask_researcher=True)})
    plain = build_loop_agent(
        loop=policy.for_role("other"), deps_type=type(None), output_type=_Answer
    )
    asker = build_loop_agent(
        loop=policy.for_role("reader"), deps_type=type(None), output_type=_Answer
    )
    assert ASK_RESEARCHER not in plain.agent._function_toolset.tools  # pyright: ignore[reportPrivateUsage]
    assert ASK_RESEARCHER in asker.agent._function_toolset.tools  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("second_id", ["q2", "q1"])
def test_only_one_intent_question_can_receive_the_researcher_answer(
    tmp_path: Path, second_id: str
) -> None:
    from traceome.domain.agent_records import AgentRunFinishedPayload, project_agent_runs

    def ask(key: str, text: str) -> ToolCallPart:
        return ToolCallPart(
            ASK_RESEARCHER,
            {
                "found_so_far": "Two possible targets.",
                "conflict": "Choose scope.",
                "question": text,
            },
            tool_call_id=key,
        )

    model, seen = _scripted(
        [
            ModelResponse(parts=[ask("q1", "Include A?"), ask(second_id, "Exclude B?")]),
            ModelResponse(parts=[ask("only", "Include A?")]),
            _final(),
        ]
    )
    policy = LoopPolicy(roles={"reader": LoopOverride(ask_researcher=True)})
    agent, _ = _agent(model, policy=policy, role="reader")
    store = _store(tmp_path)
    pause = _run(agent, store)
    if second_id == "q1":
        assert isinstance(pause, Paused) and pause.cause == "stuck" and not pause.question
        assert not _tool_events(store) and not store.events()[-1].payload.get("deferred_call_ids")
        return
    assert isinstance(pause, Paused) and pause.cause == "question"
    assert len(seen) == 2 and "one question" in str(seen[1][-1]).lower()
    assert pause.question and pause.question.question == "Include A?"
    assert sum(e["status"] == "asked_researcher" for e in _tool_events(store)) == 1
    fresh = _store(tmp_path)
    receipt = project_agent_runs(fresh.events())[pause.run_event_id].result
    assert receipt and receipt.deferred_call_ids == ("only",)
    with pytest.raises(ValueError, match="one deferred call"):
        AgentRunFinishedPayload.model_validate(
            {**receipt.model_dump(mode="json"), "deferred_call_ids": ["q1", second_id]}
        )
    answer = Continuation(paused_run_event_id=pause.run_event_id, instruction="Yes")
    assert isinstance(_run(agent, fresh, continuation=answer), AgentCompleted)
    assert [
        (p.tool_call_id, p.content)
        for m in seen[-1]
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.content == "Yes"
    ] == [("only", "Yes")]


def test_recovery_verifies_deferred_arguments_and_id(tmp_path: Path) -> None:
    from traceome.agents.runtime import _load_transcript
    from traceome.domain.agent_records import AgentRunFinishedPayload

    model, _ = _scripted(
        [
            _call(
                ASK_RESEARCHER,
                found_so_far="A match",
                conflict="Unclear scope",
                question="Include A?",
            )
        ]
    )
    policy = LoopPolicy(roles={"reader": LoopOverride(ask_researcher=True)})
    agent, _ = _agent(model, policy=policy, role="reader")
    store = _store(tmp_path)
    pause = _run(agent, store)
    assert isinstance(pause, Paused) and pause.cause == "question"
    receipt = AgentRunFinishedPayload.model_validate(store.events()[-1].payload)
    assert _load_transcript(receipt, None)
    for field, value in (
        ("tool_call_id", "other"),
        (
            "args",
            {"found_so_far": "A match", "conflict": "Unclear scope", "question": "Exclude B?"},
        ),
    ):
        data = receipt.model_dump(mode="json")
        data["transcript"][-1]["parts"][0][field] = value
        with pytest.raises(ValueError, match="deferred question"):
            _load_transcript(AgentRunFinishedPayload.model_validate(data), None)


def test_ask_researcher_round_trips_call_deferred_to_deferred_tool_results(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    answers: list[str] = []

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        returns = [
            p
            for p in (last.parts if isinstance(last, ModelRequest) else [])
            if isinstance(p, ToolReturnPart) and p.tool_name == ASK_RESEARCHER
        ]
        if returns:
            answers.append(str(returns[0].content))
            return _final("chr17 as the researcher intends")
        if len(messages) == 1:
            return _call("lookup", key="paper")
        return _call(
            ASK_RESEARCHER,
            found_so_far="The paper names two BRCA1 variants.",
            conflict="Both could be the studied target.",
            question="Which of the two variants is your target?",
        )

    policy = LoopPolicy(roles={"reader": LoopOverride(ask_researcher=True)})
    agent, executed = _agent(FunctionModel(fn), policy=policy, role="reader")

    paused = _run(agent, store)

    assert isinstance(paused, Paused)
    assert paused.cause == "question"
    assert paused.question is not None
    assert paused.question.question == "Which of the two variants is your target?"
    assert [n.text for n in paused.agent_notes] == [
        "The paper names two BRCA1 variants.",
        "Conflict: Both could be the studied target.",
        "Question: Which of the two variants is your target?",
    ]
    statuses = [e["status"] for e in _tool_events(store)]
    assert statuses == ["succeeded", "asked_researcher"]
    finished = store.events()[-1].payload
    assert Paused.model_validate(finished["pause"]) == paused and finished["transcript"]

    resumed = _run(
        agent,
        store,
        continuation=Continuation(
            paused_run_event_id=paused.run_event_id, instruction="The c.68_69delAG one."
        ),
    )

    assert isinstance(resumed, AgentCompleted)
    assert resumed.continue_count == 1
    assert answers == ["The c.68_69delAG one."]
    assert executed == ["paper"]


def test_accepted_output_reads_only_the_old_empty_conflict_list() -> None:
    from traceome.domain.agent_records import AcceptedOutput

    old = {"work_id": "a" * 64, "output": {}, "state": None, "conflicts": []}
    assert "conflicts" not in AcceptedOutput.model_validate(old).model_dump()
    with pytest.raises(ValueError, match="extra_forbidden"):
        AcceptedOutput.model_validate({**old, "conflicts": ["lost note"]})


def test_transient_tool_provider_error_returns_to_model_for_fallback(tmp_path: Path) -> None:
    model, _ = _scripted(
        [_call("lookup", key="flaky"), _call("lookup", key="backup"), _final("ok")]
    )
    agent, executed = _agent(
        model, results={"flaky": ProviderError("transient", "eva_503_unavailable")}
    )
    store = _store(tmp_path)
    out = _run(agent, store)
    assert isinstance(out, AgentCompleted)
    assert out.output.choice == "ok"
    assert executed == ["flaky", "backup"]
    assert [e["status"] for e in _tool_events(store)] == ["provider_failed", "succeeded"]


def test_the_agent_sees_every_failure_of_a_turn_before_the_run_can_pause(tmp_path: Path) -> None:
    down = ProviderError("exhausted", "ncbi_down")
    keys = ("a", "b", "c")
    burst = ModelResponse(
        parts=[ToolCallPart(tool_name="lookup", args={"key": key}) for key in keys]
    )
    model, _ = _scripted([burst, _call("lookup", key="backup"), _final("ok")])
    agent, executed = _agent(model, results=dict.fromkeys(keys, down))

    assert isinstance(_run(agent, _store(tmp_path)), AgentCompleted)
    assert sorted(executed) == ["a", "b", "backup", "c"]

    stubborn, _ = _scripted([burst] * 3)
    agent, executed = _agent(stubborn, results=dict.fromkeys(keys, down))
    outcome = _run(agent, _store(tmp_path / "stubborn"))
    assert isinstance(outcome, Paused) and "ncbi_down" in outcome.reason
    assert len(executed) == 9
