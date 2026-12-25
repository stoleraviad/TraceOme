"""Unit tests for switchable dev observability (JSONL/Logfire/OTLP) & Journey retry metadata."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Literal

import pytest
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traceome.agents.loop_agent import build_loop_agent
from traceome.agents.loop_policy import LoopOverride, LoopPolicy
from traceome.agents.prompts import PromptSpec
from traceome.agents.runtime import run_agent_loop
from traceome.engine.store import LocalFileStore
from traceome.observability import (
    ObservabilityHandle,
    configure_observability,
    reset_observability,
    traced_span,
)
from traceome.settings import Settings

JOURNEY_ID = "11111111-1111-4111-8111-111111111111"


def test_observability_jsonl_backend_emits_timing_cpu_ram_and_coerces_attrs(
    tmp_path: Path,
) -> None:
    spans_file = tmp_path / "telemetry" / "spans.jsonl"
    try:
        noop = configure_observability(Settings(_env_file=None, observability_backend="none"))  # type: ignore[call-arg]
        assert noop.backend == "none"
        with traced_span("traceome.should_not_emit", items=1):
            pass
        assert not spans_file.exists()

        handle = configure_observability(
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                observability_backend="jsonl",
                observability_service_name="traceome-test",
                observability_jsonl_path=spans_file,
            )
        )
        assert handle.backend == "jsonl"
        assert handle.jsonl_path == spans_file

        run_dir = tmp_path / "run"
        store = LocalFileStore(run_dir, journey_id=JOURNEY_ID)
        store.append("RunRequested", {"sample_id": "S1"})

        with traced_span(
            "traceome.run.advance",
            items=49,
            omitted=None,
            path_obj=tmp_path,
            **{"gen_ai.usage.input_tokens": 1200},
        ):
            _ = LocalFileStore(run_dir)

        handle.flush()
    finally:
        reset_observability()

    lines = [json.loads(line) for line in spans_file.read_text(encoding="utf-8").splitlines()]
    names = {rec["name"] for rec in lines}
    assert "traceome.run.advance" in names
    assert "traceome.engine.load_journey" in names

    work_span = next(rec for rec in lines if rec["name"] == "traceome.run.advance")
    attrs = work_span["attributes"]
    assert attrs["items"] == 49
    assert "omitted" not in attrs
    assert "path_obj" not in attrs
    assert attrs["gen_ai.usage.input_tokens"] == 1200
    assert 0 < work_span["start_unix_ns"] <= work_span["end_unix_ns"]
    for metric_key in (
        "traceome.wall_ms",
        "traceome.cpu_ms",
        "traceome.rss_start_mib",
        "traceome.rss_end_mib",
        "traceome.rss_delta_mib",
        "traceome.peak_rss_mib",
    ):
        assert isinstance(attrs[metric_key], (int, float))


@pytest.mark.parametrize("backend", ["jsonl", "otlp"])
def test_set_error_marks_a_handled_failure_on_every_span_path(
    tmp_path: Path, backend: Literal["jsonl", "otlp"]
) -> None:
    spans_file = tmp_path / "spans.jsonl"
    handle = configure_observability(
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            observability_backend=backend,
            otlp_endpoint="http://127.0.0.1:1/v1/traces",
            observability_jsonl_path=spans_file,
        )
    )
    try:
        with traced_span("traceome.execution.job") as failed:
            failed.set_error("the worker image could not be pulled")
        with traced_span("traceome.stage.planning"):
            pass
    finally:
        handle.flush()
        reset_observability()

    spans = {r["name"]: r for r in map(json.loads, spans_file.read_text().splitlines())}
    assert spans["traceome.execution.job"]["status"] == "ERROR"
    assert spans["traceome.execution.job"]["status_description"] == (
        "the worker image could not be pulled"
    )
    assert spans["traceome.stage.planning"]["status"] != "ERROR"


@pytest.mark.parametrize(
    "reason",
    [
        pytest.param("whole-genome FASTA required, not chrV", id="ordinary"),
        pytest.param("x" * 229 + " retry with all fields", id="space-at-cutoff"),
    ],
)
def test_agent_runtime_records_tool_request_number_and_model_retry_reasons(
    tmp_path: Path, reason: str
) -> None:
    store = LocalFileStore(tmp_path / "agent_run", journey_id=JOURNEY_ID)
    agent = build_loop_agent(
        loop=LoopPolicy(roles={"retry_demo": LoopOverride(output_retries=2)}).for_role(
            "retry_demo"
        ),
        deps_type=type(None),
        output_type=str,
    )

    @agent.agent.tool_plain
    def ping(val: str) -> str:
        return f"pong:{val}"

    @agent.result_validator
    def reject_bad(ctx: object, output: str) -> str:
        if output == "bad":
            raise ModelRetry(reason)
        return output

    step = {"n": 0}

    def fake_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("ping", {"val": "hi"})])
        if step["n"] == 2:
            return ModelResponse(parts=[ToolCallPart("final_result", {"response": "bad"})])
        return ModelResponse(parts=[ToolCallPart("final_result", {"response": "good"})])

    prompt = PromptSpec(
        role="retry_demo",
        template_sha256="a" * 64,
        rendered_sha256="b" * 64,
        rendered_text="demo prompt",
    )
    asyncio.run(
        run_agent_loop(
            agent,
            prompt=prompt,
            user_prompt="go",
            deps=None,
            journey=store,
            model=FunctionModel(fake_model),
        )
    )

    tool_evs = [ev for ev in store.events() if ev.event_type == "ToolCallRecorded"]
    assert len(tool_evs) == 1
    assert tool_evs[0].payload["request_number"] == 1

    turn_evs = [ev for ev in store.events() if ev.event_type == "ModelTurnRecorded"]
    assert len(turn_evs) == 3
    assert turn_evs[0].payload["retry_reasons"] == []
    assert turn_evs[1].payload["retry_reasons"] == []
    retry_reasons = turn_evs[2].payload["retry_reasons"]
    assert isinstance(retry_reasons, list) and len(retry_reasons) == 1
    recorded = str(retry_reasons[0])
    assert reason[:24] in recorded
    assert recorded == recorded.strip() and len(recorded) <= 240
    finish = next(e for e in store.events() if e.event_type == "AgentRunFinished")
    assert finish.payload["outcome"] == "completed"
    usage = finish.payload["usage"]
    assert isinstance(usage, dict)
    assert usage["requests"] == step["n"] == len(turn_evs)


def test_failed_flush_reports_the_backend_without_exporter_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def offline() -> None:
        raise OSError("private endpoint")

    for flush in (offline, lambda: False):
        caplog.clear()
        ObservabilityHandle(backend="otlp", service_name="test", _flusher=flush).flush()
        assert "Could not flush telemetry to otlp" in caplog.text
        assert "private endpoint" not in caplog.text


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_unwritable_optional_sink_cannot_reverse_a_commit_or_hide_an_exception(
    tmp_path: Path, backend: str, caplog: pytest.LogCaptureFixture
) -> None:
    from traceome.engine.cas import LocalCasArtifactStore
    from traceome.engine.sqlite_store import SqliteDatabase, SqliteJourneyStore

    db = SqliteDatabase(tmp_path / "run.db")
    cas = LocalCasArtifactStore(tmp_path / "artifacts")

    def open_store():
        return (
            LocalFileStore(tmp_path / "run", journey_id=JOURNEY_ID)
            if backend == "file"
            else SqliteJourneyStore(db, cas, journey_id=JOURNEY_ID)
        )

    try:
        store = open_store()
        configure_observability(
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                observability_backend="jsonl",
                observability_jsonl_path=tmp_path,
            )
        )
        with pytest.raises(ValueError, match="original"), traced_span("traceome.stage.planning"):
            store.append("RunRequested", {"sample_id": "public"})
            raise ValueError("original")
        assert [e.event_type for e in open_store().events()] == ["RunRequested"]
        assert "telemetry" in caplog.text and str(tmp_path) not in caplog.text
    finally:
        reset_observability()
        db.close()


def test_instrumentation_never_captures_http_or_exception_contents_after_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    logfire = pytest.importorskip("logfire")
    original = logfire.configure

    def offline(**kwargs: object):
        return original(**{**kwargs, "send_to_logfire": False, "token": None})

    monkeypatch.setattr(logfire, "configure", offline)
    output = tmp_path / "safe.jsonl"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        observability_backend="logfire",
        observability_system_metrics=False,
        observability_jsonl_path=output,
    )
    secret = "SYNTHETIC_MARKER_477"
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
        handle = configure_observability(settings)
        try:
            with (
                pytest.raises(RuntimeError),
                traced_span(
                    "traceome.stage.reporting",
                    **{
                        "prompt": secret,
                        "http.url": secret,
                        "s3.object": secret,
                        "job.state_code": secret,
                    },
                ),
            ):
                client.get(
                    f"https://example.invalid/{secret}?key={secret}",
                    headers={"X-Api-Key": secret},
                )
                raise RuntimeError(secret)
            handle.flush()
        finally:
            reset_observability()
        text = output.read_text()
        assert secret not in text
        assert [r["name"] for r in map(json.loads, text.splitlines())] == [
            "traceome.stage.reporting"
        ]
        client.get("https://example.invalid/after-reset")
        with traced_span("traceome.stage.planning"):
            pass
        assert output.read_text() == text
