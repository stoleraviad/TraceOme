"""Unit tests for built-in Pydantic AI Nebius model factory."""

from __future__ import annotations

import httpx
import pytest
from pydantic import SecretStr, ValidationError
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from traceome.adapters.llm import build_nebius_model
from traceome.agents.outcomes import StuckReport
from traceome.domain.contracts import ONE_LINE_PATTERN, TEXT_PATTERN
from traceome.domain.faults import ProviderError
from traceome.settings import Settings
from traceome.workflows.evidence import (
    InvestigationSummaryOutput,
)
from traceome.workflows.reporting.models import ReportExplanationOutput


def test_build_nebius_model_uses_settings_defaults_and_hides_secret() -> None:
    settings = Settings(
        nebius_api_key=SecretStr("super-secret-key-123"),
        default_model_name="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B",
        default_model_temperature=0.1,
        default_model_max_tokens=4096,
        default_model_timeout_seconds=45.0,
    )
    assert "super-secret-key-123" not in repr(settings)

    model = build_nebius_model(settings)
    assert model.model_name == "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B"
    assert model.base_url.rstrip("/") == "https://api.tokenfactory.us-north1.nebius.com/v1"
    assert model.settings == {
        "temperature": 0.1,
        "max_tokens": 4096,
        "timeout": httpx.Timeout(45.0, connect=5.0),
    }
    # OpenAI SDK retries are off so FailurePolicy owns retries
    assert model.client.max_retries == 0


def test_build_nebius_model_refuses_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "hidden-raw-env-key")
    settings = Settings(nebius_api_key=None)

    with pytest.raises(ProviderError) as exc_info:
        build_nebius_model(settings)
    assert exc_info.value.fault_class == "rejected"
    assert "nebius_api_key" in exc_info.value.detail


def test_nebius_can_constrain_the_writer_and_its_voluntary_stop_together() -> None:
    model = build_nebius_model(Settings(nebius_api_key=SecretStr("offline")))
    tools = [
        ToolDefinition(
            name=cls.__name__, parameters_json_schema=cls.model_json_schema(), kind="output"
        )
        for cls in (StuckReport, ReportExplanationOutput)
    ]
    _, request = model.prepare_request(
        None, ModelRequestParameters(output_mode="tool", output_tools=tools)
    )
    stop, writer = (tool.parameters_json_schema["properties"] for tool in request.output_tools)
    for name in ("found_so_far", "blocker"):
        assert stop[name]["pattern"] == TEXT_PATTERN
        assert "minLength" not in stop[name]
    highlights = writer["highlights"]
    assert highlights["maxItems"] == 5
    assert highlights["items"]["pattern"] == ONE_LINE_PATTERN
    assert "minLength" not in highlights["items"]
    assert StuckReport.model_json_schema()["properties"]["blocker"]["minLength"] == 1


def test_item_reply_wire_accepts_only_evidence_selections() -> None:
    model = build_nebius_model(Settings(nebius_api_key=SecretStr("offline")))
    output = ToolDefinition(
        name="final_result",
        parameters_json_schema=InvestigationSummaryOutput.model_json_schema(),
        kind="output",
    )
    _, request = model.prepare_request(
        None, ModelRequestParameters(output_mode="tool", output_tools=[output])
    )
    schema = request.output_tools[0].parameters_json_schema
    props = schema["$defs"]["EvidenceReply"]["properties"]
    assert set(props) == {"target_id", "parts", "resolution"}
    assert props["target_id"]["pattern"] == ONE_LINE_PATTERN
    with pytest.raises(ValidationError, match="extra_forbidden"):
        InvestigationSummaryOutput.model_validate(
            {"summary": [], "replies": [{"target_id": "T-0001", "text": "invented"}]}
        )
