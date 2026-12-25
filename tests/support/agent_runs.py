"""Small complete event examples for tests of agent history without a model."""

from pydantic import JsonValue

from traceome.domain.agent import AgentUsageSummary, DigestLine
from traceome.domain.agent_records import AgentRunStartedPayload, ModelTurnRecordedPayload
from traceome.domain.vocab import AgentStage


def start_data(
    role: str,
    *,
    stage: AgentStage = "planning",
    continued_from: str | None = None,
    instruction: str | None = None,
) -> dict[str, JsonValue]:
    return AgentRunStartedPayload(
        role=role,
        stage=stage,
        prompt_template_sha256="a" * 64,
        prompt_rendered_sha256="b" * 64,
        request_limit=100,
        tool_calls_limit=200,
        progress="result",
        ask_researcher=True,
        continue_count=int(continued_from is not None),
        chain=(continued_from,) if continued_from else (),
        continued_from=continued_from,
        instruction=instruction,
    ).model_dump(mode="json", exclude_none=True)


def turn_data(
    role: str,
    run_id: str,
    request: int = 1,
    tokens: tuple[int, int] = (0, 0),
    *,
    tools: tuple[str, ...] = (),
) -> dict[str, JsonValue]:
    return ModelTurnRecordedPayload(
        role=role,
        run_event_id=run_id,
        request_number=request,
        model_name="test",
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        reasoning_tokens=0,
        finish_reason="stop",
        tool_call_names=tools,
        retry_reasons=(),
        has_text=True,
    ).model_dump(mode="json")


def finish_data(
    role: str,
    run_id: str,
    *,
    continued: int = 0,
    usage: AgentUsageSummary | None = None,
    digest: tuple[DigestLine, ...] = (),
    pause_reason: str | None = None,
    asked: bool = False,
    stage: AgentStage = "planning",
) -> dict[str, JsonValue]:
    base: dict[str, JsonValue] = {
        "role": role,
        "run_event_id": run_id,
        "continue_count": continued,
        "usage": (usage or AgentUsageSummary()).model_dump(mode="json"),
    }
    if pause_reason is None:
        return {**base, "outcome": "completed"}
    if not asked:
        return {
            **base,
            "outcome": "paused_for_review",
            "transcript": [],
            "pause": {
                **base,
                "stage": stage,
                "cause": "stuck",
                "journey_digest": [line.model_dump(mode="json") for line in digest],
                "reason": pause_reason,
            },
        }
    return {
        **base,
        "outcome": "paused_for_review",
        "transcript": [],
        "deferred_call_ids": ["ask1"],
        "pause": {
            **base,
            "stage": stage,
            "cause": "question",
            "journey_digest": [line.model_dump(mode="json") for line in digest],
            "reason": pause_reason,
            "question": {
                "found_so_far": "Two assemblies.",
                "conflict": "Paper says hg19.",
                "question": "Use GRCh38 or hg19?",
            },
            "agent_notes": [
                {"role": role, "text": "Question: Use GRCh38 or hg19?", "run_event_id": run_id}
            ],
        },
    }
