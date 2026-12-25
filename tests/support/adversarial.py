"""Adversarial FunctionModel turns with a deterministic fallback per role."""

from collections.abc import Callable
from typing import Any, Literal

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

Behaviour = Literal["repeat_tool", "invent_id", "off_vocab", "never_finish", "skip_items"]
Role = Literal["paper_reader", "reference_planner", "investigation_agent", "report_explainer"]
ModelFn = Callable[[list[ModelMessage], AgentInfo], ModelResponse]

INVENTED_ID = "INVENTED-4242"
INVENTED_ACCESSION = "GCF_424242424.1"
OFF_VOCAB_SECTION = "vibes_based_grouping"
PAPER_TEXT = "Results: the BRCA1 variant chr17:43094464 G>A was found in the proband."

_ROLE_MARKER_TOOLS: dict[str, Role] = {
    "read_paper_window": "paper_reader",
    "describe_assembly": "reference_planner",
    "group_rows_by_filter": "investigation_agent",
}


def role_of(info: AgentInfo) -> Role:
    """Name the agent role from the tools it offers (the explainer has none)."""
    names = {tool.name for tool in info.function_tools}
    for marker, role in _ROLE_MARKER_TOOLS.items():
        if marker in names:
            return role
    return "report_explainer"


def _call(tool: str, args: dict[str, Any]) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name=tool, args=args)])


def _turns(messages: list[ModelMessage]) -> int:
    return sum(1 for m in messages if isinstance(m, ModelResponse))


_REPEAT_CALL: dict[Role, tuple[str, dict[str, Any]]] = {
    "paper_reader": ("read_paper_window", {"paper_index": 0, "start_char": 0}),
    "reference_planner": ("describe_assembly", {"accession": "GCF_000001405.40"}),
    "investigation_agent": ("query_table", {"status": "variant_present"}),
}


def _paper_output(**target: Any) -> dict[str, Any]:
    row = {
        "label": "BRCA1",
        "gene": "BRCA1",
        "quote": "BRCA1 variant chr17:43094464 G>A",
        "paper_index": 0,
        "stated_assembly": "GRCh38",
        "contig": "chr17",
        "position": 43094464,
        "ref": "G",
        "alt": "A",
    }
    return {"targets": [{**row, **target}], "rationale": "Adversarial paper reading."}


def _misbehave(behaviour: Behaviour, role: Role, messages: list[ModelMessage], out: str) -> Any:
    """One adversarial turn, or ``None`` to defer to the well-behaved fallback."""
    if behaviour == "repeat_tool":
        tool, args = _REPEAT_CALL[role]
        return _call(tool, args)
    if behaviour == "never_finish":
        return ModelResponse(parts=[TextPart(content="Still thinking; not done yet.")])
    if behaviour == "invent_id":
        if role == "paper_reader":
            return _call(out, _paper_output(label=INVENTED_ID, quote=f"{INVENTED_ID} G>A"))
        if role == "reference_planner":
            choice = {"accession": INVENTED_ACCESSION, "rationale": "An assembly I made up."}
            return _call(out, choice)
        if role == "investigation_agent":
            if _turns(messages) == 0:
                reason = "Invented row."
                return _call(
                    "flag_for_researcher_review", {"target_ids": [INVENTED_ID], "reason": reason}
                )
            return None
        return _call(out, {"highlights": ["{" + INVENTED_ID + ".observation}"]})
    if behaviour == "off_vocab":
        if role == "investigation_agent":
            if _turns(messages) == 0:
                args = {"section": OFF_VOCAB_SECTION}
                return _call("group_rows_by_filter", {**args, "status": "variant_present"})
            return None
        return _call(out, {"highlights": ["{finding." + OFF_VOCAB_SECTION + "}"]})
    return _call(out, {"summary": []})


def adversarial_model(behaviour: Behaviour, role: Role, fallback: FunctionModel) -> FunctionModel:
    """A stage model whose ``role`` turns misbehave and whose other turns use ``fallback``."""
    fallback_fn = fallback.function
    assert fallback_fn is not None

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if role_of(info) == role:
            turn = _misbehave(behaviour, role, messages, info.output_tools[0].name)
            if turn is not None:
                return turn
        return fallback_fn(messages, info)  # type: ignore[return-value]

    return FunctionModel(fn)


CASES: tuple[tuple[Behaviour, Role], ...] = (
    ("repeat_tool", "paper_reader"),
    ("repeat_tool", "reference_planner"),
    ("repeat_tool", "investigation_agent"),
    ("invent_id", "paper_reader"),
    ("invent_id", "reference_planner"),
    ("invent_id", "investigation_agent"),
    ("invent_id", "report_explainer"),
    ("off_vocab", "investigation_agent"),
    ("off_vocab", "report_explainer"),
    ("never_finish", "paper_reader"),
    ("never_finish", "reference_planner"),
    ("never_finish", "investigation_agent"),
    ("never_finish", "report_explainer"),
    ("skip_items", "investigation_agent"),
)
"""Every behaviour a role can express. Left out: ``repeat_tool`` for the tool-less explainer;
``off_vocab`` / ``skip_items`` for the planner (``ReferenceChoice`` has no vocabulary field or
item list) and the paper reader (no bounded field; a skipped paper target is invisible).
``skip_items`` for the explainer: since ADR 0007 its only items are exception notes, this run has
no exception rows, and a skipped exception is proven in ``test_workflows_reporting``."""
