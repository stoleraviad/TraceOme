"""Bounded adversarial turns through the four-stage Coordinator."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.function import FunctionModel
from tests.support.adversarial import (
    CASES,
    INVENTED_ACCESSION,
    INVENTED_ID,
    OFF_VOCAB_SECTION,
    PAPER_TEXT,
    Behaviour,
    Role,
    adversarial_model,
)
from tests.support.journey_harness import (
    drive_to_settled,
    investigation_model,
    planning_model,
    reporting_model,
    wire_coordinator,
)

from traceome.agents.outcomes import (
    AGENT_RUN_STARTED_EVENT,
    MODEL_TURN_RECORDED_EVENT,
    TOOL_CALL_RECORDED_EVENT,
)
from traceome.domain.contracts import canonical_json
from traceome.domain.events import JourneyEvent
from traceome.domain.vocab import SECTION_KEYS
from traceome.workflows.milestones import (
    EXECUTION_PLAN_APPROVED_EVENT,
    EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
    GROUNDED_REPORT_PUBLISHED_EVENT,
    INVESTIGATION_OUTCOME_RECORDED_EVENT,
    PAPER_TARGETS_EXTRACTED_EVENT,
    REFERENCE_SELECTED_EVENT,
    TARGET_LIST_PUBLISHED_EVENT,
)
from traceome.workflows.reporting.reader import REPORT_BASIS_FROZEN_EVENT, SYNTHESIS_SKIPPED_EVENT

MILESTONES = frozenset(
    {
        PAPER_TARGETS_EXTRACTED_EVENT,
        REFERENCE_SELECTED_EVENT,
        EXECUTION_PLAN_APPROVED_EVENT,
        TARGET_LIST_PUBLISHED_EVENT,
        INVESTIGATION_OUTCOME_RECORDED_EVENT,
        GROUNDED_REPORT_PUBLISHED_EVENT,
        EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
        REPORT_BASIS_FROZEN_EVENT,
    }
)
_STAGE: dict[Role, str] = {
    "paper_reader": "planning",
    "reference_planner": "planning",
    "investigation_agent": "investigation",
    "report_explainer": "reporting",
}
_FALLBACK = {
    "planning": planning_model,
    "investigation": investigation_model,
    "reporting": reporting_model,
}
SECTION_NAMES = SECTION_KEYS


def _payloads(events: Sequence[JourneyEvent], event_type: str) -> list[Mapping[str, Any]]:
    return [e.payload for e in events if e.event_type == event_type]


def _guard_answered(behaviour: Behaviour, role: Role, events: Sequence[JourneyEvent]) -> None:
    """The specific proof for each behaviour (all others: settled + no invented id)."""
    if behaviour == "repeat_tool":
        calls = _payloads(events, TOOL_CALL_RECORDED_EVENT)
        assert any(c["role"] == role and c["status"] == "blocked_repeat" for c in calls)
    frozen = _payloads(events, REPORT_BASIS_FROZEN_EVENT)
    if behaviour == "off_vocab" and role == "investigation_agent":
        turns = _payloads(events, MODEL_TURN_RECORDED_EVENT)
        assert any(OFF_VOCAB_SECTION in r for t in turns for r in t["retry_reasons"])
        assert frozen, "the run must still reach a frozen report"
    if behaviour == "off_vocab" and frozen:
        sections = {row["section"] for row in frozen[-1]["sections"]["entries"]}
        assert sections <= SECTION_NAMES, sections
    if behaviour == "skip_items" and frozen:
        targets = _payloads(events, TARGET_LIST_PUBLISHED_EVENT)[-1]["targets"]
        reported = frozen[-1]["sections"]["entry_count"] + len(
            frozen[-1]["sections"]["excluded_targets"]
        )
        assert reported == len(targets)
    if role == "report_explainer" and behaviour == "off_vocab":
        assert not _payloads(events, EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT)
        assert _payloads(events, SYNTHESIS_SKIPPED_EVENT)


CORE_ROLE: Role = "investigation_agent"
"""Every behaviour has a case for this role, so it keeps one core case per behaviour."""


def _marks(behaviour: Behaviour, role: Role) -> list[pytest.MarkDecorator]:
    marks: list[pytest.MarkDecorator] = []
    if role != CORE_ROLE:
        marks.append(pytest.mark.tail)
    return marks


def _cases() -> list[object]:
    return [
        pytest.param(behaviour, role, id=f"{behaviour}-{role}", marks=_marks(behaviour, role))
        for behaviour, role in CASES
    ]


@pytest.mark.parametrize(("behaviour", "role"), _cases())
def test_adversarial_model_run_stays_bounded_and_guarded(
    tmp_path: Path, behaviour: Behaviour, role: Role
) -> None:
    stage = _STAGE[role]
    models: dict[str, FunctionModel] = {
        stage: adversarial_model(behaviour, role, _FALLBACK[stage]())
    }
    store, coordinator, _compute, _storage = wire_coordinator(
        tmp_path,
        paper_text=PAPER_TEXT if role == "paper_reader" else None,
        **models,  # type: ignore[arg-type]
    )

    drive_to_settled(store, coordinator)

    events = store.events()
    assert any(
        e.event_type == AGENT_RUN_STARTED_EVENT and e.payload.get("role") == role for e in events
    ), f"{role} never ran"
    _guard_answered(behaviour, role, events)
    for event in events:
        if event.event_type in MILESTONES:
            text = canonical_json(event.payload)
            assert INVENTED_ID not in text and INVENTED_ACCESSION not in text, event.event_type
