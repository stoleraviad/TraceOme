"""Researcher-facing Journey activity, independent of storage and agent execution."""

from pydantic import Field, StrictBool, StrictInt

from traceome.domain.contracts import (
    JsonTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.vocab import FeedLevel, FeedPhase, ReviewKind, RunMode, RunState

GATE_LABELS: dict[ReviewKind, str] = {
    "gate1": "Gate 1",
    "gate2": "Gate 2",
    "gate3": "Gate 3",
    "execution": "Stage 2 review",
    "agent_work": "agent review",
    "amendment_validation": "amendment check",
    "fault": "fault review",
}

_DECISION_FACT_TYPES: frozenset[str] = frozenset({"ReferenceSelected", "PaperTargetsExtracted"})


class FeedItem(StrictFrozenContract):
    """One feed line for one Journey event (deterministic; no timestamps are invented)."""

    seq: StrictInt = Field(ge=1)
    changed_at: StrictInt | None = Field(default=None, ge=1, exclude_if=lambda v: v is None)
    event_id: Uuid
    event_type: OneLine
    occurred_at: OneLine
    phase: FeedPhase
    level: FeedLevel
    title: OneLine
    details: OneLineTuple = ()
    needs_you: StrictBool = False
    you: StrictBool = False
    review_kind: ReviewKind | None = None
    supersedes_event_id: Uuid | None = None
    superseded_by_event_id: Uuid | None = None
    stale_reason: OneLine | None = None

    @property
    def change_seq(self) -> int:
        """Cursor of the latest decision or supersession, independent of display order."""
        return self.changed_at or self.seq


class JourneyFeed(StrictFrozenContract):
    """The full feed of one Journey, in Journey order."""

    items: JsonTuple[FeedItem] = ()

    def at_levels(self, *levels: FeedLevel) -> tuple[FeedItem, ...]:
        """Return the items whose level is one of ``levels`` (a view filter)."""
        wanted = set(levels)
        return tuple(item for item in self.items if item.level in wanted)

    @property
    def key_items(self) -> tuple[FeedItem, ...]:
        """Milestones and decisions."""
        return self.at_levels("key")

    @property
    def decision_flow(self) -> tuple[FeedItem, ...]:
        """The report also includes facts that explain the planning decisions."""
        return tuple(
            item
            for item in self.items
            if item.level == "key" or item.event_type in _DECISION_FACT_TYPES
        )

    @property
    def needs_you(self) -> tuple[FeedItem, ...]:
        """Reviews still waiting for the researcher."""
        return tuple(item for item in self.items if item.needs_you)


def agent_note_line(role: str, text: str) -> str:
    """Attribute the words of an agent to its note."""
    return f"Agent note ({role}): {' '.join(text.split())}"


class ProjectedRunSummary(StrictFrozenContract):
    """Recorded request and state at one Journey revision."""

    run_id: Uuid
    sample_id: OneLine
    research_question: Text
    parent_run_id: Uuid | None = None
    mode: RunMode
    state: RunState
    created_at: OneLine
    updated_at: OneLine
