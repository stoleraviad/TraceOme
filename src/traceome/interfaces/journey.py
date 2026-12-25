"""Read-only Journey snapshots for inspecting a run at a particular event."""

from typing import Literal, Self

from pydantic import Field, StrictInt, model_validator

from traceome.domain.activity import FeedItem, JourneyFeed
from traceome.domain.brief import AgentBriefLog
from traceome.domain.contracts import (
    JsonTuple,
    OneLine,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.faults import Fault
from traceome.domain.handoffs import ApprovedExecutionPlan, RunRequest, VerifiedExecutionOutputs
from traceome.domain.item_trace import ItemTrace
from traceome.domain.provenance import AgentNoteTuple
from traceome.domain.publication import ReportEntryPage
from traceome.domain.report import RunPath
from traceome.domain.review import ReviewReceipt
from traceome.domain.review_subjects import Gate1Subject, ReviewedPublication
from traceome.domain.vocab import ReviewKind, RunMode, RunState, StageName

type JourneyExpansion = StageName | Literal["current"]


def event_stage(event: FeedItem) -> StageName:
    return "planning" if event.phase == "request" else event.phase


JOURNEY_PAGE_SIZE = 10


class JourneyReview(StrictFrozenContract):
    request_event_id: Uuid
    kind: ReviewKind
    stage: StageName
    reason: Text
    agent_notes: AgentNoteTuple
    receipt: ReviewReceipt | None


class JourneyView(StrictFrozenContract):
    """One prefix. The only information from beyond it is the available replay length."""

    request: RunRequest
    mode: RunMode | None
    bucket: OneLine | None
    state: RunState
    stop: Fault | None
    available: StrictInt = Field(ge=1)
    feed: JourneyFeed
    path: RunPath
    reviews: JsonTuple[JourneyReview]
    pending_event_id: Uuid | None
    proposal: Gate1Subject | None
    plan: ApprovedExecutionPlan | None
    outputs: VerifiedExecutionOutputs | None
    retained: StrictInt | None = Field(ge=0)
    removed: StrictInt | None = Field(ge=0)
    report: ReviewedPublication | None
    briefs: AgentBriefLog | None
    trace: ItemTrace | None = None
    entries: ReportEntryPage | None = None

    @property
    def current(self) -> StageName:
        return next(
            (n for n in self.path if n.status in ("active", "paused", "stopped")), self.path[-1]
        ).stage

    def expanded_stage(
        self, expand: JourneyExpansion | None, focus: str | None
    ) -> StageName | None:
        if expand != "current":
            return expand
        if focus:
            return next((event_stage(i) for i in self.feed.items if i.event_id == focus), None)
        return self.current

    @property
    def through(self) -> int:
        return len(self.feed.items)

    @property
    def pending(self) -> JourneyReview | None:
        return next((r for r in self.reviews if r.request_event_id == self.pending_event_id), None)

    @property
    def anchor(self) -> str | None:
        if self.state == "completed" and self.report:
            return self.report.report_id
        return self.pending_event_id

    @property
    def trace_available(self) -> bool:
        pending = self.pending
        return bool(
            self.anchor
            and (
                self.report
                or (
                    pending
                    and pending.stage == "investigation"
                    and pending.kind in ("gate2", "agent_work")
                )
            )
        )

    @model_validator(mode="after")
    def _same_window(self) -> Self:
        if not 1 <= self.through <= self.available or any(
            item.seq != seq for seq, item in enumerate(self.feed.items, start=1)
        ):
            raise ValueError("Expected a contiguous Journey prefix")
        if (self.state == "paused") != (self.pending is not None):
            raise ValueError("The pending review disagrees with this prefix")
        if self.briefs and (
            self.briefs.run_id != self.request.run_id
            or self.briefs.event_count != self.through
            or self.briefs.through.source_event_id != self.feed.items[-1].event_id
        ):
            raise ValueError("Agent context belongs to a different Journey prefix")
        if self.trace and (
            not self.trace_available
            or self.entries
            or self.trace.run_id != self.request.run_id
            or self.trace.event_count != self.through
            or self.trace.through.source_event_id != self.feed.items[-1].event_id
            or self.trace.anchor_id != self.anchor
            or (self.report and self.trace.basis_digest != self.report.basis_digest)
        ):
            raise ValueError("Item history belongs to a different Journey prefix")
        if self.entries and (
            not self.report
            or self.entries.run_id != self.request.run_id
            or self.entries.anchor_id != self.anchor
            or self.entries.report_id != self.report.report_id
            or self.entries.basis_digest != self.report.basis_digest
            or (self.entries.scope == "published") != (self.state == "completed")
            or self.entries.frozen.seq > self.through
            or self.entries.frozen.event.source_event_id
            != self.feed.items[self.entries.frozen.seq - 1].event_id
        ):
            raise ValueError("Report entries belong to a different Journey prefix")
        return self
