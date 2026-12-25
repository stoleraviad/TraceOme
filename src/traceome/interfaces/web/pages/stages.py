"""Navigation over the server's four-stage projection. Viewing never advances a run."""

from dataclasses import dataclass, field
from typing import Literal

from pydantic import Field, model_validator
from starlette.datastructures import QueryParams

from traceome.domain.activity import GATE_LABELS, FeedItem
from traceome.domain.contracts import Digest, FrozenContract, Uuid
from traceome.domain.report import RunPathStage
from traceome.domain.vocab import FeedLevel, StageName
from traceome.interfaces.api.models import ReportEntryParams
from traceome.interfaces.journey import JourneyView, event_stage
from traceome.interfaces.web.client import ApiError
from traceome.interfaces.web.pages.rendering import PageLink
from traceome.interfaces.web.view_models import filter_feed_items

_TOPIC_TYPES = {
    "Request and inputs": ("RunRequested", "RunConfigured", "InputsInspected"),
    "Paper review": ("PaperTextExtracted", "PaperTargetsExtracted"),
    "Reference selection": ("ReferenceSelected", "ExecutionProposalCompiled"),
    "Approved plan": ("ExecutionPlanApproved", "TargetListPublished"),
    "Preparation": ("ExecutionPreflightVerified", "FastqInputsStaged", "PreparedReferenceReused"),
    "Jobs": ("ExecutionJobRequested", "ExecutionJobSubmitted", "ExecutionJobObserved"),
    "Verified outputs": ("ExecutionOutputsVerified",),
    "Claims and checks": ("GvcfIndexDownloaded", "ClaimRecorded", "CheckBatchRan"),
    "Findings": ("GvcfObservationTableBuilt", "InvestigationDraftBuilt"),
    "Selection": ("Gate2NotRequired", "InvestigationOutcomeRecorded"),
    "Report basis": ("ReportBasisFrozen",),
    "Explanation": ("ExplanatorySynthesisDrafted", "ExplanatorySynthesisSkipped"),
    "Publication": ("GroundedReportPublished", "ExplanatorySynthesisPublished"),
    "Agent activity": (
        "AgentRunStarted",
        "AgentRunFinished",
        "ModelTurnRecorded",
        "ToolCallRecorded",
        "ModelRetryScheduled",
    ),
    "Review decisions": ("ReviewRequested", "ReviewDecisionRecorded"),
    "Interruptions": ("RunStopped", "SourceDrifted"),
}
TOPICS = {kind: label for label, kinds in _TOPIC_TYPES.items() for kind in kinds}
LEVELS: dict[FeedLevel, str] = {"key": "Key", "step": "Step", "quiet": "Quiet", "noise": "Other"}
_FILTER_KEYS = {"filtering", "q", "reviews", *LEVELS}


class Selection(FrozenContract):
    """Temporary view state. Keep report parameters in the existing validated query type."""

    stage: StageName | None = None
    event: Uuid | None = None
    at: int | None = Field(default=None, ge=1)
    play: Literal["1"] | None = None
    tab: Literal["changes", "approved", "current", "renumbered"] | None = None
    item: Digest | None = None
    anchor: Uuid | None = None
    start: int = Field(default=0, ge=0)
    find: str = Field(default="", max_length=256)
    q: str = Field(default="", max_length=256)
    filtering: Literal["1"] | None = None
    reviews: Literal["1"] | None = None
    key: Literal["1"] | None = None
    step: Literal["1"] | None = None
    quiet: Literal["1"] | None = None
    noise: Literal["1"] | None = None
    report: ReportEntryParams | None = None

    @classmethod
    def parse(cls, query: QueryParams) -> "Selection":
        if len(query) != len(query.multi_items()) or "report" in query:
            raise ApiError(400, "invalid_selection", "Invalid or duplicate field.")
        raw: dict[str, object] = dict(query)
        filters = {key: raw.pop(key) for key in ReportEntryParams.model_fields if key in raw}
        if filters:
            raw["report"] = ReportEntryParams.model_validate(filters)
        return cls.model_validate(raw)

    @model_validator(mode="after")
    def _coherent(self) -> "Selection":
        if self.report and self.stage != "reporting":
            raise ValueError("Choose a report before filtering it")
        if (self.anchor or self.tab or self.item) and self.stage != "investigation":
            raise ValueError("Item links require the investigation")
        if self.item and not self.anchor:
            raise ValueError("Item links need an exact review or publication")
        if self.play and self.at is None:
            raise ValueError("Playback needs an event")
        return self

    @property
    def levels(self) -> set[FeedLevel]:
        return {key for key in LEVELS if not self.filtering or getattr(self, key)}

    @property
    def filtered(self) -> bool:
        return bool(self.reviews or self.q or len(self.levels) != len(LEVELS))

    def fields(self, *, drop: set[str] | None = None) -> dict[str, object]:
        result = self.model_dump(exclude_defaults=True, exclude={"play", "report", *(drop or ())})
        if self.report:
            result.update(self.report.model_dump(exclude_defaults=True))
        return result


@dataclass(frozen=True)
class Navigation:
    run: str
    selection: Selection

    @property
    def base(self) -> str:
        return f"/workspace/{self.run}"

    def url(self, **values: object) -> PageLink:
        return PageLink.to(self.base, **values)

    def carry(self) -> dict[str, object]:
        return self.selection.model_dump(exclude_defaults=True, include={"at", *_FILTER_KEYS})

    def go(self, stage: StageName | None = None, **values: object) -> PageLink:
        return self.url(**{**self.carry(), "stage": stage, **values})

    def here(self, **values: object) -> PageLink:
        return self.url(**{**self.selection.fields(), **values})

    def report(self, params: ReportEntryParams) -> PageLink:
        return self.go("reporting", **params.model_dump(exclude_defaults=True))

    def no_filters(self) -> dict[str, object]:
        return self.selection.fields(drop=_FILTER_KEYS)


@dataclass
class Section:
    node: RunPathStage
    summary: str
    entries: list[FeedItem] = field(default_factory=list)
    topics: dict[str, list[FeedItem]] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.node.status != "not_executed" or bool(self.entries)

    @property
    def visible(self) -> int:
        return sum(map(len, self.topics.values()))


def _summary(node: RunPathStage, view: JourneyView) -> str:
    if node.status == "not_executed":
        return "Not reached" if view.stop else "Not started"
    if node.status == "paused" and view.pending:
        return f"Waiting · {GATE_LABELS[view.pending.kind]}"
    if node.status == "stopped":
        return "Run stopped"
    if node.stage == "planning" and view.proposal:
        return (
            f"{len(view.proposal.target_labels)} items approved" if view.plan else "Plan proposed"
        )
    if node.stage == "execution" and view.outputs:
        return f"{len(view.outputs.outputs)} outputs verified"
    if node.stage == "investigation" and view.retained is not None:
        return f"{view.retained} retained · {view.removed} removed"
    if node.stage == "reporting" and view.state == "completed":
        return node.bullets[0] if node.bullets else "Published"
    return "Completed" if node.status == "completed" else "Current stage"


@dataclass
class Stages:
    sections: dict[StageName, Section]
    events: dict[str, FeedItem]
    selected: StageName
    current: StageName
    focus: FeedItem | None

    @classmethod
    def resolve(cls, view: JourneyView, selection: Selection) -> "Stages":
        sections: dict[StageName, Section] = {
            n.stage: Section(n, _summary(n, view)) for n in view.path
        }
        current = view.current
        events = {i.event_id: i for i in view.feed.items}
        focus = events.get(selection.event) if selection.event else None
        if selection.event and not focus:
            raise ApiError(404, "event_missing", "Event outside this view.")
        selected = selection.stage or (event_stage(focus) if focus else current)
        if focus and event_stage(focus) != selected:
            raise ApiError(409, "event_changed", "Event belongs to another stage.")
        for item in view.feed.items:
            sections[event_stage(item)].entries.append(item)
        if not sections[selected].available:
            raise ApiError(409, "stage_unavailable", "Stage not reached.")
        for item in filter_feed_items(
            view.feed.items,
            selection.levels,
            query=selection.q,
            reviews_only=bool(selection.reviews),
        ):
            topic = TOPICS.get(item.event_type, "Other activity")
            sections[event_stage(item)].topics.setdefault(topic, []).append(item)
        return cls(sections, events, selected, current, focus)
