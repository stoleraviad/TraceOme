"""Pure, lazy-cached read kernel over one immutable Journey prefix."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

from traceome.domain.agent_records import AgentRecordError, AgentRun, project_agent_runs
from traceome.domain.brief import AgentBriefLog, TranscriptPointer
from traceome.domain.contracts import ContentId
from traceome.domain.events import ArtifactReference, JourneyEvent
from traceome.domain.evidence import EvidenceIndex
from traceome.domain.execution import RunActuals
from traceome.domain.faults import ObservationSourceError
from traceome.domain.item_trace import ItemTrace
from traceome.domain.ports import ArtifactReader
from traceome.domain.provenance import ArtifactCard, ArtifactIndex
from traceome.domain.report import RunPath, StoppedReportSections
from traceome.domain.vocab import RunMode
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.milestones import RunMilestones, project_milestones
from traceome.workflows.read_models.brief_log import read_briefs, transcript_pointers
from traceome.workflows.read_models.closing import build_run_path, build_stopped_report
from traceome.workflows.read_models.item_trace import build_item_trace
from traceome.workflows.read_models.run_actuals import compute_run_actuals
from traceome.workflows.reporting import ReviewedReport, read_reviewed_report


@dataclass(frozen=True, slots=True)
class CausalIndex:
    """Single-pass causal and artifact lookup table over one immutable event prefix."""

    by_id: Mapping[str, JourneyEvent]
    positions: Mapping[str, int]
    parent_ids: Mapping[str, tuple[str, ...]]
    children: Mapping[str, tuple[str, ...]]
    artifact_references: Mapping[str, tuple[tuple[JourneyEvent, ArtifactReference], ...]]

    @classmethod
    def build(cls, events: Sequence[JourneyEvent]) -> "CausalIndex":
        by_id: dict[str, JourneyEvent] = {}
        positions: dict[str, int] = {}
        parent_ids: dict[str, tuple[str, ...]] = {}
        children: dict[str, list[str]] = defaultdict(list)
        artifacts: dict[str, list[tuple[JourneyEvent, ArtifactReference]]] = defaultdict(list)

        for idx, event in enumerate(events):
            uid = event.event_id
            by_id[uid] = event
            positions[uid] = idx
            parent_ids[uid] = event.parent_ids
            for parent in event.parent_ids:
                children[parent].append(uid)
            for ref in event.artifact_references:
                artifacts[ref.artifact_id].append((event, ref))

        return cls(
            by_id=MappingProxyType(by_id),
            positions=MappingProxyType(positions),
            parent_ids=MappingProxyType(parent_ids),
            children=MappingProxyType({k: tuple(v) for k, v in children.items()}),
            artifact_references=MappingProxyType({k: tuple(v) for k, v in artifacts.items()}),
        )


@dataclass(frozen=True)
class JourneySnapshot:
    """Single-prefix read kernel sharing causal indexing and lazy projections."""

    events: tuple[JourneyEvent, ...]
    milestones: RunMilestones
    _artifacts: ArtifactReader
    available: int = 0

    def __post_init__(self) -> None:
        if self.available == 0 and self.events:
            object.__setattr__(self, "available", len(self.events))

    @classmethod
    def from_events(
        cls,
        events: Sequence[JourneyEvent],
        artifacts: ArtifactReader,
        *,
        milestones: RunMilestones | None = None,
        available: int | None = None,
    ) -> "JourneySnapshot":
        frozen = tuple(events)
        projected = milestones if milestones is not None else project_milestones(frozen)
        return cls(
            events=frozen,
            milestones=projected,
            _artifacts=artifacts,
            available=len(frozen) if available is None else available,
        )

    @cached_property
    def causal(self) -> CausalIndex:
        return CausalIndex.build(self.events)

    @cached_property
    def runs(self) -> Mapping[str, AgentRun]:
        return MappingProxyType(project_agent_runs(self.events))

    @cached_property
    def evidence(self) -> EvidenceIndex:
        return EvidenceIndex.from_events(self.events)

    @cached_property
    def artifacts(self) -> ArtifactIndex:
        return ArtifactIndex.from_events(self.events)

    @property
    def artifact_cards(self) -> tuple[ArtifactCard, ...]:
        return self.artifacts.cards

    @cached_property
    def history(self) -> InvestigationHistory:
        try:
            runs = self.runs
        except AgentRecordError as exc:
            raise ObservationSourceError(f"Investigation history is incomplete. {exc}") from exc
        except ValueError as exc:
            raise ObservationSourceError(
                "Invalid agent activity or continuation in the investigation history"
            ) from exc
        return InvestigationHistory(self.events, self._artifacts, runs)

    @cached_property
    def path(self) -> RunPath:
        return build_run_path(self.milestones, self.evidence)

    @cached_property
    def actuals(self) -> RunActuals:
        return compute_run_actuals(self.events, milestones=self.milestones, runs=self.runs)

    @cached_property
    def briefs(self) -> AgentBriefLog:
        return read_briefs(self.events, runs=self.runs, reviews=self.milestones.reviews)

    @cached_property
    def transcripts(self) -> tuple[TranscriptPointer, ...]:
        return transcript_pointers(self.events, runs=self.runs)

    @cached_property
    def reviewed_report(self) -> ReviewedReport:
        return read_reviewed_report(self.milestones, self.history)

    def stopped_report(self, *, mode: RunMode) -> StoppedReportSections:
        return build_stopped_report(
            self.milestones, self.history, mode=mode, evidence=self.evidence
        )

    def trace(self, *, anchor_id: str | None = None, claim_id: str | None = None) -> ItemTrace:
        return build_item_trace(
            self.milestones, self.history, anchor_id=anchor_id, claim_id=claim_id
        )

    def find_artifact(
        self,
        journey_id: str,
        artifact_id: str,
        *,
        expected: ArtifactReference | None = None,
    ) -> ArtifactReference | None:
        """Resolve one artifact reference strictly bound to ``journey_id`` in O(1)."""
        try:
            wanted = str(ContentId.parse(artifact_id))
        except ValueError:
            return None
        for event, ref in self.causal.artifact_references.get(wanted, ()):
            if (
                ref.journey_id == journey_id
                and ref.source_event_id == event.event_id
                and (expected is None or ref == expected)
            ):
                return ref
        return None
