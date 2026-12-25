"""Delivery-layer facade over ``JourneySnapshot`` translating read faults to ``RunServiceError``."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from pydantic import ValidationError

from traceome.domain.brief import AgentBriefLog, TranscriptPointer
from traceome.domain.events import ArtifactReference, JourneyEvent
from traceome.domain.evidence import EvidenceIndex
from traceome.domain.execution import RunActuals
from traceome.domain.item_trace import ItemTrace
from traceome.domain.ports import ArtifactReader
from traceome.domain.provenance import ArtifactCard
from traceome.domain.publication import ReportEntryPage, ReportEntryQuery
from traceome.domain.report import RunPath, StoppedReportSections
from traceome.interfaces.commands import RunConfiguration, RunServiceError
from traceome.workflows.evidence import ObservationSourceError
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.read_models.item_trace import TraceUnavailable
from traceome.workflows.read_models.snapshot import JourneySnapshot
from traceome.workflows.reporting import (
    ReportConservationError,
    ReviewedReport,
    UnsupportedReportFormat,
)


def run_configuration(events: Sequence[JourneyEvent]) -> RunConfiguration:
    try:
        config = RunConfiguration.find(events)
    except ValidationError as exc:
        raise RunServiceError("run_unreadable", str(exc)) from exc
    if config is None:
        raise RunServiceError("run_not_configured", "the run has no RunConfigured event")
    return config


@dataclass(frozen=True)
class RunSnapshot:
    """All derived reads use these events. Only the available length can extend past them."""

    events: tuple[JourneyEvent, ...]
    milestones: RunMilestones
    available: int
    _artifacts: ArtifactReader

    @cached_property
    def journey(self) -> JourneySnapshot:
        return JourneySnapshot(self.events, self.milestones, self._artifacts, self.available)

    @cached_property
    def config(self) -> RunConfiguration:
        return run_configuration(self.events)

    @cached_property
    def evidence(self) -> EvidenceIndex:
        try:
            return self.journey.evidence
        except ValueError as exc:
            raise RunServiceError(
                "run_unreadable", "The recorded claims and checks are inconsistent."
            ) from exc

    @property
    def path(self) -> RunPath:
        return self.journey.path

    @property
    def history(self) -> InvestigationHistory:
        return self.journey.history

    @property
    def artifact_cards(self) -> tuple[ArtifactCard, ...]:
        return self.journey.artifact_cards

    @property
    def actuals(self) -> RunActuals:
        return self.journey.actuals

    @property
    def transcripts(self) -> tuple[TranscriptPointer, ...]:
        return self.journey.transcripts

    def briefs(self) -> AgentBriefLog:
        try:
            return self.journey.briefs
        except (KeyError, ValueError, IndexError) as exc:
            raise RunServiceError(
                "brief_incomplete", "The working context cannot be reconciled with this Journey."
            ) from exc

    def find_artifact(
        self,
        journey_id: str,
        artifact_id: str,
        *,
        expected: ArtifactReference | None = None,
    ) -> ArtifactReference | None:
        return self.journey.find_artifact(journey_id, artifact_id, expected=expected)

    def trace(self, *, anchor_id: str | None = None, claim_id: str | None = None) -> ItemTrace:
        try:
            return self.journey.trace(anchor_id=anchor_id, claim_id=claim_id)
        except TraceUnavailable as exc:
            raise RunServiceError("trace_unavailable", str(exc)) from exc
        except (ValueError, KeyError, IndexError, OSError) as exc:
            raise RunServiceError(
                "trace_incomplete", "The evidence for this view is incomplete or inconsistent."
            ) from exc

    def reviewed_report(self) -> ReviewedReport:
        try:
            return self.journey.reviewed_report
        except UnsupportedReportFormat as exc:
            raise RunServiceError("report_format_unsupported", str(exc)) from exc
        except (ReportConservationError, ObservationSourceError, OSError) as exc:
            raise RunServiceError(
                "report_incomplete",
                "The selected report or its supporting evidence could not be verified.",
            ) from exc

    def verified_end(self) -> ReviewedReport | StoppedReportSections:
        if self.milestones.published_report is not None:
            reviewed = self.reviewed_report()
            if reviewed.publication is None:
                raise RunServiceError("report_incomplete", "The publication path is missing.")
            return reviewed
        if self.milestones.stop is None:
            raise RunServiceError(
                "report_not_published", "The run has no published or closing report yet."
            )
        try:
            return self.journey.stopped_report(mode=self.config.mode)
        except ObservationSourceError as exc:
            raise RunServiceError(
                "report_incomplete", "The recorded attempts are inconsistent."
            ) from exc

    def entry_page(self, query: ReportEntryQuery, basis_digest: str | None) -> ReportEntryPage:
        report = self.milestones.published_report
        pending = self.milestones.first_pending_review
        active = (
            report.report_id
            if report
            else (pending.request_event_id if pending and pending.request.kind == "gate3" else None)
        )
        if active != query.anchor_id:
            raise RunServiceError("report_changed", "The selected report is no longer active.")
        page = self.reviewed_report().entry_page(query, mode=self.config.mode)
        if basis_digest is not None and page.basis_digest != basis_digest:
            raise RunServiceError("report_changed", "The report basis differs from this selection.")
        return page
