"""Read-only projection and exploration queries over admitted Journeys."""

import asyncio
from collections.abc import Sequence

from pydantic import ValidationError

from traceome.domain.activity import JourneyFeed
from traceome.domain.brief import AgentBriefLog
from traceome.domain.events import ArtifactReference, JourneyEvent
from traceome.domain.evidence import EvidenceIndex
from traceome.domain.exploration import ExplorationAnswer, ExplorationOverview, ExplorationQuestion
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import RunRequest
from traceome.domain.item_trace import ItemTrace
from traceome.domain.lineage import ParentComparison
from traceome.domain.publication import FindingFilters, ReportEntryPage, ReportEntryQuery
from traceome.domain.report import StoppedReportSections
from traceome.domain.review_subjects import Gate1Subject, Gate3Subject
from traceome.domain.vocab import FeedLevel, RunMode
from traceome.interfaces.commands import (
    FollowUpOptions,
    PendingReviewView,
    PublishedReportView,
    ReportView,
    RunConfiguration,
    RunServiceError,
    RunStatusView,
    RunSummary,
    StoppedReportView,
)
from traceome.interfaces.formatting import reader_failure
from traceome.interfaces.journey import (
    JOURNEY_PAGE_SIZE,
    JourneyExpansion,
    JourneyReview,
    JourneyView,
)
from traceome.interfaces.repository import RunRepository
from traceome.interfaces.runtime import ExplorationModelFactory, exploration_model
from traceome.interfaces.snapshot import RunSnapshot
from traceome.settings import Settings
from traceome.workflows.exploration import ExplorationUnavailable, RunEvidence, ask
from traceome.workflows.journey_feed import build_journey_feed
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.read_models.exploration import exploration_evidence
from traceome.workflows.read_models.follow_up import compare_requests, starting_points
from traceome.workflows.read_models.projections import derive_run_state


def pending_view(milestones: RunMilestones) -> PendingReviewView | None:
    pending = milestones.first_pending_review
    if pending is None:
        return None
    req = pending.request
    return PendingReviewView(
        request_event_id=pending.request_event_id,
        request_id=req.request_id,
        kind=req.kind,
        stage=req.stage,
        reason=req.reason,
        legal_actions=req.legal_actions,
        consequences=dict(req.consequences),
        amendable_fields=req.amendable_fields,
        subject=req.subject,
        agent_notes=req.agent_notes,
    )


def status_view(snapshot: RunSnapshot) -> RunStatusView:
    milestones, events = snapshot.milestones, snapshot.events
    config = snapshot.config
    pending = pending_view(milestones)
    stop = milestones.stop
    state = derive_run_state(milestones)
    return RunStatusView(
        run_id=events[0].journey_id,
        mode=config.mode,
        bucket=config.bucket,
        state=state,
        pending_review=pending if state == "paused" else None,
        stop=stop,
        milestones=milestones,
        run_path=snapshot.path,
        artifacts=snapshot.artifact_cards,
        transcripts=snapshot.transcripts,
    )


def project_journey(snapshot: RunSnapshot, *, feed: JourneyFeed | None = None) -> JourneyView:
    state, events = snapshot.milestones, snapshot.events
    if state.run_request is None:
        raise ValueError("Missing run request")
    config = RunConfiguration.find(events)
    receipts = {r.request_event_id: r for r in state.reviews.receipts}
    reviews = tuple(
        JourneyReview(
            request_event_id=r.request_event_id,
            kind=r.request.kind,
            stage=r.request.stage,
            reason=r.request.reason,
            agent_notes=r.request.agent_notes,
            receipt=receipts.get(r.request_event_id),
        )
        for r in state.reviews.requests
    )
    pending = state.first_pending_review if state.stop is None else None
    plan = state.approved_plan
    proposal_id = (
        plan.approval_receipt.request_event_id
        if plan
        else (pending.request_event_id if pending and pending.request.kind == "gate1" else None)
    )
    proposal = next(
        (
            Gate1Subject.model_validate(r.request.subject)
            for r in state.reviews.requests
            if r.request_event_id == proposal_id and r.request.kind == "gate1"
        ),
        None,
    )
    report = state.published_report
    publication = state.reviewed_publication(report) if report else None
    if pending and pending.request.kind == "gate3":
        publication = Gate3Subject.model_validate(pending.request.subject)
    findings = state.investigation_outcome.findings if state.investigation_outcome else None
    try:
        briefs = snapshot.journey.briefs
    except (KeyError, ValueError, IndexError):
        briefs = None
    return JourneyView(
        request=state.run_request,
        mode=config.mode if config else None,
        bucket=config.bucket if config else None,
        state=derive_run_state(state),
        stop=state.stop,
        available=snapshot.available,
        feed=feed if feed is not None else build_journey_feed(events),
        path=snapshot.path,
        reviews=reviews,
        pending_event_id=pending.request_event_id if pending else None,
        proposal=proposal,
        plan=plan,
        outputs=state.verified_outputs,
        retained=len(findings.accounted_ids()) if findings else None,
        removed=len(findings.unreported) if findings else None,
        report=publication,
        briefs=briefs,
    )


class RunQueryService:
    """Stateless read projections over ``RunRepository`` and ``JourneySnapshot``."""

    def __init__(
        self,
        settings: Settings,
        runs: RunRepository,
        *,
        exploration_model_factory: ExplorationModelFactory = exploration_model,
    ) -> None:
        self._settings = settings
        self._runs = runs
        self._exploration_model_factory = exploration_model_factory

    def default_lookup_bucket(self, mode: RunMode, bucket: str | None) -> str | None:
        return self._settings.default_reuse_bucket if mode == "live" else bucket

    def list_runs(self) -> tuple[RunSummary, ...]:
        """Summaries of every readable run, newest first."""
        return self._runs.summaries()

    def get_status(self, run_id: str) -> RunStatusView:
        return status_view(self._runs.open(run_id).snapshot())

    def follow_up_parent(
        self, snapshot: RunSnapshot
    ) -> tuple[FollowUpOptions, RunRequest, RunConfiguration]:
        milestones, events = snapshot.milestones, snapshot.events
        parent, publication = milestones.run_request, milestones.grounded_report_event_id
        if milestones.published_report is None or parent is None or publication is None:
            raise RunServiceError("report_not_published", "Choose a completed, published run.")
        config = snapshot.config
        try:
            trace = snapshot.trace()
            choices = starting_points(events, milestones, trace)
        except (KeyError, ValueError, OSError, IndexError) as exc:
            raise RunServiceError(
                "report_incomplete", "The parent evidence could not be verified."
            ) from exc
        return (
            FollowUpOptions(
                parent_run_id=parent.run_id,
                report_id=trace.anchor_id,
                through=trace.through,
                through_count=trace.event_count,
                sample_id=parent.sample_id,
                research_question=parent.research_question,
                paper_count=len(parent.paper_artifacts),
                mode=config.mode,
                default_reuse_bucket=self.default_lookup_bucket(config.mode, config.bucket),
                choices=choices,
            ),
            parent,
            config,
        )

    def get_follow_up_options(self, run_id: str) -> FollowUpOptions:
        return self.follow_up_parent(self._runs.open(run_id).snapshot())[0]

    def get_parent_comparison(self, run_id: str) -> ParentComparison:
        """Re-read the parent at the cited cutoff, even when a bookmark was added later."""
        child = self._runs.open(run_id).snapshot()
        request = child.milestones.run_request
        if not request or not request.origin:
            raise RunServiceError("parent_not_linked", "This run has no recorded parent.")
        origin = request.origin
        try:
            snapshot = self._runs.open(origin.parent_run_id).snapshot(origin.through_count)
            choices, parent, config = self.follow_up_parent(snapshot)
            child_config = child.config
            if (
                origin.through_count != choices.through_count
                or config.mode != child_config.mode
                or config.scenario != child_config.scenario
                or origin.lookup_requested != bool(child_config.reuse_bucket)
                or origin.lookup_bucket != child_config.reuse_bucket
            ):
                raise ValueError("Inconsistent continuation settings")
            return compare_requests(
                request,
                parent,
                choices.choices,
                through=choices.through,
                report_id=choices.report_id,
                advanced=snapshot.available > origin.through_count,
            )
        except (ValueError, KeyError, OSError, IndexError) as exc:
            raise RunServiceError(
                "parent_unavailable", "The original parent revision could not be verified."
            ) from exc

    def get_journey(
        self,
        run_id: str,
        *,
        through: int | None = None,
        expand: JourneyExpansion | None = None,
        focus: str | None = None,
        report_query: ReportEntryQuery | None = None,
        basis_digest: str | None = None,
    ) -> JourneyView:
        """Project one snapshot. A later decision can change even the earliest feed items."""
        run = self._runs.open(run_id)
        try:
            snapshot = run.snapshot(through)
            feed = run.feed(None, 0) if through is None else None
            view = project_journey(snapshot, feed=feed)
            stage = view.expanded_stage(expand, focus)
            if stage == "reporting" and view.report and view.anchor:
                query = report_query or ReportEntryQuery(
                    anchor_id=view.anchor, limit=JOURNEY_PAGE_SIZE
                )
                page = snapshot.entry_page(query, basis_digest)
                return view.validated_copy(update={"entries": page})
            if report_query:
                raise RunServiceError("report_changed", "No report is active at this position.")
            if stage == "investigation" and view.trace_available:
                trace = snapshot.trace(anchor_id=view.anchor)
                return view.validated_copy(update={"trace": trace})
            return view
        except RunServiceError:
            raise
        except (ValueError, KeyError, IndexError) as exc:
            raise RunServiceError(
                "run_unreadable", "This Journey could not be reconciled."
            ) from exc

    def get_feed(
        self,
        run_id: str,
        *,
        include_quiet: bool = False,
        after_seq: int = 0,
        levels: Sequence[FeedLevel] | None = None,
    ) -> JourneyFeed:
        """The run's feed: key decisions and steps, plus bookkeeping with ``include_quiet``."""
        selected: tuple[FeedLevel, ...]
        if levels is not None:
            selected = tuple(levels)
        else:
            selected = ("key", "step", "quiet") if include_quiet else ("key", "step")
        return self._runs.open(run_id).feed(selected, after_seq)

    def _exploration_evidence(self, run_id: str) -> RunEvidence:
        snapshot = self._runs.open(run_id).snapshot()
        report = snapshot.verified_end()
        mode = snapshot.config.mode
        try:
            return exploration_evidence(
                snapshot.milestones,
                report,
                head=snapshot.events[-1].event_id,
                mode=mode,
            )
        except ValueError as exc:
            raise RunServiceError(
                "report_incomplete", "The run's evidence links could not be verified."
            ) from exc

    def get_exploration(self, run_id: str) -> ExplorationOverview:
        """Opening a conversation needs only the saved run."""
        return self._exploration_evidence(run_id).overview()

    async def ask_run_async(self, run_id: str, question: ExplorationQuestion) -> ExplorationAnswer:
        """Async-native exploration query avoiding nested event-loop bounce in HTTP handlers."""
        evidence = await asyncio.to_thread(self._exploration_evidence, run_id)
        try:
            question.require_revision(evidence.revision)
        except ValueError as exc:
            raise RunServiceError(
                "report_changed", "Reopen Explore for this run before asking again."
            ) from exc
        try:
            async with self._exploration_model_factory(self._settings, evidence.mode) as model:
                return await ask(model, evidence, question)
        except (ProviderError, ExplorationUnavailable) as exc:
            usage = exc.usage if isinstance(exc, ExplorationUnavailable) else None
            raise RunServiceError(
                "runtime_unavailable", reader_failure(usage), reader_usage=usage
            ) from exc

    def ask_run(self, run_id: str, question: ExplorationQuestion) -> ExplorationAnswer:
        """Synchronous entry point for CLI and unit tests."""
        return asyncio.run(self.ask_run_async(run_id, question))

    def get_report(self, run_id: str) -> ReportView:
        """Read the approved publication or closing evidence from a terminal Journey."""
        run = self._runs.open(run_id)
        snapshot = run.snapshot()
        milestones = snapshot.milestones
        reviewed = snapshot.verified_end()
        report = milestones.published_report
        artifacts = snapshot.artifact_cards
        actuals = snapshot.actuals
        transcripts = snapshot.transcripts
        if isinstance(reviewed, StoppedReportSections):
            return StoppedReportView(
                run_id=run.store.journey_id,
                sections=reviewed,
                run_path=snapshot.path,
                artifacts=artifacts,
                actuals=actuals,
                transcripts=transcripts,
            )
        assert report is not None and reviewed.publication is not None
        return PublishedReportView(
            publication=reviewed.publication,
            run_id=run.store.journey_id,
            report_id=report.report_id,
            basis_digest=report.basis_digest,
            sections=report.sections,
            explanatory_synthesis=milestones.explanatory_synthesis,
            markdown_artifact=reviewed.frozen.artifact_references[2],
            run_path=snapshot.path,
            artifacts=artifacts,
            actuals=actuals,
            transcripts=transcripts,
        )

    def get_report_entries(
        self,
        run_id: str,
        *,
        anchor_id: str,
        offset: int = 0,
        limit: int = 25,
        search: str = "",
        filters: FindingFilters | None = None,
        basis_digest: str | None = None,
    ) -> ReportEntryPage:
        """Read the complete selection only while its exact review or publication is active."""
        try:
            query = ReportEntryQuery(
                anchor_id=anchor_id,
                offset=offset,
                limit=limit,
                search=search.strip(),
                filters=filters or FindingFilters(),
            )
        except ValidationError as exc:
            raise RunServiceError("invalid_report_page", str(exc)) from exc
        return self._runs.open(run_id).snapshot().entry_page(query, basis_digest)

    def get_agent_briefs(self, run_id: str) -> AgentBriefLog:
        """Return recorded working context, including explicit gaps and continuations."""
        return self._runs.open(run_id).snapshot().briefs()

    def get_item_trace(
        self, run_id: str, *, anchor_id: str | None = None, claim_id: str | None = None
    ) -> ItemTrace:
        """Read one coherent Journey prefix, irrespective of feed visibility and pagination."""
        return self._runs.open(run_id).snapshot().trace(anchor_id=anchor_id, claim_id=claim_id)

    def get_evidence(self, run_id: str) -> EvidenceIndex:
        """Rebuild the run's cards from the same admitted events used for item traces."""
        return self._runs.open(run_id).snapshot().evidence

    def read_events(self, run_id: str) -> tuple[JourneyEvent, ...]:
        """All admitted Journey events for ``run_id`` in append order (read-only snapshot)."""
        return self._runs.open(run_id).store.events()

    def read_artifact(self, run_id: str, ref: ArtifactReference) -> bytes:
        """Read the exact artifact reference recorded by this run."""
        return self._artifact(run_id, ref.artifact_id, expected=ref)[1]

    def resolve_artifact(self, run_id: str, artifact_id: str) -> tuple[ArtifactReference, bytes]:
        """Resolve and read one artifact strictly referenced by ``run_id``'s Journey."""
        return self._artifact(run_id, artifact_id)

    def _artifact(
        self, run_id: str, artifact_id: str, *, expected: ArtifactReference | None = None
    ) -> tuple[ArtifactReference, bytes]:
        run = self._runs.open(run_id)
        ref = run.snapshot().find_artifact(run.store.journey_id, artifact_id, expected=expected)
        if ref is None:
            raise RunServiceError(
                "artifact_not_found", f"run {run_id} has no artifact {artifact_id}"
            )
        return ref, run.store.get_bytes(ref)

    def journey_stat(self, run_id: str) -> tuple[int, int]:
        """Lightweight fingerprint of ``run_id``'s Journey (``(count, max_seq)`` or ``stat``)."""
        return self._runs.version(run_id)
