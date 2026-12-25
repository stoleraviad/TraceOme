"""Drive a run from the CLI, API or web workspace using its recorded configuration."""

import asyncio
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, closing, nullcontext
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from traceome.domain.activity import JourneyFeed
from traceome.domain.brief import AgentBriefLog
from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import ArtifactReference, JourneyEvent
from traceome.domain.evidence import EvidenceIndex
from traceome.domain.exploration import ExplorationAnswer, ExplorationOverview, ExplorationQuestion
from traceome.domain.faults import Fault, ProviderError
from traceome.domain.handoffs import RunRequest, StageStopped, distinct_fastqs, split_s3_uri
from traceome.domain.item_trace import ItemTrace
from traceome.domain.lineage import FollowUpOrigin, ParentComparison
from traceome.domain.publication import FindingFilters, ReportEntryPage, ReportEntryQuery
from traceome.domain.review import ReviewDecision, ReviewDecisionRefused
from traceome.domain.vocab import FeedLevel
from traceome.engine.errors import JourneyAlreadyExists
from traceome.engine.journal import make_event
from traceome.engine.persistence import utc_text
from traceome.engine.review import ReviewEngine
from traceome.interfaces import demo
from traceome.interfaces.commands import (
    BUCKET_NAME_RE,
    RUN_CONFIGURED_EVENT,
    FollowUpCommand,
    FollowUpOptions,
    ReportView,
    RunConfiguration,
    RunOptions,
    RunServiceError,
    RunServiceErrorCode,
    RunStatusView,
    RunSummary,
    StartRunCommand,
    SubmitReviewCommand,
)
from traceome.interfaces.demo import DEMO_BUCKET
from traceome.interfaces.intake import read_paper
from traceome.interfaces.journey import JourneyExpansion, JourneyView
from traceome.interfaces.queries import RunQueryService, status_view
from traceome.interfaces.repository import OpenRun, run_repository
from traceome.interfaces.runtime import (
    ExplorationModelFactory,
    HeartbeatObserver,
    RuntimeConfigError,
    RuntimeContext,
    build_run_options,
    build_runtime,
    exploration_model,
)
from traceome.interfaces.snapshot import run_configuration
from traceome.observability import set_current_span_attributes
from traceome.settings import Settings
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.milestones import (
    RUN_REQUESTED_EVENT,
    RUN_STOPPED_EVENT,
)
from traceome.workflows.read_models.follow_up import selection_digest
from traceome.workflows.selection import reviewed_selection

RuntimeFactory = Callable[..., RuntimeContext]


def _s3_bucket(location: str) -> str | None:
    if not location.startswith("s3://"):
        return None
    try:
        bucket, _key = split_s3_uri(location)
    except ValueError:
        return None
    return bucket


def resolve_bucket(cmd: StartRunCommand, *, configured: str | None) -> str:
    """The bucket a run stages into and writes outputs to.

    ``same_as_fastq``: every FASTQ is an ``s3://`` object in one bucket, used in place (ADR 0002).
    ``configured_bucket``: the command's bucket, else the configured default.
    """
    bucket = _resolve_bucket(cmd, configured=configured)
    if not BUCKET_NAME_RE.fullmatch(bucket):
        raise RunServiceError("bucket_invalid", f"{bucket!r} is not an S3 bucket name")
    return bucket


def _resolve_bucket(cmd: StartRunCommand, *, configured: str | None) -> str:
    if cmd.bucket_mode == "same_as_fastq":
        buckets = {_s3_bucket(loc) for loc in cmd.fastq_inputs}
        if None in buckets:
            raise RunServiceError(
                "bucket_unresolved", "same_as_fastq needs every FASTQ to be an s3:// object"
            )
        if len(buckets) != 1:
            raise RunServiceError(
                "bucket_unresolved",
                f"same_as_fastq needs the FASTQs in one bucket, got {sorted(map(str, buckets))}",
            )
        bucket = str(buckets.pop())
        if cmd.bucket is not None and cmd.bucket != bucket:
            raise RunServiceError(
                "bucket_conflict",
                f"bucket {cmd.bucket!r} disagrees with the FASTQs' bucket {bucket!r}",
            )
        return bucket
    bucket = cmd.bucket or configured
    if not bucket:
        raise RunServiceError(
            "bucket_unresolved",
            "configured_bucket needs --bucket or TRACEOME_S3_BUCKET",
        )
    return bucket


class RunService:
    """Admit runs, record decisions and advance stages; delegate read projections to ``RunQueryService``."""

    def __init__(
        self,
        settings: Settings,
        *,
        on_heartbeat: HeartbeatObserver | None = None,
        runtime_factory: RuntimeFactory = build_runtime,
        exploration_model_factory: ExplorationModelFactory = exploration_model,
        paper_reader: Callable[[str], tuple[bytes, str]] = read_paper,
    ) -> None:
        self._settings = settings
        self._read_paper = paper_reader
        self._on_heartbeat = on_heartbeat
        self._runtime_factory = runtime_factory
        self._runs = run_repository(settings)
        self.queries = RunQueryService(
            settings,
            self._runs,
            exploration_model_factory=exploration_model_factory,
        )

    @property
    def runs_dir(self) -> Path:
        return self._runs.runs_dir

    def close(self) -> None:
        self._runs.close()

    def list_options(self) -> RunOptions:
        """Secret-free options for a start form or ``traceome config``."""
        return build_run_options(self._settings)

    def demo_command(
        self,
        *,
        scenario: str | None = None,
        sample_id: str | None = None,
        research_question: str | None = None,
        fastq_inputs: Sequence[str] = (),
        target_hints: Sequence[str] | None = None,
        **fields: Any,
    ) -> StartRunCommand:
        """A demo ``StartRunCommand``: what the command leaves out comes from the recorded scenario
        (its sample, question and targets, and stand-in FASTQs under ``<data_dir>/demo/files``).
        ``fields`` are the remaining ``StartRunCommand`` fields (papers, bucket, requested_by)."""
        name = scenario or demo.DEFAULT_SCENARIO
        recorded = self._shipped_scenario(name)
        files = demo.files_dir(self._settings)
        fastqs = tuple(fastq_inputs) or tuple(
            str(p) for p in demo.build_demo_fastqs(files, recorded)
        )
        return StartRunCommand.model_validate(
            {
                **fields,
                "sample_id": sample_id or recorded.sample_id,
                "research_question": research_question or recorded.research_question,
                "fastq_inputs": fastqs,
                "target_hints": (
                    tuple(target_hints) if target_hints is not None else recorded.target_hints
                ),
                "mode": "demo",
                "scenario": name,
            }
        )

    def launch(
        self,
        selection: StartRunCommand | tuple[str, FollowUpCommand],
        *,
        advance: bool = False,
    ) -> tuple[RunStatusView, bool]:
        """Return the original run on retry. Only a new admission may dispatch work."""
        parent, cmd = selection if isinstance(selection, tuple) else (None, selection)
        digest = None
        if cmd.intent_id is not None:
            digest = canonical_json_digest(
                {"parent": parent, "command": cmd.model_dump(mode="json")}
            )
            try:
                return self._admitted(cmd.intent_id, digest), False
            except RunServiceError as error:
                if error.code != "run_not_found":
                    raise
        try:
            if isinstance(selection, tuple):
                result = self._start_linked(*selection, advance=advance, digest=digest)
            else:
                result = self._start(selection, advance, digest=digest)
        except JourneyAlreadyExists:
            if cmd.intent_id is None or digest is None:
                raise
            return self._admitted(cmd.intent_id, digest), False
        return result, True

    def _admitted(self, run_id: str, digest: str) -> RunStatusView:
        snapshot = self._runs.open(run_id).snapshot()
        if snapshot.config.intent_digest != digest:
            raise RunServiceError(
                "intent_conflict", "This launch ID already belongs to a different request."
            )
        return status_view(snapshot)

    def start_follow_up(
        self, run_id: str, cmd: FollowUpCommand, *, advance: bool = True
    ) -> RunStatusView:
        return self.launch((run_id, cmd), advance=advance)[0]

    def _start_linked(
        self, run_id: str, cmd: FollowUpCommand, *, advance: bool, digest: str | None
    ) -> RunStatusView:
        """Begin with a verified parent selection and re-admit all inputs and permissions."""
        run = self._runs.open(run_id)
        options, parent, config = self.queries.follow_up_parent(run.snapshot())
        choice = next((p for p in options.choices if p.source == cmd.source), None)
        if choice is None or cmd.through != options.through:
            raise RunServiceError(
                "follow_up_stale", "Reload the parent's recorded starting points."
            )
        if choice.needs_edit and cmd.target_hints is None:
            raise RunServiceError(
                "request_invalid",
                "Edit the selection. Some recorded labels cannot be used verbatim as intake hints.",
            )
        hints = choice.labels if cmd.target_hints is None else cmd.target_hints
        papers: list[tuple[bytes, str]] = []
        if cmd.include_original_papers:
            for ref in parent.paper_artifacts:
                try:
                    data = run.store.get_bytes(ref)
                    if not ref.matches_bytes(data):
                        raise ValueError("Changed paper")
                except (ValueError, OSError) as exc:
                    raise RunServiceError(
                        "paper_refused", "Original paper unavailable or changed."
                    ) from exc
                papers.append((data, ref.media_type))
        request = StartRunCommand(
            intent_id=cmd.intent_id,
            mode=config.mode,
            scenario=config.scenario,
            sample_id=parent.sample_id,
            fastq_inputs=tuple(f.location for f in parent.fastq_inputs),
            target_hints=hints,
            research_question=cmd.research_question,
            requested_by=cmd.requested_by,
            review_checkpoint=cmd.review_checkpoint,
            bucket=config.bucket,
            bucket_mode=config.bucket_mode,
            reuse=cmd.reuse,
            reuse_bucket=cmd.reuse_bucket,
            paper_paths=cmd.paper_paths,
        )
        origin = FollowUpOrigin(
            parent_run_id=parent.run_id,
            report_id=options.report_id,
            publication=options.choices[-1].source,
            through=options.through,
            through_count=options.through_count,
            kind=choice.kind,
            source=choice.source,
            selection_digest=selection_digest(choice),
            source_count=len(choice.labels),
            selection_changed=hints != choice.labels,
            copied_paper_count=len(papers),
            lookup_requested=cmd.reuse,
            lookup_bucket=(cmd.reuse_bucket or options.default_reuse_bucket) if cmd.reuse else None,
        )
        return self._start(
            request,
            advance,
            digest=digest,
            parent=parent,
            origin=origin,
            inherited_papers=tuple(papers),
        )

    def start_run(self, cmd: StartRunCommand, *, advance: bool = True) -> RunStatusView:
        """Inspect the inputs, record ``RunRequested`` + ``RunConfigured`` and optionally advance."""
        return self.launch(cmd, advance=advance)[0]

    def _start(
        self,
        cmd: StartRunCommand,
        advance: bool,
        *,
        digest: str | None,
        parent: RunRequest | None = None,
        origin: FollowUpOrigin | None = None,
        inherited_papers: tuple[tuple[bytes, str], ...] = (),
    ) -> RunStatusView:
        configured = self._settings.s3_bucket or (DEMO_BUCKET if cmd.mode == "demo" else None)
        bucket = resolve_bucket(cmd, configured=configured)
        config = RunConfiguration(
            intent_digest=digest,
            mode=cmd.mode,
            bucket=bucket,
            bucket_mode=cmd.bucket_mode,
            reuse_bucket=(cmd.reuse_bucket or self.queries.default_lookup_bucket(cmd.mode, bucket))
            if cmd.reuse
            else None,
            scenario=self._demo_scenario(cmd),
            s3_access_key_id_secret_selector=cmd.s3_access_key_id_secret_selector,
            s3_secret_access_key_secret_selector=cmd.s3_secret_access_key_secret_selector,
        )
        requested_by = (cmd.requested_by or self._settings.requested_by).strip()
        if not requested_by:
            raise RunServiceError("request_invalid", "requested_by must not be blank")
        run_id = cmd.intent_id or str(uuid.uuid4())
        set_current_span_attributes(**{"traceome.run_id": run_id})
        papers = inherited_papers + tuple(self._read_paper(path) for path in cmd.paper_paths)
        with self._runtime(config) as runtime:
            try:
                fastqs = distinct_fastqs(
                    tuple(inspect_fastq_input(loc, runtime.storage) for loc in cmd.fastq_inputs)
                )
            except ValidationError as exc:
                raise RunServiceError(
                    "fastq_input_refused", "The input identity could not be verified."
                ) from exc
            except (ProviderError, ValueError) as exc:
                raise RunServiceError("fastq_input_refused", str(exc)) from exc
            if parent is not None and fastqs != parent.fastq_inputs:
                raise RunServiceError(
                    "follow_up_input_changed",
                    "The recorded input identity changed. Start a separate run with the new input.",
                )

            run = self._runs.create(run_id)
            store = run.store
            request_event_id = str(uuid.uuid4())
            refs = tuple(
                store.put_bytes(
                    data,
                    media_type=media_type,
                    journey_id=run_id,
                    source_event_id=request_event_id,
                )
                for data, media_type in papers
            )
            request = RunRequest(
                run_id=run_id,
                sample_id=cmd.sample_id,
                fastq_inputs=fastqs,
                paper_artifacts=refs,
                target_hints=cmd.target_hints,
                research_question=cmd.research_question,
                review_checkpoint=cmd.review_checkpoint,
                requested_by=requested_by,
                requested_at=utc_text(),
                origin=origin,
            )
            with self._runs.writing(run_id):
                store.initialize(
                    (
                        make_event(
                            run_id,
                            RUN_REQUESTED_EVENT,
                            request.model_dump(mode="json"),
                            event_id=request_event_id,
                            artifact_references=refs,
                        ),
                        make_event(
                            run_id,
                            RUN_CONFIGURED_EVENT,
                            config.model_dump(mode="json"),
                            parent_ids=(request_event_id,),
                        ),
                    )
                )
                if not advance:
                    return status_view(run.snapshot())
                return self._advance(run, config, runtime)

    def resume_run(self, run_id: str) -> RunStatusView:
        """Advance a run until it completes, stops or pauses for the researcher."""
        run = self._runs.open(run_id, snapshot=False)
        with self._runs.writing(run_id):
            config = run_configuration(run.store.events())
            return self._advance(run, config)

    def submit_review(self, cmd: SubmitReviewCommand, *, resume: bool = True) -> RunStatusView:
        """Record one decision (refused before any write if stale or illegal); then advance."""
        run = self._runs.open(cmd.run_id, snapshot=False)
        with self._runs.writing(cmd.run_id):
            return self._submit_review(run, cmd, resume=resume)

    def _submit_review(
        self,
        run: OpenRun,
        cmd: SubmitReviewCommand,
        *,
        resume: bool,
    ) -> RunStatusView:
        store = run.store
        snapshot = run.snapshot()
        milestones, events = snapshot.milestones, snapshot.events
        config = snapshot.config
        if milestones.stop is not None:
            raise RunServiceError("run_ended", f"run {cmd.run_id} has ended; it takes no decision")
        target = next(
            (r for r in milestones.reviews.requests if r.request_event_id == cmd.request_event_id),
            None,
        )
        if target is None:
            raise RunServiceError(
                "review_unknown", f"run {cmd.run_id} has no review {cmd.request_event_id}"
            )
        if target.pending and cmd.action in {"approve", "amend", "continue"}:
            if target.request.kind == "gate1":
                try:
                    reviewed_selection(events, milestones, cmd.request_event_id)
                except (ValueError, KeyError, IndexError) as exc:
                    raise RunServiceError(
                        "proposal_incomplete", "The selection does not match the recorded proposal."
                    ) from exc
            elif target.request.kind == "gate2" or (
                target.request.kind == "agent_work" and target.request.stage == "investigation"
            ):
                snapshot.trace(anchor_id=cmd.request_event_id)
            elif target.request.kind == "gate3":
                reviewed = snapshot.reviewed_report()
                if reviewed.request_event_id != cmd.request_event_id:
                    raise RunServiceError("report_incomplete", "The report review changed.")
        try:
            decision = ReviewDecision(
                request_id=target.request.request_id,
                basis_digest=target.request.basis_digest,
                action=cmd.action,
                decided_by=cmd.decided_by or self._settings.requested_by,
                reason=cmd.reason,
                amendments=cmd.payload,
            )
            ReviewEngine(store).record_decision(cmd.request_event_id, decision)
        except ReviewDecisionRefused as exc:
            raise RunServiceError(exc.code, str(exc)) from exc
        except ValidationError as exc:
            raise RunServiceError("review_decision_invalid", str(exc)) from exc
        if resume:
            return self._advance(run, config)
        after = run.snapshot()
        if after.milestones.stop is not None:
            self._record_stop(run, after.milestones.stop)
            after = run.snapshot()
        return status_view(after)

    # Read projections (delegated to RunQueryService)

    def list_runs(self) -> tuple[RunSummary, ...]:
        return self.queries.list_runs()

    def get_status(self, run_id: str) -> RunStatusView:
        return self.queries.get_status(run_id)

    def get_follow_up_options(self, run_id: str) -> FollowUpOptions:
        return self.queries.get_follow_up_options(run_id)

    def get_parent_comparison(self, run_id: str) -> ParentComparison:
        return self.queries.get_parent_comparison(run_id)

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
        return self.queries.get_journey(
            run_id,
            through=through,
            expand=expand,
            focus=focus,
            report_query=report_query,
            basis_digest=basis_digest,
        )

    def get_feed(
        self,
        run_id: str,
        *,
        include_quiet: bool = False,
        after_seq: int = 0,
        levels: Sequence[FeedLevel] | None = None,
    ) -> JourneyFeed:
        return self.queries.get_feed(
            run_id, include_quiet=include_quiet, after_seq=after_seq, levels=levels
        )

    def get_exploration(self, run_id: str) -> ExplorationOverview:
        return self.queries.get_exploration(run_id)

    async def ask_run_async(self, run_id: str, question: ExplorationQuestion) -> ExplorationAnswer:
        return await self.queries.ask_run_async(run_id, question)

    def ask_run(self, run_id: str, question: ExplorationQuestion) -> ExplorationAnswer:
        return self.queries.ask_run(run_id, question)

    def get_report(self, run_id: str) -> ReportView:
        return self.queries.get_report(run_id)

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
        return self.queries.get_report_entries(
            run_id,
            anchor_id=anchor_id,
            offset=offset,
            limit=limit,
            search=search,
            filters=filters,
            basis_digest=basis_digest,
        )

    def get_agent_briefs(self, run_id: str) -> AgentBriefLog:
        return self.queries.get_agent_briefs(run_id)

    def get_item_trace(
        self, run_id: str, *, anchor_id: str | None = None, claim_id: str | None = None
    ) -> ItemTrace:
        return self.queries.get_item_trace(run_id, anchor_id=anchor_id, claim_id=claim_id)

    def get_evidence(self, run_id: str) -> EvidenceIndex:
        return self.queries.get_evidence(run_id)

    def read_events(self, run_id: str) -> tuple[JourneyEvent, ...]:
        return self.queries.read_events(run_id)

    def read_artifact(self, run_id: str, ref: ArtifactReference) -> bytes:
        return self.queries.read_artifact(run_id, ref)

    def resolve_artifact(self, run_id: str, artifact_id: str) -> tuple[ArtifactReference, bytes]:
        return self.queries.resolve_artifact(run_id, artifact_id)

    def journey_stat(self, run_id: str) -> tuple[int, int]:
        return self.queries.journey_stat(run_id)

    @classmethod
    def _demo_scenario(cls, cmd: StartRunCommand) -> str | None:
        """The scenario a demo run replays (the command's, else the default); ``None`` when live."""
        if cmd.mode != "demo":
            return None
        return cls._shipped_scenario(cmd.scenario or demo.DEFAULT_SCENARIO).name

    @staticmethod
    def _shipped_scenario(name: str) -> demo.DemoScenario:
        try:
            return demo.scenario(name)
        except KeyError as exc:
            raise RunServiceError("demo_scenario_unknown", str(exc.args[0])) from exc

    def _runtime(self, config: RunConfiguration) -> AbstractContextManager[RuntimeContext]:
        overrides: dict[str, str] = {}
        if config.s3_access_key_id_secret_selector is not None:
            overrides["s3_access_key_id_secret_selector"] = config.s3_access_key_id_secret_selector
        if config.s3_secret_access_key_secret_selector is not None:
            overrides["s3_secret_access_key_secret_selector"] = (
                config.s3_secret_access_key_secret_selector
            )
        effective_settings = (
            Settings.model_validate({**self._settings.model_dump(), **overrides})
            if overrides
            else self._settings
        )
        try:
            runtime = self._runtime_factory(
                effective_settings,
                mode=config.mode,
                bucket=config.bucket,
                reuse_bucket=config.reuse_bucket,
                on_heartbeat=self._on_heartbeat,
                scenario=config.scenario,
            )
        except (RuntimeConfigError, ProviderError) as exc:
            raise RunServiceError("runtime_unavailable", str(exc)) from exc

        return closing(runtime) if self._runtime_factory is build_runtime else nullcontext(runtime)

    def _advance(
        self,
        run: OpenRun,
        config: RunConfiguration,
        runtime: RuntimeContext | None = None,
    ) -> RunStatusView:
        store = run.store
        stop = run.snapshot().milestones.stop
        if stop is not None:
            self._record_stop(run, stop)
            return status_view(run.snapshot())
        with self._runtime(config) if runtime is None else nullcontext(runtime) as context:
            try:
                coordinator = context.coordinator(store)
            except RuntimeConfigError as exc:
                raise RunServiceError("runtime_unavailable", str(exc)) from exc
            advance = coordinator.advance(store, cursor=run.cursor())
            outcome = context.runner.run(advance) if context.runner else asyncio.run(advance)
        if isinstance(outcome, StageStopped):
            self._record_stop(run, outcome.fault)
        return status_view(run.snapshot())

    def _record_stop(self, run: OpenRun, fault: Fault) -> None:
        """The run ended (abort or a hard stop): record it once, so every later call sees it."""
        snapshot = run.snapshot()
        milestones, events = snapshot.milestones, snapshot.events
        if milestones.stopped_fault is not None:
            return
        run.store.append(
            RUN_STOPPED_EVENT,
            fault.model_dump(mode="json"),
            parent_ids=(milestones.stop_anchor or events[-1].event_id,),
        )


__all__ = [
    "RunQueryService",
    "RunService",
    "RunServiceError",
    "RunServiceErrorCode",
    "RuntimeFactory",
    "resolve_bucket",
]
