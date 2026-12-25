"""Commands and typed views shared by the three delivery surfaces."""

from typing import Annotated, Final, Literal

from pydantic import BeforeValidator, Field, StrictBool, StrictInt, model_validator

from traceome.domain.activity import ProjectedRunSummary
from traceome.domain.brief import TranscriptPointer
from traceome.domain.contracts import (
    BUCKET_NAME_RE,
    BucketName,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_uuid,
    coerce_list_to_tuple,
)
from traceome.domain.events import ArtifactReference, EventPointer
from traceome.domain.execution import ACTUALS_NOTE, JobActual, RunActuals, TokenActual
from traceome.domain.exploration import ReaderUsage
from traceome.domain.faults import Fault
from traceome.domain.handoffs import (
    RUN_CONFIGURED_EVENT,
    SCENARIO_NAME_RE,
    BucketMode,
    ReviewCheckpoint,
    RunConfiguration,
    ScenarioName,
    TargetHintTuple,
)
from traceome.domain.immutable import ReadOnlyJsonObject
from traceome.domain.lineage import FollowUpChoice
from traceome.domain.provenance import AgentNoteTuple, ArtifactCard
from traceome.domain.publication import PublicationPath
from traceome.domain.report import (
    ExplanatorySynthesis,
    ReportSections,
    RunPath,
    StoppedReportSections,
)
from traceome.domain.review import ReadOnlyConsequences, ReviewRefusalCode
from traceome.domain.review_subjects import review_subject
from traceome.domain.vocab import ReviewAction, ReviewKind, RunMode, RunState, StageName
from traceome.workflows.milestones import RunMilestones

RunServiceErrorCode = Literal[
    ReviewRefusalCode,
    "artifact_not_found",
    "brief_incomplete",
    "bucket_conflict",
    "bucket_invalid",
    "bucket_unresolved",
    "demo_scenario_unknown",
    "fastq_input_refused",
    "follow_up_input_changed",
    "follow_up_stale",
    "intent_conflict",
    "invalid_after_seq",
    "invalid_feed_level",
    "invalid_report_page",
    "invalid_window",
    "paper_refused",
    "parent_not_linked",
    "parent_unavailable",
    "proposal_incomplete",
    "report_changed",
    "report_format_unsupported",
    "report_incomplete",
    "report_not_published",
    "request_invalid",
    "review_decision_invalid",
    "review_unknown",
    "run_busy",
    "run_ended",
    "run_id_invalid",
    "run_not_configured",
    "run_not_found",
    "run_unreadable",
    "runtime_unavailable",
    "trace_incomplete",
    "trace_unavailable",
    "unauthorized",
]

ERROR_HTTP_STATUS: Final[dict[RunServiceErrorCode, int]] = {
    "run_not_found": 404,
    "artifact_not_found": 404,
    "review_unknown": 404,
    "run_id_invalid": 400,
    "request_invalid": 400,
    "demo_scenario_unknown": 400,
    "bucket_unresolved": 400,
    "bucket_conflict": 400,
    "bucket_invalid": 400,
    "fastq_input_refused": 400,
    "paper_refused": 400,
    "review_decision_invalid": 400,
    "review_decision_illegal": 400,
    "invalid_feed_level": 400,
    "intent_conflict": 409,
    "invalid_after_seq": 400,
    "invalid_window": 400,
    "unauthorized": 401,
    "run_busy": 409,
    "run_ended": 409,
    "report_not_published": 409,
    "report_changed": 409,
    "invalid_report_page": 400,
    "report_format_unsupported": 409,
    "report_incomplete": 409,
    "proposal_incomplete": 409,
    "follow_up_stale": 409,
    "parent_not_linked": 404,
    "parent_unavailable": 409,
    "follow_up_input_changed": 409,
    "trace_unavailable": 409,
    "trace_incomplete": 409,
    "brief_incomplete": 409,
    "review_decision_conflict": 409,
    "review_decision_stale": 409,
    "review_decision_basis_mismatch": 409,
    "runtime_unavailable": 503,
    "run_unreadable": 500,
    "run_not_configured": 500,
}

WEB_ERROR_MESSAGES: Final[dict[str, str]] = {
    "control_plane_unavailable": "Could not reach the control plane.",
    "invalid_response": "The control plane returned an unreadable record.",
    "run_not_found": "This run could not be found.",
    "run_unreadable": "The recorded events could not be reconciled.",
    "invalid_selection": "This link contains invalid or repeated fields.",
    "invalid_window": "That event is outside the recorded run.",
    "stage_unavailable": "This run had not reached that stage at the selected event.",
    "event_missing": "That event is not in this part of the Journey.",
    "event_changed": "That event belongs to a different stage.",
    "trace_incomplete": "The evidence for this selection could not be verified.",
    "item_missing": "This claim is missing from this review or publication.",
    "report_changed": "That edition is no longer active. Reopen the run to see the current report.",
    "trace_changed": "That review or publication has changed. Reopen the run to see its current items.",
    "trace_unavailable": "There is no item record at this point in the Journey.",
    "report_format_unsupported": "This report requires a different version of TraceOme.",
    "report_incomplete": "The report or its evidence could not be verified.",
    "report_not_published": "Explore opens after publication or when the run stops.",
    "invalid_report_page": "The report search or page range is invalid.",
}


class RunServiceError(ValueError):
    """A stable failure code and the detail safe to show on each surface."""

    def __init__(
        self, code: RunServiceErrorCode, detail: str, *, reader_usage: ReaderUsage | None = None
    ) -> None:
        self.code: RunServiceErrorCode = code
        self.detail = detail
        self.reader_usage = reader_usage
        super().__init__(f"{code}: {detail}")


def validated_run_id(run_id: str) -> str:
    try:
        return canonical_uuid(run_id, "run_id")
    except ValueError as exc:
        raise RunServiceError("run_id_invalid", str(exc)) from exc


class _Launch(StrictFrozenContract):
    intent_id: Uuid | None = None
    reuse: StrictBool = False
    reuse_bucket: BucketName | None = None

    @model_validator(mode="after")
    def _verify_source(self) -> "_Launch":
        if self.reuse_bucket is not None and not self.reuse:
            raise ValueError("reuse_bucket requires reuse")
        return self


class StartRunCommand(_Launch):
    """Start one run: the researcher's question, FASTQs in place, optional papers and hints."""

    sample_id: OneLine
    review_checkpoint: ReviewCheckpoint | None = None
    research_question: Text
    fastq_inputs: NonEmptyTuple[OneLine]
    """Read references stay in place. The Journey stores metadata only."""
    paper_paths: OneLineTuple = ()
    """Small local paper files (PDF / text) kept as content-addressed artifacts."""
    target_hints: TargetHintTuple = ()
    bucket: BucketName | None = None
    bucket_mode: BucketMode = "configured_bucket"
    mode: RunMode = "live"
    scenario: ScenarioName | None = None
    """The recorded demo scenario a ``demo`` run replays (default: the shipped default scenario).
    A ``live`` run names none."""
    requested_by: OneLine | None = None
    """Defaults to ``Settings.requested_by``."""
    s3_access_key_id_secret_selector: OneLine | None = None
    s3_secret_access_key_secret_selector: OneLine | None = None

    @model_validator(mode="after")
    def _distinct_inputs(self) -> "StartRunCommand":
        if len(set(self.fastq_inputs)) != len(self.fastq_inputs):
            raise ValueError("fastq_inputs must not repeat a location")
        if self.mode == "live" and self.scenario is not None:
            raise ValueError("a live run replays no demo scenario")
        if self.mode == "demo" and (
            self.s3_access_key_id_secret_selector is not None
            or self.s3_secret_access_key_secret_selector is not None
        ):
            raise ValueError("a demo run accepts no cloud secret selectors")
        return self


class FollowUpCommand(_Launch):
    """A new request bound to a parent head and a single selected revision."""

    through: EventPointer
    source: EventPointer
    research_question: Text
    review_checkpoint: ReviewCheckpoint | None = None
    requested_by: OneLine | None = None
    target_hints: TargetHintTuple | None = None
    include_original_papers: StrictBool = False
    paper_paths: OneLineTuple = ()


class FollowUpOptions(StrictFrozenContract):
    parent_run_id: Uuid
    report_id: Uuid
    through: EventPointer
    through_count: StrictInt = Field(gt=0)
    sample_id: OneLine
    research_question: Text
    paper_count: StrictInt = Field(ge=0)
    mode: RunMode
    default_reuse_bucket: BucketName | None = None
    choices: Annotated[
        tuple[FollowUpChoice, ...], Field(min_length=2), BeforeValidator(coerce_list_to_tuple)
    ]


class ReviewDecisionFields(StrictFrozenContract):
    """Shared review-answer payload used by ``SubmitReviewCommand`` and ``ReviewDecisionBody``."""

    request_event_id: Uuid
    action: ReviewAction
    payload: ReadOnlyJsonObject = Field(default_factory=dict, validate_default=True)
    reason: Text | None = None
    """The researcher's own words: the answer to an agent's question, or a note on any decision."""
    decided_by: OneLine | None = None
    """Defaults to ``Settings.requested_by``."""

    @model_validator(mode="after")
    def _payload_only_with_amend(self) -> "ReviewDecisionFields":
        if (self.action == "amend") != bool(self.payload):
            raise ValueError("payload must be a non-empty object if and only if action is 'amend'")
        return self


class SubmitReviewCommand(ReviewDecisionFields):
    """Answer one pending review. ``payload`` is the amendment object of an ``amend``."""

    run_id: Uuid


class DemoScenarioOption(StrictFrozenContract):
    """One recorded demo scenario a launcher can offer (``RunOptions.demo_scenarios``)."""

    name: ScenarioName
    source: Text
    """Which run it was recorded from (and whether that was a dev-cycle run)."""
    sample_id: OneLine
    research_question: Text
    target_count: StrictInt = Field(ge=0)


class SetupStatus(StrictFrozenContract):
    """Report startup requirements without exposing credentials."""

    nebius_api_key_set: bool = False
    s3_credentials_set: bool = False
    nebius_cli_available: bool = False
    nebius_profile_configured: bool = False
    worker_image_set: bool = False
    worker_secret_selectors_set: bool = False
    live_ready: bool = False
    """True when all live Nebius prerequisites (LLM key, S3 creds, CLI+profile, worker image, and worker SecretStash selectors) are set."""


class RunOptions(StrictFrozenContract):
    """Runtime choices available to the CLI and browser."""

    version: OneLine
    env: OneLine
    data_dir: OneLine
    modes: JsonTuple[RunMode] = ("live", "demo")
    default_mode: RunMode = "live"
    default_bucket: OneLine | None = None
    default_reuse_bucket: BucketName | None = None
    bucket_modes: JsonTuple[BucketMode] = (
        "same_as_fastq",
        "configured_bucket",
    )
    worker_image: OneLine | None = None
    default_model_name: OneLine
    requested_by: OneLine
    live_ready: bool
    """The local setup checks passed. The service does not contact the provider here."""
    setup: SetupStatus = Field(default_factory=SetupStatus)
    demo_scenarios: JsonTuple[DemoScenarioOption] = ()
    default_demo_scenario: ScenarioName | None = None

    @model_validator(mode="after")
    def _readiness(self) -> "RunOptions":
        if self.live_ready != self.setup.live_ready:
            raise ValueError("live_ready must agree with the setup checklist")
        return self


class PendingReviewView(StrictFrozenContract):
    """The review waiting for the researcher: code-written reason, agent notes kept apart."""

    request_event_id: Uuid
    request_id: Uuid
    kind: ReviewKind
    stage: StageName
    reason: Text
    legal_actions: JsonTuple[ReviewAction]
    consequences: ReadOnlyConsequences
    amendable_fields: OneLineTuple = ()
    subject: ReadOnlyJsonObject
    agent_notes: AgentNoteTuple = ()

    @model_validator(mode="after")
    def _subject(self) -> "PendingReviewView":
        review_subject(self.kind, self.stage, self.subject)
        return self


TERMINAL_RUN_STATES: Final[frozenset[RunState]] = frozenset({"completed", "stopped"})


class RunSummary(ProjectedRunSummary):
    """The recorded state plus any activity observed by this server."""

    active: bool = False


class RunStatusView(StrictFrozenContract):
    """One run as the Journey has it now."""

    run_id: Uuid
    mode: RunMode
    bucket: OneLine | None
    state: RunState
    pending_review: PendingReviewView | None = None
    stop: Fault | None = None
    """Why the run ended, as its latest ``RunStopped`` recorded (set iff ``state == "stopped"``)."""
    milestones: RunMilestones
    run_path: RunPath
    artifacts: JsonTuple[ArtifactCard] = ()
    transcripts: JsonTuple[TranscriptPointer] = ()

    @model_validator(mode="after")
    def _state_invariants(self) -> "RunStatusView":
        if (self.state == "stopped") != (self.stop is not None):
            raise ValueError("stop must be set if and only if state == 'stopped'")
        if (self.state == "paused") != (self.pending_review is not None):
            raise ValueError("pending_review must be set if and only if state == 'paused'")
        return self


class PublishedReportView(StrictFrozenContract):
    """The published report exactly as Stage 4 recorded it, plus cards and actuals."""

    kind: Literal["published"] = "published"
    run_id: Uuid
    report_id: Uuid
    basis_digest: OneLine
    sections: ReportSections
    publication: PublicationPath
    explanatory_synthesis: ExplanatorySynthesis | None = None
    """Agent-selected highlights resolved from the approved report."""
    markdown_artifact: ArtifactReference | None = None
    run_path: RunPath
    artifacts: JsonTuple[ArtifactCard] = ()
    actuals: RunActuals
    transcripts: JsonTuple[TranscriptPointer] = ()


class StoppedReportView(StrictFrozenContract):
    """Report the evidence available when the run stopped."""

    kind: Literal["stopped"] = "stopped"
    run_id: Uuid
    sections: StoppedReportSections
    run_path: RunPath
    artifacts: JsonTuple[ArtifactCard] = ()
    actuals: RunActuals
    transcripts: JsonTuple[TranscriptPointer] = ()


ReportView = Annotated[PublishedReportView | StoppedReportView, Field(discriminator="kind")]
"""``GET /runs/{id}/report``: a completed run's published report or a stopped run's closing one."""


__all__ = [
    "validated_run_id",
    "ACTUALS_NOTE",
    "BUCKET_NAME_RE",
    "BucketMode",
    "BucketName",
    "DemoScenarioOption",
    "JobActual",
    "PendingReviewView",
    "PublishedReportView",
    "RUN_CONFIGURED_EVENT",
    "ReportView",
    "ReviewDecisionFields",
    "RunActuals",
    "RunConfiguration",
    "RunMode",
    "RunOptions",
    "RunState",
    "RunStatusView",
    "RunSummary",
    "SCENARIO_NAME_RE",
    "ScenarioName",
    "SetupStatus",
    "StartRunCommand",
    "StoppedReportView",
    "SubmitReviewCommand",
    "TERMINAL_RUN_STATES",
    "TokenActual",
    "TranscriptPointer",
]
