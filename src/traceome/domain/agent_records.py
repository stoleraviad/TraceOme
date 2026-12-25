"""Validate one ordered Journey prefix and associate each agent event with its attempt."""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Annotated, ClassVar, Final, Literal, Self

from pydantic import AfterValidator, Field, JsonValue, StrictInt, model_validator

from traceome.domain.agent import (
    AgentUsageSummary,
    DigestLine,
    ItemProgress,
    ProgressMode,
    ResearcherQuestion,
)
from traceome.domain.brief import AgentBrief
from traceome.domain.contracts import (
    Digest,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_json,
    canonical_json_digest,
)
from traceome.domain.events import ArtifactReference, JourneyEvent, UuidTuple
from traceome.domain.faults import Fault, FaultKind
from traceome.domain.immutable import ReadOnlyDict, ReadOnlyJsonObject, read_only_json
from traceome.domain.provenance import AgentNoteTuple
from traceome.domain.review_subjects import AgentPauseSubject
from traceome.domain.vocab import (
    AGENT_STAGES,
    AgentRunOutcome,
    AgentStage,
    FaultClass,
    FinishReason,
    ToolCallStatus,
)

TOOL_CALL_RECORDED_EVENT = "ToolCallRecorded"
AGENT_RUN_STARTED_EVENT = "AgentRunStarted"
AGENT_RUN_FINISHED_EVENT = "AgentRunFinished"
MODEL_TURN_RECORDED_EVENT = "ModelTurnRecorded"
MODEL_RETRY_SCHEDULED_EVENT = "ModelRetryScheduled"
_MAX_DIGEST_LINES: Final = 40
_Natural = Annotated[StrictInt, Field(ge=0)]
_Positive = Annotated[StrictInt, Field(gt=0)]
_FrozenValue = Annotated[JsonValue, AfterValidator(read_only_json)]


def agent_work_id(journey_id: str, stage: str, role: str, sources: Mapping[str, str]) -> str:
    return canonical_json_digest(
        {"journey": journey_id, "stage": stage, "role": role, "sources": dict(sources)}
    )


class Paused(AgentPauseSubject):
    """A pause records the public question, the stage and the agent's own notes."""

    stage: OneLine
    reason: OneLine
    agent_notes: AgentNoteTuple = ()

    def review_subject(self) -> AgentPauseSubject:
        return AgentPauseSubject.model_validate(
            self.model_dump(include=set(AgentPauseSubject.model_fields))
        )


class AgentStopped(StrictFrozenContract):
    """Agent run stopped due to a classified operational, worker, or invariant fault."""

    fault: Fault
    run_event_id: Uuid
    usage: AgentUsageSummary


class AcceptedOutput(StrictFrozenContract):
    work_id: Digest
    output: _FrozenValue
    state: _FrozenValue

    @model_validator(mode="before")
    @classmethod
    def _legacy_empty_conflicts(cls, data: object) -> object:
        if isinstance(data, Mapping) and data.get("conflicts") in ([], ()):
            return {k: v for k, v in data.items() if k != "conflicts"}
        return data


class AgentRunStartedPayload(StrictFrozenContract):
    role: OneLine
    stage: AgentStage
    prompt_template_sha256: Digest
    prompt_rendered_sha256: Digest
    request_limit: _Positive
    tool_calls_limit: _Positive
    total_tokens_limit: _Positive | None = None
    progress: ProgressMode
    ask_researcher: bool
    continue_count: _Natural
    chain: UuidTuple
    work_id: Digest | None = None
    sources: Annotated[dict[OneLine, str], AfterValidator(ReadOnlyDict)] | None = None
    brief: AgentBrief | None = None
    brief_digest: Digest | None = None
    user_prompt_sha256: Digest | None = None
    retry_of: Uuid | None = None
    continued_from: Uuid | None = None
    instruction: Text | None = None

    @model_validator(mode="after")
    def _identity(self) -> Self:
        if self.stage == "agent":
            if self.brief is not None:
                raise ValueError("An agent brief requires a workflow stage")
        elif AGENT_STAGES.get(self.role) != self.stage:
            raise ValueError("Agent role does not belong to this stage")
        if (self.work_id is None) != (self.sources is None):
            raise ValueError("Work identity and source inputs must be recorded together")
        if self.continue_count != len(self.chain) or self.continued_from != (
            self.chain[-1] if self.chain else None
        ):
            raise ValueError("Continuation count and chain disagree")
        if self.instruction is not None and self.continued_from is None:
            raise ValueError("Only a continuation carries an instruction")
        if self.brief is None:
            if self.brief_digest is not None or self.user_prompt_sha256 is not None:
                raise ValueError("Incomplete brief receipt")
        elif (
            self.continued_from
            or self.brief.role != self.role
            or not self.user_prompt_sha256
            or canonical_json_digest(self.brief.model_dump(mode="json")) != self.brief_digest
        ):
            raise ValueError("Agent context digest missing or inconsistent")
        return self


class _Activity(StrictFrozenContract):
    role: OneLine
    run_event_id: Uuid
    request_number: _Positive


class ModelTurnRecordedPayload(_Activity):
    event_type: ClassVar[str] = MODEL_TURN_RECORDED_EVENT
    model_name: OneLine
    usage_source: Literal["scripted", "provider", "unmeasured"] | None = None
    input_tokens: _Natural
    output_tokens: _Natural
    reasoning_tokens: _Natural | None
    finish_reason: FinishReason | None
    tool_call_names: OneLineTuple
    retry_reasons: OneLineTuple
    has_text: bool


class ModelRetryScheduledPayload(_Activity):
    event_type: ClassVar[str] = MODEL_RETRY_SCHEDULED_EVENT
    attempt: _Positive
    fault: FaultKind
    message: Text
    told_agent: Text | None
    status_code: StrictInt | None
    error_type: OneLine | None
    delay_seconds: float = Field(ge=0, allow_inf_nan=False)


class ToolCallRecordedPayload(_Activity):
    event_type: ClassVar[str] = TOOL_CALL_RECORDED_EVENT
    tool_name: OneLine
    args: ReadOnlyJsonObject
    status: ToolCallStatus
    deferred_call_id: OneLine | None = None
    item_progress: ItemProgress | None = None
    result_ref: ArtifactReference | None = None
    result_fingerprint: Digest | None = None
    empty: bool | None = None
    progress: bool | None = None
    stuck: Literal["warn", "pause"] | None = None
    stuck_reason: OneLine | None = None
    refusal_reason: Text | None = None
    note: Text | None = None
    detail: Text | None = None
    error_type: OneLine | None = None
    fault_class: FaultClass | None = None

    @property
    def counted(self) -> bool:
        return self.status in ("succeeded", "replayed", "conflicted")

    @model_validator(mode="after")
    def _result(self) -> Self:
        if (self.stuck is None) != (self.stuck_reason is None):
            raise ValueError("A repeat decision must include its reason")
        if self.result_ref is not None and self.status not in ("succeeded", "replayed"):
            raise ValueError("Only a returned result can have an artifact")
        if self.result_ref and self.result_ref.artifact_id != f"sha256:{self.result_fingerprint}":
            raise ValueError("Tool result fingerprint does not match the saved result")
        if self.status == "blocked_repeat" and not self.stuck:
            raise ValueError("A blocked repeat must record the guard decision")
        return self


class ModelFailure(StrictFrozenContract):
    fault: FaultKind
    attempts: _Positive
    error_type: OneLine | None = None
    status_code: StrictInt | None = None
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    retry_after_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class AgentRunFinishedPayload(StrictFrozenContract):
    event_type: ClassVar[str] = AGENT_RUN_FINISHED_EVENT
    role: OneLine
    run_event_id: Uuid
    outcome: AgentRunOutcome
    continue_count: _Natural
    usage: AgentUsageSummary
    work_id: Digest | None = None
    accepted: AcceptedOutput | None = None
    pause: Paused | None = None
    stop: AgentStopped | None = None
    transcript_ref: ArtifactReference | None = None
    transcript: Annotated[list[ReadOnlyJsonObject], AfterValidator(read_only_json)] | None = None
    deferred_call_ids: OneLineTuple = ()
    model_error: ModelFailure | None = None

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        if (self.outcome == "paused_for_review") != (self.pause is not None) or (
            self.outcome == "stopped"
        ) != (self.stop is not None):
            raise ValueError("The recorded outcome must match the pause or stop")
        if (self.outcome == "completed" and self.work_id is not None) != (
            self.accepted is not None
        ):
            raise ValueError("Only completed checkpointed work can have an accepted output")
        if self.accepted is not None and self.accepted.work_id != self.work_id:
            raise ValueError("Accepted output belongs to another input revision")
        if self.model_error and self.outcome not in ("paused_for_review", "stopped"):
            raise ValueError("A successful or interrupted run cannot report a terminal model error")
        if self.stop and (
            self.stop.run_event_id != self.run_event_id or self.stop.usage != self.usage
        ):
            raise ValueError("Agent stop does not match its attempt")
        if self.pause:
            if (
                self.pause.role,
                self.pause.run_event_id,
                self.pause.continue_count,
                self.pause.usage,
            ) != (self.role, self.run_event_id, self.continue_count, self.usage):
                raise ValueError("Agent pause does not match its attempt")
            if (self.transcript_ref is None) == (self.transcript is None):
                raise ValueError(
                    "A pause requires one transcript to continue. Amend to start a fresh run"
                )
            if len(self.deferred_call_ids) != int(self.pause.cause == "question"):
                raise ValueError("A researcher question requires exactly one deferred call")
        elif (
            self.transcript_ref is not None or self.transcript is not None or self.deferred_call_ids
        ):
            raise ValueError("Only a pause can carry a transcript or a deferred question")
        return self


@dataclass(slots=True)
class AgentRun:
    """One attempt can remain open at the end of a prefix or after a process interruption."""

    start: JourneyEvent
    inputs: AgentRunStartedPayload
    usage: AgentUsageSummary = field(default_factory=AgentUsageSummary)
    turns: dict[str, ModelTurnRecordedPayload] = field(default_factory=dict)
    tools: dict[str, ToolCallRecordedPayload] = field(default_factory=dict)
    retries: dict[str, ModelRetryScheduledPayload] = field(default_factory=dict)
    finish: JourneyEvent | None = None
    result: AgentRunFinishedPayload | None = None

    @property
    def chain(self) -> tuple[str, ...]:
        return (*self.inputs.chain, self.start.event_id)


class AgentRecordError(ValueError):
    """A recorded attempt disagrees with its events."""


class AttemptCursor(StrictFrozenContract):
    """Check the next event without saving the prompt, transcript or tool results."""

    journey_id: Uuid
    stage: AgentStage
    role: OneLine
    work_id: Digest | None
    chain: UuidTuple
    last_id: Uuid
    outcome: AgentRunOutcome | None = None
    retried: bool = False
    request_limit: _Positive
    request_number: _Natural = 0
    retrying: bool = False
    can_retry_cut_off: bool = False
    retry_attempts: Annotated[dict[FaultKind, _Positive], AfterValidator(ReadOnlyDict)] = Field(
        default_factory=ReadOnlyDict
    )
    pending_tools: OneLineTuple = ()
    question: ResearcherQuestion | None = None
    deferred_call_id: OneLine | None = None
    usage: AgentUsageSummary = Field(default_factory=AgentUsageSummary)
    lines: tuple[DigestLine, ...] = ()
    omitted: _Natural = 0


def _start(
    event: JourneyEvent, inputs: AgentRunStartedPayload, runs: dict[str, AttemptCursor]
) -> AttemptCursor:
    if event.event_id in runs:
        raise AgentRecordError("Repeated agent attempt")
    prior = None
    if inputs.sources is not None and inputs.work_id != agent_work_id(
        event.journey_id, inputs.stage, inputs.role, inputs.sources
    ):
        raise AgentRecordError("Recorded agent inputs disagree with the work identity")
    if inputs.continued_from is not None:
        prior = runs.get(inputs.continued_from)
        if (
            not prior
            or prior.outcome != "paused_for_review"
            or (*prior.chain, inputs.continued_from) != inputs.chain
            or prior.role != inputs.role
            or prior.stage != inputs.stage
            or prior.journey_id != event.journey_id
            or prior.last_id not in event.parent_ids
        ):
            raise AgentRecordError("Continuation must follow the same role's paused attempt")
    if inputs.retry_of is not None:
        retry = runs.get(inputs.retry_of)
        if (
            not retry
            or not inputs.work_id
            or retry.work_id != inputs.work_id
            or retry.chain != inputs.chain
            or retry.outcome not in (None, "interrupted")
        ):
            raise AgentRecordError(
                "Retry must name an unfinished or interrupted attempt at the same work"
            )
        if retry.retried:
            raise AgentRecordError("This attempt has already been retried")
        runs[inputs.retry_of] = retry.validated_copy(update={"retried": True})
    return AttemptCursor(
        journey_id=event.journey_id,
        stage=inputs.stage,
        role=inputs.role,
        work_id=inputs.work_id,
        chain=inputs.chain,
        request_limit=inputs.request_limit,
        last_id=event.event_id,
        lines=prior.lines if prior else (),
        omitted=prior.omitted if prior else 0,
    )


def _check_artifact(event: JourneyEvent, reference: ArtifactReference | None) -> None:
    if event.artifact_references != ((reference,) if reference else ()) or (
        reference is not None
        and (
            reference.source_event_id != event.event_id or reference.journey_id != event.journey_id
        )
    ):
        raise AgentRecordError("Agent activity differs from its recorded artifact")


def _finish(state: AttemptCursor, event: JourneyEvent, result: AgentRunFinishedPayload) -> None:
    if result.outcome == "completed" and (state.request_number == 0 or state.retrying):
        raise AgentRecordError("Agent completion requires a recorded model turn")
    if result.work_id != state.work_id or result.continue_count != len(state.chain):
        raise AgentRecordError("Agent completion disagrees with the recorded work")
    if result.pause and result.pause.stage != state.stage:
        raise AgentRecordError("Agent pause belongs to a different stage")
    if result.stop and result.stop.fault.stage != state.stage:
        raise AgentRecordError("Agent stop belongs to a different stage")
    if result.usage != state.usage:
        raise AgentRecordError("Agent usage disagrees with recorded model turns or tool calls")
    if result.pause and (state.lines, state.omitted) != (
        result.pause.journey_digest,
        result.pause.omitted_digest_lines,
    ):
        raise AgentRecordError("Tool calls disagree with the recorded pause digest")
    if (
        result.pause
        and result.pause.cause == "question"
        and (
            not state.question
            or result.pause.question != state.question
            or (state.deferred_call_id and result.deferred_call_ids != (state.deferred_call_id,))
        )
    ):
        raise AgentRecordError("Question differs from the deferred tool call")
    _check_artifact(event, result.transcript_ref)


def _model_request(
    state: AttemptCursor, activity: ModelTurnRecordedPayload | ModelRetryScheduledPayload
) -> dict[str, object]:
    """Transport retries precede a response. A cut-off retry follows one on the same request."""
    retry = isinstance(activity, ModelRetryScheduledPayload)
    cut_off = retry and activity.fault == "cut_off"
    if cut_off and not state.can_retry_cut_off:
        raise AgentRecordError("Cannot retry a response that was not cut off")
    same_request = state.retrying or cut_off
    expected = state.request_number if same_request else state.request_number + 1
    if activity.request_number != expected:
        raise AgentRecordError("Agent request number disagrees with the previous activity")
    if expected > state.request_limit:
        raise AgentRecordError("Agent request limit exceeded")
    attempts = dict(state.retry_attempts) if same_request else {}
    if isinstance(activity, ModelRetryScheduledPayload):
        if activity.attempt != attempts.get(activity.fault, 0) + 1:
            raise AgentRecordError("Model retry attempt disagrees with the recorded fault count")
        attempts[activity.fault] = activity.attempt
    return {
        "request_number": expected,
        "retrying": retry,
        "retry_attempts": attempts,
        "can_retry_cut_off": isinstance(activity, ModelTurnRecordedPayload)
        and activity.finish_reason == "length",
        "pending_tools": activity.tool_call_names
        if isinstance(activity, ModelTurnRecordedPayload)
        else (),
    }


def _consume_call(state: AttemptCursor, call: ToolCallRecordedPayload) -> tuple[str, ...]:
    if call.request_number != state.request_number or call.tool_name not in state.pending_tools:
        raise AgentRecordError("Agent tool call has no matching request in the last model turn")
    index = state.pending_tools.index(call.tool_name)
    return state.pending_tools[:index] + state.pending_tools[index + 1 :]


type AgentActivity = (
    AgentRunStartedPayload
    | AgentRunFinishedPayload
    | ToolCallRecordedPayload
    | ModelTurnRecordedPayload
    | ModelRetryScheduledPayload
)

_ACTIVITY_TYPES = {
    cls.event_type: cls
    for cls in (
        AgentRunFinishedPayload,
        ModelTurnRecordedPayload,
        ToolCallRecordedPayload,
        ModelRetryScheduledPayload,
    )
}

AGENT_EVENT_TYPES = frozenset({AGENT_RUN_STARTED_EVENT, *_ACTIVITY_TYPES})


def usage_after(
    usage: AgentUsageSummary, activity: ModelTurnRecordedPayload | ToolCallRecordedPayload
) -> AgentUsageSummary:
    """Count only recorded model responses and counted tool calls, including on replay."""
    if isinstance(activity, ToolCallRecordedPayload):
        if not activity.counted:
            return usage
        return usage.validated_copy(update={"tool_calls": usage.tool_calls + 1})
    return AgentUsageSummary(
        requests=usage.requests + 1,
        tool_calls=usage.tool_calls,
        unmeasured_requests=usage.unmeasured_requests + int(activity.usage_source == "unmeasured"),
        input_tokens=usage.input_tokens + activity.input_tokens,
        output_tokens=usage.output_tokens + activity.output_tokens,
    )


def advance_agent(attempts: dict[str, AttemptCursor], event: JourneyEvent) -> AgentActivity | None:
    """Apply one event to the same attempt state used by full and incremental replay."""
    if event.event_type == AGENT_RUN_STARTED_EVENT:
        start = AgentRunStartedPayload.model_validate(event.payload)
        attempts[event.event_id] = _start(event, start, attempts)
        return start
    schema = _ACTIVITY_TYPES.get(event.event_type)
    if schema is None:
        return None
    activity = schema.model_validate(event.payload)
    uid = activity.run_event_id
    state = attempts.get(uid)
    if (
        not state
        or state.retried
        or state.outcome
        or state.journey_id != event.journey_id
        or activity.role != state.role
        or event.parent_ids != (state.last_id,)
    ):
        raise AgentRecordError("Agent activity has a missing, crossed or finished attempt")
    change: dict[str, object] = {"last_id": event.event_id}
    if isinstance(activity, AgentRunFinishedPayload):
        _finish(state, event, activity)
        change["outcome"] = activity.outcome
        change["pending_tools"] = ()
        change["retry_attempts"] = {}
        if not activity.pause:
            change["lines"] = ()
            change["omitted"] = 0
    elif isinstance(activity, ToolCallRecordedPayload):
        change["pending_tools"] = _consume_call(state, activity)
        if activity.status == "asked_researcher":
            if state.question or state.pending_tools != ("ask_researcher",):
                raise AgentRecordError("Only one question can be deferred")
            change["question"] = ResearcherQuestion.model_validate(activity.args)
            change["deferred_call_id"] = activity.deferred_call_id
        change["can_retry_cut_off"] = False
        _check_artifact(event, activity.result_ref)
        change["lines"], change["omitted"] = _extend_digest(state.lines, state.omitted, activity)
    else:
        change.update(_model_request(state, activity))
        change.update(question=None, deferred_call_id=None)
    if isinstance(activity, (ModelTurnRecordedPayload, ToolCallRecordedPayload)):
        change["usage"] = usage_after(state.usage, activity)
    attempts[uid] = state.validated_copy(update=change)
    return activity


def project_agent_runs(events: Iterable[JourneyEvent]) -> dict[str, AgentRun]:
    """Index one ordered Journey prefix by attempt, keeping incomplete attempts visible."""
    runs: dict[str, AgentRun] = {}
    states: dict[str, AttemptCursor] = {}
    seen: set[str] = set()
    journey = None
    for event in events:
        activity = advance_agent(states, event)
        if activity is None:
            continue
        if journey is None:
            journey = event.journey_id
        if event.journey_id != journey or event.event_id in seen:
            raise AgentRecordError("Agent activity must be distinct and belong to one Journey")
        seen.add(event.event_id)
        if isinstance(activity, AgentRunStartedPayload):
            runs[event.event_id] = AgentRun(event, activity)
            continue
        run = runs[activity.run_event_id]
        run.usage = states[activity.run_event_id].usage
        if isinstance(activity, AgentRunFinishedPayload):
            run.finish = event
            run.result = activity
        elif isinstance(activity, ToolCallRecordedPayload):
            run.tools[event.event_id] = activity
        elif isinstance(activity, ModelTurnRecordedPayload):
            run.turns[event.event_id] = activity
        else:
            run.retries[event.event_id] = activity
    return runs


def tool_calls_of(
    runs: Mapping[str, AgentRun], chain: Collection[str]
) -> tuple[ToolCallRecordedPayload, ...]:
    return tuple(call for uid, run in runs.items() if uid in chain for call in run.tools.values())


def build_journey_digest(
    events: Iterable[JourneyEvent],
    run_event_ids: Collection[str],
    *,
    max_lines: int = _MAX_DIGEST_LINES,
) -> tuple[tuple[DigestLine, ...], int]:
    if max_lines <= 0:
        raise ValueError("A digest requires a positive line limit")
    calls = tool_calls_of(project_agent_runs(events), run_event_ids)
    lines: tuple[DigestLine, ...] = ()
    omitted = 0
    for call in calls:
        lines, omitted = _extend_digest(lines, omitted, call, max_lines)
    return lines, omitted


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"


def _extend_digest(
    lines: tuple[DigestLine, ...],
    omitted: int,
    payload: ToolCallRecordedPayload,
    max_lines: int = _MAX_DIGEST_LINES,
) -> tuple[tuple[DigestLine, ...], int]:
    """Collapse consecutive equal calls and retain the most recent lines."""
    note_raw = (
        payload.stuck_reason
        or payload.note
        or payload.refusal_reason
        or payload.detail
        or payload.error_type
    )
    status = "refused" if payload.refusal_reason else payload.status
    empty = payload.empty is True
    stuck = payload.stuck
    line = DigestLine(
        request_number=payload.request_number,
        tool_name=payload.tool_name,
        args=_clip(canonical_json(payload.args), 160),
        status=f"{status}{' (empty)' if empty else ''}{f' [{stuck}]' if stuck else ''}",
        note=_clip(note_raw, 240) if note_raw else None,
    )
    previous = lines[-1] if lines else None
    if previous is not None and (
        previous.tool_name,
        previous.args,
        previous.status,
        previous.note,
    ) == (line.tool_name, line.args, line.status, line.note):
        return (*lines[:-1], previous.validated_copy(update={"times": previous.times + 1})), omitted
    if len(lines) >= max_lines:
        return (*lines[1:], line), omitted + 1
    return (*lines, line), omitted
