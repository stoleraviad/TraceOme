"""Run and record stage agents, enforce budgets and resume approved pauses."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn, get_args

from pydantic import BaseModel, JsonValue, ValidationError
from pydantic_ai import (
    DeferredToolRequests,
    DeferredToolResults,
    ModelSettings,
    RunContext,
    ToolDefinition,
    capture_run_messages,
)
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs, WrapToolExecuteHandler
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelTimeoutError,
    OutputTokenLimitExceeded,
    RetryModelRequest,
    ToolFailed,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    repair_messages,
)
from pydantic_ai.models import ModelRequestContext

from traceome.agents.attempt import AgentAttempt
from traceome.agents.guards import (
    LEDGER_METADATA_KEY,
    ItemProgressSource,
    ProgressState,
    RepeatedCallGuard,
    StuckDetector,
    StuckVerdict,
    ToolLedger,
    UnitCircuitBreaker,
    is_empty_result,
    result_fingerprint,
    tool_call_key,
    tool_json,
)
from traceome.agents.loop_agent import (
    ASK_RESEARCHER,
    AgentModel,
    LoopAgent,
    ToolRefusal,
    is_scripted_model,
)
from traceome.agents.loop_policy import RoleLoop
from traceome.agents.outcomes import (
    AgentCheckpoint,
    AgentCompleted,
    AgentOutcome,
    Continuation,
    StuckReport,
)
from traceome.agents.prompts import PromptSpec
from traceome.domain.agent import AgentUsageSummary, ItemProgress, ResearcherQuestion
from traceome.domain.agent_records import (
    AgentRun,
    AgentRunFinishedPayload,
    AgentRunStartedPayload,
    AgentStopped,
    ModelRetryScheduledPayload,
    ModelTurnRecordedPayload,
    Paused,
    ToolCallRecordedPayload,
    project_agent_runs,
    tool_calls_of,
)
from traceome.domain.brief import AgentBrief
from traceome.domain.contracts import canonical_json_digest, sha256_bytes
from traceome.domain.events import ArtifactReference
from traceome.domain.faults import (
    HTTP_STATUS_FAULTS,
    FaultClass,
    FaultKind,
    InvariantViolation,
    ProviderError,
    Reaction,
    RetryWindow,
    reason_evidence,
)
from traceome.domain.ports import ArtifactStore, JourneyStore
from traceome.domain.vocab import AgentStage, FinishReason, PauseCause
from traceome.observability import traced_span

SleepFn = Callable[[float], Awaitable[None]]

_NO_WORDS_ANSWER = "The researcher answered continue with no words; go on with what you have."

HaltRoute = Literal["pause", "policy", "stop"]


class _Halt(Exception):
    """Transport a pause, stop or policy decision from a model or tool hook to the loop."""

    def __init__(
        self,
        reason: str,
        *,
        route: HaltRoute,
        fault_class: FaultClass = "worker_failed",
        original_class: FaultClass | None = None,
        cause: PauseCause = "stuck",
        model_error: Mapping[str, JsonValue] | None = None,
    ) -> None:
        super().__init__(reason)
        self.cause: PauseCause = cause
        self.reason = reason
        self.route: HaltRoute = route
        self.fault_class: FaultClass = fault_class
        self.original_class: FaultClass = original_class or fault_class
        self.model_error = dict(model_error) if model_error is not None else None


def _model_fault(error: Exception) -> FaultKind:
    """Classify ``error``, raised by one model call."""
    if isinstance(error, ModelHTTPError):
        refused = 400 <= error.status_code < 500
        return HTTP_STATUS_FAULTS.get(error.status_code, "refused" if refused else "unknown")
    if isinstance(error, ModelTimeoutError) and error.phase in ("read", None):
        return "no_reply"
    if isinstance(error, ModelConnectionError):
        return "connection_failed"
    return "unknown"


def _has_complete_args(part: ToolCallPart) -> bool:
    # External constraint: A model can send an empty string before its first argument. An empty object is complete.
    if part.args is None or part.args == "":
        return False
    try:
        part.args_as_dict(raise_if_invalid=True)
    except (ValueError, AssertionError):
        return False
    return True


def _is_unusable_cut_off(response: ModelResponse) -> bool:
    """Whether the reply token cap ended ``response`` before it held one complete tool call."""
    return response.finish_reason == "length" and not any(
        isinstance(part, ToolCallPart) and _has_complete_args(part) for part in response.parts
    )


def _reply_timeout_seconds(settings: ModelSettings) -> float | None:
    """How long a request under ``settings`` waits for the model's reply."""
    timeout = settings.get("timeout")
    return timeout if timeout is None or isinstance(timeout, (int, float)) else timeout.read


def _safe_words(error: Exception | None) -> str | None:
    """The error's own message, unless it can quote the provider's reply."""
    source = (
        error.__cause__ if isinstance(error, (ModelAPIError, UnexpectedModelBehavior)) else error
    )
    if source is None or (source is not error and not isinstance(source, ValidationError)):
        return None
    return " ".join(str(reason_evidence(source)["reason"]).split())


def _describe_fault(fault: FaultKind, error: Exception | None, settings: ModelSettings) -> str:
    """Say in one line what went wrong with a model call made under ``settings``."""
    if fault == "cut_off":
        cap = settings.get("max_tokens")
        return (
            "the reply was cut off by the reply token cap "
            f"(max_tokens={cap if cap is not None else 'model default'}) "
            "before it gave a usable answer"
        )
    if fault == "no_reply":
        seconds = _reply_timeout_seconds(settings)
        limit = f"{seconds:g} s" if seconds is not None else "the client's own limit"
        return f"the model sent no reply within {limit}"
    name = type(error).__name__
    if isinstance(error, ModelHTTPError):
        return f"the model service answered HTTP {error.status_code} ({name})"
    if fault == "connection_failed":
        return f"the connection to the model service failed ({name})"
    words = _safe_words(error)
    return (
        f"the model call failed with an unrecognised error ({name}{f': {words}' if words else ''})"
    )


def _note_for_agent(fault: FaultKind, what: str, *, failed: int, reaction: Reaction) -> str:
    """Tell the agent why its last request gave no answer and what it may do about it."""
    advice = {
        "no_reply": "Nothing was received. Answer the same request again, in a smaller step.",
        "cut_off": "That reply was discarded. Answer again with a shorter reply that calls a tool.",
    }.get(fault, "Nothing of it was kept. Answer the same request again, differently if you can.")
    return (
        f"[model call failed] On your last request, {what}. {advice} "
        f"This is attempt {failed + 1} of {reaction.attempts}; "
        "if the last attempt fails too, this run pauses."
    )


def _args_as_mapping(args: ValidatedToolArgs) -> dict[str, Any]:
    # External constraint: Pydantic AI unwraps a single model in the schema but wraps it for execution.
    if len(args) == 1 and isinstance(request := next(iter(args.values())), BaseModel):
        return request.model_dump(mode="json")
    return args


def _item_of(deps: object, call: ToolCallPart, args: Mapping[str, Any]) -> ItemProgress | None:
    if isinstance(deps, ItemProgressSource):
        return deps.item_progress(call.tool_name, args)
    return None


def _state_of(deps: object) -> str | None:
    """The deps' working-state digest when they expose one (``ProgressState``), else ``None``."""
    return deps.progress_digest() if isinstance(deps, ProgressState) else None


def _clean_one_line(text: str, fallback: str) -> str:
    cleaned = " ".join(text.split())
    return cleaned if cleaned else fallback


@dataclass(slots=True)
class _RunTurnState:
    """Minimal turn state shared between the composable recording, retry and guard capabilities."""

    single_question: bool = False
    last_finish_reason: FinishReason | None = None
    request_settings: ModelSettings = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.request_settings is None:
            self.request_settings = {}


class _ToolGuardCapability(AbstractCapability[Any]):
    """Enforce repeat/stuck/circuit-breaker guards, run-local read cache and tool ledger."""

    def __init__(
        self,
        *,
        loop: RoleLoop,
        attempt: AgentAttempt,
        turn_state: _RunTurnState,
        seed_history: Sequence[ToolCallRecordedPayload] = (),
    ) -> None:
        self._loop = loop
        self._attempt = attempt
        self._turn_state = turn_state
        self._repeat_guard = RepeatedCallGuard(progress=loop.settings.progress)
        self._cache: dict[tuple[str, str], JsonValue | ArtifactReference] = {}
        self.ledger = ToolLedger(attempt.load_result)
        self._stuck: dict[str | None, StuckDetector] = {}
        self._breaker = UnitCircuitBreaker(loop.settings.guard_config)
        self._replay(seed_history)

    def _replay(self, history: Sequence[ToolCallRecordedPayload]) -> None:
        """Recover known results and read-only tool responses from the paused attempts."""
        for payload in history:
            if not payload.counted or payload.refusal_reason:
                continue
            if payload.result_fingerprint:
                self._repeat_guard.remember_result(payload.result_fingerprint)
            ref = payload.result_ref
            if ref is None:
                continue
            tool_name, args = payload.tool_name, payload.args
            self.ledger.add(tool_name, args, ref)
            if not self._loop.tool(tool_name).mutating:
                self._cache[tool_call_key(tool_name, args)] = ref

    def _cached_result(self, key: tuple[str, str]) -> JsonValue:
        cached = self._cache[key]
        if not isinstance(cached, ArtifactReference):
            return cached
        value = self._attempt.load_result(cached)
        self._cache[key] = value
        return value

    async def for_run(self, ctx: RunContext[Any]) -> "_ToolGuardCapability":
        """One instance per agent run: set the working-state baseline and return ``self``."""
        self._repeat_guard.baseline(_state_of(ctx.deps))
        return self

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        failure = self._breaker.end_turn()
        if failure is not None:
            raise _Halt(failure, route="pause")
        self.ledger.begin_request()
        return request_context

    def _detector(self, item: ItemProgress | None) -> StuckDetector:
        key = item.item_id if item else None
        if key not in self._stuck:
            self._stuck[key] = StuckDetector(warnings=self._loop.settings.stuck_warnings)
        return self._stuck[key]

    def _loop_verdict(self, verdict: StuckVerdict, item: ItemProgress | None) -> None:
        if verdict.action == "pause":
            raise _Halt(verdict.reason, route="pause")
        focus = f" on {item.label}" if item else ""
        raise ToolFailed(
            f"Loop warning: {verdict.reason}. You are looping without progress. Change approach, "
            "finish with your result, or end with report_stuck explaining what blocks you. "
            f"The next loop{focus} pauses this run for the researcher."
        )

    def _refuse_repeat(
        self, call: ToolCallPart, args: Mapping[str, Any], item: ItemProgress | None
    ) -> None:
        if self._loop.tool(call.tool_name).allow_repeat or not self._repeat_guard.is_repeat(
            call.tool_name,
            args,
            item=item,
        ):
            return
        focus = f" on {item.label}" if item else ""
        verdict = self._detector(item).trigger(
            "repeat",
            f"repeated call to {call.tool_name!r}{focus} with identical arguments and no new results "
            "since it last ran",
        )
        self._attempt.tool(
            call,
            args,
            "blocked_repeat",
            item=item,
            stuck=verdict.action,
            stuck_reason=verdict.reason,
        )
        self._loop_verdict(verdict, item)

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Loop guard first, then the Run Tool Cache, then the tool itself."""
        inputs = _args_as_mapping(args)
        if call.tool_name == ASK_RESEARCHER:
            if not self._turn_state.single_question:
                detail = "Send one question in its own turn. No question was submitted."
                self._attempt.tool(call, inputs, "failed", detail=detail)
                raise ToolFailed(detail)
            self._attempt.tool(call, inputs, "asked_researcher", deferred_call_id=call.tool_call_id)
            return await handler(args)
        item = _item_of(ctx.deps, call, inputs)
        self._refuse_repeat(call, inputs, item)
        key = tool_call_key(call.tool_name, inputs)
        if self._loop.tool(call.tool_name).mutating or key not in self._cache:
            return await handler(args)
        value = self._cached_result(key)
        fingerprint = result_fingerprint(value)
        self._repeat_guard.record(call.tool_name, inputs, fingerprint=fingerprint, item=item)
        self.ledger.add(call.tool_name, inputs, value)
        self._attempt.tool(
            call,
            inputs,
            "replayed",
            item=item,
            result=value,
            keep_result=True,
            result_fingerprint=fingerprint,
            progress=False,
        )
        return {
            "note": "Identical earlier call; this is its cached result (not re-run).",
            "result": value,
        }

    async def after_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        inputs = _args_as_mapping(args)
        tool = self._loop.tool(call.tool_name)
        item = _item_of(ctx.deps, call, inputs)
        if isinstance(result, ToolRefusal):
            self._repeat_guard.record(call.tool_name, inputs, fingerprint=None, item=item)
            reply = result.model_dump(mode="json")
            refusal_verdict = (
                self._detector(item).observe_result(
                    call.tool_name, empty=True, limit=tool.empty_result_limit
                )
                if tool.refusal_is_empty
                else None
            )
            self._attempt.tool(
                call,
                inputs,
                "succeeded",
                item=item,
                result=reply,
                keep_result=True,
                refusal_reason=result.error,
                result_fingerprint=result_fingerprint(reply),
                progress=False,
                stuck=refusal_verdict.action if refusal_verdict else None,
                stuck_reason=refusal_verdict.reason if refusal_verdict else None,
            )
            if refusal_verdict is not None:
                self._loop_verdict(refusal_verdict, item)
            return reply
        fingerprint = result_fingerprint(result)
        empty = is_empty_result(result)
        state = _state_of(ctx.deps) if tool.mutating else None
        progressed = self._repeat_guard.record(
            call.tool_name,
            inputs,
            fingerprint=fingerprint,
            mutating=tool.mutating,
            state=state,
            item=item,
        )
        self._breaker.record_progress()
        verdict = self._detector(item).observe_result(
            call.tool_name, empty=empty, limit=tool.empty_result_limit
        )
        cached: JsonValue | None = None
        if not tool.mutating:
            cached = tool_json(result)
            self._cache[tool_call_key(call.tool_name, inputs)] = cached
            self.ledger.add(call.tool_name, inputs, cached)
        self._attempt.tool(
            call,
            inputs,
            "succeeded",
            result=cached,
            keep_result=not tool.mutating,
            item=item,
            result_fingerprint=fingerprint,
            empty=empty,
            progress=progressed,
            stuck=verdict.action if verdict else None,
            stuck_reason=verdict.reason if verdict else None,
        )
        if verdict is not None:
            self._loop_verdict(verdict, item)
        return result

    async def on_tool_execute_error(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        """Record the failed call and tell the model when it can try a different tool."""
        inputs = _args_as_mapping(args)
        if isinstance(error, _Halt):
            raise error
        if isinstance(error, InvariantViolation):
            self._attempt.tool(
                call, inputs, "failed", error_type=type(error).__name__, detail=error.detail
            )
            raise error
        if isinstance(error, ProviderError):
            self._attempt.tool(
                call,
                inputs,
                "provider_failed",
                fault_class=error.fault_class,
                detail=error.detail,
            )
            what = f"({error.fault_class}): {error.detail}"
        else:
            name = type(error).__name__
            detail = _clean_one_line(str(reason_evidence(error)["reason"]), name)
            self._attempt.tool(call, inputs, "failed", error_type=name, detail=detail)
            what = f"with an unexpected error ({name}): {detail}"
        msg = f"Tool {call.tool_name} failed {what}. Try an alternative source or approach."
        self._breaker.record_failure(msg)
        raise ToolFailed(msg)


class _TurnRecorderCapability(AbstractCapability[Any]):
    """Record every completed model turn and capture pending retry reasons."""

    def __init__(self, *, attempt: AgentAttempt, turn_state: _RunTurnState) -> None:
        self._attempt = attempt
        self._turn_state = turn_state
        self._pending_retry_reasons: tuple[str, ...] = ()

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        self._attempt.request_number += 1
        retry_reasons: list[str] = []
        if request_context.messages:
            latest_msg = request_context.messages[-1]
            if isinstance(latest_msg, ModelRequest):
                for part in latest_msg.parts:
                    if isinstance(part, RetryPromptPart):
                        message = part.model_response()
                    elif isinstance(part, ToolReturnPart) and part.outcome == "retried":
                        message = part.model_response_str()
                    elif isinstance(part, RetryFeedbackPart):
                        message = str(part.content)
                    else:
                        continue
                    text = _clean_one_line(message.replace("\0", " "), "retry_requested")
                    retry_reasons.append(text[:240].rstrip())
        self._pending_retry_reasons = tuple(retry_reasons)
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        self._turn_state.last_finish_reason = response.finish_reason
        turn = ModelTurnRecordedPayload(
            role=self._attempt.inputs.role,
            request_number=self._attempt.request_number,
            model_name=response.model_name or "unknown",
            usage_source="unmeasured"
            if response.usage.unmeasured_requests
            else "scripted"
            if is_scripted_model(ctx.model)
            else "provider",
            run_event_id=self._attempt.run_id,
            input_tokens=response.usage.input_tokens or 0,
            output_tokens=response.usage.output_tokens or 0,
            reasoning_tokens=response.usage.output_reasoning_tokens,
            finish_reason=response.finish_reason,
            tool_call_names=tuple(
                part.tool_name for part in response.parts if isinstance(part, ToolCallPart)
            ),
            retry_reasons=self._pending_retry_reasons,
            has_text=any(
                isinstance(part, TextPart) and bool(part.content.strip()) for part in response.parts
            ),
        )
        self._turn_state.single_question = turn.tool_call_names == (ASK_RESEARCHER,)
        self._attempt.record(turn)
        self._pending_retry_reasons = ()
        return response


class _ModelRetryCapability(AbstractCapability[Any]):
    """Retry transient model/cut-off failures per FailurePolicy and record retry schedules."""

    def __init__(
        self,
        *,
        loop: RoleLoop,
        attempt: AgentAttempt,
        turn_state: _RunTurnState,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self._failure_policy = loop.settings.failure_policy
        self._attempt = attempt
        self._turn_state = turn_state
        self._sleep = sleep
        self._retries = RetryWindow(self._failure_policy)
        self._failure_note: str | None = None

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        self._turn_state.request_settings = request_context.model_settings or {}
        self._retries = RetryWindow(self._failure_policy)
        self._failure_note = None
        return request_context

    async def prepare_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Tell the agent why its last attempt failed; the note is sent, never kept in the history."""
        if self._failure_note is not None:
            request_context.messages = [
                *request_context.messages,
                ModelRequest.user_text_prompt(self._failure_note),
            ]
        return request_context

    async def on_model_request_error(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        if isinstance(error, (UsageLimitExceeded, UserError, InvariantViolation)):
            raise error
        return await self._react(_model_fault(error), error)

    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        if _is_unusable_cut_off(response):
            await self._react("cut_off")
        return response

    async def _react(self, fault: FaultKind, error: Exception | None = None) -> NoReturn:
        """Try the failed model call again as its ``Reaction`` says, or ask the researcher."""
        settings = self._turn_state.request_settings
        what = _describe_fault(fault, error, settings)
        error_type = type(error).__name__ if error is not None else None
        status_code = error.status_code if isinstance(error, ModelHTTPError) else None
        retry_after = error.retry_after if isinstance(error, ModelHTTPError) else None
        wait = self._retries.next_wait(fault, retry_after=retry_after)
        failed = self._retries.attempts(fault)
        if wait is not None:
            reaction = self._failure_policy.reaction(fault)
            if reaction.tell_agent:
                self._failure_note = _note_for_agent(fault, what, failed=failed, reaction=reaction)
            self._attempt.record(
                ModelRetryScheduledPayload(
                    role=self._attempt.inputs.role,
                    run_event_id=self._attempt.run_id,
                    request_number=self._attempt.request_number,
                    attempt=failed,
                    fault=fault,
                    message=what,
                    told_agent=self._failure_note,
                    status_code=status_code,
                    error_type=error_type,
                    delay_seconds=wait,
                )
            )
            await self._sleep(wait)
            raise RetryModelRequest()

        model_error: dict[str, JsonValue] = {"fault": fault, "attempts": failed}
        if error_type is not None:
            model_error["error_type"] = error_type
        if status_code is not None:
            model_error["status_code"] = status_code
        if fault == "no_reply":
            model_error["timeout_seconds"] = _reply_timeout_seconds(settings)
        reason = f"{what}; gave up after {failed} attempt{'' if failed == 1 else 's'}"
        if retry_after is not None:
            model_error["retry_after_seconds"] = retry_after
            reason += f"; the service asked to wait {retry_after:g} s"
        if fault == "cut_off":
            raise _Halt(reason, route="pause", cause="truncated", model_error=model_error)
        raise _Halt(
            reason,
            route="policy",
            fault_class="rejected" if fault == "refused" else "exhausted",
            original_class="rejected" if fault == "refused" else "transient",
            model_error=model_error,
        ) from error


@dataclass(frozen=True, slots=True)
class _PriorRun:
    """A checked continuation and the tool history available to its new attempt."""

    pause: Paused
    chain: tuple[str, ...]
    finished_event_id: str
    seed: tuple[ToolCallRecordedPayload, ...]
    transcript: list[ModelMessage]
    deferred_call_ids: tuple[str, ...]


def _load_transcript(
    finished: AgentRunFinishedPayload, artifacts: ArtifactStore | None
) -> list[ModelMessage]:
    if finished.transcript_ref is not None:
        if artifacts is None:
            raise ValueError("a continued run needs the artifact store to read its transcript")
        messages = ModelMessagesTypeAdapter.validate_json(
            artifacts.get_bytes(finished.transcript_ref)
        )
    else:
        messages = ModelMessagesTypeAdapter.validate_python(finished.transcript)
    if finished.pause and finished.pause.cause == "question":
        last = next((m for m in reversed(messages) if isinstance(m, ModelResponse)), None)
        calls = [p for p in last.parts if isinstance(p, ToolCallPart)] if last else []
        if (
            len(calls) != 1
            or calls[0].tool_name != ASK_RESEARCHER
            or (calls[0].tool_call_id,) != finished.deferred_call_ids
            or not finished.pause.question
            or calls[0].args_as_dict() != finished.pause.question.model_dump()
        ):
            raise ValueError("Transcript differs from the deferred question")
    return messages


def _load_prior(
    runs: Mapping[str, AgentRun],
    continuation: Continuation,
    role: str,
    stage: AgentStage,
    artifacts: ArtifactStore | None,
) -> _PriorRun:
    paused_id = continuation.paused_run_event_id
    run = runs.get(paused_id)
    if run is None or run.finish is None or run.result is None:
        raise ValueError(f"continuation names no finished agent run: {paused_id}")
    if run.inputs.role != role:
        raise ValueError(f"continuation run {paused_id} belongs to another role")
    if run.inputs.stage != stage:
        raise ValueError(f"continuation run {paused_id} belongs to another stage")
    pause = run.result.pause
    if pause is None:
        raise ValueError(f"continuation run {paused_id} did not pause")
    return _PriorRun(
        pause=pause,
        chain=run.chain,
        finished_event_id=run.finish.event_id,
        seed=tool_calls_of(runs, run.chain),
        transcript=_load_transcript(run.result, artifacts),
        deferred_call_ids=run.result.deferred_call_ids,
    )


_CONTINUE_DIRECTIVES: Mapping[PauseCause, str] = {
    "stuck": (
        "Do not repeat a call or an approach above that was refused or kept failing: try another "
        "way, or finish with what you have."
    ),
    "budget": "You have a fresh turn and tool-call budget.",
    "truncated": (
        "That reply reached the reply token cap. Take a shorter step now: make one direct tool "
        "call or give a short final answer."
    ),
}
"""What each resumed pause tells the agent. A ``question`` is answered as its tool call instead."""


if set(_CONTINUE_DIRECTIVES) != set(get_args(PauseCause)) - {"question"}:
    raise RuntimeError("Each non-question pause requires a continuation directive")


def _continue_note(prior: _PriorRun, answer: str) -> str:
    """The user message that resumes a non-question pause: why it paused and what to do now."""
    return (
        f"[continue #{len(prior.chain)}] The researcher approved continuing after your last "
        f"attempt paused ({prior.pause.cause}: {prior.pause.reason}). {_CONTINUE_DIRECTIVES[prior.pause.cause]}\n"
        f"Researcher instruction: {answer}"
    )


def _question_from(requests: DeferredToolRequests) -> tuple[ResearcherQuestion, tuple[str, ...]]:
    asks = [c for c in requests.calls if c.tool_name == ASK_RESEARCHER]
    if len(asks) != 1 or len(requests.calls) != 1 or requests.approvals:
        raise ValueError("only ask_researcher may defer a call in the default agent loop")
    metadata = requests.metadata.get(asks[0].tool_call_id)
    if not metadata:
        raise ValueError("A deferred question must include the researcher prompt")
    question = ResearcherQuestion.model_validate(metadata.get("question"))
    return question, (asks[0].tool_call_id,)


async def run_agent_loop[DepsT, OutputT](
    loop_agent: LoopAgent[DepsT, OutputT],
    *,
    prompt: PromptSpec,
    user_prompt: str,
    deps: DepsT,
    journey: JourneyStore,
    stage: AgentStage = "agent",
    model: AgentModel = None,
    parent_ids: Sequence[str] = (),
    continuation: Continuation | None = None,
    sleep: SleepFn = asyncio.sleep,
    artifacts: ArtifactStore | None = None,
    checkpoint: AgentCheckpoint | None = None,
    brief: AgentBrief | None = None,
) -> AgentOutcome[OutputT]:
    """Start a fresh stage agent or resume the transcript of an approved pause."""
    loop = loop_agent.loop
    settings = loop.settings
    role = loop.role
    runs = project_agent_runs(journey.events()) if checkpoint or continuation else {}
    work_id = None
    retry_of = None
    if checkpoint is not None:
        work_id = checkpoint.work_id(journey.journey_id, stage, role)
        recovered, retry_of = checkpoint.recover(
            runs,
            work_id=work_id,
            role=role,
            stage=stage,
            output_type=loop_agent.output_type,
        )
        if recovered is not None:
            return recovered
    prior = (
        _load_prior(runs, continuation, role, stage, artifacts)
        if continuation is not None
        else None
    )
    chain = prior.chain if prior is not None else ()
    continue_count = len(chain)
    inputs = AgentRunStartedPayload(
        role=role,
        stage=stage,
        prompt_template_sha256=prompt.template_sha256,
        prompt_rendered_sha256=prompt.rendered_sha256,
        request_limit=settings.request_limit,
        tool_calls_limit=settings.tool_calls_limit,
        total_tokens_limit=settings.total_tokens_limit,
        progress=settings.progress,
        ask_researcher=settings.ask_researcher,
        continue_count=continue_count,
        chain=chain,
        work_id=work_id,
        sources=dict(checkpoint.sources) if checkpoint else None,
        brief=brief,
        brief_digest=canonical_json_digest(brief.model_dump(mode="json")) if brief else None,
        user_prompt_sha256=sha256_bytes(user_prompt.encode("utf-8")) if brief else None,
        retry_of=retry_of,
        continued_from=continuation.paused_run_event_id if continuation else None,
        instruction=continuation.instruction if continuation else None,
    )
    parents = (*parent_ids, prior.finished_event_id) if prior else parent_ids
    attempt = AgentAttempt(inputs, journey, artifacts, tuple(dict.fromkeys(parents)))
    turn_state = _RunTurnState()
    tool_guard = _ToolGuardCapability(
        loop=loop,
        attempt=attempt,
        turn_state=turn_state,
        seed_history=prior.seed if prior else (),
    )
    turn_recorder = _TurnRecorderCapability(attempt=attempt, turn_state=turn_state)
    model_retry = _ModelRetryCapability(
        loop=loop,
        attempt=attempt,
        turn_state=turn_state,
        sleep=sleep,
    )
    transcript: list[ModelMessage] = []
    run_prompt: str | None = user_prompt
    history: list[ModelMessage] | None = None
    deferred_results: DeferredToolResults | None = None
    if prior is not None and continuation is not None:
        answer = continuation.instruction or _NO_WORDS_ANSWER
        if prior.pause.cause == "question":
            run_prompt = None
            history = prior.transcript
            deferred_results = DeferredToolResults(calls={prior.deferred_call_ids[0]: answer})
        else:
            run_prompt = _continue_note(prior, answer)
            history = repair_messages(prior.transcript, repair_last_response=True)

    policy = settings.failure_policy
    try:
        try:
            with capture_run_messages() as transcript, traced_span("traceome.agent.run") as span:
                result = await loop_agent.agent.run(
                    run_prompt,
                    deps=deps,
                    instructions=prompt.rendered_text,
                    model=model,
                    usage_limits=settings.usage_limits,
                    message_history=history,
                    deferred_tool_results=deferred_results,
                    metadata={LEDGER_METADATA_KEY: tool_guard.ledger},
                    capabilities=[tool_guard, model_retry, turn_recorder],
                )
                span.set(
                    **{
                        "gen_ai.usage.input_tokens": attempt.usage.input_tokens,
                        "gen_ai.usage.output_tokens": attempt.usage.output_tokens,
                        "traceome.unmeasured_requests": attempt.usage.unmeasured_requests,
                    }
                )
        except _Halt as halt:
            if halt.route == "pause" or (
                halt.route == "policy" and policy.route(halt.fault_class) == "review"
            ):
                return attempt.pause(
                    transcript, halt.cause, halt.reason, model_error=halt.model_error
                )
            return attempt.stop(
                halt.fault_class, halt.original_class, halt.reason, model_error=halt.model_error
            )
        except UsageLimitExceeded:
            used, limits = attempt.usage, settings.usage_limits
            spent = [
                f"requests {used.requests}/{limits.request_limit}",
                f"tool calls {used.tool_calls}/{limits.tool_calls_limit}",
            ]
            if limits.total_tokens_limit is not None:
                tokens = used.input_tokens + used.output_tokens
                spent.append(f"tokens {tokens}/{limits.total_tokens_limit}")
            return attempt.pause(
                transcript, "budget", f"{role} reached its budget for one run ({', '.join(spent)})"
            )
        except UnexpectedModelBehavior as exc:
            if (
                isinstance(exc, OutputTokenLimitExceeded)
                or turn_state.last_finish_reason == "length"
            ):
                return attempt.pause(
                    transcript,
                    "truncated",
                    _describe_fault("cut_off", exc, turn_state.request_settings),
                )
            detail = f"{role} kept breaking its output rules ({type(exc).__name__})"
            if policy.route("semantic") == "review":
                return attempt.pause(transcript, "stuck", detail)
            return attempt.stop("semantic", "semantic", detail)
        except InvariantViolation as exc:
            return attempt.stop(
                "invariant",
                "invariant",
                f"{role} broke the rule {exc.invariant_id}: {exc.detail}",
                invariant_id=exc.invariant_id,
            )
        # Fault boundary: Keep provider error details out of recorded agent failures.
        except Exception as exc:  # noqa: BLE001
            return attempt.stop(
                "worker_failed",
                "worker_failed",
                f"unexpected agent runtime error ({type(exc).__name__})",
            )

        output = result.output
        if isinstance(output, DeferredToolRequests):
            try:
                question, call_ids = _question_from(output)
            except ValueError as exc:
                return attempt.stop(
                    "invariant", "invariant", str(exc), invariant_id="only-ask-researcher-defers"
                )
            return attempt.pause(
                transcript,
                "question",
                f"{role} asks the researcher a question",
                notes=(
                    question.found_so_far,
                    f"Conflict: {question.conflict}",
                    f"Question: {question.question}",
                ),
                question=question,
                deferred_call_ids=call_ids,
            )
        if isinstance(output, StuckReport):
            return attempt.pause(
                transcript,
                "stuck",
                f"{role} reported it is stuck",
                notes=(f"{output.found_so_far}\n\nBlocker: {output.blocker}",),
            )
        accepted = (
            checkpoint.accepted(work_id, loop_agent.output_type, output)
            if checkpoint is not None and work_id is not None
            else None
        )
        attempt.finish("completed", accepted=accepted)
        return AgentCompleted(
            output=output,
            state=accepted.state if accepted else None,
            run_event_id=attempt.run_id,
            usage=attempt.usage,
            continue_count=continue_count,
        )
    finally:
        attempt.interrupt_if_open()


__all__ = [
    "AgentCompleted",
    "AgentOutcome",
    "AgentStopped",
    "AgentUsageSummary",
    "Paused",
    "run_agent_loop",
]
