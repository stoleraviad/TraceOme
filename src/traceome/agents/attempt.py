"""Persist one ordered agent attempt from its inputs to its last acknowledged event."""

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ToolCallPart

from traceome.agents.guards import canonical_tool_args
from traceome.domain.agent import AgentUsageSummary, ItemProgress, ResearcherQuestion
from traceome.domain.agent_records import (
    AGENT_RUN_STARTED_EVENT,
    AcceptedOutput,
    AgentRunFinishedPayload,
    AgentRunStartedPayload,
    AgentStopped,
    ModelRetryScheduledPayload,
    ModelTurnRecordedPayload,
    Paused,
    ToolCallRecordedPayload,
    build_journey_digest,
    usage_after,
)
from traceome.domain.contracts import canonical_json
from traceome.domain.events import ArtifactReference
from traceome.domain.faults import Fault
from traceome.domain.ports import ArtifactStore, JourneyStore
from traceome.domain.provenance import agent_note
from traceome.domain.vocab import (
    AgentRunOutcome,
    FaultClass,
    PauseCause,
    ToolCallStatus,
)


class AgentAttempt:
    """Only an acknowledged append can become the parent of the next receipt."""

    def __init__(
        self,
        inputs: AgentRunStartedPayload,
        journey: JourneyStore,
        artifacts: ArtifactStore | None,
        parents: Sequence[str],
    ) -> None:
        self.inputs = inputs
        self._journey = journey
        self._artifacts = artifacts
        payload = {k: v for k, v in inputs.model_dump(mode="json").items() if v is not None}
        if inputs.continued_from:
            payload["instruction"] = inputs.instruction
        self.run_id = journey.append(AGENT_RUN_STARTED_EVENT, payload, parent_ids=parents).event_id
        self._parent: str | None = self.run_id
        self.usage = AgentUsageSummary()
        self.request_number = 0

    def record(
        self,
        activity: ModelTurnRecordedPayload
        | ModelRetryScheduledPayload
        | ToolCallRecordedPayload
        | AgentRunFinishedPayload,
        *,
        event_id: str | None = None,
        artifact: ArtifactReference | None = None,
    ) -> None:
        """A lost acknowledgement leaves an unknown outcome. Replay resolves it before more work."""
        if self._parent is None:
            raise RuntimeError("Cannot extend a finished or unconfirmed agent attempt")
        payload = activity.model_dump(mode="json", include=activity.model_fields_set)
        if isinstance(activity, AgentRunFinishedPayload) and activity.model_error is not None:
            payload["model_error"] = activity.model_error.model_dump(
                mode="json", exclude_unset=True
            )
        parent, self._parent = self._parent, None
        event = self._journey.append(
            activity.event_type,
            payload,
            parent_ids=(parent,),
            artifact_references=(artifact,) if artifact else (),
            event_id=event_id,
        )
        if not isinstance(activity, AgentRunFinishedPayload):
            self._parent = event.event_id
        if isinstance(activity, (ModelTurnRecordedPayload, ToolCallRecordedPayload)):
            self.usage = usage_after(self.usage, activity)

    def load_result(self, ref: ArtifactReference) -> JsonValue:
        if self._artifacts is None:
            raise ValueError("a continued run needs the artifact store to read earlier results")
        return json.loads(self._artifacts.get_bytes(ref))

    def _save(self, event_id: str, value: JsonValue) -> ArtifactReference | None:
        if self._artifacts is None:
            return None
        return self._artifacts.put_bytes(
            canonical_json(value).encode("utf-8"),
            media_type="application/json",
            journey_id=self._journey.journey_id,
            source_event_id=event_id,
        )

    def tool(
        self,
        call: ToolCallPart,
        args: Mapping[str, Any],
        status: ToolCallStatus,
        *,
        result: JsonValue = None,
        keep_result: bool = False,
        item: ItemProgress | None = None,
        result_fingerprint: str | None = None,
        empty: bool | None = None,
        progress: bool | None = None,
        refusal_reason: str | None = None,
        stuck: Literal["warn", "pause"] | None = None,
        stuck_reason: str | None = None,
        fault_class: FaultClass | None = None,
        error_type: str | None = None,
        detail: str | None = None,
        deferred_call_id: str | None = None,
    ) -> None:
        """Keep a returned JSON null distinct from a call that produced no result."""
        event_id = str(uuid.uuid4())
        ref = self._save(event_id, result) if keep_result else None
        fields: dict[str, Any] = {
            "role": self.inputs.role,
            "run_event_id": self.run_id,
            "request_number": self.request_number,
            "tool_name": call.tool_name,
            "args": canonical_tool_args(args),
            "status": status,
        }
        optional: dict[str, Any] = {
            "item_progress": item,
            "result_ref": ref,
            "result_fingerprint": result_fingerprint,
            "empty": empty,
            "progress": progress,
            "refusal_reason": refusal_reason,
            "stuck": stuck,
            "stuck_reason": stuck_reason,
            "fault_class": fault_class,
            "error_type": error_type,
            "detail": detail,
            "deferred_call_id": deferred_call_id,
        }
        for key, value in optional.items():
            if value is not None:
                fields[key] = value
        self.record(ToolCallRecordedPayload(**fields), event_id=event_id, artifact=ref)

    def finish(
        self,
        outcome: AgentRunOutcome,
        *,
        event_id: str | None = None,
        transcript_ref: ArtifactReference | None = None,
        accepted: AcceptedOutput | None = None,
        pause: Paused | None = None,
        stop: AgentStopped | None = None,
        transcript: list[dict[str, JsonValue]] | None = None,
        deferred_call_ids: tuple[str, ...] | None = None,
        model_error: dict[str, JsonValue] | None = None,
    ) -> None:
        fields: dict[str, Any] = {
            "role": self.inputs.role,
            "run_event_id": self.run_id,
            "outcome": outcome,
            "continue_count": self.inputs.continue_count,
            "usage": self.usage,
        }
        optional: dict[str, Any] = {
            "work_id": self.inputs.work_id or None,
            "transcript_ref": transcript_ref,
            "accepted": accepted,
            "pause": pause,
            "stop": stop,
            "transcript": transcript,
            "deferred_call_ids": deferred_call_ids or None,
            "model_error": model_error,
        }
        for key, value in optional.items():
            if value is not None:
                fields[key] = value
        self.record(
            AgentRunFinishedPayload(**fields),
            event_id=event_id,
            artifact=transcript_ref,
        )

    def interrupt_if_open(self) -> None:
        if self._parent is not None:
            self.finish("interrupted")

    def pause(
        self,
        transcript: Sequence[ModelMessage],
        cause: PauseCause,
        reason: str,
        *,
        notes: Sequence[str | None] = (),
        question: ResearcherQuestion | None = None,
        deferred_call_ids: tuple[str, ...] = (),
        model_error: dict[str, JsonValue] | None = None,
    ) -> Paused:
        """Pin the continuation transcript and its digest to the finish event."""
        lines, omitted = build_journey_digest(
            self._journey.events(), (*self.inputs.chain, self.run_id)
        )
        role = self.inputs.role
        paused = Paused(
            role=role,
            stage=self.inputs.stage,
            cause=cause,
            reason=" ".join(reason.split()) or "agent paused",
            run_event_id=self.run_id,
            usage=self.usage,
            continue_count=self.inputs.continue_count,
            journey_digest=lines,
            omitted_digest_lines=omitted,
            agent_notes=tuple(
                note for text in notes if (note := agent_note(role, text, self.run_id)) is not None
            ),
            question=question,
        )
        messages = ModelMessagesTypeAdapter.dump_python(list(transcript), mode="json")
        event_id = str(uuid.uuid4())
        ref = self._save(event_id, messages)
        self.finish(
            "paused_for_review",
            event_id=event_id,
            pause=paused,
            transcript_ref=ref,
            transcript=messages if ref is None else None,
            deferred_call_ids=deferred_call_ids or None,
            model_error=model_error,
        )
        return paused

    def stop(
        self,
        fault_class: FaultClass,
        original: FaultClass,
        detail: str,
        *,
        invariant_id: str | None = None,
        model_error: dict[str, JsonValue] | None = None,
    ) -> AgentStopped:
        fault = Fault(
            stage=self.inputs.stage,
            step=self.inputs.role,
            fault_class=fault_class,
            original_class=original,
            route="stop",
            detail=detail,
            invariant_id=invariant_id,
        )
        stopped = AgentStopped(fault=fault, run_event_id=self.run_id, usage=self.usage)
        self.finish(
            "stopped",
            model_error=model_error,
            stop=stopped,
        )
        return stopped
