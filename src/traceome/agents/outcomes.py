"""Structured completion, pause, stop and durable checkpoint outcomes for the agent loop."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any

from pydantic import JsonValue, TypeAdapter

from traceome.domain.agent import AgentUsageSummary, DigestLine, ResearcherQuestion
from traceome.domain.agent_records import (
    AGENT_RUN_FINISHED_EVENT,
    AGENT_RUN_STARTED_EVENT,
    MODEL_TURN_RECORDED_EVENT,
    TOOL_CALL_RECORDED_EVENT,
    AcceptedOutput,
    AgentRun,
    AgentStopped,
    Paused,
    agent_work_id,
)
from traceome.domain.contracts import (
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_json,
    canonical_uuid,
)
from traceome.domain.provenance import NoteText
from traceome.domain.vocab import PauseCause


@lru_cache(maxsize=64)
def _type_adapter(output_type: type[Any]) -> TypeAdapter[Any]:
    return TypeAdapter(output_type)


class StuckReport(StrictFrozenContract):
    """An agent's voluntary ending: it cannot finish and says why (``Result | StuckReport``)."""

    found_so_far: NoteText
    blocker: NoteText


@dataclass(frozen=True, slots=True)
class AgentCompleted[OutputT]:
    """Agent run finished with a validated structured output."""

    output: OutputT
    run_event_id: str
    usage: AgentUsageSummary
    continue_count: int = 0
    state: JsonValue = None

    def __post_init__(self) -> None:
        canonical_uuid(self.run_event_id, "run_event_id")


type AgentOutcome[OutputT] = AgentCompleted[OutputT] | Paused | AgentStopped


class Continuation(StrictFrozenContract):
    """Researcher-approved continuation with a new call budget, saved transcript and repeat history."""

    paused_run_event_id: Uuid
    instruction: Text | None = None


@dataclass(frozen=True, slots=True)
class AgentCheckpoint:
    """Workflow-owned inputs and the public effects of validation needed by the next step."""

    sources: Mapping[str, str]
    capture: Callable[[JsonValue], JsonValue] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", MappingProxyType(dict(self.sources)))

    def work_id(self, journey_id: str, stage: str, role: str) -> str:
        return agent_work_id(journey_id, stage, role, self.sources)

    def accepted[OutputT](
        self, work_id: str, output_type: type[OutputT], output: OutputT
    ) -> AcceptedOutput:
        value = _type_adapter(output_type).dump_python(output, mode="json")
        return AcceptedOutput(
            work_id=work_id,
            output=value,
            state=self.capture(value) if self.capture is not None else None,
        )

    def recover[OutputT](
        self,
        runs: dict[str, AgentRun],
        *,
        work_id: str,
        role: str,
        stage: str,
        output_type: type[OutputT],
    ) -> tuple[AgentOutcome[OutputT] | None, str | None]:
        """Return a durable outcome or the unfinished attempt a fresh call must disclose."""
        latest = next(
            (
                run
                for run in reversed(runs.values())
                if run.inputs.role == role and run.inputs.stage == stage
            ),
            None,
        )
        if latest is None or latest.inputs.work_id != work_id:
            return None, None
        if latest.inputs.sources != self.sources:
            raise ValueError("Recorded agent inputs disagree with the work identity")
        start = latest.start
        finish = latest.result
        if finish is None or finish.outcome == "interrupted":
            return None, start.event_id
        if finish.pause:
            return finish.pause, None
        if finish.stop:
            return finish.stop, None
        accepted = finish.accepted
        if accepted is None:
            raise ValueError("Missing accepted checkpoint output")
        output: OutputT = _type_adapter(output_type).validate_json(canonical_json(accepted.output))
        if self.capture is None and accepted.state is not None:
            raise ValueError("Unexpected agent state on recovery")
        return AgentCompleted(
            output=output,
            state=accepted.state,
            run_event_id=start.event_id,
            usage=finish.usage,
            continue_count=finish.continue_count,
        ), None


__all__ = [
    "AGENT_RUN_FINISHED_EVENT",
    "AGENT_RUN_STARTED_EVENT",
    "MODEL_TURN_RECORDED_EVENT",
    "TOOL_CALL_RECORDED_EVENT",
    "AgentCheckpoint",
    "AgentCompleted",
    "AgentOutcome",
    "AgentStopped",
    "AgentUsageSummary",
    "Continuation",
    "DigestLine",
    "Paused",
    "PauseCause",
    "ResearcherQuestion",
    "StuckReport",
]
