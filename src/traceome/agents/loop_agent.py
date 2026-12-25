"""Build a stage agent with its role, instructions, tools and output contract."""

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import Field
from pydantic_ai import Agent, CallDeferred, DeferredToolRequests, RunContext, ToolOutput
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import AbstractModel, KnownModelName, Model

from traceome.agents.guards import ledger_from_context
from traceome.agents.loop_policy import RoleLoop
from traceome.agents.outcomes import StuckReport
from traceome.domain.agent import ResearcherQuestion
from traceome.domain.contracts import OneLine, StrictFrozenContract
from traceome.domain.provenance import NoteText

AgentModel = Model | KnownModelName | str | None


def is_scripted_model(model: AbstractModel) -> bool:
    """Whether ``model`` is an offline test/function model rather than a live provider."""
    return model.system in {"function", "test"}


ASK_RESEARCHER = "ask_researcher"
FINAL_RESULT_TOOL = "final_result"
REPORT_STUCK_TOOL = "report_stuck"

_ASK_TEXT = Field(min_length=1, max_length=2000)


class ToolRefusal(StrictFrozenContract):
    """A completed invocation that deliberately returned no evidence."""

    error: OneLine


async def ask_researcher(
    ctx: RunContext[Any],
    found_so_far: Annotated[NoteText, _ASK_TEXT],
    conflict: Annotated[NoteText, _ASK_TEXT],
    question: Annotated[NoteText, _ASK_TEXT],
) -> str:
    """Ask the researcher ONE question about their intent, then stop and wait for the answer.

    Only for intent the researcher alone knows (which of two readings they mean, which target or
    trade-off matters). Never ask for a value a paper, a tool or the Run can give — look it up.
    Send this call alone. Do not ask about conflicting data. ``found_so_far`` is what your
    reads show, ``conflict`` is what stops you in one sentence, ``question`` is the intent question.
    """
    ask = ResearcherQuestion(found_so_far=found_so_far, conflict=conflict, question=question)
    raise CallDeferred(metadata={"question": ask})


@dataclass(frozen=True, slots=True)
class LoopAgent[DepsT, OutputT]:
    """A role's Pydantic AI agent plus its resolved ``RoleLoop``; run it with ``run_agent_loop``."""

    output_type: type[OutputT]
    loop: RoleLoop
    agent: Agent[DepsT, OutputT | StuckReport | DeferredToolRequests]

    def result_validator(
        self,
        fn: Callable[[RunContext[DepsT], OutputT], OutputT | Awaitable[OutputT]],
    ) -> Callable[[RunContext[DepsT], OutputT], OutputT | Awaitable[OutputT]]:
        """Register an output validator that only sees the role's own result type.

        A voluntary ``StuckReport`` (or a deferred question) is never validated as a result.
        """
        output_type = self.output_type

        async def _validate(
            ctx: RunContext[DepsT], output: OutputT | StuckReport | DeferredToolRequests
        ) -> OutputT | StuckReport | DeferredToolRequests:
            if not isinstance(output, output_type):
                return output
            value = fn(ctx, output)
            return await value if inspect.isawaitable(value) else value

        self.agent.output_validator(_validate)
        return fn


def build_loop_agent[DepsT, OutputT](
    *,
    loop: RoleLoop,
    deps_type: type[DepsT],
    output_type: type[OutputT],
    model: AgentModel = None,
    capabilities: Sequence[AbstractCapability[DepsT]] = (),
) -> LoopAgent[DepsT, OutputT]:
    """Build ``loop.role``'s agent with the shared ``Result | StuckReport`` output contract."""
    outputs: list[Any] = [
        ToolOutput(output_type, name=FINAL_RESULT_TOOL),
        ToolOutput(
            StuckReport,
            name=REPORT_STUCK_TOOL,
            description=(
                "End your work without a result only when you genuinely cannot finish: say what "
                "you found so far and what blocks you. The researcher reviews it."
            ),
        ),
    ]
    if loop.settings.ask_researcher:
        outputs.append(DeferredToolRequests)
    agent: Agent[DepsT, OutputT | StuckReport | DeferredToolRequests] = Agent(
        model,
        name=loop.role,
        deps_type=deps_type,
        output_type=outputs,
        retries=loop.settings.output_retries,
        capabilities=list(capabilities),
        validation_context=ledger_from_context,
    )
    if loop.settings.ask_researcher:
        agent.tool(ask_researcher)
    return LoopAgent(output_type=output_type, loop=loop, agent=agent)
