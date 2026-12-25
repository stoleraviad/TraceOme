"""Bounded tool selection for a single question, with no Journey writer or stage runtime."""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictInt, ValidationError
from pydantic_ai import Agent, ModelRetry, RunContext, ToolOutput
from pydantic_ai.capabilities import Hooks, RetryOnModelErrors
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.usage import RunUsage

from traceome.agents.guards import StuckDetector
from traceome.agents.loop_agent import is_scripted_model
from traceome.agents.loop_policy import LoopSettings
from traceome.agents.prompts import load_prompt
from traceome.domain.comparison import (
    ComparisonPlan,
    LimitRule,
    Membership,
    Nonnegative,
    Operation,
    Rule,
)
from traceome.domain.contracts import (
    JsonTuple,
    LlmOutputContract,
    NullLikeAsNone,
    OneLine,
    canonical_json,
)
from traceome.domain.exploration import (
    MAX_ANSWER_CARDS,
    EvidenceCard,
    ExplorationAnswer,
    ExplorationPromptPayload,
    ExplorationQuestion,
    ExplorationRunContext,
    ReaderUsage,
    SelectionStep,
    TargetGroup,
    TargetID,
)
from traceome.observability import traced_span
from traceome.workflows.comparison_text import OPERATION_LABELS
from traceome.workflows.exploration.evidence import RunEvidence, Topic

_LIMITS = LoopSettings(
    request_limit=8, tool_calls_limit=12, total_tokens_limit=64000, output_retries=1
)
_TIMEOUT_SECONDS = 90
_OPERATION_HELP = ". ".join(f"{value} = {label}" for value, label in OPERATION_LABELS.items())
_Reference = Annotated[StrictInt, Field(ge=1)]
_Reason = Literal["clarify", "new_work", "unsupported"]
_REASONS: dict[_Reason, str] = {
    "clarify": "Ask about a specific target ID, measurement, decision or saved comparison.",
    "new_work": "This reader cannot change the report, start work or amend a decision.",
    "unsupported": "I cannot answer that question from the available records and tools.",
}


class ExplorationUnavailable(Exception):
    """The model did not finish with checked evidence within the question budget."""

    def __init__(self, usage: ReaderUsage | None = None) -> None:
        super().__init__()
        self.usage = usage


class _FromRead(LlmOutputContract):
    """Select a complete group returned in this question."""

    reference: _Reference = Field(description="Reference from the active search or calculation.")
    group: Membership = Field(description="One group key from that reference.")


_Scope = Literal["all"] | Annotated[list[TargetID], Field(min_length=1, max_length=100)] | _FromRead


def _group(card: EvidenceCard, key: Membership) -> TargetGroup:
    for group in card.groups:
        if group.key == key:
            return group
    raise ModelRetry("Choose a group key from this reference, or clarify.")


class _TrialLimit(LlmOutputContract):
    """A proposed change to one reviewed minimum leaves the other in force."""

    test: Literal["change_depth", "change_quality"] = Field(
        description="Use change_depth to try a different DP minimum or change_quality to try a different GQ minimum."
    )
    minimum: Nonnegative = Field(description="The proposed replacement value for this limit.")

    def rule(self) -> LimitRule:
        return LimitRule(
            test="passes",
            minimum_depth=self.minimum if self.test == "change_depth" else "reviewed",
            minimum_genotype_quality=self.minimum if self.test == "change_quality" else "reviewed",
        )


class _Selection(LlmOutputContract):
    references: JsonTuple[_Reference] = Field(
        max_length=MAX_ANSWER_CARDS,
        description="Unique references returned by this question's tools, in display order.",
    )
    reason: Annotated[_Reason | None, NullLikeAsNone] = Field(
        default=None, description="Only when no references answer the question."
    )


_PAGE = 12
_CHUNK = 240


def _preview(
    card: EvidenceCard, offset: int = 0, group: Membership | None = None
) -> dict[str, object]:
    if group is None:
        values = tuple(
            line[i : i + _CHUNK]
            for line in (card.title, *card.lines)
            for i in range(0, len(line), _CHUNK)
        )
    else:
        values = _group(card, group).target_ids
    if offset < 0 or offset % _PAGE or (offset and offset >= len(values)):
        raise ModelRetry("Use the next_offset returned for these fields or this group.")
    end = offset + _PAGE
    return {
        "preview": values[offset:end],
        "offset": offset,
        "next_offset": end if end < len(values) else None,
    }


def _named_targets(question: str) -> set[str]:
    return set(re.findall(r"\bT-[0-9]+\b", question.upper()))


@dataclass
class _Reader:
    evidence: RunEvidence
    question: ExplorationQuestion
    cards: dict[int, EvidenceCard] = field(default_factory=dict)
    reads: list[str] = field(default_factory=list)
    pages: set[tuple[int, int, Membership | None]] = field(default_factory=set)
    delivered: set[int] = field(default_factory=set)
    active_group: int | None = None
    comparison: int | Literal["retry"] | None = None
    guard: StuckDetector = field(
        default_factory=lambda: StuckDetector(warnings=_LIMITS.stuck_warnings)
    )

    @property
    def requested(self) -> set[str]:
        return _named_targets(self.question.question)

    @property
    def previous(self) -> tuple[str, ...]:
        return self.question.history[-1].focus if self.question.history else ()

    def opened(self, reference: int) -> EvidenceCard:
        if reference not in self.delivered:
            raise ModelRetry(
                "Wait for a returned reference before using it in scope or final_result."
            )
        return self.cards[reference]

    def compare(
        self, scope: _Scope, left: Rule, operation: Operation, right: Rule | None
    ) -> EvidenceCard:
        """Use the whole active group and carry its exact source through every calculation."""
        parents = ()
        sources = ()
        if isinstance(scope, _FromRead):
            parent = self.opened(scope.reference)
            if scope.reference != self.active_group or not parent.selection:
                raise ModelRetry(
                    f"Choose a group from the active scope (reference {self.active_group})."
                )
            members = _group(parent, scope.group)
            target_ids = members.target_ids
            if self.requested and parent.kind == "recorded" and set(target_ids) != self.requested:
                raise ModelRetry("This group does not contain exactly the requested targets.")
            parents = (
                *parent.parents,
                SelectionStep(reference=scope.reference, selection=parent.selection, group=members),
            )
            if not target_ids:
                return self.evidence.unavailable(
                    "The selected group is empty. There are no targets to compare.", parents=parents
                )
            sources = parent.sources
        elif self.active_group is not None:
            raise ModelRetry("Use the reference and group from the previous selection as scope.")
        else:
            if (set(scope) if isinstance(scope, list) else set()) != self.requested:
                raise ModelRetry("Scope must include exactly the IDs named in the question.")
            target_ids = tuple(scope) if isinstance(scope, list) else "all"
        try:
            plan = ComparisonPlan(
                question=self.question.question,
                target_ids=target_ids,
                left=left,
                operation=operation,
                right=right,
            )
        except ValidationError as exc:
            raise ModelRetry(
                "Choose one rule or two rules with a set operation. Select each ID once."
            ) from exc
        return self.evidence.compare(plan, parents=parents, sources=sources)

    def require_selection(self, refs: tuple[int, ...]) -> None:
        if not refs:
            return
        selected = [self.opened(ref) for ref in refs]
        if self.comparison == "retry":
            raise ModelRetry(
                "The comparison failed. Fix the calculation or clarify. For a group, "
                "use the earlier filter or search as the scope of compare_targets."
            )
        if self.comparison is not None and self.comparison not in refs:
            raise ModelRetry("Include the final comparison with its full scope, or clarify.")
        if not self.requested:
            shown = {target for card in selected if not card.groups for target in card.focus}
            if self.active_group:
                group = self.opened(self.active_group)
                members = {tid for part in group.groups for tid in part.target_ids}
                if shown - members:
                    raise ModelRetry("Choose individual records within the selected group.")
                if self.active_group not in refs and (not members or members != shown):
                    raise ModelRetry(
                        "Include the selected group, inspect every matching target or clarify."
                    )
            if len(self.previous) > 1 and self.active_group is None:
                previous = set(self.previous)
                named = _named_targets(" ".join(turn.question for turn in self.question.history))
                if previous & shown and not previous <= (shown & named):
                    raise ModelRetry(
                        "Reopen the previous selection with compare_targets or find_targets. "
                        "Apply a rank or filter to that group as the scope, or clarify."
                    )
            return
        covered = self.requested.copy() if self.comparison is not None else set()
        for card in selected:
            covered.update(card.focus)
            covered.update(tid for group in card.groups for tid in group.target_ids)
        if covered != self.requested:
            raise ModelRetry(
                "Select the requested targets only, a calculation over those IDs, or clarify."
            )

    def _repeat(self) -> dict[str, object]:
        verdict = self.guard.trigger("repeat", "Use the previous read or finish.")
        if verdict.action == "pause":
            raise ExplorationUnavailable
        return {"warning": verdict.reason}

    def page(self, reference: int, offset: int, group: Membership | None) -> dict[str, object]:
        key = (reference, offset, group)
        self.reads.append("read_page")
        if key in self.pages:
            return self._repeat()
        page = _preview(self.opened(reference), offset, group)
        self.pages.add(key)
        return page

    def issue(self, name: str, card: EvidenceCard) -> dict[str, object]:
        """Keep complete cards local. The model sees a small preview and an opaque selector."""
        self.reads.append(name)
        for reference, existing in self.cards.items():
            if card == existing:
                return {"reference": reference, **self._repeat()}
        reference = len(self.cards) + 1
        self.cards[reference] = card
        if name == "compare_targets" or (self.active_group is None and card.selection):
            self.active_group = reference
        return {
            "reference": reference,
            "kind": card.kind,
            "title": card.title[:160],
            **_preview(card),
            "groups": [
                {
                    "key": g.key,
                    "count": len(g.target_ids),
                    "first_ids": g.target_ids[:_PAGE],
                    "next_offset": _PAGE if len(g.target_ids) > _PAGE else None,
                }
                for g in card.groups
            ],
        }


def _delivered(
    ctx: RunContext[_Reader], request_context: ModelRequestContext
) -> ModelRequestContext:
    """Only tool returns included in a model request support a subsequent selection."""
    reader = ctx.deps
    reader.delivered.clear()
    reader.comparison = None
    for message in request_context.messages:
        for part in message.parts:
            match part:
                case ToolReturnPart(
                    tool_name=tool, outcome="success", content={"reference": int(ref)}
                ) if ref in reader.cards:
                    reader.delivered.add(ref)
                    if tool == "compare_targets":
                        reader.comparison = ref
                case (
                    ToolReturnPart(tool_name="compare_targets")
                    | RetryPromptPart(tool_name="compare_targets")
                ):
                    reader.comparison = "retry"
    return request_context


@lru_cache(maxsize=1)
def _exploration_agent() -> Agent[_Reader, _Selection]:
    name = "run_explorer"
    instructions = load_prompt(Path(__file__).with_name("instructions.md"), name)
    agent: Agent[_Reader, _Selection] = Agent(
        None,
        name=name,
        deps_type=_Reader,
        instructions=instructions.rendered_text,
        output_type=ToolOutput(_Selection, name="final_result"),
        capabilities=[
            RetryOnModelErrors(max_attempts=2, initial_delay=0.5, max_delay=5.0),
            Hooks[_Reader](before_model_request=_delivered),
        ],
        retries=_LIMITS.output_retries,
    )
    agent.instrument = False

    @agent.tool
    async def compare_targets(
        ctx: RunContext[_Reader],
        scope: _Scope,
        left: Annotated[Rule | _TrialLimit, Field(discriminator="test")],
        operation: Annotated[Operation, Field(description=_OPERATION_HELP)],
        right: Rule | None = None,
    ) -> dict[str, object]:
        """Calculate DP, GQ, rank, ALT or AD rules over one explicit population.
        Scope is 'all' for the whole table, an array for IDs named in the question,
        or {reference, group} for a complete group, including members beyond first_ids.
        For a follow-up reopen the original group first, then use it as scope.
        For a proposed change to a saved cutoff use change_depth or change_quality and a minimum.
        For independent filters, passes meets all enabled minima, below misses any.
        Set each minimum to a nonnegative integer, reviewed or off. Ranks include ties.
        Use operation='only' with left alone. Combine two rules in one call only
        when the current question requests both over the same population.
        """
        rule = left.rule() if isinstance(left, _TrialLimit) else left
        return ctx.deps.issue("compare_targets", ctx.deps.compare(scope, rule, operation, right))

    @agent.tool
    async def read_run(ctx: RunContext[_Reader], topic: Topic) -> dict[str, object]:
        """Read a recorded topic. The comparison topic retrieves the saved proposal and its status."""
        return ctx.deps.issue(f"read_run · {topic}", ctx.deps.evidence.read(topic))

    @agent.tool
    async def inspect_target(ctx: RunContext[_Reader], target_id: TargetID) -> dict[str, object]:
        """Read one exact target ID with GT, DP, GQ, AD, MIN_DP, file evidence and saved interpretation."""
        return ctx.deps.issue("inspect_target", ctx.deps.evidence.target(target_id))

    @agent.tool
    async def find_targets(
        ctx: RunContext[_Reader], text: Annotated[OneLine, Field(max_length=128)]
    ) -> dict[str, object]:
        """Find IDs by label, target ID, contig:<name>, contig:pos, status:<key>, record:<kind>,
        depth:<state>, quality:<state>, joint:<dp>:<gq> or source:<event_id>. Use compare_targets
        for custom DP/GQ thresholds and ranks."""
        return ctx.deps.issue("find_targets", ctx.deps.evidence.find(text))

    @agent.tool
    async def read_page(
        ctx: RunContext[_Reader],
        reference: _Reference,
        offset: StrictInt,
        group: Membership | None = None,
    ) -> dict[str, object]:
        """Read more fields, or the next IDs of a group. Use next_offset from the same result."""
        return ctx.deps.page(reference, offset, group)

    @agent.output_validator
    async def require_reads(ctx: RunContext[_Reader], result: _Selection) -> _Selection:
        response = ctx.messages[-1]
        if not isinstance(response, ModelResponse) or len(response.tool_calls) != 1:
            raise ModelRetry("Wait for the tool results, then send final_result on its own.")
        refs = result.references
        if bool(refs) == bool(result.reason) or len(set(refs)) != len(refs):
            raise ModelRetry(
                "Select unique opened references only, or give an empty list with a reason."
            )
        ctx.deps.require_selection(refs)
        return result

    return agent


_TOOLS = {
    "inspect_target",
    "find_targets",
    "compare_targets",
    "read_run",
    "read_page",
    "final_result",
}


def _step(message: ModelResponse) -> str:
    """Show the tool path without returning any model text or tool arguments."""
    return (
        ", ".join(
            part.tool_name if part.tool_name in _TOOLS else "Unsupported tool"
            for part in message.parts
            if isinstance(part, ToolCallPart)
        )
        or "No tool selected"
    )


async def ask(
    model: Model, evidence: RunEvidence, question: ExplorationQuestion
) -> ExplorationAnswer:
    question.require_revision(evidence.revision)
    reader = _Reader(evidence, question)
    payload = ExplorationPromptPayload(
        question=question.question,
        history=tuple(turn.question for turn in question.history),
        previous_target=reader.previous[0] if len(reader.previous) == 1 else None,
        run=ExplorationRunContext(
            original_question=evidence.original_question[:1200],
            scope=evidence.scope,
            reviewed_minima=evidence.thresholds,
            rows=len(evidence.rows) if evidence.thresholds else None,
            has_saved_comparison=evidence.comparison is not None,
        ),
    )
    prompt = canonical_json(payload.model_dump(mode="json"))
    scripted = is_scripted_model(model)
    usage = RunUsage()
    try:
        with traced_span("traceome.agent.run") as span:
            result = await _exploration_agent().run(
                prompt,
                model=model,
                deps=reader,
                usage=usage,
                usage_limits=_LIMITS.usage_limits,
                timeout=_TIMEOUT_SECONDS,
            )
            span.set(
                **{
                    "gen_ai.usage.input_tokens": usage.input_tokens,
                    "gen_ai.usage.output_tokens": usage.output_tokens,
                    "traceome.unmeasured_requests": usage.unmeasured_requests,
                }
            )
    except (TimeoutError, AgentRunError, ExplorationUnavailable) as exc:
        reported = (
            ReaderUsage.model_validate(usage, from_attributes=True)
            if usage.requests and not scripted
            else None
        )
        raise ExplorationUnavailable(reported) from exc
    output = result.output
    cards = (
        (evidence.unavailable(_REASONS[output.reason]),)
        if output.reason
        else tuple(reader.cards[key] for key in output.references)
    )
    return ExplorationAnswer(
        run_id=evidence.run_id,
        revision=evidence.revision,
        question=question.question,
        cards=cards,
        reads=tuple(reader.reads),
        steps=tuple(_step(msg) for msg in result.all_messages() if isinstance(msg, ModelResponse)),
        requests=usage.requests,
        unmeasured_requests=usage.unmeasured_requests,
        scripted=scripted,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
    )
