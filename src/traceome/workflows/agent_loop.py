"""Translate workflow pauses and decisions into reviews and exact agent continuations."""

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import JsonValue, TypeAdapter

from traceome.agents.loop_agent import AgentModel, LoopAgent
from traceome.agents.loop_policy import (
    LoopOverride,
    LoopPolicy,
    LoopSettings,
    RoleLoop,
    ToolLoopOverride,
)
from traceome.agents.outcomes import (
    AgentCheckpoint,
    AgentCompleted,
    AgentOutcome,
    Continuation,
)
from traceome.agents.prompts import PromptSpec
from traceome.agents.runtime import run_agent_loop
from traceome.domain.agent_records import AgentStopped, Paused, project_agent_runs
from traceome.domain.brief import BriefItem
from traceome.domain.contracts import canonical_json, canonical_json_digest
from traceome.domain.events import JourneyEvent
from traceome.domain.handoffs import StagePausedForReview, StageStopped
from traceome.domain.ports import ArtifactStore, JourneyStore
from traceome.domain.review import (
    ReviewProjection,
    ReviewRequest,
    latest_instruction,
    project_reviews,
    standing_approval,
)
from traceome.domain.steering import ItemQuestion
from traceome.domain.vocab import ReviewKind, StageName
from traceome.engine.review import ReviewEngine, new_review_request
from traceome.workflows.briefing import make_brief
from traceome.workflows.policies import (
    DEFAULT_WORKFLOW_FAILURE_POLICY,
    KNOWN_AGENT_ROLES,
    AgentRole,
)

_STAGE = TypeAdapter(StageName)
AGENT_WORK_REVIEW_KIND: ReviewKind = "agent_work"

WORKFLOW_LOOP_POLICY = LoopPolicy(
    default=LoopSettings(
        request_limit=60,
        tool_calls_limit=200,
        failure_policy=DEFAULT_WORKFLOW_FAILURE_POLICY,
    ),
    roles={
        "paper_reader": LoopOverride(ask_researcher=True),
        "investigation_agent": LoopOverride(
            request_limit=120,
            tool_calls_limit=400,
            progress="state_epoch",
        ),
    },
    tools={
        "read_reply_evidence": ToolLoopOverride(refusal_is_empty=True),
        "group_rows_by_filter": ToolLoopOverride(mutating=True),
        "flag_for_researcher_review": ToolLoopOverride(mutating=True),
    },
)
"""The only workflow loop policy. Roles without an override inherit the global default."""

if not set(WORKFLOW_LOOP_POLICY.roles) <= KNOWN_AGENT_ROLES:
    unknown = sorted(set(WORKFLOW_LOOP_POLICY.roles) - KNOWN_AGENT_ROLES)
    raise ValueError(f"WORKFLOW_LOOP_POLICY references unknown roles: {unknown}")


def loop_for(role: AgentRole) -> RoleLoop:
    """Resolve ``role``'s loop policy (global default → sparse role → sparse tool)."""
    if role not in KNOWN_AGENT_ROLES:
        raise ValueError(f"unknown workflow agent role: {role!r}")
    return WORKFLOW_LOOP_POLICY.for_role(role)


def _continue_consequence(paused: Paused) -> str:
    if paused.cause == "question":
        return (
            "Answer the agent's question: your words become its answer and it resumes its "
            "transcript with a fresh turn/tool budget."
        )
    return (
        f"Continue the agent (continue #{paused.continue_count + 1}; no cap) from where it "
        "paused, with a fresh turn/tool budget: it resumes its transcript and keeps its earlier "
        "results. Optional words reach it as your instruction."
    )


def _pause_basis(paused: Paused) -> str:
    return canonical_json_digest(
        {
            "stage": paused.stage,
            "role": paused.role,
            "run_event_id": paused.run_event_id,
            "cause": paused.cause,
            "reason": paused.reason,
        }
    )


def _pause_id(paused: Paused) -> str:
    return str(uuid.uuid5(uuid.UUID(paused.run_event_id), "agent_work"))


def _pause_reason(paused: Paused) -> str:
    return f"Agent {paused.role} paused ({paused.cause}): {paused.reason}"


def verify_pause_request(paused: Paused, request: ReviewRequest, event: JourneyEvent) -> None:
    """Resume only the question and notes the researcher saw for this attempt."""
    if (
        event.parent_ids != (paused.run_event_id,)
        or request.kind != AGENT_WORK_REVIEW_KIND
        or request.stage != paused.stage
        or request.request_id != _pause_id(paused)
        or request.reason != _pause_reason(paused)
        or request.basis_digest != _pause_basis(paused)
        or request.typed_subject != paused.review_subject()
        or request.agent_notes != paused.agent_notes
    ):
        raise ValueError("The review differs from the recorded pause")


def agent_review_request(
    paused: Paused, *, amendable_fields: Sequence[str], amend_consequence: str
) -> ReviewRequest:
    """Derive the exact public question from a saved pause, including its notes."""
    return new_review_request(
        kind=AGENT_WORK_REVIEW_KIND,
        request_id=_pause_id(paused),
        stage=_STAGE.validate_python(paused.stage),
        reason=_pause_reason(paused),
        basis_digest=_pause_basis(paused),
        actions={
            "continue": ("agent", _continue_consequence(paused)),
            "amend": (
                "stage",
                f"{amend_consequence} Starts a fresh agent run (repeat history reset).",
            ),
            "abort": ("stop", "Stop the run cleanly."),
        },
        amendable_fields=amendable_fields,
        subject=paused.review_subject(),
        agent_notes=paused.agent_notes,
    )


def open_agent_review(
    paused: Paused,
    *,
    journey: JourneyStore,
    amendable_fields: Sequence[str],
    amend_consequence: str,
) -> StagePausedForReview:
    request = agent_review_request(
        paused, amendable_fields=amendable_fields, amend_consequence=amend_consequence
    )
    ReviewEngine(journey).ensure_review(request, parent_ids=(paused.run_event_id,))
    return StagePausedForReview(review_request=request)


def route_agent_outcome(
    outcome: AgentOutcome[object],
    *,
    journey: JourneyStore,
    amendable_fields: Sequence[str],
    amend_consequence: str,
) -> StagePausedForReview | StageStopped:
    """Map a non-completed agent outcome: ``Paused`` → review, ``AgentStopped`` → stop."""
    if isinstance(outcome, AgentStopped):
        return StageStopped(fault=outcome.fault)
    if not isinstance(outcome, Paused):
        raise TypeError("route_agent_outcome expects a Paused or AgentStopped outcome")
    return open_agent_review(
        outcome,
        journey=journey,
        amendable_fields=amendable_fields,
        amend_consequence=amend_consequence,
    )


def work_checkpoint(
    reviews: ReviewProjection,
    sources: Mapping[str, str],
    *,
    capture: Callable[[JsonValue], JsonValue] | None = None,
) -> AgentCheckpoint:
    """A bookmark or retry keeps the current inputs. A new instruction starts a revision."""
    receipt = latest_instruction(reviews.receipts)
    revision = receipt.decision_event_id if receipt else "initial"
    return AgentCheckpoint(sources={**sources, "revision": revision}, capture=capture)


@dataclass(frozen=True, slots=True)
class BriefContext:
    """Optional Journey evidence, items and steering questions attached to a fresh agent brief."""

    sources: Sequence[str | None] = ()
    items: Sequence[BriefItem] | None = None
    item_count: int | None = None
    questions: Sequence[ItemQuestion] = ()


@dataclass(frozen=True, slots=True)
class AgentReviewPolicy:
    """How a pause from this stage agent is offered to the researcher."""

    amendable_fields: Sequence[str]
    amend_consequence: str


async def run_stage_agent[DepsT, OutputT](
    loop_agent: LoopAgent[DepsT, OutputT],
    *,
    prompt: PromptSpec,
    checkpoint: AgentCheckpoint,
    user_prompt: str,
    deps: DepsT,
    journey: JourneyStore,
    artifacts: ArtifactStore,
    stage: StageName,
    model: AgentModel,
    parent_ids: Sequence[str],
    continuation: Continuation | None,
    review_policy: AgentReviewPolicy,
    brief_context: BriefContext = BriefContext(),
) -> AgentCompleted[OutputT] | StagePausedForReview | StageStopped:
    """Run a stage agent and route a pause or stop through the shared review loop."""
    brief = None
    if continuation is None:
        brief = make_brief(
            journey.events(),
            loop_agent.loop.role,
            checkpoint,
            items=brief_context.items,
            item_count=brief_context.item_count,
            evidence_ids=brief_context.sources,
            questions=brief_context.questions,
        )
        user_prompt += "\n\nWorking context from the Journey\n" + canonical_json(
            brief.model_dump(mode="json")
        )
    outcome = await run_agent_loop(
        loop_agent,
        prompt=prompt,
        checkpoint=checkpoint,
        user_prompt=user_prompt,
        brief=brief,
        deps=deps,
        journey=journey,
        stage=stage,
        model=model,
        parent_ids=parent_ids,
        continuation=continuation,
        artifacts=artifacts,
    )
    if isinstance(outcome, AgentCompleted):
        return outcome
    return route_agent_outcome(
        outcome,
        journey=journey,
        amendable_fields=review_policy.amendable_fields,
        amend_consequence=review_policy.amend_consequence,
    )


def pending_continuation(
    events: Sequence[JourneyEvent], role: AgentRole, *, reviews: ReviewProjection | None = None
) -> Continuation | None:
    """Find the still-active authorization to continue this role's last pause."""
    if reviews is None:
        reviews = project_reviews(events)
    instruction = latest_instruction(reviews.receipts)
    if instruction is None or instruction.decision.action != "continue":
        return None
    runs = project_agent_runs(events)
    latest = next((run for run in reversed(runs.values()) if run.inputs.role == role), None)
    if latest and (not latest.result or latest.result.outcome == "interrupted"):
        prior = latest.inputs.continued_from
        latest = runs[prior] if prior else None
    if not latest or not latest.result or not latest.result.pause or not latest.finish:
        return None
    after = {e.event_id: e for e in events[events.index(latest.finish) + 1 :]}
    pause = latest.result.pause
    receipt = standing_approval(
        reviews.receipts,
        since_event_ids=after.keys(),
        basis_digest=_pause_basis(pause),
        approving=frozenset({"continue"}),
    )
    if receipt is None:
        return None
    event = after.get(receipt.request_event_id)
    if event is None or receipt.destination != "agent":
        raise ValueError("The answer does not follow its recorded pause")
    verify_pause_request(pause, reviews.request_for(receipt.request_event_id), event)
    return Continuation(
        paused_run_event_id=pause.run_event_id,
        instruction=receipt.decision.reason,
    )
