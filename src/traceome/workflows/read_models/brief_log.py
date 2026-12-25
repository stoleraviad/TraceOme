"""Verify brief receipts from one Journey prefix without reading any private transcript."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from traceome.agents.packets import clip_text_ends
from traceome.domain.agent_records import AgentRun, project_agent_runs
from traceome.domain.brief import AgentBrief, AgentBriefLog, BriefAttempt, TranscriptPointer
from traceome.domain.events import EventPointer, JourneyEvent, resolve_event_pointer
from traceome.domain.handoffs import RunRequest
from traceome.domain.observations import GVCF_OBSERVATION_TABLE_EVENT
from traceome.domain.review import ReviewProjection, ReviewReceipt, ReviewRequest, project_reviews
from traceome.domain.review_subjects import Gate2Subject
from traceome.domain.steering import label_key, review_selectors
from traceome.workflows.agent_loop import verify_pause_request
from traceome.workflows.briefing import question_excerpt
from traceome.workflows.evidence.receipts import original_review, pause_source
from traceome.workflows.milestones import RUN_REQUESTED_EVENT


@dataclass(slots=True)
class _BriefSources:
    """Only events at or before the brief's own cutoff can support it."""

    by_id: dict[str, JourneyEvent] = field(default_factory=dict)
    requests: dict[str, ReviewRequest] = field(default_factory=dict)
    receipts: dict[str, ReviewReceipt] = field(default_factory=dict)
    original: JourneyEvent | None = None


def _check_sources(
    brief: AgentBrief, through: JourneyEvent, sources: _BriefSources, runs: Mapping[str, AgentRun]
) -> None:
    by_id = sources.by_id
    if through.event_id != brief.through.source_event_id:
        raise ValueError("The working context has the wrong cutoff")
    resolve_event_pointer(through, brief.through)
    for pointer in brief.evidence:
        resolve_event_pointer(by_id.get(pointer.source_event_id), pointer)
    original = sources.original
    request = RunRequest.model_validate(original.payload) if original else None
    if (
        brief.request_event_id != (original.event_id if original else None)
        or brief.question != question_excerpt(request.research_question if request else None)[0]
        or brief.checkpoint != (request.review_checkpoint if request else None)
        or brief.origin != (request.origin if request else None)
    ):
        raise ValueError("The brief does not refer to the original request")
    by_request = sources.requests
    if brief.prior_notes:
        originals = [note for req in by_request.values() for note in req.agent_notes]
        for note in brief.prior_notes.notes:
            if note.role != brief.role or note not in originals:
                raise ValueError("A prior note does not appear on this role's reviews")
    by_receipt = sources.receipts
    pause_tables: dict[str, str] = {}
    for q in brief.questions:
        if q.decision_event_id not in by_receipt:
            raise ValueError("Missing question receipt at the brief cutoff")
        by_receipt[q.decision_event_id].verify_question(q)
        parent = original_review(by_id, q.request_event_id)
        source = by_request[parent.event_id]
        if (
            brief.role != "investigation_agent"
            or source.stage != "investigation"
            or by_id[q.table_event_id].event_type != GVCF_OBSERVATION_TABLE_EVENT
        ):
            raise ValueError("Item question lacks an investigation table")
        if source.kind == "gate2":
            previous = Gate2Subject.model_validate(source.subject)
            selected = review_selectors(previous.items).get(label_key(q.selector))
            if (
                previous.table_event_id != q.table_event_id
                or selected is None
                or selected.target_id != q.original_target_id
                or selected.claim_id != q.claim_id
                or selected.label != q.label
            ):
                raise ValueError("Item question changed its source row")
        elif source.kind == "agent_work":
            if parent.event_id not in pause_tables:
                pause_tables[parent.event_id] = pause_source(by_id, parent, runs).table.event_id
            if pause_tables[parent.event_id] != q.table_event_id:
                raise ValueError("Item question changed its paused table")
        else:
            raise ValueError("Item question has no original review table")
        if not any(
            item.claim_id == q.claim_id and item.target_id == q.target_id and item.label == q.label
            for item in brief.items
        ):
            raise ValueError("Item question is missing from the working rows")
    for item in brief.decisions:
        receipt = by_receipt.get(item.decision_event_id)
        if receipt is None:
            raise ValueError("Missing decision receipt at the brief cutoff")
        if (
            receipt.request_event_id != item.request_event_id
            or receipt.decision.action != item.action
            or item.kind != by_request[receipt.request_event_id].kind
            or item.decided_by != clip_text_ends(receipt.decision.decided_by, 96)
            or item.changed_fields != tuple(sorted(receipt.decision.amendments))
            or (item.comment is not None and item.comment != receipt.decision.reason)
        ):
            raise ValueError("A decision in the brief disagrees with its receipt")


def brief_attempts(
    events: Sequence[JourneyEvent], runs: Mapping[str, AgentRun], reviews: ReviewProjection
) -> dict[str, BriefAttempt]:
    """Check the recorded briefs in cutoff order. Resolve continuations in attempt order."""
    answers = {r.decision_event_id: r for r in reviews.receipts}
    requests = {r.request_event_id: r.request for r in reviews.requests}
    order = {e.event_id: i for i, e in enumerate(events)}
    if len(order) != len(events):
        raise ValueError("Repeated event in agent context")
    fresh = [(uid, run.inputs.brief) for uid, run in runs.items() if run.inputs.brief]
    sources = _BriefSources()
    through = 0
    for uid, brief in sorted(fresh, key=lambda pair: pair[1].through_count):
        if brief.through_count > order[uid]:
            raise ValueError("The working context depends on a future event")
        for event in events[through : brief.through_count]:
            key = event.event_id
            sources.by_id[key] = event
            if key in requests:
                sources.requests[key] = requests[key]
            if key in answers:
                sources.receipts[key] = answers[key]
            if event.event_type == RUN_REQUESTED_EVENT and sources.original is None:
                sources.original = event
        through = brief.through_count
        _check_sources(brief, events[through - 1], sources, runs)

    results: dict[str, BriefAttempt] = {}
    for uid, run in runs.items():
        data = run.inputs
        index = order[uid]
        prior = data.continued_from
        answer_id = None
        if prior and prior in results:
            original = results[prior].original_run_event_id
            if data.sources is None:
                raise ValueError("Missing instruction source")
            answer_id = data.sources["revision"]
            receipt = answers[answer_id]
            request = requests[receipt.request_event_id]
            finish = runs[prior].finish
            result = runs[prior].result
            if (
                finish is None
                or not order[finish.event_id]
                < order[receipt.request_event_id]
                < order[answer_id]
                < index
                or receipt.decision.action != "continue"
                or receipt.destination != "agent"
                or result is None
                or result.pause is None
                or receipt.decision.reason != data.instruction
            ):
                raise ValueError("The continuation does not match the approved answer")
            verify_pause_request(result.pause, request, events[order[receipt.request_event_id]])
            brief = results[prior].brief
            digest = results[prior].brief_digest
        elif data.brief and data.brief_digest:
            original = uid
            brief = data.brief
            digest = data.brief_digest
        else:
            continue
        results[uid] = BriefAttempt(
            role=brief.role,
            agent_run_event_id=uid,
            brief=brief,
            brief_digest=digest,
            user_prompt_sha256=data.user_prompt_sha256,
            prompt_rendered_sha256=data.prompt_rendered_sha256,
            outcome=run.result.outcome if run.result else None,
            retry_of=data.retry_of,
            continued_from=prior,
            original_run_event_id=original,
            answer_event_id=answer_id,
            instruction=data.instruction,
            tools_called=tuple(dict.fromkeys(call.tool_name for call in run.tools.values())),
            models=tuple(dict.fromkeys(turn.model_name for turn in run.turns.values())),
        )
    return results


def read_briefs(
    events: Sequence[JourneyEvent],
    *,
    runs: Mapping[str, AgentRun] | None = None,
    reviews: ReviewProjection | None = None,
) -> AgentBriefLog:
    if not events or any(event.journey_id != events[-1].journey_id for event in events):
        raise ValueError("Agent context requires a single nonempty Journey")
    projected_runs = project_agent_runs(events) if runs is None else runs
    projected_reviews = project_reviews(events) if reviews is None else reviews
    results = brief_attempts(events, projected_runs, projected_reviews)
    return AgentBriefLog(
        run_id=events[-1].journey_id,
        through=EventPointer.at(events[-1]),
        event_count=len(events),
        attempts=tuple(results.values()),
        unrecorded_attempts=len(projected_runs) - len(results),
    )


def transcript_pointers(
    events: Sequence[JourneyEvent], *, runs: Mapping[str, AgentRun] | None = None
) -> tuple[TranscriptPointer, ...]:
    """Read question-pause transcripts from ``AgentRunFinished``."""
    return tuple(
        TranscriptPointer(
            role=run.inputs.role,
            run_event_id=run.start.event_id,
            finished_event_id=run.finish.event_id,
            artifact=run.result.transcript_ref,
        )
        for run in (project_agent_runs(events) if runs is None else runs).values()
        if run.finish
        and run.result
        and run.result.pause
        and run.result.pause.cause == "question"
        and run.result.transcript_ref
    )
