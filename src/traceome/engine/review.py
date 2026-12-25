"""Event-sourced HITL Review projection, write-time validator, and authority engine."""

import threading
import uuid
from collections.abc import Callable, Mapping, Sequence

from traceome.domain.events import JourneyEvent
from traceome.domain.handoffs import StagePausedForReview
from traceome.domain.ports import JourneyStore
from traceome.domain.provenance import AgentNote
from traceome.domain.review import (
    REVIEW_DECISION_RECORDED_EVENT,
    REVIEW_REQUESTED_EVENT,
    PendingReview,
    ReviewDecision,
    ReviewDecisionPayload,
    ReviewDestination,
    ReviewProjection,
    ReviewReceipt,
    ReviewRequest,
    evaluate_review_decision,
    project_reviews,
)
from traceome.domain.review_subjects import ReviewSubject
from traceome.domain.vocab import ReviewAction, ReviewKind, StageName
from traceome.engine.errors import JourneyChanged


class ReviewEngine:
    """Thread-safe imperative shell coordinating Review requests and decisions over a store."""

    def __init__(self, store: JourneyStore) -> None:
        self._store = store
        self._lock = threading.RLock()

    def project(self) -> ReviewProjection:
        """Project current pending reviews and receipts from the underlying Journey."""
        with self._lock:
            return project_reviews(self._store.events())

    def request_review(
        self,
        request: ReviewRequest,
        *,
        parent_ids: Sequence[str] = (),
    ) -> JourneyEvent:
        """Append one ``ReviewRequested`` event, refusing duplicate ``request_id``."""
        with self._lock:
            events = self._store.events()
            if any(
                r.request.request_id == request.request_id for r in project_reviews(events).requests
            ):
                raise ValueError(f"duplicate ReviewRequest request_id: {request.request_id}")
            return self._store.append(
                REVIEW_REQUESTED_EVENT,
                request.model_dump(mode="json"),
                parent_ids=parent_ids,
                expected_count=len(events),
            )

    def ensure_review(
        self,
        request: ReviewRequest,
        *,
        parent_ids: Sequence[str],
    ) -> JourneyEvent:
        """Deliver one saved question once. Reopening it requires identical content and sources."""
        if not parent_ids:
            raise ValueError("An idempotent review requires the identifier of the saved work")
        parents = tuple(parent_ids)
        with self._lock:
            while True:
                events = self._store.events()
                by_id = {e.event_id: e for e in events}
                for existing in project_reviews(events).requests:
                    event = by_id[existing.request_event_id]
                    same_id = existing.request.request_id == request.request_id
                    same_source = (
                        event.parent_ids == parents
                        and existing.request.kind == request.kind
                        and existing.request.stage == request.stage
                    )
                    if same_id or same_source:
                        if not same_source or request != existing.request:
                            raise ValueError("Saved review has different content or sources")
                        if not existing.pending:
                            raise JourneyChanged("The saved review already has an answer")
                        return event
                try:
                    return self._store.append(
                        REVIEW_REQUESTED_EVENT,
                        request.model_dump(mode="json"),
                        parent_ids=parents,
                        expected_count=len(events),
                    )
                except JourneyChanged:
                    if len(self._store.events()) <= len(events):
                        raise

    def record_decision(
        self,
        request_event_id: str,
        decision: ReviewDecision,
        *,
        custom_validator: Callable[[PendingReview, ReviewDecision], None] | None = None,
    ) -> tuple[ReviewReceipt, bool]:
        """Record one exact decision, returning ``(receipt, is_fresh)``; replays are inert."""
        with self._lock:
            while True:
                events = self._store.events()
                projection = project_reviews(events)
                evaluation = evaluate_review_decision(
                    projection.requests,
                    projection.receipts,
                    request_event_id,
                    decision,
                    custom_validator=custom_validator,
                )
                if evaluation.status == "replay":
                    assert evaluation.replay_receipt is not None
                    return evaluation.replay_receipt, False

                payload = ReviewDecisionPayload(
                    request_event_id=request_event_id,
                    decision=decision,
                    destination=evaluation.destination,
                )
                try:
                    event = self._store.append(
                        REVIEW_DECISION_RECORDED_EVENT,
                        payload.model_dump(mode="json"),
                        parent_ids=(request_event_id,),
                        expected_count=len(events),
                    )
                except JourneyChanged:
                    if len(self._store.events()) <= len(events):
                        raise
                    continue
                break
            receipt = ReviewReceipt(
                request_event_id=request_event_id,
                decision_event_id=event.event_id,
                decision=decision,
                destination=evaluation.destination,
            )
            return receipt, True


ReviewActions = Mapping[ReviewAction, tuple[ReviewDestination, str]]
"""``{action: (destination, plain-language consequence)}``: one entry per legal action."""


def new_review_request(
    *,
    kind: ReviewKind,
    stage: StageName,
    reason: str,
    basis_digest: str,
    actions: ReviewActions,
    amendable_fields: Sequence[str] = (),
    subject: ReviewSubject,
    request_id: str | None = None,
    agent_notes: Sequence[AgentNote] = (),
) -> ReviewRequest:
    """Issue a fresh review ID for the given kind and decision basis."""
    return ReviewRequest(
        request_id=request_id or str(uuid.uuid4()),
        kind=kind,
        stage=stage,
        reason=reason,
        basis_digest=basis_digest,
        legal_actions=tuple(actions),
        action_destinations={action: dest for action, (dest, _) in actions.items()},
        consequences={action: text for action, (_, text) in actions.items()},
        amendable_fields=tuple(amendable_fields),
        subject=subject.model_dump(mode="json"),
        agent_notes=tuple(agent_notes),
    )


def open_review(
    journey: JourneyStore,
    *,
    kind: ReviewKind,
    stage: StageName,
    reason: str,
    basis_digest: str,
    actions: ReviewActions,
    parent_ids: Sequence[str],
    amendable_fields: Sequence[str] = (),
    subject: ReviewSubject,
    agent_notes: Sequence[AgentNote] = (),
    obligation_id: str | None = None,
) -> StagePausedForReview:
    """Build, record and return one review: the single way a stage pauses for the researcher."""
    request = new_review_request(
        request_id=obligation_id,
        kind=kind,
        stage=stage,
        reason=reason,
        basis_digest=basis_digest,
        actions=actions,
        amendable_fields=amendable_fields,
        subject=subject,
        agent_notes=agent_notes,
    )
    engine = ReviewEngine(journey)
    if obligation_id is None:
        engine.request_review(request, parent_ids=parent_ids)
    else:
        engine.ensure_review(request, parent_ids=parent_ids)
    return StagePausedForReview(review_request=request)
