"""Bind each review decision to one request and its exact subject."""

from collections.abc import Callable, Collection, Mapping, Sequence
from functools import cached_property
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, StrictBool, model_validator

from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_json,
)
from traceome.domain.events import JourneyEvent
from traceome.domain.immutable import ReadOnlyDict, ReadOnlyJsonObject
from traceome.domain.provenance import AgentNoteTuple
from traceome.domain.review_subjects import (
    Gate2Subject,
    Gate3Subject,
    ReviewSubject,
    review_subject,
)
from traceome.domain.steering import QuestionOrigin, label_key
from traceome.domain.vocab import ReviewAction, ReviewKind, StageName

ReviewDestination = Literal["retry", "agent", "stage", "stop"]
"""Where a resolved Review decision routes the Coordinator."""

ReviewRefusalReason = Literal["conflict", "stale", "basis_mismatch", "illegal"]
"""Closed set of refusal reasons returned before any write when an answer is invalid."""


ReviewRefusalCode = Literal[
    "review_decision_conflict",
    "review_decision_stale",
    "review_decision_basis_mismatch",
    "review_decision_illegal",
]
_REFUSAL_CODES: dict[ReviewRefusalReason, ReviewRefusalCode] = {
    "conflict": "review_decision_conflict",
    "stale": "review_decision_stale",
    "basis_mismatch": "review_decision_basis_mismatch",
    "illegal": "review_decision_illegal",
}


ReadOnlyActionDestinations = Annotated[
    dict[ReviewAction, ReviewDestination],
    AfterValidator(ReadOnlyDict),
]
ReadOnlyConsequences = Annotated[
    dict[ReviewAction, Text],
    AfterValidator(ReadOnlyDict),
]


class ReviewRequest(StrictFrozenContract):
    """One generic HITL Review ask bound to an exact immutable ``basis_digest`` (ADR 0038)."""

    request_id: Uuid
    kind: ReviewKind
    """What the researcher is asked about (set where the request is built, never guessed)."""
    stage: StageName
    reason: Text
    """Always code-written (ADR 0007); an agent's own words go in ``agent_notes``."""
    basis_digest: Digest
    legal_actions: NonEmptyTuple[ReviewAction]
    action_destinations: ReadOnlyActionDestinations
    consequences: ReadOnlyConsequences
    amendable_fields: OneLineTuple = ()
    subject: ReadOnlyJsonObject
    agent_notes: AgentNoteTuple = ()
    """The agents' words behind this ask, tagged by role and run (ADR 0007), shown as notes."""

    @property
    def typed_subject(self) -> ReviewSubject:
        return review_subject(self.kind, self.stage, self.subject)

    @model_validator(mode="after")
    def _validate_declarations(self) -> "ReviewRequest":
        subject = self.typed_subject
        if (
            isinstance(subject, (Gate2Subject, Gate3Subject))
            and subject.basis_digest != self.basis_digest
        ):
            raise ValueError("Review and subject must have the same basis digest")
        actions = set(self.legal_actions)
        if len(actions) != len(self.legal_actions):
            raise ValueError("legal_actions must not contain duplicates")
        if len(set(self.amendable_fields)) != len(self.amendable_fields):
            raise ValueError("amendable_fields must not contain duplicates")
        if set(self.action_destinations) != actions:
            raise ValueError("every legal action must declare exactly one destination")
        if set(self.consequences) != actions:
            raise ValueError("every legal action must declare a plain-language consequence")
        if ("amend" in actions) != bool(self.amendable_fields):
            raise ValueError("amendable_fields must be non-empty if and only if 'amend' is legal")
        return self


class ReviewDecision(StrictFrozenContract):
    """One researcher decision bound to the exact ``request_id`` and ``basis_digest``."""

    request_id: Uuid
    basis_digest: Digest
    action: ReviewAction
    decided_by: OneLine
    reason: Text | None = None
    amendments: ReadOnlyJsonObject = Field(default_factory=ReadOnlyDict)

    @model_validator(mode="after")
    def _validate_amendments(self) -> "ReviewDecision":
        if (self.action == "amend") != bool(self.amendments):
            raise ValueError("amendments must be non-empty if and only if action is 'amend'")
        return self


class PendingReview(StrictFrozenContract):
    """Projected state of one recorded ``ReviewRequest`` event in a Journey."""

    request_event_id: Uuid
    request: ReviewRequest
    pending: StrictBool = True


class ReviewReceipt(StrictFrozenContract):
    """Immutable proof that one ``ReviewRequest`` event received its exact ``ReviewDecision``."""

    request_event_id: Uuid
    decision_event_id: Uuid
    decision: ReviewDecision
    destination: ReviewDestination

    @model_validator(mode="after")
    def _validate_distinct_events(self) -> "ReviewReceipt":
        if self.request_event_id == self.decision_event_id:
            raise ValueError("request_event_id and decision_event_id must be distinct events")
        return self

    @property
    def requests_replan(self) -> bool:
        return self.decision.action == "replan" and self.destination == "stage"

    def verify_question(self, question: QuestionOrigin) -> None:
        questions = self.decision.amendments.get("reconsider")
        if (
            self.request_event_id != question.request_event_id
            or self.decision_event_id != question.decision_event_id
            or self.decision.action != "amend"
            or self.decision.decided_by != question.asked_by
            or not isinstance(questions, Mapping)
        ):
            raise ValueError("Item question has no matching researcher decision")
        selectors = {question.original_target_id.casefold(), label_key(question.label)}
        texts = [
            v.strip() if isinstance(v, str) else None
            for k, v in questions.items()
            if k.strip() == question.selector
        ]
        if label_key(question.selector) not in selectors or texts != [question.text]:
            raise ValueError("Item question does not match the original words")


class ReviewDecisionRefused(ValueError):
    """Raised before any write when a submitted ReviewDecision cannot be accepted."""

    def __init__(
        self,
        reason: ReviewRefusalReason,
        request_event_id: str,
        detail: str | None = None,
    ) -> None:
        self.reason: ReviewRefusalReason = reason
        self.code: ReviewRefusalCode = _REFUSAL_CODES[reason]
        self.request_event_id = request_event_id
        super().__init__(self.code if detail is None else f"{self.code}: {detail}")


class ReviewEvaluation(StrictFrozenContract):
    """Outcome of evaluating a ``ReviewDecision`` against projected requests and receipts."""

    status: Literal["fresh", "replay"]
    pending_request: PendingReview | None
    replay_receipt: ReviewReceipt | None
    destination: ReviewDestination

    @model_validator(mode="after")
    def _validate_status_fields(self) -> "ReviewEvaluation":
        if self.status == "fresh" and (
            self.pending_request is None or self.replay_receipt is not None
        ):
            raise ValueError("fresh evaluation requires pending_request and no replay_receipt")
        if self.status == "replay" and (
            self.replay_receipt is None or self.pending_request is not None
        ):
            raise ValueError("replay evaluation requires replay_receipt and no pending_request")
        return self


def evaluate_review_decision(
    requests: Sequence[PendingReview],
    receipts: Sequence[ReviewReceipt],
    request_event_id: str,
    decision: ReviewDecision,
    *,
    custom_validator: Callable[[PendingReview, ReviewDecision], None] | None = None,
) -> ReviewEvaluation:
    """Evaluate a decision for exactness, idempotent replay, conflict, staleness, or illegality."""
    retained = [r for r in receipts if r.request_event_id == request_event_id]
    if len(retained) > 1:
        raise ValueError("Review has duplicate answer receipts for request_event_id")
    if retained:
        if canonical_json(retained[0].decision.model_dump(mode="json")) != canonical_json(
            decision.model_dump(mode="json")
        ):
            raise ReviewDecisionRefused("conflict", request_event_id)
        return ReviewEvaluation(
            status="replay",
            pending_request=None,
            replay_receipt=retained[0],
            destination=retained[0].destination,
        )

    pending = [r for r in requests if r.request_event_id == request_event_id and r.pending]
    if len(pending) > 1:
        raise ValueError("Review has duplicate pending requests for request_event_id")
    if len(pending) != 1:
        raise ReviewDecisionRefused("stale", request_event_id)

    target = pending[0]
    if decision.request_id != target.request.request_id:
        raise ReviewDecisionRefused(
            "illegal",
            request_event_id,
            "decision request_id does not match request",
        )
    if decision.basis_digest != target.request.basis_digest:
        raise ReviewDecisionRefused(
            "basis_mismatch",
            request_event_id,
            "decision basis_digest does not match request",
        )
    if decision.action not in target.request.legal_actions:
        raise ReviewDecisionRefused(
            "illegal",
            request_event_id,
            f"action {decision.action!r} is not declared legal",
        )
    if decision.action == "amend":
        illegal_fields = sorted(set(decision.amendments) - set(target.request.amendable_fields))
        if illegal_fields:
            raise ReviewDecisionRefused(
                "illegal",
                request_event_id,
                f"undeclared amendable fields: {', '.join(illegal_fields)}",
            )
    if custom_validator is not None:
        try:
            custom_validator(target, decision)
        except ReviewDecisionRefused:
            raise
        except ValueError as error:
            raise ReviewDecisionRefused("illegal", request_event_id, str(error)) from error

    return ReviewEvaluation(
        status="fresh",
        pending_request=target,
        replay_receipt=None,
        destination=target.request.action_destinations[decision.action],
    )


def latest_instruction(
    receipts: Sequence[ReviewReceipt], *, since_event_ids: Collection[str] | None = None
) -> ReviewReceipt | None:
    """A retry repeats the last instruction without revising its inputs or authority."""
    for receipt in reversed(receipts):
        if since_event_ids is not None and receipt.decision_event_id not in since_event_ids:
            break
        if receipt.decision.action != "retry":
            return receipt
    return None


def standing_approval(
    receipts: Sequence[ReviewReceipt],
    *,
    since_event_ids: Collection[str],
    basis_digest: str,
    approving: frozenset[ReviewAction] = frozenset({"approve"}),
) -> ReviewReceipt | None:
    """Only the latest instruction after this basis can authorize it."""
    receipt = latest_instruction(receipts, since_event_ids=since_event_ids)
    if (
        receipt is None
        or receipt.decision.action not in approving
        or receipt.decision.basis_digest != basis_digest
    ):
        return None
    return receipt


def mark_review_answered(
    requests: Sequence[PendingReview],
    request_event_id: str,
) -> tuple[PendingReview, ...]:
    """Return ``requests`` with only ``request_event_id`` marked ``pending=False``."""
    return tuple(
        request.validated_copy(update={"pending": False})
        if request.request_event_id == request_event_id
        else request
        for request in requests
    )


REVIEW_REQUESTED_EVENT = "ReviewRequested"
REVIEW_DECISION_RECORDED_EVENT = "ReviewDecisionRecorded"


class ReviewDecisionPayload(StrictFrozenContract):
    """Canonical payload shape stored inside a ``ReviewDecisionRecorded`` Journey event."""

    request_event_id: Uuid
    decision: ReviewDecision
    destination: ReviewDestination


class ReviewProjection(StrictFrozenContract):
    """Pure folded state of all Review requests and receipts in a Journey."""

    requests: JsonTuple[PendingReview] = ()
    receipts: JsonTuple[ReviewReceipt] = ()

    @property
    def has_pending(self) -> bool:
        """Return whether any Review request is currently awaiting a decision."""
        return any(request.pending for request in self.requests)

    @cached_property
    def requests_by_event(self) -> Mapping[str, ReviewRequest]:
        return ReadOnlyDict((r.request_event_id, r.request) for r in self.requests)

    def request_for(self, event_id: str) -> ReviewRequest:
        try:
            return self.requests_by_event[event_id]
        except KeyError as exc:
            raise ValueError("Review decision has no matching request") from exc

    def replan_target(self, receipt: ReviewReceipt) -> StageName | None:
        """Which earlier stage must replace its approval after this decision?"""
        if receipt.requests_replan:
            match self.request_for(receipt.request_event_id).stage:
                case "execution":
                    return "planning"
                case "reporting":
                    return "investigation"
        return None

    def receipts_for_stage(self, stage: str) -> tuple[ReviewReceipt, ...]:
        """Decisions that affect this stage in Journey order, including returns for rework."""
        return tuple(
            r
            for r in self.receipts
            if self.request_for(r.request_event_id).stage == stage or self.replan_target(r) == stage
        )

    def pending_for_stage(self, stage: str) -> tuple[PendingReview, ...]:
        """Return currently pending Review requests owned by ``stage``."""
        return tuple(r for r in self.requests if r.pending and r.request.stage == stage)


def apply_review_event(state: ReviewProjection, event: JourneyEvent) -> ReviewProjection:
    """Admit a request or its exact decision. A second recorded answer is invalid."""
    if event.event_type == REVIEW_REQUESTED_EVENT:
        request = ReviewRequest.model_validate(event.payload)
        if any(r.request.request_id == request.request_id for r in state.requests):
            raise ValueError(f"duplicate ReviewRequest request_id: {request.request_id}")
        pending = PendingReview(request_event_id=event.event_id, request=request)
        return ReviewProjection(requests=(*state.requests, pending), receipts=state.receipts)
    if event.event_type != REVIEW_DECISION_RECORDED_EVENT:
        return state
    body = ReviewDecisionPayload.model_validate(event.payload)
    if event.parent_ids != (body.request_event_id,):
        raise ValueError(
            "ReviewDecisionRecorded parent_ids must contain exactly its request_event_id"
        )
    evaluation = evaluate_review_decision(
        state.requests, state.receipts, body.request_event_id, body.decision
    )
    if evaluation.status != "fresh" or evaluation.pending_request is None:
        raise ValueError("ReviewDecisionRecorded cannot replay an already answered request")
    if body.destination != evaluation.destination:
        raise ValueError(
            "ReviewDecisionRecorded destination disagrees with ReviewRequest declaration"
        )
    receipt = ReviewReceipt(
        request_event_id=body.request_event_id,
        decision_event_id=event.event_id,
        decision=body.decision,
        destination=body.destination,
    )
    return ReviewProjection(
        requests=mark_review_answered(state.requests, body.request_event_id),
        receipts=(*state.receipts, receipt),
    )


def project_reviews(events: Sequence[JourneyEvent]) -> ReviewProjection:
    state = ReviewProjection()
    for event in events:
        state = apply_review_event(state, event)
    return state
