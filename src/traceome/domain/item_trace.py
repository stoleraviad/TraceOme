"""Read-only account of a claim across the investigation's numbered tables."""

from typing import Literal, Self

from pydantic import Field, StrictBool, StrictInt, model_validator

from traceome.domain.contracts import (
    ArtifactIdentity,
    Digest,
    JsonTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.events import ArtifactReference, EventPointer, UtcTimestamp
from traceome.domain.evidence import CheckAnswer, Pointer, VariantCard
from traceome.domain.lineage import FollowUpOrigin
from traceome.domain.observations import FindingTuple, ObservedTargetRow
from traceome.domain.provenance import AgentNote, AgentNoteTuple
from traceome.domain.report import ReportPreference
from traceome.domain.request_scope import RequestScope
from traceome.domain.review import ReviewReceipt
from traceome.domain.steering import ItemConsultation, QuestionOrigin
from traceome.domain.vocab import CheckMethod, ReviewKind, UnreportedReason

TraceScope = Literal["agent_work", "gate2", "gate3", "published"]
Disposition = Literal[
    "active", "removed", "in_draft", "excluded_from_draft", "published", "excluded_at_publication"
]
ReplyStatus = Literal["answered", "partial", "unresolved", "no_recorded_reply", "unconfirmed"]


def response_status(reply: AgentNote | None, *, completed: bool) -> ReplyStatus:
    if not reply:
        return "no_recorded_reply" if completed else "unconfirmed"
    if any(r.path.endswith(".reply.unanswered") for r in reply.references):
        return "unresolved"
    if any(r.path.endswith(".reply.partial") for r in reply.references):
        return "partial"
    return "answered"


class TraceQuestion(StrictFrozenContract):
    asked: QuestionOrigin
    reply_status: ReplyStatus
    response_target_id: OneLine | None
    draft_event_id: Uuid | None
    agent_finished_event_id: Uuid | None
    reply: AgentNote | None
    current_target_id: OneLine | None
    disposition: Disposition
    report_decision_id: Uuid | None

    @model_validator(mode="after")
    def _support(self) -> Self:
        completed = self.reply_status != "unconfirmed"
        if any(
            (source is not None) != completed
            for source in (
                self.response_target_id,
                self.draft_event_id,
                self.agent_finished_event_id,
            )
        ):
            raise ValueError("A response requires the row, completion and draft together")
        if self.reply_status != response_status(self.reply, completed=completed):
            raise ValueError("Only an attributed reply supports an answer")
        if (self.current_target_id is None) != (self.disposition == "removed"):
            raise ValueError("Only a removed item can lack a current row")
        if self.disposition in ("active", "removed") and self.report_decision_id is not None:
            raise ValueError("A report choice cannot apply outside the report")
        if (
            self.disposition in ("excluded_from_draft", "excluded_at_publication")
            and self.report_decision_id is None
        ):
            raise ValueError("An excluded item must name the responsible decision")
        return self


class QuestionChange(StrictFrozenContract):
    """An actual change recorded under a decision that also asked a question."""

    decision_event_id: Uuid
    claim_id: Digest
    label: OneLine
    effect: Literal["included"] | UnreportedReason
    at: Pointer


class QuestionHistory(StrictFrozenContract):
    claim_id: Digest | None
    questions: JsonTuple[TraceQuestion]
    changes: JsonTuple[QuestionChange]
    report_edits: JsonTuple[ReportPreference]
    approval_decision_id: Uuid | None


class QuestionIndex(QuestionHistory):
    """Compact read pinned to the same snapshot as the full item trace."""

    run_id: Uuid
    through: EventPointer
    event_count: StrictInt = Field(gt=0)
    scope: TraceScope
    anchor_id: Uuid
    basis_digest: Digest


class TraceSelection(StrictFrozenContract):
    """The proposal the researcher approved, even when the execution plan was reused."""

    proposal: EventPointer
    revision: StrictInt = Field(gt=0)
    request_event_id: Uuid
    selection_digest: Digest
    target_count: StrictInt = Field(ge=0)
    scope: RequestScope


class TraceExecution(StrictFrozenContract):
    """The exact plan and the verified output actually read for this table."""

    plan: EventPointer
    plan_decision_id: Uuid
    plan_digest: Digest
    pipeline: OneLine
    outputs: EventPointer
    observation_input: ArtifactIdentity
    reused_from_run_id: Uuid | None


class TraceChange(StrictFrozenContract):
    """One item in a decision's batch of removal receipts."""

    claim_id: Digest
    label: OneLine
    reason: UnreportedReason
    at: Pointer


class TraceReview(StrictFrozenContract):
    """The question, its scope and any answer, including its author's original words."""

    kind: ReviewKind
    request_event_id: Uuid
    basis_digest: Digest
    reason: Text
    requested_at: UtcTimestamp
    receipt: ReviewReceipt | None
    agent_notes: AgentNoteTuple
    changes: JsonTuple[TraceChange]


class TraceRevision(StrictFrozenContract):
    """One grouping of an immutable table. A carried grouping has no new agent statement."""

    draft_event_id: Uuid
    basis_digest: Digest
    table: ArtifactReference
    recorded_at: UtcTimestamp
    carried_from_draft_event_id: Uuid | None
    findings: FindingTuple
    agent_summary: AgentNote | None
    agent_finished_event_id: Uuid | None

    @model_validator(mode="after")
    def _source(self) -> Self:
        current = self.carried_from_draft_event_id is None
        if (self.agent_summary is not None) != current or (
            self.agent_finished_event_id is not None
        ) != current:
            raise ValueError("Only a new grouping has its own summary and completed attempt")
        if self.carried_from_draft_event_id == self.draft_event_id:
            raise ValueError("A revision cannot carry itself")
        return self


class TraceAppearance(StrictFrozenContract):
    """A number is local to one draft. Only the original carries quoted text."""

    seq: StrictInt = Field(gt=0)
    draft_event_id: Uuid
    observation: ObservedTargetRow
    flagged: StrictBool
    flag: AgentNote | None
    flag_event_id: Uuid | None
    inspection_notes: OneLineTuple
    consultation: ItemConsultation | None = None

    @model_validator(mode="after")
    def _flag_source(self) -> Self:
        if self.flagged != (self.flag_event_id is not None) or (
            self.flag is not None and not self.flagged
        ):
            raise ValueError("Each flag requires the original source event")
        if self.consultation and self.consultation.question.target_id != self.observation.target_id:
            raise ValueError("A reply belongs to a different item")
        return self


class BlockedRepeat(StrictFrozenContract):
    """The blocked call and the earlier call on the same unchanged item."""

    event_id: Uuid
    previous_event_id: Uuid
    tool_name: OneLine


class TracePause(StrictFrozenContract):
    """The table a paused agent was reading, before it submitted a grouping."""

    seq: StrictInt = Field(gt=0)
    request_event_id: Uuid
    agent_run_event_id: Uuid
    table: ArtifactReference
    recorded_at: UtcTimestamp
    observation: ObservedTargetRow
    blocked_repeat: BlockedRepeat | None = Field(default=None, exclude_if=lambda v: v is None)


class TraceCheck(StrictFrozenContract):
    """One actual answer, including checks since superseded on the card."""

    method: CheckMethod
    at: Pointer
    answer: CheckAnswer


class TracedItem(StrictFrozenContract):
    card: VariantCard
    checks: JsonTuple[TraceCheck]
    current_target_id: OneLine | None
    included_at_gate1: StrictBool
    versions: JsonTuple[TraceAppearance]
    pauses: JsonTuple[TracePause] = ()
    excluded_from_report: StrictBool

    @property
    def appearances(self) -> tuple[TraceAppearance | TracePause, ...]:
        return tuple(sorted((*self.versions, *self.pauses), key=lambda entry: entry.seq))

    @model_validator(mode="after")
    def _recorded_identity(self) -> Self:
        appearances = self.appearances
        if len({v.seq for v in appearances}) != len(appearances):
            raise ValueError("An item can appear only once at a Journey event")
        if any(v.observation.claim_id != self.card.claim_id for v in appearances):
            raise ValueError("Observations must belong to the traced claim")
        if self.current_target_id is not None:
            if not appearances or appearances[-1].observation.target_id != self.current_target_id:
                raise ValueError("Current item number disagrees with the last observation")
        elif self.excluded_from_report or not any(c.removed for c in self.card.checks):
            raise ValueError("A missing item needs a recorded removal")
        return self


class ItemTrace(StrictFrozenContract):
    """A scoped projection of a complete Journey prefix, optionally focused on one claim."""

    run_id: Uuid
    through: EventPointer
    event_count: StrictInt = Field(gt=0)
    scope: TraceScope
    anchor_id: Uuid
    basis_digest: Digest
    research_question: Text
    review_checkpoint: Text | None
    requested_by: OneLine
    origin: FollowUpOrigin | None = Field(default=None, exclude_if=lambda v: v is None)
    request_event_id: Uuid
    execution: TraceExecution
    selection: TraceSelection | None
    reviews: JsonTuple[TraceReview]
    revisions: JsonTuple[TraceRevision]
    items: JsonTuple[TracedItem]

    question_history: QuestionHistory

    @property
    def paused_claim_id(self) -> str | None:
        """Focus only a recorded item loop at the active pause."""
        if self.scope == "agent_work":
            for item in self.items:
                if any(
                    p.request_event_id == self.anchor_id and p.blocked_repeat for p in item.pauses
                ):
                    return item.card.claim_id
        return None

    def question_index(self) -> QuestionIndex:
        history = self.question_history
        return QuestionIndex(
            run_id=self.run_id,
            through=self.through,
            event_count=self.event_count,
            anchor_id=self.anchor_id,
            scope=self.scope,
            basis_digest=self.basis_digest,
            claim_id=history.claim_id,
            questions=history.questions,
            changes=history.changes,
            report_edits=history.report_edits,
            approval_decision_id=history.approval_decision_id,
        )

    @model_validator(mode="after")
    def _review_source(self) -> Self:
        if not self.revisions and self.scope != "agent_work":
            raise ValueError("Only a paused agent may precede the first draft")
        pauses = {r.request_event_id for r in self.reviews if r.kind == "agent_work"}
        if self.scope == "agent_work" and self.anchor_id not in pauses:
            raise ValueError("The active pause needs a review request")
        for item in self.items:
            if any(p.request_event_id not in pauses for p in item.pauses):
                raise ValueError("A paused observation needs its review request")
            if any(v.seq > self.event_count for v in item.appearances):
                raise ValueError("Item history extends beyond the Journey")
        return self
