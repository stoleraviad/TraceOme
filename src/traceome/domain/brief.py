"""What a workflow role was given, where it came from and what was left out."""

from typing import Annotated

from pydantic import BeforeValidator, Field, StrictInt

from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    coerce_list_to_tuple,
)
from traceome.domain.events import ArtifactReference, EventPointer
from traceome.domain.lineage import FollowUpOrigin
from traceome.domain.provenance import AgentNoteTuple
from traceome.domain.steering import Questions
from traceome.domain.vocab import (
    AgentRole,
    AgentRunOutcome,
    ClaimVerdict,
    ReviewAction,
    ReviewKind,
    RowKey,
)


class PacketCut(StrictFrozenContract):
    """Explicit disclosure that a packet omitted items and how to inspect them."""

    field: OneLine
    omitted_count: StrictInt = Field(gt=0)
    why: OneLine
    read_with: OneLine | None = None


class BriefItem(StrictFrozenContract):
    label: OneLine
    claim_id: Digest | None
    target_id: OneLine | None
    verdict: ClaimVerdict | None
    status: RowKey | None


class BriefDecision(StrictFrozenContract):
    request_event_id: Uuid
    decision_event_id: Uuid
    kind: ReviewKind
    action: ReviewAction
    decided_by: OneLine
    changed_fields: OneLineTuple
    comment: Text | None


class PriorNotes(StrictFrozenContract):
    description: OneLine
    notes: AgentNoteTuple


class AgentBrief(StrictFrozenContract):
    """A bounded input, separate from the role's tool results and full stage prompt."""

    role: AgentRole
    through: EventPointer
    through_count: StrictInt = Field(gt=0)
    request_event_id: Uuid | None
    origin: FollowUpOrigin | None = Field(default=None, exclude_if=lambda v: v is None)
    question: Text | None
    checkpoint: Text | None
    responsibility: OneLine
    authority: OneLine
    evidence: JsonTuple[EventPointer]
    items: Annotated[
        tuple[BriefItem, ...], Field(max_length=12), BeforeValidator(coerce_list_to_tuple)
    ]
    decisions: Annotated[
        tuple[BriefDecision, ...], Field(max_length=6), BeforeValidator(coerce_list_to_tuple)
    ]
    questions: Questions = ()
    prior_notes: PriorNotes | None
    omissions: JsonTuple[PacketCut]


class BriefAttempt(StrictFrozenContract):
    role: AgentRole
    agent_run_event_id: Uuid
    brief: AgentBrief
    brief_digest: Digest
    user_prompt_sha256: Digest | None
    prompt_rendered_sha256: Digest
    outcome: AgentRunOutcome | None
    retry_of: Uuid | None
    continued_from: Uuid | None
    original_run_event_id: Uuid
    answer_event_id: Uuid | None
    instruction: Text | None
    tools_called: OneLineTuple
    models: OneLineTuple


class TranscriptPointer(StrictFrozenContract):
    """S1-H: an agent's question-pause transcript, kept as a content-addressed artifact."""

    role: OneLine
    run_event_id: Uuid
    finished_event_id: Uuid
    artifact: ArtifactReference


class AgentBriefLog(StrictFrozenContract):
    run_id: Uuid
    through: EventPointer
    event_count: StrictInt = Field(gt=0)
    attempts: JsonTuple[BriefAttempt]
    unrecorded_attempts: StrictInt = Field(ge=0)
