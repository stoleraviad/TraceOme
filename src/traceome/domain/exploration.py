"""One read-only conversation is scoped to one verified end of a Journey."""

from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, StrictInt, model_validator

from traceome.domain.comparison import Membership
from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    coerce_list_to_tuple,
)
from traceome.domain.observations import ObservationThresholds
from traceome.domain.vocab import RunMode

MAX_QUESTION_LENGTH = 600
MAX_ANSWER_CARDS = 5
MAX_TARGET_ID_LENGTH = 64
CONTEXT_TURNS = 4
Question = Annotated[OneLine, Field(max_length=MAX_QUESTION_LENGTH)]
TargetID = Annotated[OneLine, Field(max_length=MAX_TARGET_ID_LENGTH)]
_Focus = Annotated[
    tuple[TargetID, ...], Field(max_length=MAX_ANSWER_CARDS), BeforeValidator(coerce_list_to_tuple)
]
Count = Annotated[StrictInt, Field(ge=0)]


def target_focus(ids: tuple[str, ...]) -> tuple[str, ...]:
    """Keep small referents whole. A large group must be reopened from its rule."""
    if len(ids) > MAX_ANSWER_CARDS or any(len(item) > MAX_TARGET_ID_LENGTH for item in ids):
        return ()
    return ids


class EvidenceLink(StrictFrozenContract):
    """The application chooses the destination. A model cannot supply a URL."""

    label: OneLine
    event_id: Uuid
    claim_id: Digest | None = None


class TargetGroup(StrictFrozenContract):
    key: Membership
    label: OneLine
    target_ids: OneLineTuple


class SelectionStep(StrictFrozenContract):
    """The complete group used as input to the next calculation in this answer."""

    reference: Annotated[StrictInt, Field(ge=1)]
    selection: OneLine
    group: TargetGroup


class EvidenceCard(StrictFrozenContract):
    """A complete answer fragment produced by a checked read or a calculation."""

    title: OneLine
    lines: NonEmptyTuple[Text]
    sources: NonEmptyTuple[EvidenceLink]
    groups: JsonTuple[TargetGroup] = ()
    selection: OneLine | None = None
    parents: JsonTuple[SelectionStep] = ()
    focus: _Focus = ()
    kind: Literal["recorded", "exploratory", "unavailable"] = "recorded"


class ExplorationRunContext(StrictFrozenContract):
    """Compact run summary passed into each exploration question prompt."""

    original_question: Text
    scope: OneLine
    reviewed_minima: ObservationThresholds | None = None
    rows: Count | None = None
    has_saved_comparison: bool = False


class ExplorationPromptPayload(StrictFrozenContract):
    """Typed user-prompt contract shared by the exploration agent and offline scripted model."""

    question: Question
    history: JsonTuple[Question] = ()
    previous_target: TargetID | None = None
    run: ExplorationRunContext


class ExplorationOverview(StrictFrozenContract):
    run_id: Uuid
    revision: Digest
    mode: RunMode
    kind: Literal["published", "stopped"]
    report_id: Uuid | None
    basis_digest: Digest | None
    original_question: Text
    sample_id: OneLine
    file_sample: OneLine | None
    thresholds: ObservationThresholds | None
    row_count: Count | None
    initial: EvidenceCard
    suggestions: JsonTuple[Question]

    @model_validator(mode="after")
    def _edition(self) -> Self:
        published = self.kind == "published"
        if published != bool(self.report_id) or published != bool(self.basis_digest):
            raise ValueError("Only a published report has a publication anchor")
        if (self.thresholds is None) != (self.row_count is None):
            raise ValueError("A saved table has both a row count and reviewed minima")
        return self


class ConversationTurn(StrictFrozenContract):
    """Earlier questions and referents are hints. They never supply evidence."""

    revision: Digest
    question: Question
    focus: _Focus = ()


class ExplorationQuestion(StrictFrozenContract):
    revision: Digest
    question: Question
    history: Annotated[
        tuple[ConversationTurn, ...],
        Field(max_length=CONTEXT_TURNS),
        BeforeValidator(coerce_list_to_tuple),
    ] = ()

    def require_revision(self, revision: str) -> None:
        if self.revision != revision or any(turn.revision != revision for turn in self.history):
            raise ValueError("The question or its history belongs to another revision")


class ReaderUsage(StrictFrozenContract):
    """Completed model responses and their reported tokens for one question."""

    requests: Count
    unmeasured_requests: Count
    input_tokens: Count
    output_tokens: Count


class ExplorationAnswer(ReaderUsage):
    run_id: Uuid
    revision: Digest
    question: Question
    cards: Annotated[
        tuple[EvidenceCard, ...],
        Field(min_length=1, max_length=MAX_ANSWER_CARDS),
        BeforeValidator(coerce_list_to_tuple),
    ]
    reads: OneLineTuple
    steps: OneLineTuple
    scripted: bool

    @property
    def turn(self) -> ConversationTurn:
        """Carry a short focus only when every card can contribute its complete referent."""
        focus = ()
        if all(card.kind != "unavailable" and card.focus for card in self.cards):
            ids = dict.fromkeys(target for card in self.cards for target in card.focus)
            focus = target_focus(tuple(ids))
        return ConversationTurn(revision=self.revision, question=self.question, focus=focus)
