"""Researcher questions are scoped to the item shown at one specific decision."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Annotated

from pydantic import BeforeValidator, Field, model_validator

from traceome.domain.contracts import (
    Digest,
    OneLine,
    StrictFrozenContract,
    Text,
    Uuid,
    coerce_list_to_tuple,
)
from traceome.domain.grounding import COORDINATE_RE
from traceome.domain.provenance import AgentNote
from traceome.domain.vocab import OBSERVATION_STATUSES, ClaimVerdict, RowKey

MAX_QUESTIONS = 12
QuestionText = Annotated[Text, Field(max_length=600)]


class DisplayedClaim(StrictFrozenContract):
    claim_id: Digest
    label: OneLine
    target_id: OneLine

    @property
    def description(self) -> str:
        return f"{self.target_id} · {self.label}"


class ReviewItem(DisplayedClaim):
    verdict: ClaimVerdict
    status: RowKey

    @property
    def identity(self) -> DisplayedClaim:
        return DisplayedClaim(claim_id=self.claim_id, target_id=self.target_id, label=self.label)

    @model_validator(mode="after")
    def _row_status(self) -> "ReviewItem":
        if self.verdict == "verified":
            if self.status not in OBSERVATION_STATUSES:
                raise ValueError("A verified item must have an observation status")
        elif self.status != self.verdict:
            raise ValueError("An unverified item's status must be its verdict")
        return self


def label_key(label: str) -> str:
    """Coordinate selectors preserve the file's contig spelling. Allele case is immaterial."""
    cleaned = " ".join(label.split())
    if coordinate := COORDINATE_RE.fullmatch(cleaned):
        return coordinate["contig"] + cleaned[coordinate.end("contig") :].casefold()
    return cleaned.casefold()


def unique_labels[T](items: Iterable[tuple[str, T]]) -> dict[str, T]:
    """Use only labels that identify a single item in the displayed selection."""
    groups: dict[str, list[T]] = defaultdict(list)
    for label, item in items:
        groups[label_key(label)].append(item)
    return {key: values[0] for key, values in groups.items() if len(values) == 1}


def review_selectors(items: Sequence[ReviewItem]) -> dict[str, ReviewItem]:
    """Displayed IDs take precedence. Only unambiguous labels are aliases."""
    selectors = unique_labels((item.label, item) for item in items)
    selectors.update((item.target_id.casefold(), item) for item in items)
    return selectors


class QuestionOrigin(StrictFrozenContract):
    """The item and words at the decision, before any regrouping."""

    request_event_id: Uuid
    decision_event_id: Uuid
    table_event_id: Uuid
    claim_id: Digest
    label: OneLine
    selector: OneLine
    original_target_id: OneLine
    asked_by: OneLine
    text: QuestionText


class ItemQuestion(QuestionOrigin):
    """A request mapped by claim to the table given to one agent."""

    target_id: OneLine

    def origin(self) -> QuestionOrigin:
        return QuestionOrigin.model_validate(self.model_dump(exclude={"target_id"}))


class ItemConsultation(StrictFrozenContract):
    question: ItemQuestion
    reply: AgentNote | None


Questions = Annotated[
    tuple[ItemQuestion, ...], Field(max_length=MAX_QUESTIONS), BeforeValidator(coerce_list_to_tuple)
]
Consultations = Annotated[
    tuple[ItemConsultation, ...],
    Field(max_length=MAX_QUESTIONS),
    BeforeValidator(coerce_list_to_tuple),
]
