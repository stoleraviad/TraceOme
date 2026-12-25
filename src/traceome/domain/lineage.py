"""A cross-Journey citation records the selected revision and the full parent cutoff."""

from collections import Counter
from typing import Literal

from pydantic import Field, StrictBool, StrictInt, model_validator

from traceome.domain.contracts import (
    BucketName,
    Digest,
    JsonTuple,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.events import EventPointer

SourceKind = Literal["intake", "investigation", "publication"]


def label_difference(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[str, ...]:
    """Preserve the order and multiplicity of submitted labels."""
    available = Counter(right)
    difference: list[str] = []
    for label in left:
        if available[label]:
            available[label] -= 1
        else:
            difference.append(label)
    return tuple(difference)


class FollowUpChoice(StrictFrozenContract):
    kind: SourceKind
    source: EventPointer
    labels: OneLineTuple
    claim_ids: JsonTuple[Digest] = ()
    needs_edit: OneLineTuple = ()

    @model_validator(mode="after")
    def _complete(self) -> "FollowUpChoice":
        if self.kind != "intake" and len(self.claim_ids) != len(self.labels):
            raise ValueError("A reviewed selection must account for each item")
        return self


class FollowUpOrigin(StrictFrozenContract):
    """Set by code on a new request. The parent provides history, never authority."""

    parent_run_id: Uuid
    report_id: Uuid
    publication: EventPointer
    through: EventPointer
    through_count: StrictInt = Field(gt=0)
    kind: SourceKind
    source: EventPointer
    selection_digest: Digest
    source_count: StrictInt = Field(ge=0)
    selection_changed: StrictBool
    copied_paper_count: StrictInt = Field(ge=0)
    lookup_requested: StrictBool
    lookup_bucket: BucketName | None = Field(default=None, exclude_if=lambda value: value is None)


class ParentComparison(StrictFrozenContract):
    """A verified comparison of two requests, independent of any new findings."""

    run_id: Uuid
    origin: FollowUpOrigin
    parent_advanced: StrictBool
    parent_question: Text
    research_question: Text
    source_labels: OneLineTuple
    proposed_labels: OneLineTuple
    added: OneLineTuple
    left_out: OneLineTuple
