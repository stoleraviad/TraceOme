"""Original words, proposed readings and label coverage at the boundary of authorized work."""

from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, StrictInt, StrictStr, model_validator

from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    LlmOutputContract,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    coerce_list_to_tuple,
)
from traceome.domain.provenance import NoteText

TargetSourceKind = Literal["paper_quote", "researcher_hint", "database"]


class TargetProvenance(StrictFrozenContract):
    """How one target entered the proposal. A named target can also have paper support."""

    label: OneLine
    source: TargetSourceKind
    claim_id: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    proposed_site: OneLine | None = Field(default=None, exclude_if=lambda v: v is None)
    quote: Text | None = None
    assembly_quote: OneLine | None = Field(default=None, exclude_if=lambda v: v is None)
    quote_source_event_id: StrictStr | None = None
    hint_origin: Literal["run_request", "gate1_amendment"] | None = None

    @property
    def source_excerpt(self) -> str | None:
        if self.quote and self.assembly_quote:
            return f"{self.quote}\nAssembly evidence · {self.assembly_quote}"
        return self.quote


class QuestionPart(LlmOutputContract):
    """One agent interpretation. Code checks the quote and proposed labels separately."""

    excerpt: Text = Field(
        max_length=500,
        description="Quote one exact, distinctive passage from the researcher's original question.",
    )
    intent: Literal["investigate", "background", "source_only", "conditional", "unclear"] = Field(
        description="How you read the passage. A source question or condition grants no permission."
    )
    expected_answer: NoteText = Field(
        max_length=500,
        description="What would answer this part, including constraints or open choices?",
    )
    labels: OneLineTuple = Field(
        default=(),
        max_length=12,
        description="Relevant exact labels if known. Leave empty for a broad question.",
    )


QuestionParts = Annotated[
    tuple[QuestionPart, ...], Field(max_length=6), BeforeValidator(coerce_list_to_tuple)
]


class ScopeReading(StrictFrozenContract):
    role: Literal["paper_reader", "reference_planner"]
    run_event_id: Uuid
    part: QuestionPart
    excerpt_start: StrictInt | None = Field(ge=0)
    unmatched: OneLineTuple


class PaperCoverage(StrictFrozenContract):
    label: OneLine
    source_event_id: Uuid | None
    read_chars: StrictInt = Field(ge=0)
    total_chars: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def _bounds(self) -> "PaperCoverage":
        if self.read_chars > self.total_chars or bool(self.total_chars) != bool(
            self.source_event_id
        ):
            raise ValueError("Paper coverage differs from the extraction")
        return self

    @property
    def warning(self) -> str | None:
        if not self.source_event_id:
            return f"{self.label} was unavailable. Its contents were not checked."
        if self.read_chars < self.total_chars:
            return f"Astra saw {self.read_chars} of {self.total_chars} characters in {self.label}. Other targets may be missing."
        return None


PaperCoverageTuple = JsonTuple[PaperCoverage]


def coverage_warnings(coverage: PaperCoverageTuple | None) -> tuple[str, ...]:
    if coverage is None:
        return ("The paper reading record could not be verified. Coverage is unknown.",)
    return tuple(message for doc in coverage if (message := doc.warning))


class RequestScope(StrictFrozenContract):
    request_event_id: Uuid | None
    question: Text
    named: OneLineTuple
    unmatched: OneLineTuple
    additional: OneLineTuple
    last_selection_event_id: Uuid | None
    readings: JsonTuple[ScopeReading]
    cautions: OneLineTuple
    paper_coverage: PaperCoverageTuple = Field(default=(), exclude_if=lambda v: not v)
