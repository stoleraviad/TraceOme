"""Define reporting dependencies, frozen documents and review drafts."""

from dataclasses import dataclass
from typing import Annotated, Self

from pydantic import (
    Field,
    StrictBool,
    model_validator,
)

from traceome.agents.loop_agent import AgentModel
from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    LlmOutputContract,
    NonEmptyTuple,
    OneLine,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.events import EventPointer
from traceome.domain.grounding import CitedTuple
from traceome.domain.ports import ArtifactStore
from traceome.domain.report import (
    ExcludedTargetRecord,
    JourneyLogLine,
    ReportEntryFact,
    ReportSections,
    report_basis_digest,
)
from traceome.domain.review import ReviewRequest
from traceome.domain.review_subjects import Gate3Subject
from traceome.workflows.policies import (
    INVESTIGATION_POLICY,
    REPORTING_POLICY,
    InvestigationPolicy,
    ReportingPolicy,
)


class FrozenReportBasis(StrictFrozenContract):
    """The Stage 4 basis frozen before Gate 3: the typed ``ReportSections`` plus the evidence
    pointers and citations, bound by the one ``basis_digest`` that Gate 3 approves (ADR 0005)."""

    report_id: Uuid
    run_id: Uuid
    basis_digest: Digest
    evidence_pointers: NonEmptyTuple[EventPointer]
    citations: CitedTuple = ()
    sections: ReportSections
    synthesis_requested: StrictBool
    investigation_digest: Digest

    @model_validator(mode="after")
    def _digest_covers_the_sections(self) -> "FrozenReportBasis":
        if self.basis_digest != report_basis_digest(
            self.sections, self.evidence_pointers, self.citations
        ):
            raise ValueError("basis_digest does not cover the frozen sections")
        return self

    @property
    def reference_genome(self) -> str:
        return self.sections.run_metadata.reference_genome

    @property
    def investigation_basis_digest(self) -> str:
        return self.sections.run_metadata.investigation_basis_digest

    @property
    def entry_count(self) -> int:
        return self.sections.entry_count

    @property
    def excluded_targets(self) -> tuple[ExcludedTargetRecord, ...]:
        return self.sections.excluded_targets


class ReportReviewDraft(StrictFrozenContract):
    """One outstanding publication choice, including the text or a reason for its omission."""

    basis_event_id: Uuid
    review: ReviewRequest
    reason: Text | None

    @model_validator(mode="after")
    def _exact_review(self) -> Self:
        if self.review.kind != "gate3" or self.review.stage != "reporting":
            raise ValueError("A saved report review must be a Gate 3 question")
        subject = Gate3Subject.model_validate(self.review.subject)
        if subject.synthesis_skipped_reason != self.reason:
            raise ValueError("The review must show the recorded reason for skipping synthesis")
        return self


Highlight = Annotated[OneLine, Field(pattern=r"^\{[A-Za-z0-9_.-]+\}$")]


class ReportExplanationOutput(LlmOutputContract):
    """Choose complete observations in presentation order. The report supplies their text."""

    highlights: JsonTuple[Highlight] = Field(
        max_length=5,
        description="Copy up to five distinct reference strings from this packet, in order. An empty list is valid.",
    )

    @model_validator(mode="after")
    def _distinct_highlights(self) -> Self:
        if len(set(self.highlights)) != len(self.highlights):
            raise ValueError("Select each highlight only once")
        return self


@dataclass(frozen=True, slots=True)
class PreparedReportBasis:
    """In-RAM Claim-Check ``FrozenReportBasis`` + full ``all_entries`` / log for rendering."""

    basis: FrozenReportBasis
    all_entries: tuple[ReportEntryFact, ...]
    journey_log: tuple[JourneyLogLine, ...] = ()


@dataclass(frozen=True, slots=True)
class ReportingDeps:
    """Least-privilege dependencies for Stage 4 (ZERO external cloud or bio network ports!)."""

    artifacts: ArtifactStore
    model: AgentModel = None
    include_synthesis: bool = True
    policy: ReportingPolicy = REPORTING_POLICY
    investigation_defaults: InvestigationPolicy = INVESTIGATION_POLICY
