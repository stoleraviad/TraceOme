"""Boundary and internal contracts for Stage 1 (``workflows.planning``)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Self

from pydantic import (
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

from traceome.agents.loop_agent import AgentModel
from traceome.domain.contracts import (
    JsonTuple,
    LlmOutputContract,
    MaybeOneLine,
    NullLikeAsNone,
    OneLine,
    StrictFrozenContract,
    Text,
)
from traceome.domain.execution import (
    ReferenceSelection,
    Stage2ReusePointer,
)
from traceome.domain.grounding import RSID_RE, paper_identifier
from traceome.domain.handoffs import FastqInputs, TargetSiteTuple
from traceome.domain.index_source import (
    ReusePreparedS3Index,
)
from traceome.domain.ports import (
    ArtifactStore,
    ComputePricePort,
    PaperSourcePort,
    ReferenceSourcePort,
)
from traceome.domain.provenance import NoteText
from traceome.domain.reference import ReferenceChoice
from traceome.domain.request_scope import (
    PaperCoverageTuple,
    QuestionParts,
)
from traceome.workflows.amendments import ExecutionChoices
from traceome.workflows.policies import (
    EXECUTION_ESTIMATOR_POLICY,
    PAPER_INTAKE_POLICY,
    ExecutionEstimatorPolicy,
    PaperIntakePolicy,
)


class PaperTargetCandidate(LlmOutputContract):
    """One candidate target proposed by ``paper_reader`` with a verbatim grounding quote."""

    quote: Text = Field(
        description="Exact verbatim quote copied from read_paper_window grounding this target."
    )
    label: OneLine = Field(
        description="Short target identifier from the paper (e.g. rsID, chr:pos REF>ALT, or gene)."
    )
    paper_index: StrictInt = Field(
        ge=0,
        description="0-based index of the paper from which the verbatim quote was copied.",
    )
    stated_assembly: MaybeOneLine = Field(
        default=None,
        description="Genome assembly name or accession stated for this target, or null if unstated.",
    )
    contig: MaybeOneLine = Field(
        default=None,
        description="Contig or chromosome name stated in the paper, or null if unstated.",
    )
    position: Annotated[StrictInt | None, NullLikeAsNone] = Field(
        default=None,
        ge=1,
        description="1-based genomic position; MUST be null unless contig is also set.",
    )
    ref: MaybeOneLine = Field(
        default=None,
        description="Reference allele stated in the paper (requires contig and position), or null.",
    )
    alt: MaybeOneLine = Field(
        default=None,
        description="Alternate allele stated in the paper; MUST be null unless ref is also set.",
    )
    gene: MaybeOneLine = Field(
        default=None,
        description="Gene symbol stated in the paper, or null if unstated.",
    )
    change: MaybeOneLine = Field(
        default=None,
        description="Variant change notation (e.g. p.Val600Glu) stated with a gene, or null.",
    )

    @field_validator("label")
    @classmethod
    def _copy_observed_rsids(cls, label: str, info: ValidationInfo) -> str:
        if "quote" not in info.data:
            return label
        observed = {m.group().lower(): m.group() for m in RSID_RE.finditer(info.data["quote"])}
        return RSID_RE.sub(lambda m: observed.get(m.group().lower(), m.group()), label)

    @model_validator(mode="after")
    def _validate_candidate_coupling(self) -> Self:
        if self.position is not None and self.contig is None:
            raise ValueError("position requires contig (leave position null when contig is null)")
        if self.ref is not None and self.position is None:
            raise ValueError(
                "ref requires contig and position (leave ref null when position is null)"
            )
        if self.alt is not None and self.ref is None:
            raise ValueError("alt requires ref (leave alt null when ref is null)")
        paper_identifier(self.label, self.quote)
        return self


class PaperReadingOutput(LlmOutputContract):
    """Structured output returned by ``paper_reader`` and verified by ADR 0049."""

    targets: JsonTuple[PaperTargetCandidate] = Field(
        default=(),
        description="Grounded target candidates extracted from the paper(s); empty if none found.",
    )
    stated_assembly: MaybeOneLine = Field(
        default=None,
        description="Overall genome assembly stated in the paper(s), or null if not stated.",
    )
    rationale: NoteText = Field(
        description="Concise rationale explaining what targets and assembly were found or omitted."
    )
    question_parts: QuestionParts = Field(
        default=(),
        description="Propose up to six readings of the original request, including only, all, also or if. These are interpretations for review, never changes to scope.",
    )


class ReferencePlannerOutput(ReferenceChoice):
    """The request reading accompanies a choice but cannot supply reference metadata."""

    question_parts: QuestionParts = Field(
        default=(),
        description="Propose up to six readings of the original request, including only, all, also or if. These are interpretations for review, never changes to scope.",
    )


class PaperRead(StrictFrozenContract):
    """Evidence saved with the completed reader turn before planning can resume."""

    targets: TargetSiteTuple = ()
    coverage: PaperCoverageTuple = ()


@dataclass(frozen=True, slots=True)
class ReuseMiss:
    reason: str


Stage2ReuseLookup = Callable[
    [str, FastqInputs, ReferenceSelection], Stage2ReusePointer | ReuseMiss | None
]
"""Read-only lookup of a ``stage2_reuse_key`` in the run bucket (wired by the composition root)."""


@dataclass(frozen=True, slots=True)
class PlanningDeps:
    """Least-privilege ports & settings injected into Stage 1 (no Compute/ObjectStore/BioTools)."""

    artifacts: ArtifactStore
    references: ReferenceSourcePort
    papers: PaperSourcePort | None = None
    model: AgentModel = None
    execution_choices: ExecutionChoices | None = None
    estimator_policy: ExecutionEstimatorPolicy = EXECUTION_ESTIMATOR_POLICY
    paper_policy: PaperIntakePolicy = PAPER_INTAKE_POLICY
    prepared_lookup: Callable[[ReferenceSelection], ReusePreparedS3Index | None] | None = None
    reuse_lookup: Stage2ReuseLookup | None = None
    """Finds an earlier run's verified Stage 2 outputs to offer at Gate 1; ``None`` never offers."""
    prices: ComputePricePort | None = None
    """Gate 1 uses the policy price table when live rates are unavailable."""
