"""The recorded proposal shared by reviewers, the executor and independent readers."""

from pydantic import Field, StrictBool, StrictInt, model_validator

from traceome.domain.contracts import (
    Digest,
    InputsDigest,
    NonEmptyTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.execution import (
    CostEstimate,
    ExecutionParameters,
    ReferenceSelection,
    Stage2ReusePointer,
)
from traceome.domain.handoffs import FastqInputs, TargetSiteTuple
from traceome.domain.index_source import (
    IndexSource,
)
from traceome.domain.request_scope import PaperCoverageTuple, QuestionParts
from traceome.domain.review import ReviewRequest


class InputsInspected(StrictFrozenContract):
    """The counts displayed for one recorded planning input set."""

    work_id: Digest
    sample_id: OneLine
    fastq_count: StrictInt = Field(gt=0)
    total_fastq_bytes: StrictInt = Field(ge=0)
    paper_count: StrictInt = Field(ge=0)


class PaperTargetsFact(StrictFrozenContract):
    """Payload of ``PaperTargetsExtracted`` (S1 fact, chained by ``supersedes_event_id``)."""

    target_count: StrictInt = Field(ge=0)
    stated_assembly: OneLine | None = None
    rationale: Text
    targets: TargetSiteTuple = ()
    paper_artifact_ids: OneLineTuple = ()
    coverage: PaperCoverageTuple = ()
    rejected_targets: OneLineTuple = ()
    question_parts: QuestionParts = ()
    supersedes_event_id: Uuid | None = None
    inputs_digest: InputsDigest
    stale_reason: Text | None = None
    """Why the superseded fact was re-derived (``None`` on the first derivation)."""

    @property
    def reference_notes(self) -> str:
        """The paper context seen by the reference planner and bound to its checkpoint."""
        return (
            f"Paper reader rationale: {self.rationale} "
            f"(stated_assembly={self.stated_assembly}, targets={self.target_count})"
        )

    @model_validator(mode="after")
    def _count_targets(self) -> "PaperTargetsFact":
        if any(site.source != "paper_discovered" for site in self.targets):
            raise ValueError("Paper extraction requires a cited paper subject")
        if self.target_count != len(self.targets):
            raise ValueError("The paper target count differs from the recorded sites")
        return self


class ReferenceSelectedFact(ReferenceSelection):
    """Payload of ``ReferenceSelected``: the verified selection plus lineage and rejected facts."""

    rejected_accessions: OneLineTuple = ()
    question_parts: QuestionParts = ()
    supersedes_event_id: Uuid | None = None
    inputs_digest: InputsDigest
    stale_reason: Text | None = None

    def selection(self) -> ReferenceSelection:
        """Return the bare ``ReferenceSelection`` (without lineage fields)."""
        return ReferenceSelection.model_validate(
            self.model_dump(include=set(ReferenceSelection.model_fields))
        )


class CheckedIndexes(StrictFrozenContract):
    """The alternatives checked for one recorded reference at Gate 1."""

    routes: NonEmptyTuple[IndexSource]
    galaxy_failed: StrictBool
    result_notes: OneLineTuple = ()
    declined_source: Stage2ReusePointer | None = None


class CompiledProposal(StrictFrozenContract):
    """Pure deterministic proposal ready for HITL Gate 1 Review (ADR 0035 / ADR 0038)."""

    plan_id: Uuid
    target_list_id: Uuid
    run_id: Uuid
    reference_genome: OneLine
    pipeline_name: OneLine
    parameters: ExecutionParameters
    reference_selection: ReferenceSelection
    checked_indexes: CheckedIndexes | None = None
    lookup_note: str = Field(default="", exclude_if=lambda s: not s)
    fastq_inputs: FastqInputs
    targets: TargetSiteTuple
    plan_digest: Digest
    targets_basis_digest: Digest
    review_request: ReviewRequest
    cost_estimate: CostEstimate | None = None
    replanned: OneLineTuple | None = None
    supersedes_event_id: Uuid | None = None
    inputs_digest: InputsDigest = Field(default_factory=dict, validate_default=True)
    stale_reason: Text | None = None
    stage2_reuse_key: Digest | None = None
    """A draft with no key cannot advertise reusable outputs."""
    reuse_source: Stage2ReusePointer | None = None
    """The earlier run whose verified Stage 2 outputs this proposal reuses."""

    @model_validator(mode="after")
    def _reuse_binding(self) -> "CompiledProposal":
        if self.reuse_source is not None:
            self.reuse_source.require_match(self.stage2_reuse_key, self.reference_genome)
        return self
