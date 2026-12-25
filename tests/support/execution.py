"""Deterministic execution values for tests that start after planning or execution."""

from traceome.domain.execution import (
    ExecutionParameters,
    ExecutionSummary,
    ReferenceSelection,
    Stage2ReusePointer,
    WorkerToolVersions,
)
from traceome.domain.handoffs import ApprovedExecutionPlan, RunRequest, TargetList, TargetSite
from traceome.domain.ports import JourneyStore
from traceome.domain.review import ReviewDecision
from traceome.engine.review import ReviewEngine
from traceome.workflows.milestones import (
    EXECUTION_PLAN_APPROVED_EVENT,
    EXECUTION_PROPOSAL_COMPILED_EVENT,
    RUN_REQUESTED_EVENT,
    TARGET_LIST_PUBLISHED_EVENT,
)
from traceome.workflows.planning.estimator import compile_execution_proposal
from traceome.workflows.planning.reuse import ExecutionOffer
from traceome.workflows.selection import approved_handoff


def execution_parameters() -> ExecutionParameters:
    return ExecutionParameters(
        h100_disk_gib=250, cpu_disk_gib=100, gpu_capacity="on_demand", h100_estimated_minutes=16
    )


def selected_reference(
    accession: str = "GCF_000001405.40", *, url: str | None = None
) -> ReferenceSelection:
    return ReferenceSelection(
        accession=accession,
        assembly_name="GRCh38.p14"
        if accession in {"GCF_000001405.40", "GRCh38.p14"}
        else accession,
        organism_name="Homo sapiens",
        taxon_id=9606,
        reference_bases=1000,
        companion_fasta_url=url,
        rationale="Use the recorded assembly.",
    )


def execution_summary() -> ExecutionSummary:
    return ExecutionSummary(
        bucket="test-bucket",
        receipt_key="run/receipt.json",
        reused_from_run_id=None,
        bioneb_origin=None,
        job_id="job-1",
        gpu_hardware="h100:1",
        gpu_timeout_seconds=14400,
        h100_disk_gib=250,
        bam_download=False,
        elapsed_seconds=42,
        output_roles=("gvcf",),
        image="worker:test",
        tool_versions=WorkerToolVersions(parabricks="4.8", bwa="0.7", samtools="1.13"),
        logs=(),
        timing=None,
    )


def approve_proposal(
    store: JourneyStore,
    targets: tuple[TargetSite, ...],
    *,
    parameters: ExecutionParameters | None = None,
    reference: ReferenceSelection | None = None,
    reuse_source: Stage2ReusePointer | None = None,
) -> tuple[ApprovedExecutionPlan, TargetList]:
    """Exercise execution against a proposal that can be verified from the saved request."""
    request_event = next(
        event for event in store.events() if event.event_type == RUN_REQUESTED_EVENT
    )
    request = RunRequest.model_validate(request_event.payload)
    reference = reference or selected_reference()
    parameters = parameters or execution_parameters()
    compiled = compile_execution_proposal(
        request=request,
        offer=ExecutionOffer(reference=reference, source=reuse_source),
        parameters=parameters,
        targets=targets,
        request_event_id=request_event.event_id,
    )
    proposal = store.append(
        EXECUTION_PROPOSAL_COMPILED_EVENT,
        compiled.model_dump(mode="json"),
        parent_ids=(request_event.event_id,),
    )
    engine = ReviewEngine(store)
    review = compiled.review_request
    question = engine.request_review(review, parent_ids=(proposal.event_id,))
    approval, _ = engine.record_decision(
        question.event_id,
        ReviewDecision(
            request_id=review.request_id,
            basis_digest=review.basis_digest,
            action="approve",
            decided_by=request.requested_by,
        ),
    )
    plan = approved_handoff(compiled, approval, None)
    selected = TargetList(
        target_list_id=compiled.target_list_id,
        run_id=request.run_id,
        targets=targets,
        basis_digest=compiled.targets_basis_digest,
    )
    parents = (proposal.event_id, approval.decision_event_id)
    store.append(EXECUTION_PLAN_APPROVED_EVENT, plan.model_dump(mode="json"), parent_ids=parents)
    store.append(TARGET_LIST_PUBLISHED_EVENT, selected.model_dump(mode="json"), parent_ids=parents)
    return plan, selected
