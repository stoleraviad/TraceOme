"""Derive the same review terms and execution handoff for planning and replay."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue

from traceome.domain.contracts import canonical_json_digest
from traceome.domain.execution import (
    OPTIONAL_OUTPUTS,
    CostEstimate,
    ExecutionParameters,
    ReferenceSelection,
    Stage2ReusePointer,
)
from traceome.domain.handoffs import ApprovedExecutionPlan, FastqInput, RunAssembly, RunRequest
from traceome.domain.index_source import IndexRoute, ReusePreparedS3Index
from traceome.domain.proposal import CompiledProposal
from traceome.domain.request_scope import RequestScope, TargetProvenance
from traceome.domain.review import ReviewReceipt
from traceome.domain.review_subjects import Gate1Subject


def stage2_reuse_key(
    fastq_inputs: Sequence[FastqInput],
    reference: ReferenceSelection,
    parameters: ExecutionParameters,
) -> str:
    """Identify compatible outputs across runs by inputs, reference and requested files."""
    return canonical_json_digest(
        {
            "fastq_inputs": [
                fq.model_dump(
                    mode="json", include={"location", "byte_count", "crc32c", "etag", "mtime_ns"}
                )
                for fq in fastq_inputs
            ],
            "reference": {
                **reference.model_dump(
                    mode="json",
                    include={
                        "accession",
                        "reference_bases",
                        "companion_fasta_url",
                        "companion_md5",
                    },
                ),
                **(
                    {
                        "galaxy_manifest": reference.galaxy.model_dump(
                            mode="json", exclude={"rationale"}
                        )
                    }
                    if reference.galaxy
                    else {"prebuilt_index_id": None, "prebuilt_index_url": None}
                ),
            },
            "outputs": parameters.model_dump(mode="json", include=set(OPTIONAL_OUTPUTS)),
        }
    )


def execution_plan_digest(
    *,
    request: RunRequest,
    reference: ReferenceSelection,
    parameters: ExecutionParameters,
    pipeline_name: str = "parabricks-germline-gvcf",
    reuse_source: Stage2ReusePointer | None = None,
) -> str:
    """Bind execution choices and any reuse receipt independently of target edits."""
    plan_basis: dict[str, JsonValue] = {
        "run_id": request.run_id,
        "sample_id": request.sample_id,
        "reference_genome": reference.accession,
        "pipeline_name": pipeline_name,
        "parameters": parameters.model_dump(mode="json"),
        "reference_execution": {
            "accession": reference.accession,
            "reference_bases": reference.reference_bases,
            "index_source": reference.index_source.model_dump(
                mode="json", exclude={"rationale": True, "galaxy": {"rationale"}}
            ),
            "companion_fasta_url": reference.companion_fasta_url,
            "companion_md5": reference.companion_md5,
        },
        "fastq_inputs": [fq.model_dump(mode="json") for fq in request.fastq_inputs],
    }
    if reuse_source is not None:
        plan_basis["reuse_source"] = reuse_source.model_dump(mode="json")
    return canonical_json_digest(plan_basis)


def usd(cents: int) -> str:
    return f"${cents / 100:.2f}"


def execution_plan_id(plan_digest: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"traceome:plan:{plan_digest}"))


@dataclass(frozen=True, slots=True)
class ReviewTermsContext:
    plan_id: str
    scope: RequestScope
    checkpoint: str | None
    targets: tuple[TargetProvenance, ...]
    revision: int
    index_routes: tuple[IndexRoute, ...]
    declined_source: Stage2ReusePointer | None
    replanned: tuple[str, ...] | None
    reuse_source: Stage2ReusePointer | None
    lookup_note: str


@dataclass(frozen=True, slots=True)
class ReviewTerms:
    reason: str
    approval: str
    subject: Gate1Subject


def review_terms(
    reference: ReferenceSelection,
    parameters: ExecutionParameters,
    cost: CostEstimate,
    context: ReviewTermsContext,
    *,
    execution_edit: Literal["merge", "replace"] = "merge",
) -> ReviewTerms:
    targets = context.targets
    reuse_source = context.reuse_source
    target_count = len(targets)
    reuses = cost.reuses_stage2_outputs
    reused_from = (
        f" from earlier run {reuse_source.output_prefix.split('/')[0] if reuse_source.bioneb else reuse_source.run_id} (worker image {reuse_source.image})"
        if reuse_source is not None
        else ""
    )
    if reuse_source:
        reused_from += (
            f" in {reuse_source.bucket}, matching FASTQs, reference, index and output options"
        )
        if reuse_source.bioneb:
            reused_from += f" (BioNeb pbrun germline, original sample {reuse_source.bioneb.sample}, {reuse_source.output_prefix})"
    route = {
        "prepared": "Reuse prepared S3 reference",
        "galaxy": "Galaxy prebuilt pull",
        "build": "CPU BWA index prep",
    }[reference.index_source.kind]
    timeout = (
        "disabled"
        if execution_edit == "merge" and parameters.gpu_timeout_seconds is None
        else f"{parameters.gpu_timeout_seconds}s"
    )
    projected_work = (
        f"Reuse verified Stage 2 gVCF{reused_from} on {reference.accession} -> "
        f"Stage 3 ({target_count} target lookup(s) + C bcftools) -> Stage 4 Reporting"
        if reuses
        else (
            f"Stage 2 ({route} "
            f"+ paid H100 Parabricks ({parameters.gpu_capacity}) "
            f"~{parameters.h100_estimated_minutes} min, "
            f"disk {parameters.h100_disk_gib}Gi, timeout {timeout}) -> "
            f"Stage 3 ({target_count} target lookup(s) + C bcftools) -> Stage 4 Reporting"
        )
    )
    projected_work = f"{projected_work}; compute cost {cost.display}"
    if not reuses:
        prep = next(
            (line.usd_cents for line in cost.lines if line.job == "cpu_reference_prep"), None
        )
        if isinstance(reference.index_source, ReusePreparedS3Index):
            prep = 0
        price = usd(prep) if prep is not None else "unpriced"
        projected_work += (
            f". {reference.index_source.rationale} Estimated reference preparation {price}"
        )
    if context.lookup_note:
        projected_work += f". {context.lookup_note}"
    return ReviewTerms(
        reason=f"Approve plan on {reference.accession} ({reference.assembly_name}) — {projected_work}.",
        approval=f"Authorizes: {projected_work}.",
        subject=Gate1Subject(
            execution_edit=execution_edit,
            plan_id=context.plan_id,
            scope=context.scope,
            review_checkpoint=context.checkpoint,
            reference_genome=reference.accession,
            assembly_name=reference.assembly_name,
            reference_source=reference.source,
            fallback_from=reference.fallback_from,
            companion_fasta_url=reference.companion_fasta_url,
            index_source=reference.index_source,
            parameters=parameters,
            projected_work=projected_work,
            reuses_stage2_outputs=reuses,
            reuse_source=reuse_source,
            cost_estimate=cost,
            targets=targets,
            target_count=target_count,
            target_labels=tuple(t.label for t in targets),
            proposal_revision=context.revision,
            index_routes=context.index_routes,
            declined_reuse_source=context.declined_source,
            replanned=context.replanned,
        ),
    )


def approved_handoff(
    compiled: CompiledProposal,
    approval_receipt: ReviewReceipt,
    prior_event_id: str | None,
) -> ApprovedExecutionPlan:
    return ApprovedExecutionPlan(
        plan_id=compiled.plan_id,
        run_id=compiled.run_id,
        reference_genome=compiled.reference_genome,
        pipeline_name=compiled.pipeline_name,
        parameters=compiled.parameters,
        reference_selection=compiled.reference_selection,
        fastq_inputs=compiled.fastq_inputs,
        plan_digest=compiled.plan_digest,
        approval_receipt=approval_receipt,
        run_assembly=RunAssembly(
            accession=compiled.reference_selection.accession,
            paired_accession=compiled.reference_selection.paired_accession,
            assembly_name=compiled.reference_selection.assembly_name,
        ),
        supersedes_event_id=prior_event_id,
        stage2_reuse_key=compiled.stage2_reuse_key,
        reuse_source=compiled.reuse_source,
    )
