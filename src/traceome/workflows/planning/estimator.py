"""Estimate storage, runtime and timeouts for the proposed execution."""

import math
from collections.abc import Sequence
from typing import Literal

from traceome.domain.contracts import canonical_json_digest
from traceome.domain.execution import (
    CostEstimate,
    CostLine,
    CostRate,
    ExecutionParameters,
    ReferenceSelection,
)
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import RunRequest, TargetSite
from traceome.domain.index_source import PrebuiltGalaxyManifest, ReusePreparedS3Index
from traceome.domain.ports import ComputePricePort, ComputeRate
from traceome.domain.proposal import CompiledProposal
from traceome.domain.vocab import GpuCapacity
from traceome.engine.review import new_review_request
from traceome.workflows.amendments import ExecutionChoices, Gate1Amendment, amendable_fields
from traceome.workflows.planning.decisions import stale_reason
from traceome.workflows.planning.reuse import ExecutionOffer
from traceome.workflows.policies import EXECUTION_ESTIMATOR_POLICY, ExecutionEstimatorPolicy
from traceome.workflows.selection import (
    ReadingSource,
    ReviewTermsContext,
    compare_scope,
    execution_plan_digest,
    execution_plan_id,
    planning_notes,
    review_terms,
    selection_identity,
    stage2_reuse_key,
    target_provenance,
    usd,
)

GIB = 1024**3


def _rounded_gib(need_bytes: float, *, minimum: int, step: int, multiplier: int) -> int:
    return max(minimum, math.ceil(multiplier * need_bytes / GIB / step) * step)


def estimate_parameters(
    *,
    fastq_bytes: int,
    reference_bases: int,
    chosen: ExecutionChoices | None = None,
    policy: ExecutionEstimatorPolicy = EXECUTION_ESTIMATOR_POLICY,
) -> ExecutionParameters:
    """Size Parabricks disks and estimate compute time from the inputs and policy."""
    if fastq_bytes < 0:
        raise ValueError("fastq_bytes must be non-negative")
    if reference_bases < 1:
        raise ValueError("reference_bases must be at least 1")

    index_bytes = policy.index_bytes_per_base * reference_bases
    h100_need = fastq_bytes + index_bytes + 2.0 * policy.bam_spill_ratio * fastq_bytes
    h100_disk = _rounded_gib(
        h100_need,
        minimum=policy.h100_min_disk_gib,
        step=policy.disk_step_gib,
        multiplier=policy.disk_safety_multiplier,
    )
    cpu_disk = _rounded_gib(
        float(index_bytes),
        minimum=policy.cpu_min_disk_gib,
        step=policy.disk_step_gib,
        multiplier=policy.disk_safety_multiplier,
    )
    est_minutes = max(
        1,
        math.ceil(policy.time_base_minutes + policy.time_minutes_per_fastq_gb * fastq_bytes / 1e9),
    )

    gpu_timeout: int | None = policy.gpu_timeout_seconds
    cpu_timeout: int | None = policy.cpu_timeout_seconds
    overrides: dict[str, object] = {}

    if chosen is not None:
        overrides = chosen.model_dump(
            exclude_none=True,
            exclude={
                "disable_gpu_timeout",
                "gpu_timeout_seconds",
                "disable_cpu_timeout",
                "cpu_timeout_seconds",
            },
        )
        if chosen.disable_gpu_timeout:
            gpu_timeout = None
        elif chosen.gpu_timeout_seconds is not None:
            gpu_timeout = chosen.gpu_timeout_seconds
        if chosen.disable_cpu_timeout:
            cpu_timeout = None
        elif chosen.cpu_timeout_seconds is not None:
            cpu_timeout = chosen.cpu_timeout_seconds

    payload: dict[str, object] = {
        **policy.outputs.model_dump(),
        "h100_disk_gib": h100_disk,
        "cpu_disk_gib": cpu_disk,
        "h100_estimated_minutes": est_minutes,
        "gpu_timeout_seconds": gpu_timeout,
        "cpu_timeout_seconds": cpu_timeout,
        "gpu_hardware": policy.gpu_hardware,
        "cpu_hardware": policy.cpu_hardware,
        "gpu_capacity": policy.default_gpu_capacity,
        **overrides,
    }
    return ExecutionParameters.model_validate(payload)


POLICY_TABLE_SOURCE = "policy price table"
_CAPACITIES: tuple[GpuCapacity, ...] = ("preemptible", "on_demand")


def _table_rate(
    hardware: str, capacity: GpuCapacity, policy: ExecutionEstimatorPolicy
) -> CostRate | None:
    table = (
        policy.spot_price_usd_per_hour if capacity == "preemptible" else policy.price_usd_per_hour
    )
    price = table.get(hardware)
    if price is None:
        return None
    return CostRate(
        hardware=hardware,
        capacity=capacity,
        usd_cents_per_hour=round(price * 100),
        source=POLICY_TABLE_SOURCE,
    )


def _rate(
    hardware: str,
    capacity: GpuCapacity,
    rates: Sequence[ComputeRate],
    policy: ExecutionEstimatorPolicy,
) -> CostRate | None:
    """The live rate pulled for ``(hardware, capacity)``, else the policy table's (or ``None``)."""
    for live in rates:
        if live.hardware == hardware and live.capacity == capacity:
            return CostRate(
                hardware=hardware,
                capacity=capacity,
                usd_cents_per_hour=round(live.usd_per_hour * 100),
                source=live.source,
                pulled_at=live.pulled_at,
            )
    return _table_rate(hardware, capacity, policy)


def estimate_cost(
    parameters: ExecutionParameters,
    *,
    reference: ReferenceSelection,
    reuses_stage2_outputs: bool = False,
    rates: Sequence[ComputeRate] = (),
    price_problem: str | None = None,
    policy: ExecutionEstimatorPolicy = EXECUTION_ESTIMATOR_POLICY,
) -> CostEstimate:
    """Price the proposed route and identify any missing rates."""
    if reuses_stage2_outputs:
        return CostEstimate(
            lines=(),
            total_usd_cents=0,
            display="~$0.00 (estimate: reuses verified Stage 2 outputs, no new compute)",
            reuses_stage2_outputs=True,
            note=policy.price_note,
        )
    cpu_minutes = (
        policy.cpu_prebuilt_pull_estimated_minutes
        if isinstance(reference.index_source, PrebuiltGalaxyManifest)
        else policy.cpu_index_prep_estimated_minutes
    )
    wanted: tuple[
        tuple[Literal["cpu_reference_prep", "gpu_parabricks"], str, GpuCapacity, int], ...
    ] = (
        ("cpu_reference_prep", parameters.cpu_hardware, "on_demand", cpu_minutes),
        (
            "gpu_parabricks",
            parameters.gpu_hardware,
            parameters.gpu_capacity,
            parameters.h100_estimated_minutes,
        ),
    )
    lines: list[CostLine] = []
    unpriced: list[str] = []
    for job, hardware, capacity, minutes in wanted:
        if job == "cpu_reference_prep" and isinstance(reference.index_source, ReusePreparedS3Index):
            continue
        rate = _rate(hardware, capacity, rates, policy)
        if rate is None:
            unpriced.append(f"{hardware} {capacity}")
            continue
        lines.append(
            CostLine(
                job=job,
                hardware=hardware,
                estimated_minutes=minutes,
                usd_cents_per_hour=rate.usd_cents_per_hour,
                usd_cents=round(rate.usd_cents_per_hour * minutes / 60),
                capacity=capacity,
                rate_source=rate.source,
                pulled_at=rate.pulled_at,
            )
        )
    gpu_rates = tuple(
        rate
        for rate in (
            _rate(parameters.gpu_hardware, capacity, rates, policy) for capacity in _CAPACITIES
        )
        if rate is not None
    )
    total = sum(line.usd_cents for line in lines)
    offered = " vs ".join(
        f"{'spot' if r.capacity == 'preemptible' else 'on-demand'} {usd(r.usd_cents_per_hour)}/h"
        for r in gpu_rates
    )
    pulled = sorted({r.pulled_at for r in gpu_rates if r.pulled_at is not None})
    when = f", pulled {pulled[-1]}" if pulled else f", {POLICY_TABLE_SOURCE}"
    chosen = "spot, uncapped" if parameters.gpu_capacity == "preemptible" else "on-demand"
    display = f"~{usd(total)} (estimate; GPU {chosen}"
    display += f"; {offered}{when})" if offered else ")"
    note = policy.price_note
    if price_problem:
        note = f"{note} {price_problem}"
    if unpriced:
        note = f"{note} No rate for: {', '.join(unpriced)} (not included)."
    return CostEstimate(
        lines=tuple(lines),
        total_usd_cents=total,
        display=display,
        reuses_stage2_outputs=False,
        gpu_rates=gpu_rates,
        price_problem=price_problem,
        note=note,
    )


def pull_rates(
    prices: ComputePricePort | None, parameters: ExecutionParameters
) -> tuple[tuple[ComputeRate, ...], str | None]:
    """Use provider rates when available and disclose any fallback to estimated rates."""
    if prices is None:
        return (), None
    wanted: tuple[tuple[str, GpuCapacity], ...] = (
        (parameters.gpu_hardware, "preemptible"),
        (parameters.gpu_hardware, "on_demand"),
        (parameters.cpu_hardware, "on_demand"),
    )
    rates: list[ComputeRate] = []
    failed: list[str] = []
    for hardware, capacity in wanted:
        try:
            rates.append(prices.rate(hardware, capacity=capacity))
        except ProviderError as exc:
            failed.append(f"{hardware} {capacity}: {exc.detail}")
    problem = (
        f"Live price pull failed ({'; '.join(failed)}); those jobs use the policy price table."
        if failed
        else None
    )
    return tuple(rates), problem


def compile_execution_proposal(
    *,
    request: RunRequest,
    offer: ExecutionOffer,
    targets: Sequence[TargetSite],
    parameters: ExecutionParameters,
    pipeline_name: str = "parabricks-germline-gvcf",
    proposal_revision: int = 1,
    policy: ExecutionEstimatorPolicy = EXECUTION_ESTIMATOR_POLICY,
    supersedes: tuple[str, CompiledProposal] | None = None,
    replanned: Sequence[str] = (),
    readings: Sequence[ReadingSource] = (),
    request_event_id: str | None = None,
    last_selection_event_id: str | None = None,
    rates: Sequence[ComputeRate] = (),
    price_problem: str | None = None,
) -> CompiledProposal:
    """Compile the execution choices, review terms and decision request for Gate 1."""
    if proposal_revision < 1:
        raise ValueError("proposal_revision must be at least 1")

    reference, reuse_source, indexes = offer.reference, offer.source, offer.indexes
    target_tuple = tuple(targets)
    plan_digest = execution_plan_digest(
        request=request,
        reference=reference,
        parameters=parameters,
        pipeline_name=pipeline_name,
        reuse_source=reuse_source,
    )
    plan_id = execution_plan_id(plan_digest)

    selection = selection_identity(request.run_id, plan_digest, target_tuple, proposal_revision)
    cost = estimate_cost(
        parameters,
        reference=reference,
        reuses_stage2_outputs=offer.reuses_outputs,
        rates=rates,
        price_problem=price_problem,
        policy=policy,
    )
    scope = compare_scope(
        request,
        target_tuple,
        request_event_id=request_event_id,
        last_selection_event_id=last_selection_event_id,
        readings=readings,
    )
    changes = None if proposal_revision == 1 else tuple(replanned)
    terms = review_terms(
        reference,
        parameters,
        cost,
        ReviewTermsContext(
            plan_id=plan_id,
            scope=scope,
            checkpoint=request.review_checkpoint,
            targets=target_provenance(target_tuple, scope=scope),
            revision=proposal_revision,
            index_routes=tuple(route.kind for route in indexes.routes) if indexes else (),
            declined_source=indexes.declined_source if indexes else None,
            replanned=changes,
            reuse_source=reuse_source,
            lookup_note=offer.lookup_note,
        ),
    )
    review_request = new_review_request(
        request_id=selection.request_id,
        kind="gate1",
        stage="planning",
        reason=terms.reason,
        basis_digest=plan_digest,
        actions={
            "approve": ("stage", terms.approval),
            **(
                {"retry": ("stage", "Retry the Galaxy lookup using the recorded assembly.")}
                if indexes and indexes.galaxy_failed
                else {}
            ),
            "amend": (
                "stage",
                "Re-plans only what you change: targets → recompile only (same plan_digest, "
                "Stage 2 gVCF reusable); reference_genome → reference planner only; "
                "paper_artifacts → paper reader + reference planner; execution_choices → "
                "estimator only (gpu_capacity preemptible|on_demand re-pulls the rates); "
                "index_route → reprice a full run with the selected reference preparation; "
                "reuse_stage2_outputs=false → run the full proposal instead of "
                "reusing an earlier run's verified Stage 2 outputs (true switches back).",
            ),
            "reject": (
                "stage",
                "Re-runs both planning agents, telling them this reference and these paper "
                "targets were rejected so the replan never proposes them again.",
            ),
            "abort": ("stop", "Stops this run cleanly without launching any cloud compute jobs."),
        },
        amendable_fields=amendable_fields(Gate1Amendment),
        subject=terms.subject,
        agent_notes=planning_notes(readings),
    )

    inputs = {
        "reference": canonical_json_digest(reference.model_dump(mode="json")),
        "targets": canonical_json_digest([t.model_dump(mode="json") for t in target_tuple]),
        "parameters": canonical_json_digest(parameters.model_dump(mode="json")),
    }
    return CompiledProposal(
        inputs_digest=inputs,
        supersedes_event_id=supersedes[0] if supersedes else None,
        stale_reason=stale_reason(supersedes[1], inputs) if supersedes else None,
        plan_id=plan_id,
        target_list_id=selection.target_list_id,
        run_id=request.run_id,
        reference_genome=reference.accession,
        pipeline_name=pipeline_name,
        parameters=parameters,
        reference_selection=reference,
        fastq_inputs=request.fastq_inputs,
        targets=target_tuple,
        plan_digest=plan_digest,
        targets_basis_digest=selection.targets_basis_digest,
        review_request=review_request,
        cost_estimate=cost,
        lookup_note=offer.lookup_note,
        replanned=changes,
        checked_indexes=indexes,
        stage2_reuse_key=stage2_reuse_key(request.fastq_inputs, reference, parameters),
        reuse_source=reuse_source,
    )
