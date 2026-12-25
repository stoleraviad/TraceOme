"""Project recorded job durations, costs and token usage from a Journey prefix."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Final

from traceome.domain.agent_records import AgentRun, project_agent_runs
from traceome.domain.contracts import StrictFrozenContract
from traceome.domain.events import JourneyEvent
from traceome.domain.execution import (
    ACTUALS_NOTE,
    CostEstimate,
    CostLine,
    ExecutionJobObservedPayload,
    JobActual,
    RunActuals,
    TokenActual,
    WorkerOperation,
)
from traceome.workflows.execution_receipts import JobHistory
from traceome.workflows.milestones import (
    EXECUTION_PLAN_APPROVED_EVENT,
    EXECUTION_PROPOSAL_COMPILED_EVENT,
    RunMilestones,
    project_milestones,
)

_JOB_LINE: Final[dict[WorkerOperation, str]] = {
    "consume_prepared_reference": "gpu_parabricks",
    "prepare_reference": "cpu_reference_prep",
    "pull_reference": "cpu_reference_prep",
}


class _RecordedCost(StrictFrozenContract):
    cost_estimate: CostEstimate | None


def _proposal_cost(event: JourneyEvent) -> CostEstimate | None:
    if event.event_type != EXECUTION_PROPOSAL_COMPILED_EVENT:
        raise ValueError("Expected the recorded execution proposal")
    return _RecordedCost.model_validate(event.payload, extra="ignore").cost_estimate


def job_actuals(
    events: Sequence[JourneyEvent], *, history: JobHistory | None = None
) -> tuple[JobActual, ...]:
    """Price each job using the plan approved when it was submitted, including failed attempts."""
    history = history or JobHistory(events)
    proposed: dict[str, CostLine] = {}
    approved: dict[str, CostLine] = {}
    job_lines: dict[str, dict[str, CostLine]] = {}
    for event in events:
        if event.event_type == EXECUTION_PROPOSAL_COMPILED_EVENT:
            estimate = _proposal_cost(event)
            proposed = {line.job: line for line in estimate.lines} if estimate else {}
        elif event.event_type == EXECUTION_PLAN_APPROVED_EVENT:
            approved = proposed
        elif job_id := history.submission_ids.get(event.event_id):
            job_lines.setdefault(job_id, approved)

    jobs: list[JobActual] = []
    for job_id, recorded in history.latest.items():
        submitted = history.by_name.get(recorded.job_name)
        operation = recorded.operation
        timing = recorded.timing
        line_key = _JOB_LINE.get(operation)
        lines = job_lines.get(job_id, {})
        line = lines.get(line_key) if line_key is not None else None
        run_seconds = timing.run_seconds if timing else None
        cents = (
            round(run_seconds / 3600 * line.usd_cents_per_hour)
            if run_seconds is not None and line is not None
            else None
        )
        jobs.append(
            JobActual(
                operation=operation,
                job_id=job_id,
                status=recorded.status,
                hardware=line.hardware if line is not None else "unknown",
                capacity=submitted.capacity if submitted else "unknown",
                failure_reason=recorded.failure_reason
                if isinstance(recorded, ExecutionJobObservedPayload)
                else None,
                queue_seconds=timing.queue_seconds if timing else None,
                run_seconds=run_seconds,
                usd_cents_per_hour=line.usd_cents_per_hour if line is not None else None,
                rate_source=line.rate_source if line is not None else None,
                usd_cents=cents,
            )
        )
    return tuple(jobs)


def _model_usage(role: str, attempts: Sequence[AgentRun]) -> TokenActual:
    """Count retries without a response separately. A cut-off response already has a turn."""
    turns = [turn for run in attempts for turn in run.turns.values()]
    failed = sum(retry.fault != "cut_off" for run in attempts for retry in run.retries.values())
    failed += sum(
        1
        for run in attempts
        if run.result and run.result.model_error and run.result.model_error.fault != "cut_off"
    )
    return TokenActual(
        role=role,
        runs=len(attempts),
        requests=len(turns),
        failed_requests=failed,
        unmeasured_requests=sum(
            t.usage_source == "unmeasured"
            or (t.usage_source is None and not (t.input_tokens or t.output_tokens))
            for t in turns
        ),
        scripted_requests=sum(
            t.usage_source == "scripted"
            or (
                t.usage_source is None
                and t.model_name.startswith("function:")
                and bool(t.input_tokens or t.output_tokens)
            )
            for t in turns
        ),
        input_tokens=sum(t.input_tokens for t in turns),
        output_tokens=sum(t.output_tokens for t in turns),
    )


def compute_run_actuals(
    events: Sequence[JourneyEvent],
    *,
    milestones: RunMilestones | None = None,
    runs: Mapping[str, AgentRun] | None = None,
) -> RunActuals:
    """Project ``RunActuals`` from recorded events (pure; same events → same actuals).

    Jobs: ``job_actuals``. Tokens include recorded turns from interrupted attempts,
    including attempts with no finish event. Estimate: the active Gate 1 proposal's.
    """
    projected = milestones if milestones is not None else project_milestones(events)
    by_role: dict[str, list[AgentRun]] = defaultdict(list)
    estimate: CostEstimate | None = None
    for run in (project_agent_runs(events) if runs is None else runs).values():
        if run.result or run.turns or run.retries:
            by_role[run.inputs.role].append(run)
    for event in events:
        if event.event_id == projected.execution_proposal_event_id:
            estimate = _proposal_cost(event)
            break

    history = JobHistory(events)
    jobs = job_actuals(events, history=history)
    token_rows = tuple(_model_usage(role, attempts) for role, attempts in by_role.items())
    return RunActuals(
        jobs=jobs,
        compute_usd_cents=sum(j.usd_cents for j in jobs if j.usd_cents is not None),
        unpriced_job_ids=tuple(j.job_id for j in jobs if j.usd_cents is None),
        unconfirmed_job_names=tuple(history.pending),
        estimate=estimate,
        tokens=token_rows,
        input_tokens=sum(t.input_tokens for t in token_rows),
        output_tokens=sum(t.output_tokens for t in token_rows),
        note=ACTUALS_NOTE,
    )


__all__ = [
    "ACTUALS_NOTE",
    "JobActual",
    "RunActuals",
    "TokenActual",
    "compute_run_actuals",
    "job_actuals",
]
