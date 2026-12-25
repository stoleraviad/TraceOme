"""Project the same checked publication or closing record that the workspace displays."""

from traceome.domain.contracts import canonical_json_digest
from traceome.domain.execution import EXECUTION_JOB_OBSERVED_EVENT, ExecutionJobObservedPayload
from traceome.domain.exploration import EvidenceCard, EvidenceLink
from traceome.domain.report import StoppedReportSections
from traceome.domain.request_scope import coverage_warnings
from traceome.domain.vocab import RunMode
from traceome.workflows.evidence.receipts import observation_source
from traceome.workflows.exploration import RunEvidence
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.read_models.closing import answered_reviews
from traceome.workflows.read_models.snapshot import JourneySnapshot
from traceome.workflows.reporting import ReviewedReport


def _plan(state: RunMilestones) -> EvidenceCard | None:
    plan, targets = state.approved_plan, state.target_list
    if not plan or not targets or not state.approved_plan_event_id:
        return None
    return EvidenceCard(
        title="Approved plan",
        lines=(
            f"{plan.pipeline_name} · {plan.reference_genome} · {plan.run_assembly.accession}",
            f"{len(targets.targets)} approved targets · {len(plan.fastq_inputs)} input files",
        ),
        sources=(EvidenceLink(label="Plan", event_id=state.approved_plan_event_id),),
    )


def _outputs(state: RunMilestones) -> EvidenceCard | None:
    outputs = state.verified_outputs
    if not outputs or not state.verified_outputs_event_id:
        return None
    summary = outputs.execution_summary
    origin = (
        f"Reused from {summary.reused_from_run_id}"
        if summary.reused_from_run_id
        else "Run execution"
    )
    return EvidenceCard(
        title="Verified outputs",
        lines=(f"{origin} · {outputs.reference_genome}", ", ".join(summary.output_roles)),
        sources=(EvidenceLink(label="Outputs", event_id=state.verified_outputs_event_id),),
    )


def _highlights(state: RunMilestones) -> EvidenceCard | None:
    explanation = state.explanatory_synthesis
    if explanation is None or not state.explanatory_synthesis_event_id:
        return None
    return EvidenceCard(
        title="Approved highlights",
        lines=(explanation.narrative, explanation.disclaimer),
        sources=(
            EvidenceLink(label="Saved explanation", event_id=state.explanatory_synthesis_event_id),
        ),
    )


def _stop_job_details(snapshot: JourneySnapshot) -> tuple[tuple[str, EvidenceLink], ...]:
    details: list[tuple[str, EvidenceLink]] = []
    for event in snapshot.events:
        if event.event_type != EXECUTION_JOB_OBSERVED_EVENT:
            continue
        obs = ExecutionJobObservedPayload.model_validate(event.payload)
        if obs.status not in {"failed", "cancelled"}:
            continue
        reason = obs.failure_reason or obs.status
        line = f"Job {obs.job_id} ({obs.operation}) {obs.status}: {reason}"
        if obs.state_code:
            line += f" ({obs.state_code})"
        details.append((line, EvidenceLink(label=f"Job {obs.job_id}", event_id=event.event_id)))
    return tuple(details)


def exploration_evidence(
    state: RunMilestones,
    report: ReviewedReport | StoppedReportSections,
    *,
    head: str,
    mode: RunMode,
    stop_details: tuple[tuple[str, EvidenceLink], ...] = (),
) -> RunEvidence:
    """Bind the conversation to the run, head, mode and verified evidence availability."""
    if isinstance(report, ReviewedReport):
        basis = report.prepared.basis
        section = basis.sections
        event = state.grounded_report_event_id
        report_id, digest = basis.report_id, basis.basis_digest
        file_sample = section.run_metadata.file_sample
        stop = None
        reviews = answered_reviews(state)
        rows = report.prepared.all_entries
        limits = section.thresholds.minima
        table = section.table_artifact_ref
        comparison = section.comparison
        unreported = section.unreported
        items = section.preferences.items if section.preferences else ()
        excluded = tuple(item for item in items if item.state == "excluded")
        notice = None
        version = digest
    else:
        section = report
        event = state.stop_anchor
        report_id = digest = None
        partial = section.evidence
        file_sample = partial.file_sample if partial else None
        stop = section.stop
        reviews = section.answered_reviews
        rows = partial.rows if partial else ()
        limits = partial.thresholds if partial else None
        table = partial.table_artifact_ref if partial else None
        comparison = partial.comparison if partial else None
        excluded = partial.draft_exclusions if partial else ()
        unreported = partial.unreported if partial else ()
        notice = partial.notice if partial else None
        version = canonical_json_digest(section.model_dump(mode="json"))
    if not (event and state.run_request_event_id):
        raise ValueError("A closed run requires recorded question and outcome events")
    meta = section.run_metadata
    return RunEvidence(
        run_id=meta.run_id,
        revision=canonical_json_digest((meta.run_id, event if stop else head, mode, version)),
        mode=mode,
        report_id=report_id,
        basis_digest=digest,
        original_question=meta.research_question,
        sample_id=meta.sample_id,
        file_sample=file_sample,
        request=EvidenceLink(label="Question", event_id=state.run_request_event_id),
        end=EvidenceLink(label="Stop" if stop else "Publication", event_id=event),
        plan=_plan(state),
        outputs=_outputs(state),
        highlights=_highlights(state) if report_id else None,
        reviews=reviews,
        stop=stop,
        stop_details=stop_details if stop else (),
        papers=section.papers,
        rows=rows,
        thresholds=limits,
        table=EvidenceLink(label="Observation table", event_id=table.source_event_id)
        if table
        else None,
        comparison=comparison,
        excluded=excluded,
        unreported=unreported,
        paper_warnings=coverage_warnings(meta.paper_coverage),
        notice=notice,
    )


def exploration_evidence_from_snapshot(
    snapshot: JourneySnapshot,
    *,
    mode: RunMode,
) -> RunEvidence:
    """Build ``RunEvidence`` from any verified Journey prefix (published, stopped or in-progress)."""
    state = snapshot.milestones
    if not snapshot.events or state.run_request is None or state.run_request_event_id is None:
        raise ValueError("Exploration requires a recorded run request")
    head = snapshot.events[-1].event_id
    if state.published_report is not None:
        return exploration_evidence(state, snapshot.reviewed_report, head=head, mode=mode)
    if state.stop is not None:
        return exploration_evidence(
            state,
            snapshot.stopped_report(mode=mode),
            head=head,
            mode=mode,
            stop_details=_stop_job_details(snapshot),
        )
    req = state.run_request
    rows = ()
    thresholds = None
    table_link = None
    file_sample = None
    outputs, targets = state.verified_outputs, state.target_list
    if outputs is not None and targets is not None:
        latest = snapshot.history.latest_table(
            source=observation_source(state, outputs, targets),
            target_list_id=targets.target_list_id,
            reference_genome=outputs.reference_genome,
            sample_id=req.sample_id,
        )
        if latest is not None:
            event, table, _ = latest
            rows = table.rows
            thresholds = table.minima
            file_sample = table.selected_sample
            table_link = EvidenceLink(label="Observation table", event_id=event.event_id)
    return RunEvidence(
        run_id=req.run_id,
        revision=canonical_json_digest((req.run_id, head, mode, "in_progress")),
        mode=mode,
        report_id=None,
        basis_digest=None,
        original_question=req.research_question,
        sample_id=req.sample_id,
        file_sample=file_sample,
        request=EvidenceLink(label="Question", event_id=state.run_request_event_id),
        end=EvidenceLink(label="Latest event", event_id=head),
        plan=_plan(state),
        outputs=_outputs(state),
        highlights=None,
        reviews=answered_reviews(state),
        stop=None,
        papers=(),
        rows=rows,
        thresholds=thresholds,
        table=table_link,
        comparison=None,
        excluded=(),
        unreported=(),
        paper_warnings=(),
        notice="Run is still in progress; showing recorded evidence through the current event.",
    )
