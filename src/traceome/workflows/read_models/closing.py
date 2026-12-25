"""Project the Run Path and a read-only closing report at the point where a run stopped."""

from collections import Counter
from collections.abc import Sequence
from typing import get_args

from pydantic import ValidationError

from traceome.domain.activity import GATE_LABELS
from traceome.domain.evidence import EvidenceIndex
from traceome.domain.faults import Fault
from traceome.domain.observations import INVESTIGATION_DRAFT_BUILT_EVENT
from traceome.domain.publication import finding_label
from traceome.domain.report import (
    AnsweredReview,
    PartialEvidence,
    RunPathStage,
    StoppedExecutionSummary,
    StoppedPlanSummary,
    StoppedReportSections,
    StoppedRunMetadata,
    StopReason,
    VerdictCount,
)
from traceome.domain.request_scope import PaperCoverageTuple, coverage_warnings
from traceome.domain.review import ReviewReceipt
from traceome.domain.vocab import (
    GPU_CAPACITY_LABELS,
    STAGE_LABELS,
    ClaimVerdict,
    RunMode,
    RunPathStageStatus,
    StageName,
)
from traceome.workflows.evidence import record_details
from traceome.workflows.evidence.receipts import InvestigationHistory, observation_source
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.reporting import (
    CONSERVATION_INVARIANT,
    build_journey_log,
    build_papers_section,
    comparison_markdown,
    draft_invalidated_after,
    latest_frozen_basis,
    literal_block,
    markdown_cell,
    markdown_text,
    number_papers,
    read_draft,
)
from traceome.workflows.selection import reviewed_selection


def _completed(milestones: RunMilestones, stage: StageName) -> bool:
    if stage == "planning":
        return milestones.approved_plan is not None and milestones.target_list is not None
    if stage == "execution":
        return milestones.verified_outputs is not None
    if stage == "investigation":
        return milestones.investigation_outcome is not None
    return milestones.published_report is not None


def current_stage(milestones: RunMilestones) -> StageName | None:
    """The first stage not completed (where a live run is, or where a stopped one ended)."""
    return next((s for s in get_args(StageName) if not _completed(milestones, s)), None)


def _answered(milestones: RunMilestones, receipt: ReviewReceipt) -> AnsweredReview:
    request = milestones.reviews.request_for(receipt.request_event_id)
    return AnsweredReview(
        stage=request.stage,
        kind=request.kind,
        action=receipt.decision.action,
        decided_by=receipt.decision.decided_by,
        reason=receipt.decision.reason,
        request_event_id=receipt.request_event_id,
        decision_event_id=receipt.decision_event_id,
    )


def answered_reviews(milestones: RunMilestones) -> tuple[AnsweredReview, ...]:
    """Every review the researcher answered, in Journey order."""
    return tuple(_answered(milestones, r) for r in milestones.reviews.receipts)


def _verdict_counts(evidence: EvidenceIndex) -> tuple[VerdictCount, ...]:
    counts = Counter[ClaimVerdict](evidence.card(cid).verdict for cid in evidence.claim_ids())
    return tuple(
        VerdictCount(verdict=v, count=counts[v]) for v in get_args(ClaimVerdict) if counts[v]
    )


def _stage_bullets(
    stage: StageName, milestones: RunMilestones, evidence: EvidenceIndex
) -> list[str]:
    m = milestones
    if stage == "planning":
        bullets: list[str] = []
        if m.approved_plan is not None:
            bullets.append(f"Reference: {m.approved_plan.reference_genome}")
            capacity = m.approved_plan.parameters.gpu_capacity
            if capacity is not None:
                bullets.append(f"GPU: {GPU_CAPACITY_LABELS[capacity]}")
            if m.approved_plan.reuse_source is not None:
                bullets.append(f"Reuses run {m.approved_plan.reuse_source.run_id[:8]}")
        if m.target_list is not None:
            bullets.append(f"{len(m.target_list.targets)} targets")
        return bullets
    if stage == "execution":
        if m.verified_outputs is None:
            return []
        return [f"{len(m.verified_outputs.outputs)} outputs verified"]
    if stage == "investigation":
        counts = _verdict_counts(evidence)
        bullets = []
        if counts:
            detail = ", ".join(f"{c.count} {c.verdict}" for c in counts)
            bullets.append(f"{sum(c.count for c in counts)} targets checked ({detail})")
        if m.investigation_outcome is not None:
            approved = m.investigation_outcome.approval_receipt is not None
            bullets.append("Gate 2 approved" if approved else "Gate 2 not required")
        return bullets
    if m.published_report is None:
        return []
    sections = m.published_report.sections
    return [
        f"{sections.entry_count} entries reported",
        *(f"{finding_label(g.name)} · {len(g.target_ids)}" for g in sections.groups),
    ]


def _stopped_bullet(milestones: RunMilestones, stop: Fault) -> str:
    receipt = milestones.aborted_receipt
    if receipt is not None:
        abort = _answered(milestones, receipt)
        return f"Stopped at {GATE_LABELS[abort.kind]} (aborted by {abort.decided_by})"
    return f"Stopped: {stop.fault_class} at {stop.stage}/{stop.step}"


def build_run_path(milestones: RunMilestones, evidence: EvidenceIndex) -> tuple[RunPathStage, ...]:
    """The four stages, each completed, current (active / paused / stopped) or not executed."""
    current = current_stage(milestones)
    decisions = Counter(a.stage for a in answered_reviews(milestones))
    stages = get_args(StageName)
    path: list[RunPathStage] = []
    for stage in stages:
        status: RunPathStageStatus
        extra: str | None = None
        pending = milestones.first_pending_review
        if current is None or stages.index(stage) < stages.index(current):
            status = "completed"
        elif stage != current:
            status = "not_executed"
        elif milestones.stop is not None:
            status = "stopped"
            extra = _stopped_bullet(milestones, milestones.stop)
        elif pending is not None:
            status = "paused"
            extra = f"Waiting for you at {GATE_LABELS[pending.request.kind]}"
        else:
            status = "active"
        bullets = _stage_bullets(stage, milestones, evidence) if status != "not_executed" else []
        path.append(
            RunPathStage(
                stage=stage,
                label=STAGE_LABELS[stage],
                status=status,
                bullets=(*bullets, *([extra] if extra else [])),
                decision_count=decisions[stage],
            )
        )
    return tuple(path)


def _with_draft_choices(
    partial: PartialEvidence, state: RunMilestones, history: InvestigationHistory
) -> PartialEvidence:
    """A new edit invalidates the previous publication choices until the next checked draft."""
    if state.investigation_outcome is None:
        return partial
    try:
        latest = latest_frozen_basis(history.events)
        if not latest:
            return partial
        basis, event_id = latest
        if (
            basis.sections.table_artifact_ref != partial.table_artifact_ref
            or state.investigation_outcome_event_id
            not in {p.source_event_id for p in basis.evidence_pointers}
        ):
            return partial
        frozen = history.by_id[event_id]
        if draft_invalidated_after(
            history.positions[frozen.event_id], history.events, state.reviews.receipts
        ):
            return partial.validated_copy(
                update={
                    "notice": "A later edit has no checked report draft. Its exclusions and comparison are unknown."
                }
            )
        sections = read_draft(frozen, history).prepared.basis.sections
        return partial.validated_copy(
            update={
                "comparison": sections.comparison,
                "draft_exclusions": tuple(
                    i for i in sections.preferences.items if i.state == "excluded"
                )
                if sections.preferences
                else (),
            }
        )
    except (ValueError, KeyError, IndexError, OSError):
        return partial.validated_copy(
            update={
                "notice": "The latest report draft could not be verified. Its exclusions and comparison are unknown."
            }
        )


def _partial_evidence(
    state: RunMilestones, history: InvestigationHistory, evidence: EvidenceIndex
) -> PartialEvidence | None:
    ids = evidence.claim_ids()
    if not ids:
        return None
    base = PartialEvidence(claim_count=len(ids), verdict_counts=_verdict_counts(evidence))
    stop = state.stop
    if stop is not None and stop.invariant_id == CONSERVATION_INVARIANT:
        return base.validated_copy(
            update={
                "notice": (
                    f"The report freeze stopped on a conservation fault ({CONSERVATION_INVARIANT}): "
                    f"{stop.detail} Observed rows are withheld. Only claim counts are available."
                )
            }
        )
    outputs, targets, request = state.verified_outputs, state.target_list, state.run_request
    if outputs is None or targets is None or request is None:
        return base.validated_copy(update={"notice": "The run stopped before file observations."})
    try:
        latest = history.latest_table(
            source=observation_source(state, outputs, targets),
            target_list_id=targets.target_list_id,
            reference_genome=outputs.reference_genome,
            sample_id=request.sample_id,
        )
        if latest is None:
            return base.validated_copy(
                update={
                    "notice": "No observation table was recorded for these inputs before the run stopped."
                }
            )
        event, table, _ = latest
        if sum(p.location == table.vcf_uri for p in outputs.outputs) != 1:
            raise ValueError("The observed file is missing from the verified outputs")
    except (ValueError, KeyError, OSError) as exc:
        reason = "invalid" if isinstance(exc, ValidationError) else type(exc).__name__
        return base.validated_copy(
            update={
                "notice": f"The observation table could not be read ({reason}). Only claim counts are available."
            }
        )
    position = history.positions[event.event_id]
    drafted = any(
        e.event_type == INVESTIGATION_DRAFT_BUILT_EVENT for e in history.events[position + 1 :]
    )
    partial = base.validated_copy(
        update={
            "table_artifact_ref": event.artifact_references[0],
            "rows": table.rows,
            "file_sample": table.selected_sample,
            "thresholds": table.minima,
            "notice": None
            if drafted
            else "The file observations were saved before a findings draft was completed.",
        }
    )
    try:
        selected = history.selection(state)
    except (ValueError, KeyError, OSError):
        return base.validated_copy(
            update={
                "notice": "Selection decisions could not be verified. Only claim counts are available."
            }
        )
    if selected.edited_after_table:
        kept = tuple(row for row in table.rows if row.claim_id in selected.targets)
        observed = {row.claim_id for row in kept}
        missing = [site.label for cid, site in selected.targets.items() if cid not in observed]
        notice = (
            "The last observation table predates the latest investigation edits. "
            "Retained observations keep their earlier IDs and limits."
        )
        if missing:
            notice += f" No observations were saved for {', '.join(missing)}."
        return partial.validated_copy(
            update={"rows": kept, "notice": notice, "unreported": selected.unreported}
        )
    partial = partial.validated_copy(update={"unreported": selected.unreported})
    return _with_draft_choices(partial, state, history)


def _paper_coverage(
    state: RunMilestones, history: InvestigationHistory
) -> PaperCoverageTuple | None:
    gate = next((r for r in reversed(state.reviews.requests) if r.request.kind == "gate1"), None)
    if gate is None:
        return ()
    try:
        selection = reviewed_selection(
            history.events,
            state,
            gate.request_event_id,
            runs=history.runs,
            published=state.target_list is not None,
        )
        return selection.scope.paper_coverage
    except (ValueError, KeyError):
        return None


def build_stopped_report(
    milestones: RunMilestones,
    history: InvestigationHistory,
    *,
    mode: RunMode,
    evidence: EvidenceIndex,
) -> StoppedReportSections:
    """What a stopped run recorded up to ``RunStopped``, per stage, without inventing the rest."""
    events = history.events
    stop = milestones.stop
    request = milestones.run_request
    stage = current_stage(milestones)
    if stop is None or request is None or stage is None:
        raise ValueError("a closing report needs a requested run that stopped before completing")
    abort = milestones.aborted_receipt
    if anchor := milestones.stop_anchor:
        events = history.through(anchor)
    plan = milestones.approved_plan
    targets = milestones.target_list
    outputs = milestones.verified_outputs
    citations = tuple(c for t in targets.targets for c in t.citations) if targets else ()
    return StoppedReportSections(
        run_metadata=StoppedRunMetadata(
            paper_coverage=_paper_coverage(milestones, history),
            run_id=request.run_id,
            mode=mode,
            sample_id=request.sample_id,
            research_question=request.research_question,
            requested_by=request.requested_by,
            requested_at=request.requested_at,
        ),
        stop=StopReason(
            stage=stage,
            fault=stop,
            abort=_answered(milestones, abort) if abort is not None else None,
        ),
        answered_reviews=answered_reviews(milestones),
        plan=(
            StoppedPlanSummary(
                reference_genome=plan.reference_genome,
                run_assembly=plan.run_assembly.accession,
                pipeline_name=plan.pipeline_name,
                gpu_capacity=plan.parameters.gpu_capacity,
                reuse_source_run_id=plan.reuse_source.run_id if plan.reuse_source else None,
                target_count=len(targets.targets),
                target_labels=tuple(t.label for t in targets.targets),
            )
            if plan is not None and targets is not None
            else None
        ),
        papers=build_papers_section(
            (),
            {},
            citations,
            number_papers(citations, events),
            {e.event_id: e for e in events},
        ),
        execution=(
            StoppedExecutionSummary(
                reference_genome=outputs.reference_genome,
                output_count=len(outputs.outputs),
                execution_provenance=outputs.execution_summary,
            )
            if outputs is not None
            else None
        ),
        evidence=_partial_evidence(milestones, history, evidence),
        key_decision_flow=build_journey_log(events)[0],
    )


_STATUS_MARK: dict[RunPathStageStatus, str] = {
    "completed": "done",
    "active": "running",
    "paused": "waiting for you",
    "stopped": "STOPPED",
    "not_executed": "not executed",
}


def render_run_path_markdown(path: Sequence[RunPathStage]) -> str:
    """The Run Path as one arrow line plus compact bullets per reached stage."""
    lines = [
        " ──▶ ".join(f"{node.label} [{_STATUS_MARK[node.status]}]" for node in path),
        "",
    ]
    for node in path:
        if node.status == "not_executed":
            continue
        decided = f" · {node.decision_count} decision(s)" if node.decision_count else ""
        lines.append(f"- **{node.label}** ({_STATUS_MARK[node.status]}{decided})")
        lines.extend(f"  - {markdown_text(bullet)}" for bullet in node.bullets)
    return "\n".join(lines) + "\n"


def render_stopped_report_markdown(
    sections: StoppedReportSections, path: Sequence[RunPathStage]
) -> str:
    """The closing report page: stop reason on top, the Run Path, then what each stage recorded."""
    meta, stop = sections.run_metadata, sections.stop
    out = [
        f"# TraceOme Closing Report — run stopped (`{meta.run_id}`)",
        "",
        f"> **Stopped in {STAGE_LABELS[stop.stage]}** — {stop.fault.fault_class} at "
        f"{stop.fault.stage}/{stop.fault.step}: {markdown_text(stop.fault.detail)}",
    ]
    if stop.fault.invariant_id is not None:
        out.append(f"> Invariant: {stop.fault.invariant_id}")
    if stop.abort is not None:
        why = f': "{markdown_text(stop.abort.reason)}"' if stop.abort.reason else ""
        out.append(
            f"> Aborted by {markdown_text(stop.abort.decided_by)} at {GATE_LABELS[stop.abort.kind]}{why}"
        )
    out += [
        ">",
        "> This run did not finish. Nothing below is an approved Grounded Report.",
        "",
        "## Run path",
        "",
        render_run_path_markdown(path),
        "## Run",
        "",
        f"- Sample: {markdown_text(meta.sample_id)} ({meta.mode} run)",
        "",
        "Research question",
        "",
        *literal_block(meta.research_question),
        "",
        f"- Requested by {markdown_text(meta.requested_by)} at {meta.requested_at}",
        "",
    ]
    for warning in coverage_warnings(meta.paper_coverage):
        out.append(f"- {markdown_cell(warning)}")
    if sections.plan is not None:
        plan = sections.plan
        out += [
            "## Approved plan (Stage 1)",
            "",
            f"- Reference: {plan.reference_genome} (assembly {plan.run_assembly})",
            f"- Pipeline: {markdown_text(plan.pipeline_name)} · GPU: "
            f"{GPU_CAPACITY_LABELS[plan.gpu_capacity] if plan.gpu_capacity else '—'}",
        ]
        if plan.reuse_source_run_id is not None:
            out.append(f"- Reuses Stage 2 outputs of run {plan.reuse_source_run_id}")
        out += [
            f"- Targets ({plan.target_count}): {markdown_text(', '.join(plan.target_labels))}",
            "",
        ]
    if sections.papers:
        out += ["## Papers", ""]
        for paper in sections.papers:
            out.append(f"- {paper.paper}: {markdown_text(paper.label)}")
            for q in paper.quotes:
                out.extend(["", *literal_block(q.quote), f"Cited for {markdown_text(q.value)}", ""])
        out.append("")
    if sections.execution is not None:
        ex = sections.execution
        out += [
            "## Verified outputs (Stage 2)",
            "",
            f"- {ex.output_count} outputs verified on {ex.reference_genome}",
            "",
        ]
    if sections.evidence is not None:
        ev = sections.evidence
        counts = ", ".join(f"{c.count} {c.verdict}" for c in ev.verdict_counts)
        out += [
            "## Partial evidence (Stage 3) — PARTIAL / UNAPPROVED",
            "",
            f"- Target identities · {ev.claim_count} claims recorded ({counts})",
        ]
        if ev.notice:
            out.append(f"- {markdown_text(ev.notice)}")
        if ev.file_sample:
            out.append(f"- File sample · {markdown_text(ev.file_sample)}")
        if limits := ev.thresholds:
            out.append(
                f"- Recorded minima · DP {limits.minimum_depth} · GQ {limits.minimum_genotype_quality}"
            )
            if ev.comparison:
                out += [
                    "",
                    "### Unapproved comparison",
                    "",
                    *comparison_markdown(ev.comparison),
                ]
        for removed in ev.unreported:
            out.append(
                f"- Removed during investigation · {markdown_cell(removed.label)} · {finding_label(removed.reason)} · decision {removed.decision_event_id}"
            )
        for excluded in ev.draft_exclusions:
            out.append(
                f"- Excluded from this draft · {excluded.target_id} · {markdown_cell(excluded.label)} · {markdown_cell(excluded.reason or 'No reason supplied.')} · decision {excluded.decision_event_id}"
            )
        if ev.rows:
            out += [
                "",
                "### File observations · partial and unapproved",
                "",
                "| Target | Label | Verdict | Status | Locus | Requested ALT | File ALT | GT | DP | GQ | Record details |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
            for row in ev.rows:
                cells = (
                    row.target_id,
                    row.label,
                    row.verdict,
                    finding_label(row.status) if row.status else None,
                    row.position_label,
                    row.expected_alt,
                    row.observed_alt,
                    row.genotype,
                    row.depth,
                    row.genotype_quality,
                    " · ".join((row.record_kind, *record_details(row))),
                )
                out.append("| " + " | ".join(markdown_cell(c) for c in cells) + " |")
        out.append("")
    if sections.answered_reviews:
        out += ["## Decisions", ""]
        for a in sections.answered_reviews:
            why = f": {markdown_text(a.reason)}" if a.reason else ""
            out.append(
                f"- {GATE_LABELS[a.kind]} ({STAGE_LABELS[a.stage]}): {a.action} by {markdown_text(a.decided_by)}{why}"
            )
        out.append("")
    if sections.key_decision_flow:
        out += ["## Key Decision Flow", ""]
        out.extend(
            f"- #{line.seq} [{line.phase}] {markdown_text(line.title)}"
            for line in sections.key_decision_flow
        )
        out.append("")
    return "\n".join(out)
