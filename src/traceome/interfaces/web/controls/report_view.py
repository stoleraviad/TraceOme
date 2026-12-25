"""Present saved and stopped reports with their evidence links."""

from nicegui import ui

from traceome.domain.activity import GATE_LABELS
from traceome.domain.events import ArtifactReference
from traceome.domain.publication import finding_label
from traceome.domain.request_scope import coverage_warnings
from traceome.domain.vocab import GPU_CAPACITY_LABELS, JOB_FAILURE_LABELS, STAGE_LABELS
from traceome.interfaces.commands import (
    PublishedReportView,
    ReportView,
    StoppedReportView,
)
from traceome.interfaces.formatting import token_summary
from traceome.interfaces.web.client import ControlPlaneClient
from traceome.interfaces.web.controls.actions import Inspector
from traceome.interfaces.web.controls.comparison import show_comparison
from traceome.interfaces.web.controls.feed_panel import event_link
from traceome.interfaces.web.controls.item_trace import trace_button
from traceome.interfaces.web.controls.report_entries import entries_link, entry_card
from traceome.interfaces.web.controls.report_preferences import show_preferences
from traceome.interfaces.web.controls.report_sections import (
    render_run_path,
    show_document,
    show_explanation,
    show_findings,
    show_observations,
    show_publication,
)
from traceome.interfaces.web.view_models import (
    entries_by_target_id,
    format_entry_alleles,
    format_locus_metrics,
    format_usd_cents,
)
from traceome.workflows.evidence import record_details


async def _open_artifact_dialog(
    client: ControlPlaneClient,
    inspector: Inspector,
    *,
    run_id: str,
    reference: ArtifactReference,
    title: str,
) -> None:
    await inspector.open(
        lambda: client.get_artifact(run_id, reference),
        lambda result: _show_artifact(result, title),
        error="Could not load artifact",
    )


def _show_artifact(raw: bytes, title: str) -> None:
    with ui.dialog() as dlg, ui.card().classes("w-[800px] max-w-full p-4"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(title).classes("text-subtitle1 font-bold")
            ui.button(icon="close", on_click=dlg.close).props(
                'flat round dense aria-label="Close artifact"'
            )
        with ui.column().classes("w-full max-h-[60vh] overflow-y-auto"):
            show_document(raw)
    dlg.on("hide", lambda _e: dlg.delete())
    dlg.open()


def render_report_view(
    report: ReportView, client: ControlPlaneClient, inspector: Inspector
) -> None:
    """Show the published observations or the stopped run's record."""
    with ui.column().classes("w-full gap-4").mark("report-view"):
        ui.link("Explore this run", f"/workspace/{report.run_id}/explore").mark("explore-run")
        if isinstance(report, StoppedReportView):
            _render_stopped(report)
        else:
            _render_published(report, client, inspector)
        _render_actuals_and_cards(report)


def _render_published(
    report: PublishedReportView, client: ControlPlaneClient, inspector: Inspector
) -> None:
    sections = report.sections
    meta = sections.run_metadata
    lookup = entries_by_target_id(sections)

    with ui.card().classes("w-full p-4 gap-3 bg-teal-50 border border-teal-300 shadow-none"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2"):
                ui.label("Grounded Report").classes("text-h6 font-bold text-teal-10")
                ui.badge(f"Published · {sections.entry_count} entries", color="teal-8")
            entries_link(report.run_id, report.report_id, report.basis_digest)
        with ui.row().classes("gap-3 flex-wrap mt-1 text-xs text-grey-8"):
            ui.label(f"Sample: {meta.sample_id}")
            ui.label(f"Reference: {meta.reference_genome}")
            ui.label(
                f"Thresholds: DP >= {sections.thresholds.minimum_depth}, "
                f"GQ >= {sections.thresholds.minimum_genotype_quality}"
                + (" (amended)" if sections.thresholds.amended else "")
            )
        show_observations(sections)
        trace_button(client, report.run_id, report.report_id, inspector=inspector)
        show_publication(report.run_id, report.publication, report.basis_digest)
        with (
            ui.expansion("Run path", icon="route").props("dense").classes("w-full rounded bg-white")
        ):
            render_run_path(report.run_path, active=False, compact=False)
        for warning in coverage_warnings(meta.paper_coverage):
            ui.label(warning).classes("text-sm text-amber-10")
        if sections.run_metadata.file_sample:
            ui.label(f"File sample · {sections.run_metadata.file_sample}").classes("text-sm")
        show_comparison(sections.comparison)
        show_preferences(sections.preferences, published=True)
        if report.markdown_artifact is not None:
            md_ref = report.markdown_artifact

            async def _show_markdown() -> None:
                await _open_artifact_dialog(
                    client,
                    inspector,
                    run_id=report.run_id,
                    reference=md_ref,
                    title="Stored Report Markdown (verbatim)",
                )

            ui.button(
                "View Stored report.md",
                icon="description",
                on_click=_show_markdown,
            ).props("outline dense color=primary").classes("mt-2")

    show_findings(sections.findings, comparisons=sections.comparisons)

    if report.explanatory_synthesis is not None:
        show_explanation(report.explanatory_synthesis, draft=False)

    ui.label("Supporting observations").classes("text-base font-semibold")
    if sections.entries_truncated:
        with (
            ui.card()
            .classes("w-full p-2 bg-amber-50 border border-amber-300 shadow-none")
            .mark("entries-truncated-notice")
        ):
            ui.label(
                f"Inline preview shows {len(sections.entries)} of {sections.entry_count} "
                "entries. Choose Explore findings for the full selection and each item's history."
            ).classes("text-xs text-amber-10")
            if sections.entries_artifact_ref is not None:
                entries_ref = sections.entries_artifact_ref

                async def _show_entries_artifact() -> None:
                    await _open_artifact_dialog(
                        client,
                        inspector,
                        run_id=report.run_id,
                        reference=entries_ref,
                        title="Full Entries Artifact (JSON)",
                    )

                ui.button(
                    "View Full Entries Artifact",
                    icon="table_view",
                    on_click=_show_entries_artifact,
                ).props("outline dense color=amber-10").classes("mt-1")

    for group in sections.groups:
        members = [lookup[tid] for tid in group.target_ids if tid in lookup]
        if not members:
            continue
        with ui.column().classes("w-full gap-2").mark(f"report-group-{group.section}"):
            ui.label(f"{finding_label(group.name)} · {len(group.target_ids)}").classes(
                "text-sm font-bold"
            )
            visible = 1 if sections.entry_count > 12 else len(members)
            for entry in members[:visible]:
                entry_card(entry, client, report.run_id, report.report_id, inspector)
            if len(members) > visible:
                with (
                    ui.expansion(f"Show {len(members) - visible} more in this preview", icon="list")
                    .classes("w-full border rounded")
                    .props("dense")
                ):
                    for entry in members[visible:]:
                        entry_card(entry, client, report.run_id, report.report_id, inspector)

    if sections.unreported or sections.excluded_targets:
        with ui.expansion("Removed & Excluded Targets", icon="rule").classes(
            "w-full border rounded"
        ):
            for u in sections.unreported:
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"{u.label} · {u.reason.replace('_', ' ')}").classes(
                        "text-sm text-grey-9"
                    )
                    event_link(report.run_id, u.decision_event_id, "Open removal decision")
                    trace_button(
                        client,
                        report.run_id,
                        report.report_id,
                        inspector=inspector,
                        claim_id=u.claim_id,
                    )
            exclusions = {
                pref.target_id: pref
                for pref in (sections.preferences.items if sections.preferences else ())
                if pref.state == "excluded"
            }
            for ex in sections.excluded_targets:
                with ui.row().classes("items-center gap-2"):
                    ui.label(
                        f"{ex.label or ex.target_id} · excluded at Gate 3 · {ex.reason}"
                    ).classes("text-sm text-grey-9")
                    if pref := exclusions.get(ex.target_id):
                        event_link(report.run_id, pref.decision_event_id, "Open exclusion decision")
                        trace_button(
                            client,
                            report.run_id,
                            report.report_id,
                            inspector=inspector,
                            claim_id=pref.claim_id,
                        )

    if sections.key_decision_flow:
        with (
            ui.expansion(
                f"Key Decision Flow ({len(sections.key_decision_flow)})",
                icon="timeline",
            )
            .classes("w-full border rounded")
            .mark("key-decision-flow")
        ):
            for line in sections.key_decision_flow:
                ui.label(f"#{line.seq} [{line.phase}] {line.title}").classes(
                    "text-xs font-medium text-grey-9"
                )
                for detail in line.details:
                    ui.label(f"  {detail}").classes("text-[11px] text-grey-7 ml-2")

    if sections.papers:
        with ui.expansion(f"Papers ({len(sections.papers)})", icon="menu_book").classes(
            "w-full border rounded"
        ):
            for paper in sections.papers:
                ui.label(f"{paper.paper}: {paper.label}").classes("text-xs font-bold mt-1")
                for q in paper.quotes:
                    ui.label(f'"{q.quote}" ({q.value})').classes("text-xs italic text-grey-8 ml-2")


def _render_stopped(report: StoppedReportView) -> None:
    sections = report.sections
    stop = sections.stop
    meta = sections.run_metadata
    with (
        ui.card()
        .classes("w-full p-4 bg-red-50 border border-red-300 shadow-none")
        .mark("stop-reason")
    ):
        ui.label(f"Run stopped in {STAGE_LABELS[stop.stage]}").classes(
            "text-h6 font-bold text-red-10"
        )
        ui.label(
            f"{stop.fault.fault_class} at {stop.fault.stage}/{stop.fault.step}: {stop.fault.detail}"
        ).classes("text-xs text-red-10")
        for warning in coverage_warnings(meta.paper_coverage):
            ui.label(warning).classes("text-sm text-amber-10")
        if stop.fault.invariant_id is not None:
            ui.label(f"Invariant: {stop.fault.invariant_id}").classes("text-xs text-red-10")
        if stop.abort is not None:
            why = f": {stop.abort.reason}" if stop.abort.reason else ""
            ui.label(
                f"Aborted by {stop.abort.decided_by} at {GATE_LABELS[stop.abort.kind]}{why}"
            ).classes("text-xs text-red-10 font-medium")
        ui.label("This run did not finish: nothing below is an approved Grounded Report.").classes(
            "text-[11px] italic text-grey-8 mt-1"
        )
        ui.label(f"Sample: {meta.sample_id} ({meta.mode} run) · {meta.research_question}").classes(
            "text-xs text-grey-8 mt-1"
        )

    render_run_path(report.run_path, active=False, compact=False)

    if sections.plan is not None:
        plan = sections.plan
        with ui.card().classes("w-full p-3 shadow-sm").mark("stopped-plan"):
            ui.label("Approved plan (Stage 1)").classes("text-subtitle2 font-bold")
            ui.label(
                f"Reference: {plan.reference_genome} (assembly {plan.run_assembly}) · "
                f"{plan.pipeline_name} · GPU: "
                f"{GPU_CAPACITY_LABELS[plan.gpu_capacity] if plan.gpu_capacity else '—'}"
            ).classes("text-xs")
            if plan.reuse_source_run_id is not None:
                ui.label(f"Reuses Stage 2 outputs of run {plan.reuse_source_run_id}").classes(
                    "text-xs text-grey-8"
                )
            ui.label(f"{plan.target_count} targets: {', '.join(plan.target_labels)}").classes(
                "text-xs text-grey-8"
            )

    if sections.papers:
        with ui.expansion(f"Papers ({len(sections.papers)})", icon="menu_book").classes(
            "w-full border rounded"
        ):
            for paper in sections.papers:
                ui.label(f"{paper.paper}: {paper.label}").classes("text-xs font-bold mt-1")
                for q in paper.quotes:
                    ui.label(f'"{q.quote}" ({q.value})').classes("text-xs italic text-grey-8 ml-2")

    if sections.execution is not None:
        ex = sections.execution
        with ui.card().classes("w-full p-3 shadow-sm").mark("stopped-execution"):
            ui.label("Verified outputs (Stage 2)").classes("text-subtitle2 font-bold")
            ui.label(f"{ex.output_count} outputs verified on {ex.reference_genome}").classes(
                "text-xs"
            )

    if sections.evidence is not None:
        ev = sections.evidence
        counts = ", ".join(f"{c.count} {c.verdict}" for c in ev.verdict_counts)
        with (
            ui.expansion(
                f"Partial evidence (Stage 3) — partial / unapproved · {ev.claim_count} claims",
                icon="science",
            )
            .classes("w-full border border-amber-300 rounded")
            .mark("partial-evidence")
        ):
            ui.label(f"Target identities · {counts}").classes("text-xs")
            if ev.notice:
                ui.label(ev.notice).classes("text-xs text-amber-10")
            if ev.file_sample:
                ui.label(f"File sample · {ev.file_sample}").classes("text-xs")
            if limits := ev.thresholds:
                ui.label(
                    f"Recorded minima · DP {limits.minimum_depth} · GQ {limits.minimum_genotype_quality}"
                ).classes("text-xs")
                if ev.comparison:
                    show_comparison(ev.comparison, unapproved=True)
            for removed in ev.unreported:
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"{removed.label} · {removed.reason.replace('_', ' ')}").classes(
                        "text-xs"
                    )
                    event_link(report.run_id, removed.decision_event_id, "Open removal decision")
            for excluded in ev.draft_exclusions:
                with ui.row().classes("items-center gap-2"):
                    ui.label(
                        f"Excluded from this draft · {excluded.target_id} · {excluded.label} · {excluded.reason or 'No reason supplied.'}"
                    ).classes("text-xs")
                    event_link(report.run_id, excluded.decision_event_id, "Open exclusion decision")
            for row in ev.rows:
                metrics = format_locus_metrics(row)
                ui.label(
                    f"• {row.label} ({row.target_id}) · {row.verdict} · "
                    f"{finding_label(row.status) if row.status else 'not observed'} · {metrics}"
                ).classes("text-xs font-medium break-words")
                details = (row.record_kind, format_entry_alleles(row), *record_details(row))
                ui.label(" · ".join(filter(None, details))).classes(
                    "text-xs text-grey-8 break-words"
                )

    if sections.answered_reviews:
        with ui.expansion(
            f"Decisions ({len(sections.answered_reviews)})", icon="how_to_reg"
        ).classes("w-full border rounded"):
            for a in sections.answered_reviews:
                why = f": {a.reason}" if a.reason else ""
                ui.label(
                    f"• {GATE_LABELS[a.kind]} ({STAGE_LABELS[a.stage]}): "
                    f"{a.action} by {a.decided_by}{why}"
                ).classes("text-xs text-grey-8")

    if sections.key_decision_flow:
        with (
            ui.expansion(f"Key Decision Flow ({len(sections.key_decision_flow)})", icon="timeline")
            .classes("w-full border rounded")
            .mark("key-decision-flow")
        ):
            for line in sections.key_decision_flow:
                ui.label(f"#{line.seq} [{line.phase}] {line.title}").classes(
                    "text-xs font-medium text-grey-9"
                )


def _render_actuals_and_cards(report: ReportView) -> None:
    actuals = report.actuals
    with ui.card().classes("w-full p-3 shadow-sm").mark("run-actuals"):
        ui.label("Run Actuals").classes("text-subtitle2 font-bold")
        if actuals.estimate is not None:
            ui.label(f"Gate 1 Estimate: {actuals.estimate.display}").classes("text-xs")
        label = "Partial compute estimate" if actuals.partial_compute else "Compute Actual"
        if actuals.unconfirmed_job_names:
            ui.label(
                "Submission unconfirmed, charges unknown · "
                + ", ".join(actuals.unconfirmed_job_names)
            ).classes("text-sm")
        if actuals.unpriced_job_ids:
            ui.label("Unpriced jobs · " + ", ".join(actuals.unpriced_job_ids)).classes("text-sm")
        ui.label(
            f"{label}: {format_usd_cents(actuals.compute_usd_cents)} · {token_summary(actuals)}"
        ).classes("text-xs font-medium mt-1")
        for job in actuals.jobs:
            ui.label(
                f"• {job.operation} on {job.hardware} {job.capacity} ({job.status}"
                f"{f': {JOB_FAILURE_LABELS[job.failure_reason]}' if job.failure_reason else ''}): "
                f"run {job.run_seconds if job.run_seconds is not None else '—'}s, "
                f"{format_usd_cents(job.usd_cents)}"
            ).classes("text-xs text-grey-8")
        ui.label(actuals.note).classes("text-[11px] italic text-grey-7 mt-1")

    cards = report.artifacts
    with (
        ui.expansion(f"Artifacts ({len(cards)})", icon="verified")
        .classes("w-full border rounded")
        .mark("artifact-cards")
    ):
        if not cards:
            ui.label("No artifact cards recorded.").classes("text-xs text-grey-6")
        for card in cards:
            with ui.card().classes("w-full p-2 bg-grey-1 shadow-none mb-1"):
                ui.label(card.location).classes("text-xs font-bold")
                for line in card.lines:
                    size = f" · {line.byte_count:,} B" if line.byte_count is not None else ""
                    ui.label(
                        f"• {line.action} by {line.actor} · check: {line.check}{size}"
                    ).classes("text-xs text-grey-8")
