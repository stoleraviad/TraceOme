"""Shared NiceGUI report sections: run path, observations, publication path and highlights."""

from collections.abc import Sequence

from nicegui import ui

from traceome.domain.activity import agent_note_line
from traceome.domain.observations import FindingTuple
from traceome.domain.provenance import AgentNote, FactReferences
from traceome.domain.publication import PublicationPath, ReportBoundary, finding_label
from traceome.domain.report import ExplanatorySynthesis, ReportSections, RunPathStage
from traceome.interfaces.formatting import publication_steps
from traceome.interfaces.web.controls.feed_panel import event_link
from traceome.interfaces.web.view_models import run_path_style


def render_run_path(path: Sequence[RunPathStage], *, active: bool, compact: bool) -> None:
    """``Planning ──▶ Execution ──▶ Investigation ──▶ Reporting`` with status nodes.

    ``compact`` (the workspace header) shows each node's bullets as a tooltip; otherwise they are
    listed under the node.
    """
    with ui.row().classes("items-start gap-1 flex-wrap").mark("run-path"):
        for idx, node in enumerate(path):
            color, icon = run_path_style(node, active=active)
            if idx:
                ui.icon("arrow_forward", color="grey-6").classes("self-center")
            mark = f"run-path-{node.stage}-{node.status}"
            if compact:
                chip = ui.chip(node.label, icon=icon, color=color).props(
                    "dense text-color=white" if node.status != "not_executed" else "dense outline"
                )
                chip.mark(mark)
                if node.bullets:
                    chip.tooltip(" · ".join(node.bullets))
                continue
            with ui.card().classes("p-2 min-w-[150px] shadow-none border").mark(mark):
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.icon(icon, color=color)
                    ui.label(node.label).classes("text-xs font-bold")
                ui.label(node.status.replace("_", " ")).classes(f"text-[11px] text-{color}")
                for bullet in node.bullets:
                    ui.label(f"• {bullet}").classes("text-[11px] text-grey-8")
                if node.decision_count:
                    ui.label(f"{node.decision_count} decision(s)").classes(
                        "text-[11px] text-grey-6 italic"
                    )


def show_boundary(boundary: ReportBoundary) -> None:
    ui.label(
        f"The appendix ends at event {boundary.appendix.seq}. "
        f"The document was frozen at event {boundary.frozen.seq}."
    ).classes("text-sm")


def show_observations(sections: ReportSections) -> None:
    removed = len(sections.unreported)
    excluded = len(sections.excluded_targets)
    if removed or excluded:
        total = sections.entry_count + removed + excluded
        counts = [f"{total} items accounted for"]
        if removed:
            counts.append(f"{removed} removed during investigation")
        if excluded:
            counts.append(f"{excluded} excluded from publication")
        counts.append(f"{sections.entry_count} published")
        ui.label(" · ".join(counts)).classes(
            "w-full px-3 py-2 rounded bg-white border-l-2 border-teal-600 text-sm font-medium"
        ).mark("publication-counts")
    with ui.column().classes("w-full gap-1"):
        ui.label("Research question").classes("text-xs font-bold text-teal-9")
        ui.label(sections.run_metadata.research_question).classes(
            "w-full text-lg font-semibold leading-snug whitespace-pre-wrap break-words"
        )
    with ui.column().classes("w-full p-3 gap-2 rounded-md bg-white").mark("report-answer"):
        ui.label("Question and observations").classes("text-sm font-bold text-teal-10")
        if not sections.groups:
            ui.label(
                "This selection contains no report items. See the run path and artifacts for the execution record."
            ).classes("text-sm")
            return
        with ui.row().classes("w-full gap-2 flex-wrap"):
            for group in sections.groups:
                with ui.column().classes("flex-1 min-w-[118px] bg-grey-1 rounded p-2 gap-0"):
                    ui.label(str(len(group.target_ids))).classes("text-xl font-bold text-teal-10")
                    ui.label(finding_label(group.name)).classes("text-xs font-medium")
        ui.label(
            "A verified item has a checked identity. Read its observation separately. "
            "A missing or unusable call leaves the sample result unknown."
        ).classes("text-xs text-slate-600")
        with (
            ui.expansion("Recorded group descriptions", icon="notes")
            .props("dense")
            .classes("w-full")
        ):
            for group in sections.groups:
                ui.label(finding_label(group.name)).classes("text-sm font-medium")
                ui.label(group.caption).classes("text-xs text-grey-8 mb-2")


def show_publication(run_id: str, path: PublicationPath, basis_digest: str) -> None:
    with ui.column().classes("w-full gap-1").mark("publication-summary"):
        show_boundary(path.boundary)
        final = path.explanation or path.facts
        ui.label(
            f"{path.approved_by} approved publication at event {path.approval.seq}. "
            f"Publication finished at event {final.seq}."
        ).classes("text-sm font-medium")
        if path.explanation_skipped:
            ui.label(f"Explanation omitted · {path.explanation_skipped}").classes("text-xs")
        if path.note:
            ui.label(path.note).classes("text-sm italic whitespace-pre-wrap break-words")
        with (
            ui.expansion("Publication path", icon="timeline")
            .classes("w-full rounded bg-white")
            .props("dense")
            .mark("publication-path")
        ):
            ui.label(f"Basis digest · {basis_digest}").classes("text-xs text-grey-7 break-all")
            ui.label("Later decisions are recorded alongside the frozen document.").classes(
                "text-xs text-grey-8"
            )
            for title, item in publication_steps(path):
                with ui.row().classes("w-full gap-2 no-wrap items-start"):
                    ui.badge(str(item.seq), color="teal-9").classes("mt-1")
                    with ui.column().classes("flex-1 gap-0"):
                        ui.label(title).classes("text-sm font-medium")
                        ui.label(item.occurred_at).classes("text-xs text-grey-8")
                        event_link(run_id, item.event.source_event_id, item.event.source_event_id)
                        ui.label(f"SHA-256 · {item.event.content_digest}").classes(
                            "text-xs font-mono text-grey-7 break-all"
                        )


def show_document(content: bytes) -> None:
    """Show the exact saved text without interpreting links, HTML or allele symbols."""
    ui.label(content.decode("utf-8")).classes(
        "w-full whitespace-pre-wrap break-words font-mono text-xs report-document"
    ).style("overflow-wrap:anywhere")


def show_source_values(references: FactReferences) -> None:
    if references:
        with (
            ui.expansion(f"Source values · {len(references)}")
            .props("dense")
            .classes("w-full text-xs")
        ):
            for ref in references:
                ui.label(f"{ref.path} = {ref.value}").classes("font-mono break-all")


def show_findings(
    findings: FindingTuple, summary: AgentNote | None = None, *, comparisons: FactReferences = ()
) -> None:
    if comparisons:
        with ui.column().classes("w-full gap-2").mark("recorded-comparisons"):
            ui.label("Recorded comparisons").classes("text-sm font-bold text-teal-10")
            for ref in comparisons:
                ui.label(ref.value).classes("text-sm whitespace-pre-wrap break-words")
    if findings:
        with (
            ui.column().classes("w-full p-3 gap-1 rounded bg-white").mark("investigation-findings")
        ):
            ui.label("Investigation findings").classes("text-sm font-bold text-teal-10")
            ui.label(
                "An item can support more than one finding. Expand a finding to see the items."
            ).classes("text-xs text-grey-8")
            for finding in findings:
                with ui.expansion(finding.display).props("dense").classes("w-full text-sm"):
                    ui.label(f"{finding.path} · {', '.join(finding.target_ids)}").classes(
                        "font-mono text-xs break-words"
                    )
    if summary:
        with ui.column().classes("w-full p-3 gap-1 rounded bg-indigo-50"):
            ui.label(agent_note_line(summary.role, summary.text)).classes("text-sm text-indigo-10")
            show_source_values(summary.references)


def show_explanation(text: ExplanatorySynthesis, *, draft: bool) -> None:
    coverage = text.coverage
    if coverage is None:
        ui.label(text.narrative).classes("text-sm whitespace-pre-wrap break-words")
        return
    counts = coverage.summary
    with (
        ui.column()
        .classes("w-full p-4 gap-2 rounded-lg bg-indigo-50 border border-indigo-200")
        .mark("explanatory-synthesis")
    ):
        with ui.row().classes("w-full gap-2 items-center"):
            ui.icon("auto_awesome", size="18px").classes("text-indigo-8")
            ui.label("Agent-selected highlights" + (" · draft" if draft else "")).classes(
                "text-sm font-semibold text-indigo-10"
            )
        ui.label(text.narrative).classes("text-sm whitespace-pre-wrap break-words")
        show_source_values(text.references)
        ui.label(
            f"The writer received totals for {counts.row_count} items and details for "
            f"{len(coverage.detail_target_ids)} of {counts.exception_count} exceptions."
        ).classes("text-xs font-semibold text-indigo-10")
        if counts.omitted_count:
            ui.label(
                f"{counts.omitted_count} exceptions appear only in the totals. "
                "Review the full list for the remaining evidence."
            ).classes("text-sm font-medium text-amber-10")
        with (
            ui.expansion(
                "What the writer saw and what was checked",
                icon="fact_check",
            )
            .classes("w-full bg-white rounded")
            .props("dense")
            .mark("explanation-coverage")
        ):
            for row in counts.statuses:
                detail = (
                    f"{row.detailed} of {row.exceptions} exceptions supplied in detail"
                    if row.exceptions
                    else "Group totals only"
                )
                ui.label(f"{finding_label(row.status)} · {row.row_count} items · {detail}").classes(
                    "text-xs"
                )
            if coverage.detail_target_ids:
                ui.label("Detailed items").classes("text-xs font-medium")
                with ui.row().classes("w-full gap-1 flex-wrap"):
                    for item in coverage.detail_target_ids:
                        ui.badge(item, color="blue-grey-6").props("outline")
            ui.label(
                "Code inserts the selected values from this report. Counts cover all included items."
            ).classes("text-xs text-grey-8")
        ui.label(text.disclaimer).classes("text-xs italic text-indigo-9")


__all__ = [
    "render_run_path",
    "show_boundary",
    "show_document",
    "show_explanation",
    "show_findings",
    "show_observations",
    "show_publication",
    "show_source_values",
]
