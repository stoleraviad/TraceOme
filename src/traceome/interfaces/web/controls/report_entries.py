"""Open the full, pinned selection and inspect the inline report entries."""

from nicegui import ui

from traceome.domain.publication import finding_label
from traceome.domain.report import ReportEntryFact
from traceome.domain.vocab import UNOBSERVED_KEYS
from traceome.interfaces.api.models import ReportEntryParams
from traceome.interfaces.web.client import ControlPlaneClient
from traceome.interfaces.web.controls.actions import Inspector
from traceome.interfaces.web.controls.item_trace import trace_button
from traceome.interfaces.web.view_models import format_entry_alleles, format_locus_metrics
from traceome.workflows.evidence import record_details


def entry_card(
    entry: ReportEntryFact,
    client: ControlPlaneClient,
    run_id: str,
    anchor_id: str,
    inspector: Inspector,
) -> None:
    unobserved = entry.status in UNOBSERVED_KEYS
    with ui.card().classes("w-full p-2 bg-grey-1 shadow-none mb-1"):
        with ui.row().classes("w-full items-center justify-between flex-wrap"):
            ui.label(entry.label).classes("text-sm font-bold")
            with ui.row().classes("gap-1"):
                ui.badge(
                    finding_label(entry.status), color="grey-8" if unobserved else "teal-8"
                ).props("dense")
                ui.badge(f"Identity · {entry.verdict}", color="grey-7").props("dense outline")
                if entry.block == "flagged":
                    ui.badge("Flagged", color="amber-9")
        for citation in entry.citations:
            ui.label(f"Source text · {citation.line}").classes(
                "text-sm whitespace-pre-wrap break-words"
            )
        for previous in entry.earlier_claims:
            with (
                ui.expansion(f"Earlier target only · {previous.label}")
                .props("dense")
                .classes("w-full")
            ):
                ui.label(f"Replacement decision · {previous.decision_event_id}").classes(
                    "text-xs break-all"
                )
                for citation in previous.citations:
                    ui.label(citation.line).classes("text-sm whitespace-pre-wrap break-words")
                    ui.label(
                        f"Source · {citation.source_event_id} · span {citation.start_offset}–{citation.end_offset}"
                    ).classes("text-xs break-all")
        fields = (format_entry_alleles(entry), format_locus_metrics(entry))
        ui.label(" · ".join(filter(None, fields))).classes("text-xs text-grey-9 mt-1 break-words")
        ui.label(entry.claim).classes("text-xs text-grey-9 mt-1")
        trace_button(
            client,
            run_id,
            anchor_id,
            inspector=inspector,
            claim_id=entry.claim_id,
        )
        if entry.differences:
            ui.label(f"Differences: {', '.join(entry.differences)}").classes(
                "text-xs text-red-9 font-medium"
            )
        if entry.stated_assembly:
            ui.label(f"Stated assembly: {entry.stated_assembly}").classes("text-[11px] text-grey-8")
        if entry.translation_note:
            ui.label(f"Translation: {entry.translation_note}").classes("text-[11px] text-blue-9")
        if entry.note:
            ui.label(f"Note: {entry.note}").classes("text-[11px] text-grey-8")
        for check_note in entry.check_notes:
            ui.label(f"Check note: {check_note}").classes("text-[11px] text-red-9")
        with (
            ui.expansion("Record details", icon="receipt_long")
            .classes("w-full text-xs")
            .props("dense")
        ):
            ui.label(f"Row in this edition · {entry.target_id}")
            ui.label(f"Record kind · {entry.record_kind}")
            for detail in record_details(entry):
                ui.label(detail)
            ui.label(f"Source · {', '.join(entry.asserted_by)}")
            for citation in entry.citations:
                ui.label(
                    f"Source · {citation.source_event_id} · span {citation.start_offset}–{citation.end_offset}"
                ).classes("text-xs break-all")
            if entry.approved_by:
                ui.label(f"Included by decision {', '.join(e[:8] for e in entry.approved_by)}")
            if entry.review_event_id:
                ui.label(f"Gate 2 decision: {entry.review_event_id[:8]}")
            if unobserved and entry.genotype:
                ui.label(f"Raw GT field · {entry.genotype} · No genotype conclusion")


def entries_link(run_id: str, anchor_id: str, basis_digest: str) -> None:
    params = ReportEntryParams(anchor_id=anchor_id, basis_digest=basis_digest)
    with (
        ui.link(target=params.browser_path(run_id), new_tab=True)
        .classes(
            "inline-flex items-center gap-2 bg-teal-9 text-white font-semibold px-4 py-2 rounded-lg no-underline"
        )
        .props('rel="noopener noreferrer"')
        .mark("browse-report-entries")
    ):
        ui.label("Explore findings")
        ui.icon("open_in_new", size="16px")
