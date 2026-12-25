"""Shared item inspector for review and publication. Reads one anchored API snapshot."""

from urllib.parse import urlencode

from nicegui import ui

from traceome.domain.activity import GATE_LABELS
from traceome.domain.item_trace import ItemTrace, TracedItem, TracePause, TraceReview
from traceome.domain.publication import finding_label
from traceome.domain.vocab import UNOBSERVED_KEYS
from traceome.interfaces.formatting import question_path, question_reply
from traceome.interfaces.web.client import ControlPlaneClient
from traceome.interfaces.web.controls.actions import Inspector
from traceome.interfaces.web.controls.feed_panel import event_link
from traceome.interfaces.web.controls.report_sections import show_source_values
from traceome.interfaces.web.controls.request_scope import show_scope_summary
from traceome.interfaces.web.controls.steering import show_consultation
from traceome.interfaces.web.view_models import format_entry_alleles, format_locus_metrics
from traceome.workflows.evidence import record_details

_SECONDARY = "text-xs text-slate-600 break-words"
_HEADING = "text-sm font-bold text-slate-900"
_PANEL = "w-full p-3 gap-2 rounded-lg border border-slate-200 shadow-none"


def _purpose(review: TraceReview) -> str:
    purpose = {
        "gate1": "Execution plan",
        "gate2": "Investigation",
        "gate3": "Publication",
    }.get(review.kind, GATE_LABELS[review.kind].capitalize())
    if review.receipt is None:
        return f"{purpose} awaiting a decision"
    action = review.receipt.decision.action
    return f"{purpose} approved" if action == "approve" else f"{purpose} · {action}"


def _decisions(trace: ItemTrace, item: TracedItem) -> None:
    ui.label("Inclusion and review").classes(_HEADING)
    links = {c.answer.evidence_event_id for c in item.checks if c.method == "researcher_approved"}
    if item.included_at_gate1:
        links.add(trace.execution.plan_decision_id)
    for review in trace.reviews:
        receipt = review.receipt
        with ui.column().classes("w-full pl-3 border-l-2 border-teal-300 gap-1"):
            with ui.row().classes("items-center gap-2"):
                ui.label(_purpose(review)).classes("text-sm font-medium")
                if receipt is not None and receipt.decision_event_id in links:
                    ui.badge("This item", color="teal-8")
                if receipt is not None:
                    ui.label(receipt.decision.decided_by).classes(_SECONDARY)
            event_id = receipt.decision_event_id if receipt else review.request_event_id
            event_link(trace.run_id, event_id, f"Open event {event_id[:8]} in Journey")
            if review.kind == "agent_work":
                for note in review.agent_notes:
                    ui.label(f"Agent note · {note.text}").classes("text-sm text-slate-700")
                    show_source_values(note.references)
            if receipt is not None and receipt.decision.reason:
                ui.label(f"Researcher comment · “{receipt.decision.reason}”").classes(
                    "text-sm text-slate-700"
                )
            if review.changes:
                for change in review.changes:
                    ui.label(f"{change.label} · {change.reason.replace('_', ' ')}").classes(
                        "text-sm text-amber-10"
                    )
            with (
                ui.expansion("Review receipt", icon="receipt_long").props("dense").classes("w-full")
            ):
                ui.label(review.reason).classes("text-sm")
                ui.label(review.model_dump_json(indent=2)).classes(
                    "w-full text-xs font-mono whitespace-pre-wrap break-all"
                )


def _history(trace: ItemTrace, item: TracedItem) -> None:
    revisions = {r.draft_event_id: (i, r) for i, r in enumerate(trace.revisions, 1)}
    ui.label("Numbers and notes by revision").classes(_HEADING)
    for version in reversed(item.appearances):
        if isinstance(version, TracePause):
            with ui.column().classes("w-full pl-3 border-l-2 border-amber-300 gap-1"):
                row = version.observation
                ui.label(f"Agent pause · {row.target_id} · {row.key.replace('_', ' ')}").classes(
                    _HEADING
                )
                ui.label("Input table at the pause. The agent had not submitted a draft.").classes(
                    _SECONDARY
                )
                event_link(
                    trace.run_id, version.request_event_id, f"Open pause at event {version.seq}"
                )
                if repeat := version.blocked_repeat:
                    ui.label(
                        f"Astra paused here after repeating {repeat.tool_name} on {row.target_id} "
                        "with the same arguments and unchanged item state."
                    ).classes("text-sm font-medium text-amber-10")
                    with ui.row().classes("w-full gap-3"):
                        event_link(trace.run_id, repeat.previous_event_id, "Open earlier call")
                        event_link(trace.run_id, repeat.event_id, "Open blocked call")
                with (
                    ui.expansion("Table at the pause", icon="history")
                    .classes("w-full")
                    .props("dense")
                ):
                    ui.label(version.table.artifact_id).classes("text-xs font-mono break-all")
                    ui.label(row.model_dump_json(indent=2, exclude_none=True)).classes(
                        "w-full text-xs font-mono whitespace-pre-wrap break-all"
                    )
            continue
        i, revision = revisions[version.draft_event_id]
        row = version.observation
        with ui.column().classes("w-full pl-3 border-l-2 border-slate-200 gap-1"):
            with ui.row().classes("items-center gap-2"):
                ui.label(f"Revision {i} · {row.target_id}").classes(_HEADING)
                ui.label(row.key.replace("_", " ")).classes("text-sm")
                if version.flagged:
                    ui.badge("Flagged", color="amber-9")
                ui.label(revision.recorded_at[:19].replace("T", " ") + " UTC").classes(_SECONDARY)
            if revision.carried_from_draft_event_id:
                origin, _ = revisions[revision.carried_from_draft_event_id]
                ui.label(f"Grouping reused from revision {origin}.").classes(_SECONDARY)
            if version.consultation:
                show_consultation(version.consultation)
            if version.flag is not None:
                ui.label(f"Astra flagged {row.target_id} in revision {i}").classes(
                    "text-xs font-bold text-indigo-9"
                )
                ui.label(f"“{version.flag.text}”").classes("text-sm text-indigo-10")
                show_source_values(version.flag.references)
                ui.label(f"Flag receipt · {version.flag_event_id}").classes(_SECONDARY)
            for note in version.inspection_notes:
                ui.label(note).classes("text-sm")
            with (
                ui.expansion("Original table and notes", icon="history")
                .props("dense")
                .classes("w-full")
            ):
                if revision.agent_summary is not None:
                    ui.label(f"Astra on revision {i} · {revision.agent_summary.text}").classes(
                        "text-sm text-indigo-9"
                    )
                    show_source_values(revision.agent_summary.references)
                ui.label(f"Table · {revision.table.source_event_id}").classes(_SECONDARY)
                ui.label(revision.table.artifact_id).classes("text-xs font-mono break-all")
                ui.label(row.model_dump_json(indent=2, exclude_none=True)).classes(
                    "w-full text-xs font-mono whitespace-pre-wrap break-all"
                )


def _detail(trace: ItemTrace, item: TracedItem) -> None:
    card, appearances = item.card, item.appearances
    row = appearances[-1].observation if appearances else None
    was = appearances[0].observation.target_id if appearances else None
    with ui.column().classes(_PANEL + " bg-teal-50"):
        with ui.row().classes("items-center gap-2"):
            ui.label(card.stated.label).classes("text-lg font-bold text-teal-10")
            if item.current_target_id is None:
                ui.badge("Removed · last table shown" if appearances else "Removed", color="grey-8")
            elif was != item.current_target_id:
                ui.badge(f"{was} → {item.current_target_id}", color="teal-9")
            if item.excluded_from_report:
                ui.badge("Excluded from this report", color="amber-10")
        if row is None:
            ui.label(
                "No recorded observation. The item left the selection before it appeared in a review table."
            ).classes("text-sm text-slate-700").mark("trace-unobserved")
        else:
            ui.label(
                f"Identity {row.verdict} · Observation "
                + (finding_label(row.status) if row.status else "not made")
            ).classes("text-sm font-medium text-teal-10")
            if row.status is None or row.status in UNOBSERVED_KEYS:
                ui.label("The recorded evidence does not settle presence or absence.").classes(
                    "text-sm"
                )
            if alleles := format_entry_alleles(row):
                ui.label(alleles).classes(_SECONDARY)
            ui.label(format_locus_metrics(row)).classes(_SECONDARY)
            for detail in record_details(row):
                ui.label(detail).classes(_SECONDARY)
        origin = "Selected at Gate 1" if item.included_at_gate1 else "Added during investigation"
        ui.label(f"{origin} · {card.stated.source.replace('_', ' ')}").classes(_SECONDARY).mark(
            "trace-origin"
        )
        for citation in card.stated.citations:
            ui.label(f"“{citation.line}”").classes("text-sm")
            event_link(
                trace.run_id,
                citation.source_event_id,
                f"Open source · {citation.start_offset}–{citation.end_offset}",
            )
        with ui.expansion("Record details", icon="receipt_long").props("dense").classes("w-full"):
            ui.label(f"Claim · {card.claim_id}").classes("text-xs font-mono break-all")
            ui.label(f"Through event · {trace.through.source_event_id}").classes(_SECONDARY)
            if row and row.genotype and (row.status is None or row.status in UNOBSERVED_KEYS):
                ui.label(f"Raw GT field · {row.genotype} · No genotype conclusion").classes(
                    _SECONDARY
                )
        query = urlencode({"run": trace.run_id, "anchor": trace.anchor_id, "claim": card.claim_id})
        ui.link("Open this item in a new tab", f"/?{query}", new_tab=True).classes(
            "text-sm text-teal-9 underline"
        ).props('rel="noopener noreferrer"').mark(f"trace-permalink-{trace.scope}")
    if appearances:
        with ui.column().classes(_PANEL):
            _history(trace, item)
    with ui.column().classes(_PANEL):
        ui.label(f"Recorded checks · {len(item.checks)}").classes(_HEADING)
        latest = tuple(c.at for c in card.checks)
        for check in item.checks:
            label = f"{check.method.replace('_', ' ')} · {check.answer.outcome.replace('_', ' ')}"
            if check.at not in latest:
                label += " · superseded"
            with ui.expansion(label, icon="fact_check").props("dense").classes("w-full"):
                ui.label(f"Batch {check.at.event_id} · answer {check.at.index + 1}").classes(
                    _SECONDARY
                )
                ui.label(check.answer.model_dump_json(indent=2, exclude_none=True)).classes(
                    "w-full text-xs font-mono whitespace-pre-wrap break-all"
                )
    with ui.column().classes(_PANEL):
        _decisions(trace, item)
    with ui.expansion("Approved work and output", icon="verified").classes(_PANEL):
        ui.label(trace.execution.pipeline).classes(_HEADING)
        ui.label(trace.execution.model_dump_json(indent=2, exclude_none=True)).classes(
            "w-full text-xs font-mono whitespace-pre-wrap break-all"
        )


def _questions(trace: ItemTrace, picker: ui.select | None = None) -> None:
    history = trace.question_history
    questions = tuple(
        q for q in history.questions if picker is None or q.asked.claim_id in picker.options
    )
    if not questions:
        return
    with (
        ui.expansion(f"Item questions · {len(questions)}", icon="question_answer")
        .classes("w-full border border-slate-200 rounded-lg")
        .props("dense")
        .mark("trace-questions")
    ):
        for question in questions:
            asked = question.asked
            with ui.column().classes("w-full gap-1 py-2 border-t border-slate-100"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label(asked.label).classes(_HEADING + " break-all")
                    if picker is not None:
                        ui.button(
                            "Show item below",
                            on_click=lambda _, cid=asked.claim_id: picker.set_value(cid),
                        ).props("flat dense no-caps").mark("trace-show-question")
                ui.label(question_path(question)).classes("text-xs font-medium text-teal-10")
                ui.label(f"{asked.asked_by} asked · {asked.text}").classes(
                    "w-full text-sm whitespace-pre-wrap break-words"
                )
                ui.label(question_reply(question)).classes(
                    "w-full text-sm text-indigo-10 whitespace-pre-wrap break-words"
                )
                with ui.row().classes("gap-3"):
                    event_link(trace.run_id, asked.decision_event_id, "Question decision")
                    if result := question.agent_finished_event_id:
                        event_link(trace.run_id, result, "Agent completion")
                    if edit := question.report_decision_id:
                        event_link(trace.run_id, edit, "Report edit")
        if history.approval_decision_id:
            event_link(trace.run_id, history.approval_decision_id, "Publication decision")


def _item_picker(trace: ItemTrace, items: dict[str, TracedItem], *, omitted: bool) -> ui.select:
    labels: dict[str, str] = {}
    value = None if omitted else trace.paused_claim_id
    for key, item in items.items():
        number = item.current_target_id
        prefix = "Excluded" if omitted and item.excluded_from_report else number or "Removed"
        labels[key] = f"{prefix} · {item.card.stated.label}"
        if (
            not omitted
            and value is None
            and number
            and item.appearances[0].observation.target_id != number
        ):
            value = key
    return (
        ui.select(
            options=labels, value=value or next(iter(items)), label="Find an item", with_input=True
        )
        .props("outlined dense")
        .classes("w-full")
        .mark("trace-item")
    )


def _show(trace: ItemTrace, claim_id: str | None, *, omitted: bool) -> None:
    items = {
        i.card.claim_id: i
        for i in trace.items
        if not omitted or i.current_target_id is None or i.excluded_from_report
    }
    with (
        ui.dialog() as dialog,
        ui.card().classes("gap-3 p-5").style("width: 800px; max-width: 96vw; max-height: 92vh"),
    ):
        with ui.row().classes("w-full items-center justify-between"):
            title = f"Removed and excluded items · {len(items)}" if omitted else "Item history"
            ui.label(title).classes("text-xl font-bold text-slate-900")
            ui.button("Close", on_click=dialog.close).props("flat dense").mark("trace-close")
        ui.label(
            f"Through event {trace.event_count} · {len(trace.revisions)} "
            f"{'revision' if len(trace.revisions) == 1 else 'revisions'}"
        ).classes(_SECONDARY)
        ui.label(f"Original question · {trace.requested_by}").classes(_HEADING)
        ui.label(trace.research_question).classes("text-sm")
        if trace.scope == "agent_work":
            ui.label(
                "The agent is paused. These observations are available before the next draft."
            ).classes("text-sm font-medium text-amber-10").mark("trace-agent-pause")
        if trace.review_checkpoint:
            ui.label("Requested checkpoint").classes("text-xs font-bold text-teal-9")
            ui.label(trace.review_checkpoint).classes("text-sm whitespace-pre-wrap")
        if selected := trace.selection:
            with (
                ui.expansion(f"Gate 1 selection · proposal {selected.revision}", icon="fact_check")
                .classes("w-full border border-slate-200 rounded-lg")
                .props("dense")
                .mark("trace-selection")
            ):
                show_scope_summary(selected.scope, selected.target_count, approved=True)
                event_link(trace.run_id, selected.request_event_id, "Open the reviewed selection")
                if amended := selected.scope.last_selection_event_id:
                    event_link(trace.run_id, amended, "Open the selection amendment")
                ui.label(f"Selection digest · {selected.selection_digest}").classes(_SECONDARY)
        if claim_id is not None:
            _questions(trace)
            _detail(trace, items[claim_id])
        elif items:
            picker = _item_picker(trace, items, omitted=omitted)
            _questions(trace, picker)
            detail = ui.column().classes("w-full gap-3")

            def render_selected() -> None:
                detail.clear()
                with detail:
                    _detail(trace, items[picker.value])

            picker.on_value_change(render_selected)
            render_selected()
        else:
            ui.label(
                "No items were removed or excluded."
                if omitted
                else "This investigation has no recorded items."
            )
    dialog.on("hide", dialog.delete)
    dialog.open()


async def open_item_history(
    client: ControlPlaneClient,
    run_id: str,
    anchor_id: str,
    *,
    inspector: Inspector,
    claim_id: str | None,
    omitted: bool = False,
) -> None:
    await inspector.open(
        lambda: client.get_item_trace(run_id, anchor_id=anchor_id, claim_id=claim_id),
        lambda trace: _show(trace, claim_id, omitted=omitted),
        error="Could not load item history",
    )


def trace_button(
    client: ControlPlaneClient,
    run_id: str,
    anchor_id: str,
    *,
    inspector: Inspector,
    claim_id: str | None = None,
) -> None:
    """Pin every request to the exact review or published report that is on screen."""

    async def show() -> None:
        await open_item_history(client, run_id, anchor_id, inspector=inspector, claim_id=claim_id)

    button = ui.button(
        "Why this item?" if claim_id else "Explore item history",
        icon="manage_search",
        on_click=show,
    ).props("no-caps dense color=teal-9")
    if claim_id:
        button.props("flat").mark(f"trace-{claim_id}")
    else:
        button.props("outline").classes("px-3").mark("trace-open")
