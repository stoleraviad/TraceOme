"""Inspect the recorded inputs and observations of a specific agent attempt."""

from nicegui import ui

from traceome.domain.brief import AgentBriefLog, BriefAttempt
from traceome.domain.publication import finding_label
from traceome.interfaces.web.client import ControlPlaneClient
from traceome.interfaces.web.controls.actions import Inspector
from traceome.interfaces.web.controls.steering import show_question

_SMALL = "text-xs text-slate-600 break-words"
_TITLE = "text-sm font-semibold text-slate-900"
_ROLES = {
    "paper_reader": "Paper reader",
    "reference_planner": "Reference planner",
    "investigation_agent": "Investigation",
    "report_explainer": "Report explanation",
}


def _attempt(attempt: BriefAttempt) -> None:
    brief = attempt.brief
    with ui.column().classes("w-full bg-teal-50 rounded-lg p-3 gap-1"):
        ui.label(f"Working context through event {brief.through_count}").classes(_TITLE)
        ui.label(brief.responsibility).classes("text-sm")
        ui.label(brief.authority).classes(_SMALL)
        if attempt.retry_of:
            ui.label(f"Retry of interrupted attempt {attempt.retry_of}").classes(_SMALL)
        if attempt.continued_from:
            ui.label("Continued from a saved conversation using the original brief.").classes(
                _TITLE
            )
            ui.label(f"Researcher reply · {attempt.instruction}").classes("text-sm")
            ui.label(f"Answer receipt · {attempt.answer_event_id}").classes(_SMALL)
    if brief.question:
        ui.label("Research question in this brief").classes(_TITLE)
        ui.label(brief.question).classes("whitespace-pre-wrap break-words text-sm")
    if brief.checkpoint:
        ui.label(f"Requested pause · {brief.checkpoint}").classes("text-sm text-teal-10")
    for q in brief.questions:
        with ui.column().classes("w-full p-3 rounded-lg gap-1 border border-teal-200"):
            show_question(q)
    if brief.omissions:
        with ui.column().classes("w-full rounded-lg bg-amber-50 gap-1 p-3"):
            ui.label("Left out of this brief").classes(_TITLE)
            for cut in brief.omissions:
                ui.label(f"{cut.omitted_count} {cut.field} · {cut.why}").classes("text-sm")
                if cut.read_with:
                    ui.label(f"See {cut.read_with}").classes(_SMALL)
    if brief.items:
        ui.label(f"Items in the brief · {len(brief.items)}").classes(_TITLE)
        with ui.column().classes("w-full gap-1"):
            for item in brief.items:
                with ui.row().classes("w-full gap-2 items-baseline"):
                    if item.target_id:
                        ui.label(item.target_id).classes("font-mono text-xs text-slate-600")
                    ui.label(item.label).classes("text-sm break-all")
                    ui.label(
                        " · ".join(finding_label(s) for s in (item.verdict, item.status) if s)
                        or "Requested"
                    ).classes(_SMALL)
    if brief.decisions:
        ui.label("Decisions included").classes(_TITLE)
        for d in brief.decisions:
            with ui.column().classes("w-full gap-1 border-l-2 border-teal-300 pl-3"):
                ui.label(f"{d.kind} · {d.action} · {d.decided_by}").classes("text-sm")
                if d.changed_fields:
                    ui.label(f"Changed {', '.join(d.changed_fields)}").classes(_SMALL)
                if d.comment:
                    ui.label(f"Comment · {d.comment}").classes("text-sm")
                ui.label(d.decision_event_id).classes(_SMALL)
    if brief.prior_notes:
        ui.label("Earlier agent comments").classes(_TITLE)
        for note in brief.prior_notes.notes:
            ui.label(note.text).classes("text-sm")
            ui.label(note.run_event_id).classes(_SMALL)
    with ui.expansion(f"Evidence references · {len(brief.evidence)}", icon="link").classes(
        "w-full"
    ):
        for pointer in brief.evidence:
            ui.label(f"{pointer.event_type} · {pointer.source_event_id}").classes(_SMALL)
    ui.label("This attempt").classes(_TITLE)
    ui.label(f"Recorded model · {', '.join(attempt.models) or 'No response recorded'}").classes(
        _SMALL
    )
    ui.label(f"Tools called · {', '.join(attempt.tools_called) or 'No calls recorded'}").classes(
        _SMALL
    )
    ui.label("A call alone does not establish a finding. Open item history for checks.").classes(
        _SMALL
    )
    with ui.expansion("Saved brief and fingerprints", icon="data_object").classes("w-full"):
        ui.label(attempt.model_dump_json(indent=2)).classes(
            "text-xs font-mono whitespace-pre-wrap break-all"
        )


def _show(log: AgentBriefLog) -> None:
    with (
        ui.dialog() as dialog,
        ui.card().classes("p-5 gap-3").style("width: 760px; max-width: 96vw; max-height: 92vh"),
    ):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Agent context").classes("text-xl font-bold text-slate-900")
            ui.button("Close", on_click=dialog.close).props("flat dense").mark("brief-close")
        ui.label(
            f"Run {log.run_id[:8]} · Snapshot through event {log.event_count}. "
            "Each brief is one part of a request. Stage instructions and tool responses are separate."
        ).classes(_SMALL)
        if log.unrecorded_attempts:
            ui.label(f"No saved context for {log.unrecorded_attempts} attempts.").classes(
                "text-amber-10"
            )
        attempts = {a.agent_run_event_id: a for a in log.attempts}
        if attempts:
            choices = {
                uid: f"{i} · {_ROLES[a.role]} · {(a.outcome or 'no recorded completion').replace('_', ' ')}"
                for i, (uid, a) in enumerate(attempts.items(), 1)
            }
            picker = (
                ui.select(choices, value=next(reversed(choices)), label="Agent attempt")
                .props("outlined dense")
                .classes("w-full")
                .mark("brief-attempt")
            )
            detail = ui.column().classes("w-full gap-2")

            def select() -> None:
                detail.clear()
                with detail:
                    _attempt(attempts[picker.value])

            picker.on_value_change(select)
            select()
        else:
            ui.label("No working context has been recorded here yet.").classes(_SMALL)
    dialog.on("hide", dialog.delete)
    dialog.open()


def brief_button(client: ControlPlaneClient, run_id: str, inspector: Inspector) -> None:
    async def show() -> None:
        await inspector.open(
            lambda: client.get_agent_briefs(run_id), _show, error="Could not load agent context"
        )

    ui.button("Agent context", icon="article", on_click=show).props(
        "flat dense no-caps color=teal-9"
    ).mark("brief-open")
