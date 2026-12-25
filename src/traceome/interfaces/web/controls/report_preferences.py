"""Show the recorded publication choices separately from the next proposed selection."""

from collections.abc import Callable
from typing import Any

from nicegui import ui
from pydantic import JsonValue

from traceome.domain.report import ReportPreferences, ReportRow
from traceome.domain.review_subjects import Gate3Subject
from traceome.interfaces.web.controls.comparison import edit_comparison
from traceome.interfaces.web.view_models import build_gate3_amendment

_STATES = {
    "excluded": "Excluded",
    "restored": "Restored",
    "absent": "Outside the current investigation",
    "changed": "Evidence changed · included again",
    "expired": "Earlier publication · included again",
}


def _setting(enabled: bool) -> str:
    return "Explanation requested" if enabled else "Facts only"


def show_preferences(prefs: ReportPreferences | None, *, published: bool = False) -> None:
    if prefs is None:
        return
    ui.label(_setting(prefs.include_synthesis)).classes("text-sm font-medium text-teal-9")
    if prefs.investigation_changed:
        ui.label(
            "The investigation changed. Earlier approvals ended. "
            + (
                "This selection was reviewed again."
                if published
                else "Review this selection again."
            )
        ).classes("text-sm text-amber-10")
    attention = any(p.state in {"changed", "absent", "expired"} for p in prefs.items)
    if not (prefs.items or prefs.previous_report_id or prefs.synthesis_decision_event_id):
        return
    if attention:
        ui.label("Some earlier choices no longer apply.").classes("text-sm font-bold text-amber-10")
    with (
        ui.expansion("Report decisions", icon="history", value=attention)
        .classes("w-full border rounded bg-white")
        .props("dense")
        .mark("report-decisions")
    ):
        if prefs.previous_report_id:
            ui.label(f"Previous draft · {prefs.previous_report_id}").classes(
                "text-xs text-grey-7 break-all"
            )
        if prefs.synthesis_decision_event_id:
            ui.label(
                f"{_setting(prefs.include_synthesis)} · {prefs.synthesis_decided_by} · decision {prefs.synthesis_decision_event_id}"
            ).classes("text-xs text-grey-8 break-all")
            if prefs.synthesis_reason:
                ui.label(prefs.synthesis_reason).classes("text-xs whitespace-pre-wrap break-words")
        for item in prefs.items:
            before = item.original_target_id
            number = (
                f"{before} → {item.target_id}"
                if item.target_id and before != item.target_id
                else before
            )
            with ui.column().classes("w-full gap-1 border-l-2 border-teal-500 pl-3 py-1"):
                ui.label(f"{number} · {item.label} · {_STATES[item.state]}").classes(
                    "text-sm font-semibold break-words"
                )
                ui.label(
                    f"{item.decided_by} · {item.action} · {item.reason or 'No reason supplied'}"
                ).classes("text-xs whitespace-pre-wrap break-words")
                ui.label(f"Decision {item.decision_event_id}").classes(
                    "text-xs text-grey-7 break-all"
                )


def _choose(options: dict[str, str], label: str) -> ui.select:
    return (
        ui.select(
            options=options, label=label, value=[], with_input=True, multiple=True, clearable=True
        )
        .classes("w-full")
        .props("dense use-chips")
    )


def _setting_control() -> ui.select:
    return (
        ui.select(
            options={
                "unchanged": "Keep current setting",
                "true": "Request explanation",
                "false": "Facts only",
            },
            value="unchanged",
            label="Explanation in the next draft",
        )
        .classes("w-full")
        .props("dense")
    )


def _value(setting: ui.select) -> bool | None:
    return {"true": True, "false": False}.get(setting.value)


def edit_preferences(
    subject: Gate3Subject, *, expanded: bool = False
) -> Callable[[], dict[str, JsonValue]]:
    with (
        ui.expansion("Amend Gate 3 Report", icon="edit", value=expanded)
        .classes("w-full mt-2 border rounded bg-white")
        .mark("report-editor")
    ):
        prefs = subject.preferences
        options = {r.target_id: r.description for r in subject.items}
        current = {p.target_id for p in prefs.items if p.state == "excluded"}
        restorable = {p.target_id for p in prefs.items if p.action == "exclude"}
        ui.label(
            "Changes affect only the next draft. The investigation and its evidence stay on the record."
        ).classes("text-sm")
        exclude = _choose(
            {k: v for k, v in options.items() if k not in current}, "Exclude from report"
        )
        if len(current) == len(options):
            exclude.disable()
        restore = _choose(
            {k: v for k, v in options.items() if k in restorable}, "Restore to report"
        )
        if not restorable:
            restore.disable()
        setting = _setting_control()

        def included() -> tuple[ReportRow, ...]:
            removed = (current | set(exclude.value or ())) - set(restore.value or ())
            return tuple(row for row in subject.items if row.target_id not in removed)

        comparison = edit_comparison(subject, included, scope_controls=(exclude, restore))
        summary = ui.label().classes("text-sm font-bold text-teal-9").mark("report-preview-count")
        search = (
            ui.input("Find an item in the next draft").classes("w-full").props("dense clearable")
        )
        columns: list[dict[str, Any]] = [
            {"name": key, "label": label, "field": key, "align": "left"}
            for key, label in (
                ("id", "Item"),
                ("label", "Label"),
                ("status", "Evidence"),
                ("current", "Now"),
                ("next", "Next draft"),
            )
        ]
        table = (
            ui.table(columns=columns, rows=[], row_key="id", pagination=8)
            .classes("w-full")
            .props("dense wrap-cells flat")
        )
        search.bind_value_to(table, "filter", lambda v: v or "")

        def build() -> dict[str, JsonValue]:
            return build_gate3_amendment(
                excluded_target_ids_text=",".join(exclude.value or ()),
                restore_target_ids_text=",".join(restore.value or ()),
                include_synthesis=_value(setting),
                comparison=comparison(),
            )

        def preview() -> None:
            removed, restored = set(exclude.value or ()), set(restore.value or ())
            next_excluded = (current | removed) - restored
            choice = _value(setting)
            mode = _setting(prefs.include_synthesis if choice is None else choice)
            summary.set_text(
                "Choose either exclude or restore for each item."
                if removed & restored
                else f"Next draft · {len(options) - len(next_excluded)} included · {len(next_excluded)} excluded · {mode}"
            )
            table.rows = [
                {
                    "id": r.target_id,
                    "label": r.label,
                    "status": r.status,
                    "current": "Excluded" if r.target_id in current else "Included",
                    "next": "Conflict"
                    if r.target_id in removed & restored
                    else "Excluded"
                    if r.target_id in next_excluded
                    else "Restored"
                    if r.target_id in restored
                    else "Included",
                }
                for r in subject.items
            ]

        for control in (exclude, restore, setting):
            control.on_value_change(preview)
        preview()
        return build
