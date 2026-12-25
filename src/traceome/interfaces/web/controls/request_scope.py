"""The researcher's question, Astra's interpretation and the actual proposal at Gate 1."""

from typing import Any

from nicegui import ui

from traceome.domain.request_scope import RequestScope
from traceome.domain.review_subjects import Gate1Subject

_SOURCE = {
    "paper_quote": "Paper",
    "researcher_hint": "Researcher",
    "database": "Database",
}


def show_request_scope(proposal: Gate1Subject) -> None:
    scope = proposal.scope
    if scope is None:
        ui.label(f"Selected items · {', '.join(proposal.target_labels) or 'None'}").classes(
            "text-sm"
        )
        return
    with (
        ui.column()
        .classes("w-full rounded-lg border border-slate-200 p-3 gap-2")
        .mark("gate1-scope")
    ):
        ui.label("What you asked").classes("text-xs font-semibold text-teal-9")
        ui.label(scope.question).classes("text-sm whitespace-pre-wrap break-words")
        show_scope_summary(scope, len(proposal.target_labels))
        if not proposal.targets:
            return
        with (
            ui.expansion("Selected items and their sources", icon="list_alt")
            .classes("w-full")
            .props("dense")
            .mark("gate1-sources")
        ):
            ui.label(
                "Named at intake compares labels. A matching label alone does not establish identity."
            ).classes("text-xs text-grey-7")
            rows = [
                {
                    "index": idx,
                    "label": item.label,
                    "named": "Yes" if item.label not in scope.additional else "No",
                    "source": "Amendment"
                    if item.hint_origin == "gate1_amendment"
                    else _SOURCE[item.source],
                    "site": item.proposed_site or "—",
                    "claim": item.claim_id or "—",
                    "quote": item.source_excerpt or "—",
                    "receipt": item.quote_source_event_id
                    or {
                        "gate1_amendment": scope.last_selection_event_id,
                        "run_request": scope.request_event_id,
                    }.get(item.hint_origin or "")
                    or "—",
                }
                for idx, item in enumerate(proposal.targets)
            ]
            columns: list[dict[str, Any]] = [
                {"name": k, "label": label, "field": k, "align": "left"}
                for k, label in (
                    ("label", "Item"),
                    ("named", "Named at intake"),
                    ("source", "Source"),
                    ("site", "Proposed site"),
                    ("quote", "Paper excerpt"),
                    ("claim", "Claim ID"),
                    ("receipt", "Source event"),
                )
            ]
            search = ui.input("Find a proposed item").props("dense clearable").classes("w-full")
            table = (
                ui.table(columns=columns, rows=rows, row_key="index", pagination=8)
                .classes("w-full")
                .props("dense wrap-cells flat")
            )
            search.bind_value_to(table, "filter", lambda v: v or "")


def show_scope_summary(scope: RequestScope, count: int, *, approved: bool = False) -> None:
    status = "approved" if approved else "proposed"
    with ui.row().classes("w-full items-center gap-2"):
        ui.badge(f"{count} {status}", color="teal-9")
        ui.badge(f"{len(scope.named)} named at intake", color="blue-grey-7")
        if scope.additional:
            ui.badge(f"{len(scope.additional)} additional", color="indigo-7")
    if approved and scope.additional:
        with (
            ui.expansion("Additional labels in the approved list", icon="list")
            .classes("w-full")
            .props("dense")
        ):
            ui.label(", ".join(scope.additional)).classes("text-sm break-words")
    if scope.unmatched:
        ui.label("Outside this proposal").classes("text-xs text-amber-10 font-semibold")
        ui.label(", ".join(scope.unmatched)).classes("text-sm break-words")
    for warning in scope.cautions:
        ui.label(warning).classes("text-xs text-amber-10")
    if scope.last_selection_event_id:
        ui.label(f"Selection amended · {scope.last_selection_event_id}").classes(
            "text-xs text-grey-7 break-all"
        )
    if scope.readings:
        with (
            ui.expansion("How Astra read the question", icon="format_quote")
            .classes("w-full bg-slate-50")
            .props("dense")
        ):
            ui.label(
                "These are proposed interpretations. Check them against the original question."
            ).classes("text-xs text-grey-7")
            for reading in scope.readings:
                part = reading.part
                with ui.column().classes("w-full gap-1 border-l-2 border-teal-500 pl-3 py-1"):
                    ui.label(part.intent.replace("_", " ").capitalize()).classes(
                        "text-xs font-bold"
                    )
                    if reading.excerpt_start is None:
                        ui.label("Astra’s wording could not be located uniquely").classes(
                            "text-xs text-amber-10"
                        )
                    else:
                        ui.label(f"Exact excerpt at character {reading.excerpt_start + 1}").classes(
                            "text-xs text-grey-7"
                        )
                    ui.label(part.excerpt).classes("text-sm italic whitespace-pre-wrap")
                    ui.label(part.expected_answer).classes("text-sm")
                    if part.labels:
                        ui.label(f"Suggested items · {', '.join(part.labels)}").classes("text-xs")
                    if reading.unmatched:
                        ui.label(f"Outside the list · {', '.join(reading.unmatched)}").classes(
                            "text-xs text-amber-10"
                        )
                    ui.label(f"{reading.role} · {reading.run_event_id}").classes(
                        "text-xs text-grey-7 break-all"
                    )
