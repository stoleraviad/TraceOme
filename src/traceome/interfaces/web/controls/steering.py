"""Explicit questions for Astra and attributed replies on the original review and item history."""

from collections.abc import Callable

from nicegui import ui

from traceome.domain.publication import finding_label
from traceome.domain.steering import MAX_QUESTIONS, ItemConsultation, ItemQuestion, ReviewItem
from traceome.interfaces.web.controls.report_sections import show_source_values

_META = "text-xs text-slate-600 break-words"
_TITLE = "text-sm font-semibold text-slate-900"


def show_question(question: ItemQuestion) -> None:
    position = question.original_target_id
    if position != question.target_id:
        position += f" → {question.target_id}"
    ui.label(f"{position} · {question.label}").classes(_TITLE)
    ui.label(f"{question.asked_by} asked").classes(_META)
    ui.label(question.text).classes("text-sm whitespace-pre-wrap break-words")
    ui.label(f"Decision · {question.decision_event_id}").classes(_META)


def show_consultation(consultation: ItemConsultation) -> None:
    with ui.column().classes("w-full rounded-lg p-3 gap-1 bg-teal-50 border border-teal-100"):
        show_question(consultation.question)
        if consultation.reply:
            ui.label("Astra’s comment on this revision").classes("text-xs font-bold text-indigo-9")
            ui.label(consultation.reply.text).classes("text-sm text-indigo-10 whitespace-pre-wrap")
            show_source_values(consultation.reply.references)
            ui.label(f"Attempt · {consultation.reply.run_event_id}").classes(_META)
        else:
            ui.label("No item-specific reply was recorded.").classes("text-sm text-amber-10")


def question_editor(items: tuple[ReviewItem, ...]) -> Callable[[], dict[str, str]]:
    options = {
        item.target_id: f"{item.target_id} · {item.label} · {finding_label(item.status)}"
        for item in items
    }
    drafts: list[Callable[[], tuple[list[str], str]]] = []
    with ui.expansion("Reconsider an item", icon="question_answer").classes(
        "w-full border rounded"
    ):
        ui.label(
            "Ask Astra to look again before reporting. The observations stay available. "
            "You’ll review the result even if Astra raises no flags."
        ).classes("text-sm text-slate-800")
        ui.label(
            f"Select up to {MAX_QUESTIONS} items. You can also edit the list below. "
            "Use Submit Amendment to send everything together."
        ).classes(_META)
        rows = ui.column().classes("w-full gap-2")

        def add() -> None:
            if len(drafts) >= MAX_QUESTIONS:
                return
            with rows, ui.column().classes("w-full p-3 gap-2 rounded-lg bg-grey-1") as row:
                if options:
                    select = (
                        ui.select(
                            options,
                            label="Items to reconsider",
                            with_input=True,
                            multiple=True,
                            value=[],
                        )
                        .props("use-chips clearable dense outlined options-dense")
                        .classes("w-full")
                        .mark("ask-items")
                    )

                    def selected() -> list[str]:
                        return list(select.value or ())

                    def reset() -> None:
                        select.set_value([])
                else:
                    ids = ui.input("Items to reconsider", placeholder="T-0001, T-0002").classes(
                        "w-full"
                    )

                    def selected() -> list[str]:
                        return [s.strip() for s in (ids.value or "").split(",") if s.strip()]

                    def reset() -> None:
                        ids.set_value("")

                body = (
                    ui.textarea("Question for Astra")
                    .props("outlined dense rows=2 maxlength=600 counter")
                    .classes("w-full")
                    .mark("ask-question")
                )

                def collect() -> tuple[list[str], str]:
                    return selected(), (body.value or "").strip()

                def clear() -> None:
                    if len(drafts) > 1:
                        drafts.remove(collect)
                        row.delete()
                    else:
                        reset()
                        body.set_value("")

                drafts.append(collect)
                ui.button("Clear question", on_click=clear).props("flat dense no-caps color=grey-8")

        add()
        ui.button("Add another question", on_click=add, icon="add").props("flat dense no-caps")

    def build() -> dict[str, str]:
        result: dict[str, str] = {}
        for draft in drafts:
            targets, text = draft()
            if not targets and not text:
                continue
            if not targets or not text:
                raise ValueError("Select an item and write the question, or clear the question.")
            for key in targets:
                if key in result:
                    raise ValueError(f"Combine your questions for {key} in a single entry.")
                result[key] = text
        if len(result) > MAX_QUESTIONS:
            raise ValueError(f"Ask about up to {MAX_QUESTIONS} items at a time.")
        return result

    return build
