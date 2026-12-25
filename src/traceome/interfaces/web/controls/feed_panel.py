"""Display the Journey and let the researcher filter its activity."""

from collections.abc import Sequence
from urllib.parse import urlencode

from nicegui import ui

from traceome.domain.activity import FeedItem
from traceome.domain.vocab import FeedLevel
from traceome.interfaces.web.view_models import (
    feed_lineage_label,
    filter_feed_items,
    merge_feed_item,
)

_LEVEL_OPTIONS: tuple[tuple[FeedLevel, str], ...] = (
    ("key", "Key"),
    ("step", "Step"),
    ("quiet", "Quiet"),
    ("noise", "Other"),
)


def event_link(run_id: str, event_id: str, label: str) -> None:
    """Open the referenced event without losing an in-progress review."""
    query = urlencode({"run": run_id, "event": event_id})
    ui.link(label, f"/?{query}", new_tab=True).classes(
        "text-xs text-teal-9 underline break-all"
    ).props('rel="noopener noreferrer"').mark("journey-event-link")


class FeedPanel:
    """Apply the same filters to the snapshot, incoming events and later replacements."""

    def __init__(self) -> None:
        self._items: list[FeedItem] = []
        self._level_boxes: list[ui.checkbox] = []
        self._levels: set[FeedLevel] = {"key", "step"}
        self._empty_placeholder: ui.label | None = None
        self._visible_count = 0
        with ui.column().classes("w-full h-full no-wrap gap-2 p-2").mark("journey-feed"):
            with ui.row().classes("w-full items-center justify-between gap-1"):
                ui.label("Live Journey Feed").classes("text-sm font-bold")
                self._count_label = ui.label("0 events").classes("text-xs text-grey-8")
            self._search = (
                ui.input(label="Event ID, # or words", on_change=self._render)
                .props("dense outlined clearable debounce=180")
                .classes("w-full")
                .mark("journey-search")
            )
            with ui.row().classes("gap-2 flex-wrap"):
                for level, title in _LEVEL_OPTIONS:
                    box = ui.checkbox(
                        title,
                        value=level in self._levels,
                        on_change=lambda e, lv=level: self._toggle_level(lv, bool(e.value)),
                    ).props("dense")
                    self._level_boxes.append(box)
                    if level == "noise":
                        box.tooltip("Model turn markers and other events")
            with ui.row().classes("w-full gap-1 items-center justify-between"):
                self._reviews = ui.checkbox("Reviews only", on_change=self._render).props("dense")
                ui.button("Latest", icon="south", on_click=self._latest).props(
                    "flat dense no-caps color=primary"
                )
            ui.separator()
            self._scroll = ui.scroll_area().classes("journey-stream w-full flex-1 min-h-0")
            with self._scroll:
                self._container = ui.column().classes("w-full gap-2 pr-2")

    def _latest(self) -> None:
        self._scroll.scroll_to(percent=1.0)

    def _toggle_level(self, level: FeedLevel, enabled: bool) -> None:
        if enabled:
            self._levels.add(level)
        else:
            self._levels.discard(level)
        self._render()

    def focus(self, event_id: str) -> None:
        for box in self._level_boxes:
            box.set_value(True)
        self._search.set_value(event_id)

    def reset(self) -> None:
        self._items.clear()
        self._search.set_value("")
        self._reviews.set_value(False)
        self._render()

    def _visible(self, items: Sequence[FeedItem]) -> tuple[FeedItem, ...]:
        return filter_feed_items(
            items,
            self._levels,
            query=str(self._search.value or ""),
            reviews_only=bool(self._reviews.value),
        )

    def add_item(self, item: FeedItem) -> bool:
        was_append = not self._items or item.seq > self._items[-1].seq
        if not merge_feed_item(self._items, item):
            return False
        if not was_append:
            self._render()
            return True
        if self._visible((item,)):
            if self._empty_placeholder is not None:
                self._empty_placeholder.delete()
                self._empty_placeholder = None
            with self._container:
                self._render_item_card(item)
            self._visible_count += 1
        elif self._empty_placeholder is not None:
            self._empty_placeholder.set_text("No matching events at the selected levels.")
        self._count_label.set_text(f"{self._visible_count} / {len(self._items)} events")
        return True

    @property
    def last_seq(self) -> int:
        return self._items[-1].seq if self._items else 0

    def _render_item_card(self, item: FeedItem) -> None:
        border = (
            "border-l-4 border-amber-500 bg-amber-50"
            if item.needs_you
            else ("border-l-4 border-teal-700 bg-teal-50" if item.you else "bg-grey-1")
        )
        with ui.card().classes(f"w-full p-2 gap-1 shadow-none {border}").mark("feed-item"):
            with ui.row().classes("w-full items-center justify-between gap-1"):
                ui.label(f"#{item.seq} · {item.phase}").classes("text-xs text-grey-8")
                with ui.row().classes("gap-1"):
                    if item.needs_you:
                        ui.badge("needs you", color="amber-8").props("dense")
                    if item.you:
                        ui.badge("you", color="teal-8").props("dense")
                    ui.badge(
                        "other" if item.level == "noise" else item.level, color="grey-7"
                    ).props("dense outline")
            title = item.title if len(item.title) <= 160 else item.title[:159] + "…"
            ui.label(title).classes("w-full text-xs font-medium break-words")
            if lineage := feed_lineage_label(item):
                ui.label(lineage).classes("w-full break-words text-xs text-orange-9")
            with (
                ui.expansion(
                    f"Details · {item.event_id[:8]}",
                    value=bool(str(self._search.value or "").strip()),
                )
                .classes("w-full text-xs text-grey-8")
                .props("dense")
            ):
                if title != item.title:
                    ui.label(item.title).classes("w-full break-words")
                for detail in item.details:
                    ui.label(detail).classes("w-full break-words")
                ui.label(item.event_type).classes("w-full break-all text-grey-7")
                ui.label(item.occurred_at).classes("w-full break-words text-grey-7")
                ui.label(item.event_id).classes("w-full break-all font-mono")

    def _render(self) -> None:
        visible = self._visible(self._items)
        self._visible_count = len(visible)
        self._count_label.set_text(f"{self._visible_count} / {len(self._items)} events")
        self._container.clear()
        self._empty_placeholder = None
        with self._container:
            if not visible:
                self._empty_placeholder = ui.label(
                    "No matching events at the selected levels."
                    if self._items
                    else "Waiting for Journey events."
                ).classes("text-xs text-grey-7 italic")
                return
            for item in visible:
                self._render_item_card(item)
