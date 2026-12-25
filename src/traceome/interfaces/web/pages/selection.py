"""Small pages of requested targets and reviewed items, keyed by their original claim."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from traceome.domain.item_trace import ItemTrace, TracedItem, TraceQuestion
from traceome.domain.observations import ObservedTargetRow
from traceome.domain.publication import finding_label
from traceome.domain.review_subjects import Gate1Subject
from traceome.interfaces.web.client import ApiError
from traceome.interfaces.web.pages.stages import Selection

_PAGE = 12


@dataclass(frozen=True)
class Window[T]:
    rows: list[T]
    matched: int
    start: int
    previous: int | None
    following: int | None


def _window[T](rows: list[T], start: int) -> Window[T]:
    offset = min(start, max(0, (len(rows) - 1) // _PAGE * _PAGE))
    return Window(
        rows[offset : offset + _PAGE],
        len(rows),
        offset,
        max(0, offset - _PAGE) if offset else None,
        offset + _PAGE if offset + _PAGE < len(rows) else None,
    )


@dataclass(frozen=True)
class Proposed:
    label: str
    source: str
    named: bool | None
    quote: str | None
    event_id: str | None
    proposed_site: str | None
    claim_id: str | None


def proposed_items(proposal: Gate1Subject, selection: Selection) -> Window[Proposed]:
    scope = proposal.scope
    extra = set(scope.additional) if scope else set()
    rows: list[Proposed] = []
    for index, label in enumerate(proposal.target_labels):
        target = proposal.targets[index] if index < len(proposal.targets) else None
        source, event_id, quote = "Unrecorded", None, None
        if target and target.label == label:
            amended = target.hint_origin == "gate1_amendment"
            source = (
                "Amendment"
                if amended
                else {
                    "researcher_hint": "Researcher",
                    "paper_quote": "Paper",
                    "database": "Database",
                }[target.source]
            )
            quote = target.source_excerpt
            event_id = target.quote_source_event_id
            if not event_id and scope and target.hint_origin:
                event_id = scope.last_selection_event_id if amended else scope.request_event_id
        site = target.proposed_site if target else None
        claim_id = target.claim_id if target else None
        if (
            selection.find.strip().casefold()
            in " ".join((label, source, quote or "", site or "", claim_id or "")).casefold()
        ):
            rows.append(
                Proposed(
                    label,
                    source,
                    label not in extra if scope else None,
                    quote,
                    event_id,
                    site,
                    claim_id,
                )
            )
    return _window(rows, selection.start)


def row_number(target_id: str) -> str:
    number = target_id.removeprefix("T-")
    return str(int(number)) if target_id.startswith("T-") and number.isdecimal() else target_id


@dataclass(frozen=True)
class Entry:
    item: TracedItem
    first: ObservedTargetRow | None
    latest: ObservedTargetRow | None
    removed_by: str | None
    questions: tuple[TraceQuestion, ...]

    @property
    def moved(self) -> bool:
        return (
            self.first is not None
            and self.item.current_target_id is not None
            and self.first.target_id != self.item.current_target_id
        )

    @property
    def title(self) -> str:
        if self.item.current_target_id is None:
            return "Removed"
        if self.item.excluded_from_report:
            return "Excluded"
        if not self.item.included_at_gate1:
            return "Added"
        if self.moved and self.first is not None:
            return f"Row {row_number(self.first.target_id)} → {row_number(self.item.current_target_id)}"
        return f"Row {row_number(self.item.current_target_id)}"

    def matches(self, phrase: str, approved: bool) -> bool:
        row = self.first if approved else self.latest
        words = [self.item.card.stated.label, self.item.card.claim_id, self.title]
        if row:
            words.extend((finding_label(row.key), finding_label(row.verdict), row.target_id))
        return phrase in " ".join(words).casefold()


def investigation(trace: ItemTrace, selection: Selection) -> dict[str, Any]:
    questions: dict[str, list[TraceQuestion]] = defaultdict(list)
    for question in trace.question_history.questions:
        questions[question.asked.claim_id].append(question)
    removals = {
        change.claim_id: review.receipt.decision_event_id
        for review in trace.reviews
        if review.receipt
        for change in review.changes
    }
    all_items: list[Entry] = []
    for item in trace.items:
        appearances = item.appearances
        first = appearances[0].observation if appearances else None
        last = appearances[-1].observation if appearances else None
        claim = item.card.claim_id
        all_items.append(Entry(item, first, last, removals.get(claim), tuple(questions[claim])))
    removed = [e for e in all_items if e.item.current_target_id is None]
    excluded = [e for e in all_items if e.item.excluded_from_report]
    moved = [e for e in all_items if e.moved]
    omitted = removed + excluded
    current = [e for e in all_items if e.item.current_target_id is not None]
    approved = [e for e in all_items if e.item.included_at_gate1]
    changes = omitted + [
        e for e in current if not e.item.excluded_from_report and not e.item.included_at_gate1
    ]
    tabs = {"changes": changes, "approved": approved, "current": current, "renumbered": moved}
    tab = selection.tab or ("changes" if changes else "current")
    if selection.item:
        selected = [e for e in all_items if e.item.card.claim_id == selection.item]
        if not selected:
            raise ApiError(404, "item_missing", "Unknown item in this edition.")
    else:
        phrase = selection.find.strip().casefold()
        selected = [e for e in tabs[tab] if not phrase or e.matches(phrase, tab == "approved")]
    return {
        "trace": trace,
        "counts": {key: len(items) for key, items in tabs.items()},
        "tab": tab,
        "revised": len(trace.revisions) > 1 or bool(changes or moved),
        "moved": moved[0] if moved and not selection.item else None,
        "removed": len(removed),
        "excluded": len(excluded),
        "window": _window(selected, selection.start),
    }
