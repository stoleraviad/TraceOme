"""Review a saved comparison and edit the next proposal without changing the current report."""

from collections.abc import Callable
from typing import Literal

from nicegui import ui
from pydantic import ValidationError

from traceome.domain.comparison import (
    Assertion,
    ComparisonPlan,
    CountAssertion,
    LimitRule,
    MembershipAssertion,
    Minimum,
    RecordRule,
    ReviewedComparison,
    Rule,
)
from traceome.domain.report import ReportRow
from traceome.domain.review_subjects import Gate3Subject
from traceome.interfaces.web.view_models import whole_number
from traceome.workflows.comparison_text import (
    OPERATION_LABELS,
    RULE_LABELS,
    assertion_text,
    comparison_lines,
    rule_text,
)

_TESTS = {key: label[:1].upper() + label[1:] for key, label in RULE_LABELS.items()}
_RELATIONS = {
    "at_least": "At least",
    "below": "Fewer than",
    "equal": "Exactly",
    "different": "Different from",
}

type Proposal = ComparisonPlan | Literal["clear"] | None


def show_comparison(comparison: ReviewedComparison | None, *, unapproved: bool = False) -> None:
    if comparison is None:
        return
    with ui.column().classes("w-full rounded border p-3 gap-2 bg-white").mark("report-comparison"):
        ui.label("Unapproved comparison" if unapproved else "Researcher comparison").classes(
            "font-semibold text-base"
        )
        for label, value in comparison_lines(comparison):
            with ui.row().classes("w-full items-baseline gap-x-3 gap-y-0"):
                ui.label(label).classes("text-xs text-slate-600 w-40")
                ui.label(value).classes("text-sm break-words min-w-0 flex-1")


def _minimum(label: str, value: Minimum) -> Callable[[], Minimum]:
    mode = (
        ui.select(
            {"reviewed": "Reviewed minimum", "set": "Change minimum", "off": "Off"},
            value="set" if isinstance(value, int) else value,
            label=label,
        )
        .props("dense")
        .classes("w-full")
    )
    custom = (
        ui.input(f"{label} minimum", value=str(value) if isinstance(value, int) else "")
        .props("dense inputmode=numeric")
        .classes("w-full")
    )
    custom.bind_visibility_from(mode, "value", value="set")
    return lambda: whole_number(custom.value, label) if mode.value == "set" else mode.value


def _criterion(label: str, initial: Rule | None) -> Callable[[], Rule]:
    criterion = (
        ui.select(_TESTS, label=label, value=initial.test if initial else None)
        .props("dense")
        .classes("w-full")
    )
    limits = initial if isinstance(initial, LimitRule) else None
    with (
        ui.row()
        .classes("w-full gap-4")
        .bind_visibility_from(criterion, "value", lambda x: x in ("passes", "below"))
    ):
        with ui.column().classes("flex-1 gap-1"):
            depth = _minimum("DP", limits.minimum_depth if limits else "reviewed")
        with ui.column().classes("flex-1 gap-1"):
            quality = _minimum("GQ", limits.minimum_genotype_quality if limits else "reviewed")

    def read() -> Rule:
        test = criterion.value
        if test is None:
            raise ValueError(f"Select {label.lower()}.")
        if test in ("passes", "below"):
            return LimitRule(test=test, minimum_depth=depth(), minimum_genotype_quality=quality())
        return RecordRule(test=test)

    return read


def _claim(initial: Assertion | None, options: dict[str, str]) -> Callable[[], Assertion | None]:
    measure = (
        ui.select(
            {"none": "Facts only", "count": "Check a count", "membership": "Check a target"},
            label="Assertion",
            value=initial.measure if initial else "none",
        )
        .props("dense")
        .classes("w-full")
    )
    count = initial if isinstance(initial, CountAssertion) else None
    member = initial if isinstance(initial, MembershipAssertion) else None
    with ui.row().classes("w-full").bind_visibility_from(measure, "value", value="count"):
        relation = (
            ui.select(_RELATIONS, label="Relation", value=count.relation if count else "at_least")
            .props("dense")
            .classes("flex-1")
        )
        number = (
            ui.input("Number of matches", value=str(count.number) if count else "")
            .props("dense inputmode=numeric")
            .classes("flex-1")
        )
    with ui.row().classes("w-full").bind_visibility_from(measure, "value", value="membership"):
        focus = (
            ui.select(
                options, label="Target", with_input=True, value=member.target_id if member else None
            )
            .props("dense")
            .classes("flex-1")
        )
        expected = (
            ui.select(
                {"yes": "Matches", "no": "Does not match"},
                label="Expected membership",
                value="no" if member and not member.expected else "yes",
            )
            .props("dense")
            .classes("flex-1")
        )

    def read() -> Assertion | None:
        if measure.value == "count":
            return CountAssertion(
                measure="count",
                relation=relation.value,
                number=whole_number(number.value, "the match count"),
            )
        if measure.value == "membership":
            return MembershipAssertion(
                measure="membership",
                target_id=str(focus.value or "").strip().upper(),
                expected=expected.value == "yes",
            )
        return None

    return read


def edit_comparison(
    subject: Gate3Subject,
    included: Callable[[], tuple[ReportRow, ...]],
    *,
    scope_controls: tuple[ui.select, ...] = (),
) -> Callable[[], Proposal]:
    current, thresholds = subject.preferences.comparison, subject.thresholds
    options = {row.target_id: row.description for row in subject.items}
    initial = current.plan if current else None
    if current and not current.result and current.plan.explicit_ids:
        try:
            if current.plan.bind(included()) != current.plan:
                initial = None
        except ValueError:
            initial = None
    actions = {
        "keep": "Keep current comparison" if current else "No comparison",
        "edit": "Edit comparison" if current else "Add comparison",
    }
    if current:
        actions["clear"] = "Remove comparison"
    mode = (
        ui.select(actions, value="keep", label="Comparison in the next draft")
        .classes("w-full")
        .props("dense")
        .mark("comparison-action")
    )
    with (
        ui.column()
        .classes("w-full gap-3 p-3 border rounded")
        .bind_visibility_from(mode, "value", value="edit")
    ) as fields:
        ui.label(
            "The next draft will calculate this rule on the saved file evidence. You can check the result before approval."
        ).classes("text-sm")
        if current and initial is None:
            ui.label(
                "The previous selection is unavailable or changed. Start a new question and reselect the current items."
            ).classes("text-amber-10")
        question = (
            ui.input("Comparison question", value=initial.question if initial else "")
            .props("dense maxlength=600")
            .classes("w-full")
        )
        specific = initial.target_ids if initial and initial.target_ids != "all" else ()
        scope = (
            ui.select(
                {"all": "All included targets", "subset": "Specific target IDs"},
                value="subset" if specific else "all",
                label="Compare",
            )
            .classes("w-full")
            .props("dense")
        )
        ids = (
            ui.select(
                options,
                label="Selected targets",
                with_input=True,
                multiple=True,
                clearable=True,
                value=list(specific),
            )
            .props("dense use-chips")
            .classes("w-full")
        )
        ids.bind_visibility_from(scope, "value", value="subset")
        if thresholds:
            ui.label(
                f"Reviewed minima · DP {thresholds.minimum_depth} · GQ {thresholds.minimum_genotype_quality}. File GT includes calls below these limits."
            ).classes("text-xs text-slate-600")
        first = _criterion("First rule", initial.left if initial else None)
        operation = (
            ui.select(
                OPERATION_LABELS,
                label="Combine rules",
                value=initial.operation if initial else "only",
            )
            .props("dense")
            .classes("w-full")
        )
        with (
            ui.column()
            .classes("w-full")
            .bind_visibility_from(operation, "value", lambda value: value != "only")
        ):
            second = _criterion("Second rule", initial.right if initial else None)
        assertion = _claim(initial.assertion if initial else None, options)

        def read() -> Proposal:
            if mode.value == "keep":
                return None
            if mode.value == "clear":
                return "clear"
            if not str(question.value or "").strip():
                raise ValueError("Enter the question this comparison should answer.")
            selected = tuple(ids.value or ())
            if scope.value == "subset" and not selected:
                raise ValueError("Enter at least one target ID for this comparison.")
            try:
                plan = ComparisonPlan(
                    question=str(question.value).strip(),
                    target_ids="all" if scope.value == "all" else selected,
                    left=first(),
                    operation=operation.value,
                    right=None if operation.value == "only" else second(),
                    assertion=assertion(),
                )
            except ValidationError as exc:
                raise ValueError(exc.errors()[0]["msg"]) from exc
            return plan.bind(included())

        if thresholds:

            def preview() -> None:
                try:
                    proposal = read()
                    if isinstance(proposal, ComparisonPlan):
                        count = (
                            len(included())
                            if proposal.target_ids == "all"
                            else len(proposal.target_ids)
                        )
                        scope = (
                            ", ".join(c.description for c in proposal.claims)
                            if proposal.target_ids != "all"
                            else "All included"
                        )
                        summary.set_text(
                            f"{count} targets · {scope} · {rule_text(proposal, thresholds)} · {assertion_text(proposal)}"
                        )
                except ValueError as exc:
                    summary.set_text(str(exc))

            ui.button("Check proposed rule", on_click=preview).props("outline dense no-caps").mark(
                "comparison-preview"
            )
            summary = ui.label().classes("text-sm font-medium").mark("comparison-summary")
            for control in (mode, *scope_controls, *fields.descendants()):
                if isinstance(control, (ui.input, ui.select)):
                    control.on_value_change(lambda: summary.set_text(""))
    return read
