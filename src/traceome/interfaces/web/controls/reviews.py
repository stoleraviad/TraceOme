"""Edit, confirm and submit decisions against the displayed review request."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from nicegui import background_tasks, ui
from nicegui.events import ValueChangeEventArguments
from pydantic import JsonValue, TypeAdapter, ValidationError

from traceome.domain.activity import agent_note_line
from traceome.domain.publication import finding_label
from traceome.domain.request_scope import coverage_warnings
from traceome.domain.review_subjects import Gate1Subject, Gate2Subject, Gate3Subject
from traceome.domain.vocab import GpuCapacity, ReviewAction
from traceome.interfaces.api.models import ReviewDecisionBody
from traceome.interfaces.commands import PendingReviewView, RunStatusView
from traceome.interfaces.gate_options import (
    GPU_CAPACITY_LABELS,
    Stage2Choice,
    gate1_option_amendment,
    gate1_options,
)
from traceome.interfaces.web.client import ControlPlaneClient
from traceome.interfaces.web.controls.actions import Inspector, run_ui_action
from traceome.interfaces.web.controls.comparison import show_comparison
from traceome.interfaces.web.controls.item_trace import trace_button
from traceome.interfaces.web.controls.report_entries import entries_link
from traceome.interfaces.web.controls.report_preferences import edit_preferences, show_preferences
from traceome.interfaces.web.controls.report_sections import (
    show_boundary,
    show_document,
    show_explanation,
    show_findings,
    show_source_values,
)
from traceome.interfaces.web.controls.request_scope import show_request_scope
from traceome.interfaces.web.controls.steering import question_editor, show_consultation
from traceome.interfaces.web.view_models import (
    build_gate1_amendment,
    build_gate2_amendment,
    format_entry_alleles,
    format_locus_metrics,
    parse_agent_pause_subject,
    parse_amendment_validation_subject,
    parse_gate1_subject,
    parse_gate2_subject,
    parse_gate3_subject,
    replacement_lines,
)

OnSubmitDecision = Callable[[ReviewDecisionBody], Awaitable[None]]

_GPU_CAPACITY_ADAPTER: TypeAdapter[GpuCapacity] = TypeAdapter(GpuCapacity)

_ACTION_LABELS: dict[ReviewAction, str] = {
    "approve": "Approve",
    "amend": "Submit Amendment",
    "replan": "Replan",
    "reject": "Reject",
    "continue": "Continue Agent",
    "retry": "Retry",
    "abort": "Abort Run",
}

_ACTION_COLORS: dict[ReviewAction, str] = {
    "approve": "primary",
    "continue": "primary",
    "amend": "amber-9",
    "replan": "secondary",
    "retry": "secondary",
    "reject": "orange-9",
    "abort": "negative",
}


def _render_agent_notes(review: PendingReviewView) -> None:
    """ADR 0007: render AgentNotes visually separated and explicitly labelled as agent notes."""
    if not review.agent_notes:
        return
    with (
        ui.card()
        .classes("w-full p-3 bg-indigo-50 border border-indigo-200 shadow-none")
        .mark("agent-notes-block")
    ):
        ui.label("Agent Notes (model prose — not code facts)").classes(
            "text-xs font-bold text-indigo-9"
        )
        for note in review.agent_notes:
            ui.label(agent_note_line(note.role, note.text)).classes("text-xs text-grey-9 mt-1")
            show_source_values(note.references)


@dataclass(slots=True)
class ReviewDraft:
    """Keep unsent input attached to the question it answers across status refreshes."""

    request_id: str
    read: Callable[[], dict[str, JsonValue]] | None
    reason: Callable[[], str | None]
    notice: ui.label
    buttons: dict[ReviewAction, ui.button] = field(default_factory=dict)
    locked: bool = False
    sending: bool = False
    verified: bool = True

    def contents(self) -> tuple[str | None, dict[str, JsonValue]] | None:
        """An invalid edit cannot be acknowledged as submitted."""
        try:
            return self.reason(), self.changes()
        except ValueError:
            return None

    def dirty(self) -> bool:
        return self.contents() != (None, {})

    def changes(self) -> dict[str, JsonValue]:
        return self.read() if self.read else {}

    def check_empty(self) -> None:
        if self.changes():
            raise ValueError(
                "You have unsent changes. Submit Amendment or discard the edits first."
            )

    def refresh(self, request_id: str | None, active: bool) -> None:
        superseded = self.request_id != request_id
        self.locked = active or superseded
        self.notice.set_text(
            "The review has changed. Copy any unsent edits before discarding them to see the latest decision."
            if superseded
            else "Run is currently advancing — decision buttons are locked."
            if active
            else ""
        )
        self.update_buttons()

    def update_buttons(self) -> None:
        for action, button in self.buttons.items():
            if not button.is_deleted:
                button.set_enabled(
                    not self.locked and not self.sending and (action != "approve" or self.verified)
                )


def render_review_card(
    status: RunStatusView,
    *,
    client: ControlPlaneClient,
    inspector: Inspector,
    active: bool,
    decided_by: Callable[[], str],
    on_submit: OnSubmitDecision,
    on_error: Callable[[str], None],
    on_discard: Callable[[], None],
) -> ReviewDraft:
    """Bind the editor, options and decision buttons to the same pending review."""
    run_id, review = status.run_id, status.pending_review
    assert review is not None
    kind_title = {
        "gate1": "Gate 1 · Execution Plan Review",
        "gate2": "Gate 2 · Investigation Review",
        "gate3": "Gate 3 · Report Publication Review",
        "agent_work": "Agent Pause · Researcher Input Needed",
        "execution": "Stage 2 · Execution Review",
        "amendment_validation": "Amendment Validation · Fix Required",
        "fault": "Fault Review",
    }.get(review.kind, f"Review ({review.kind})")

    with (
        ui.card()
        .classes("w-full p-4 border-l-4 border-amber-600 shadow-sm")
        .mark(f"review-card-{review.kind}") as card
    ):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(kind_title).classes("text-h6 font-bold text-amber-10")
            ui.badge(f"stage: {review.stage}", color="amber-8")

        ui.label(review.reason).classes("text-body2 font-medium mt-1")
        if review.kind != "gate3":
            _render_agent_notes(review)
        plan = parse_gate1_subject(review) if review.kind == "gate1" else None
        findings = parse_gate2_subject(review) if review.kind == "gate2" else None
        report = parse_gate3_subject(review) if review.kind == "gate3" else None
        if findings or report or (review.kind == "agent_work" and review.stage == "investigation"):
            if findings and findings.historical_draft_event_id:
                ui.label(
                    "Astra’s earlier notes refer to the previous table. Open the history to read them in context."
                ).classes("text-sm text-indigo-9")
            with ui.row().classes("w-full gap-2 flex-wrap"):
                if report:
                    entries_link(run_id, review.request_event_id, report.basis_digest)
                trace_button(client, run_id, review.request_event_id, inspector=inspector)

        payload_getter: Callable[[], dict[str, JsonValue]] | None = None

        editable = not active and "amend" in review.legal_actions
        if plan:
            _render_gate1_body(plan)
            if editable:
                payload_getter = _render_gate1_amendment_editor(g1=plan)
        elif findings:
            _render_gate2_body(findings)
            if editable:
                payload_getter = _render_gate2_amendment_editor(review, g2=findings)
        elif report:

            def verified() -> None:
                draft.verified = True
                draft.update_buttons()

            _render_gate3_body(report, run_id=run_id, client=client, on_verified=verified)
            if editable:
                payload_getter = edit_preferences(report)
        else:
            if review.kind == "agent_work":
                _render_agent_work_body(review)
            elif review.kind == "amendment_validation":
                _render_validation_errors(review)
            else:
                _render_generic_subject(review)
            if editable:
                payload_getter = _render_amendment_editor_for_stage(
                    review, status, expanded=review.kind == "amendment_validation"
                )

        ui.separator().classes("my-2")
        reason_placeholder = (
            "Answer the agent's question or provide instructions..."
            if review.kind == "agent_work"
            else "Optional note or rationale for your decision..."
        )
        if review.kind == "gate2":
            ui.label(
                "Decision notes stay on the record. Use Reconsider an item for a new question."
            ).classes("text-xs text-slate-600")
        reason_input = (
            ui.textarea("Your words / decision note", placeholder=reason_placeholder)
            .classes("w-full")
            .props("dense rows=2")
            .mark("review-reason-input")
        )
        reason_input.set_enabled(not active)

        def _reason() -> str | None:
            return str(reason_input.value or "").strip() or None

        draft = ReviewDraft(
            review.request_event_id,
            payload_getter,
            _reason,
            ui.label().classes("text-sm text-amber-10"),
            verified=review.kind != "gate3",
        )

        async def submit(body: ReviewDecisionBody) -> None:
            if (
                card.is_deleted
                or draft.sending
                or draft.locked
                or (body.action == "approve" and not draft.verified)
            ):
                return
            draft.sending = True
            draft.update_buttons()
            card.props("inert")
            try:
                await on_submit(body)
            finally:
                if not card.is_deleted:
                    card.props(remove="inert")
                draft.sending = False
                draft.update_buttons()

        if plan and "amend" in review.legal_actions:
            _render_gate1_options(
                plan,
                request_event_id=review.request_event_id,
                active=active,
                reason=_reason,
                decided_by=decided_by,
                on_submit=submit,
                check_empty=draft.check_empty,
                on_error=on_error,
            )

        if not active:
            ui.button("Discard unsent edits and note", on_click=on_discard).props(
                "flat dense no-caps"
            ).mark("discard-amendment")

        with ui.row().classes("w-full gap-2 flex-wrap mt-3"):
            for action in review.legal_actions:
                label = _ACTION_LABELS.get(action, action.title())
                color = _ACTION_COLORS.get(action, "primary")
                consequence = review.consequences.get(action, "")

                async def _click(act: ReviewAction = action) -> None:
                    payload: dict[str, JsonValue] = {}
                    try:
                        if act == "amend":
                            payload = draft.changes()
                            if not payload:
                                raise ValueError(
                                    "Fill at least one amendment field before submitting an amend."
                                )
                        else:
                            draft.check_empty()
                    except ValueError as exc:
                        on_error(str(exc))
                        return
                    try:
                        body = ReviewDecisionBody(
                            request_event_id=review.request_event_id,
                            action=act,
                            payload=payload,
                            reason=_reason(),
                            decided_by=decided_by() or None,
                        )
                    except ValidationError as exc:
                        on_error(f"Invalid review decision: {exc}")
                        return
                    await submit(body)

                btn = (
                    ui.button(label, on_click=_click)
                    .props(f"color={color} unelevated")
                    .mark(f"btn-action-{action}")
                )
                draft.buttons[action] = btn
                if consequence:
                    btn.tooltip(consequence)
        draft.refresh(review.request_event_id, active)
        return draft


def _render_gate1_options(
    g1: Gate1Subject,
    *,
    request_event_id: str,
    active: bool,
    reason: Callable[[], str | None],
    decided_by: Callable[[], str],
    on_submit: OnSubmitDecision,
    check_empty: Callable[[], None],
    on_error: Callable[[str], None],
) -> None:
    """Keep each toggle on the current estimate until its amendment succeeds."""
    options = gate1_options(g1)

    async def _choose(
        toggle: ui.toggle,
        current: str | None,
        *,
        gpu_capacity: GpuCapacity | None = None,
        stage2: Stage2Choice | None = None,
        index_route: str | None = None,
    ) -> None:
        async def _submit() -> None:
            amendment = gate1_option_amendment(
                g1, gpu_capacity=gpu_capacity, stage2=stage2, index_route=index_route
            )
            await on_submit(
                ReviewDecisionBody(
                    request_event_id=request_event_id,
                    action="amend",
                    payload=amendment.as_payload(),
                    reason=reason(),
                    decided_by=decided_by() or None,
                )
            )

        try:
            check_empty()
        except ValueError as exc:
            on_error(str(exc))
        else:
            await run_ui_action(
                _submit, on_error=on_error, error_prefix="Gate 1 option not submitted"
            )
        if not toggle.is_deleted:
            toggle.set_value(current)

    async def _stage2_changed(event: ValueChangeEventArguments) -> None:
        if event.value != options.stage2 and isinstance(event.sender, ui.toggle):
            choice: Stage2Choice = "reuse" if event.value == "reuse" else "full"
            await _choose(event.sender, options.stage2, stage2=choice)

    async def _gpu_changed(event: ValueChangeEventArguments) -> None:
        if event.value != options.gpu_capacity and isinstance(event.sender, ui.toggle):
            capacity = _GPU_CAPACITY_ADAPTER.validate_python(event.value)
            await _choose(event.sender, options.gpu_capacity, gpu_capacity=capacity)

    current_route = g1.index_source.kind if options.stage2 == "full" and g1.index_source else None

    async def _index_changed(event: ValueChangeEventArguments) -> None:
        if event.value in options.index_alternatives and isinstance(event.sender, ui.toggle):
            await _choose(event.sender, current_route, index_route=event.value)

    rates = {rate.capacity: rate.usd_cents_per_hour for rate in options.gpu_rates}
    with ui.card().classes("w-full p-3 bg-blue-grey-1 shadow-none mt-2").mark("gate1-options"):
        if options.reuse_offer is not None:
            ui.label("Stage 2 outputs").classes("text-xs font-bold text-grey-8")
            stage2 = ui.toggle(
                {
                    "reuse": f"Reuse earlier run {options.reuse_offer.label if options.reuse_offer.bioneb else options.reuse_offer.run_id[:8]} ($0 GPU)",
                    "full": "Full GPU run",
                },
                value=options.stage2,
                on_change=_stage2_changed,
            ).mark("gate1-stage2-toggle")
            stage2.set_enabled(not active)
        if options.index_alternatives:
            ui.label("Reference for a full GPU run").classes("text-xs font-bold text-grey-8")
            labels = {"prepared": "Prepared S3", "galaxy": "Galaxy pull", "build": "CPU build"}
            ui.toggle(
                {r: labels[r] for r in g1.index_routes},
                value=current_route,
                on_change=_index_changed,
            ).mark("gate1-index-toggle").set_enabled(not active)
        ui.label("GPU capacity").classes("text-xs font-bold text-grey-8")
        gpu = ui.toggle(
            {
                capacity: f"{label} ${rates[capacity] / 100:.2f}/h" if capacity in rates else label
                for capacity, label in GPU_CAPACITY_LABELS.items()
            },
            value=options.gpu_capacity,
            on_change=_gpu_changed,
        ).mark("gate1-gpu-toggle")
        gpu.set_enabled(options.gpu_enabled and not active)
        gpu.tooltip(
            (
                "Recalculate while keeping other execution choices."
                if g1.execution_edit == "merge"
                else "This older review replaces previous disk and timeout edits."
            )
            if options.gpu_enabled
            else "No GPU job runs while reusing verified Stage 2 outputs."
        )
        ui.label(f"Stage 2 path: {options.stage2_path}").classes("text-xs text-grey-8").mark(
            "gate1-stage2-path"
        )


def _render_amendment_editor_for_stage(
    review: PendingReviewView, status: RunStatusView, *, expanded: bool = False
) -> Callable[[], dict[str, JsonValue]]:
    """Route ``amendment_validation`` / amend-capable reviews to the matching typed editor."""
    if review.stage == "planning":
        return _render_gate1_amendment_editor(expanded=expanded)
    if review.stage == "investigation":
        return _render_gate2_amendment_editor(review, expanded=expanded)
    if review.stage == "reporting":
        for entry in reversed(status.milestones.reviews.requests):
            if entry.request.kind == "gate3":
                return edit_preferences(
                    Gate3Subject.model_validate(entry.request.subject), expanded=expanded
                )
    return _render_json_amendment_editor(review, expanded=expanded)


def _render_validation_errors(review: PendingReviewView) -> None:
    subject = parse_amendment_validation_subject(review)
    if not subject.field_errors:
        return
    with ui.card().classes("w-full p-3 bg-red-50 border border-red-300 shadow-none mt-2"):
        ui.label("Rejected Amendment Field Errors").classes("text-xs font-bold text-red-10")
        for err in subject.field_errors:
            ui.label(f"• {err.field}: {err.message or 'invalid value'}").classes(
                "text-xs text-red-9"
            )


def _render_json_amendment_editor(
    review: PendingReviewView, *, expanded: bool = False
) -> Callable[[], dict[str, JsonValue]]:
    fields_hint = ", ".join(review.amendable_fields) or "amendment JSON object"
    with ui.expansion("Amend Payload (JSON)", icon="edit", value=expanded).classes(
        "w-full mt-2 border rounded"
    ):
        ui.label(f"Amendable fields: {fields_hint}").classes("text-xs text-grey-7")
        raw_in = (
            ui.textarea("Amendment JSON object", placeholder='{"field": "value"}')
            .classes("w-full")
            .props("dense rows=3")
            .mark("amend-json-input")
        )

    def _build() -> dict[str, JsonValue]:
        text = str(raw_in.value or "").strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid amendment JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Amendment JSON must be an object")
        return parsed

    return _build


def _render_gate1_body(g1: Gate1Subject) -> None:
    with ui.column().classes("w-full gap-2 mt-2"):
        show_request_scope(g1)
        if g1.review_checkpoint:
            ui.label("Your checkpoint before reporting").classes(
                "text-xs font-semibold text-teal-9"
            )
            ui.label(g1.review_checkpoint).classes("text-sm whitespace-pre-wrap").mark(
                "gate1-checkpoint"
            )
        with ui.row().classes("gap-2 flex-wrap"):
            ui.badge(f"Reference: {g1.reference_genome}", color="teal-8")
            if g1.assembly_name:
                ui.badge(g1.assembly_name, color="grey-7")
            ui.badge(f"Estimate: {g1.cost_display}", color="blue-8")
            if g1.reuses_stage2_outputs:
                ui.badge("Reuses Stage 2 Outputs ($0 GPU)", color="green-8")
            if g1.reuse_source is not None:
                ui.badge(f"From run {g1.reuse_source.run_id}", color="green-6").mark(
                    "gate1-reuse-source"
                )
        if g1.reuse_source is not None:
            ui.label(
                f"Reuses receipt {g1.reuse_source.receipt_key} "
                f"(worker image {g1.reuse_source.image})"
            ).classes("text-xs text-green-9").mark("gate1-reuse-receipt")
        cost = g1.cost_estimate
        if cost.gpu_rates:
            with ui.row().classes("gap-2 flex-wrap").mark("gate1-gpu-rates"):
                for rate in cost.gpu_rates:
                    chosen = rate.capacity == g1.parameters.gpu_capacity
                    label = "Spot" if rate.capacity == "preemptible" else "On-demand"
                    pulled = (
                        f" · pulled {rate.pulled_at}" if rate.pulled_at else f" · {rate.source}"
                    )
                    ui.badge(
                        f"{label} GPU ${rate.usd_cents_per_hour / 100:.2f}/h{pulled}",
                        color="indigo-8" if chosen else "grey-6",
                    )
        if cost.price_problem:
            ui.label(cost.price_problem).classes("text-xs text-orange-9")
        if cost.note:
            ui.label(cost.note).classes("text-[11px] italic text-grey-7").mark("gate1-cost-note")
        ui.label(f"Projected work: {g1.projected_work}").classes("text-xs font-medium")
        if g1.replanned:
            ui.label(f"Replanned: {', '.join(g1.replanned)}").classes("text-xs text-orange-9")


def _render_gate1_amendment_editor(
    *, g1: Gate1Subject | None = None, expanded: bool = False
) -> Callable[[], dict[str, JsonValue]]:
    params = g1.parameters if g1 else None
    with ui.expansion("Amend Gate 1 Plan", icon="edit", value=expanded).classes(
        "w-full mt-2 border rounded"
    ):
        ref_in = (
            ui.input(
                "Reference Genome (accession or assembly name)",
                placeholder=g1.reference_genome if g1 else "",
            )
            .classes("w-full")
            .props("dense")
            .mark("gate1-ref-input")
        )
        targets_in = (
            ui.textarea(
                "Replace Targets (one per line)",
                placeholder="\n".join(g1.target_labels) if g1 else "",
            )
            .classes("w-full")
            .props("dense rows=2")
            .mark("gate1-targets")
        )
        if g1 and g1.scope.named and (g1.scope.additional or g1.scope.unmatched):
            original_targets = "\n".join(g1.scope.named)
            ui.button(
                "Fill with originally named items",
                on_click=lambda: targets_in.set_value(original_targets),
            ).props("flat dense no-caps").mark("gate1-original-names")
            ui.label(
                "This fills the editor. Submit an amendment to see the revised proposal."
            ).classes("text-xs text-grey-7")
        reset = (
            ui.checkbox(
                "Reset execution options to the initial settings before applying these edits"
            )
            .props("dense")
            .mark("gate1-reset-options")
        )
        with ui.row().classes("w-full gap-2"):
            h100_disk_in = (
                ui.number(
                    "H100 Disk (GiB >= 50)",
                    min=50,
                    step=50,
                    placeholder=str(params.h100_disk_gib) if params else "",
                )
                .classes("flex-1")
                .props("dense")
                .mark("gate1-h100-disk-input")
            )
            cpu_disk_in = (
                ui.number(
                    "CPU Disk (GiB >= 50)",
                    min=50,
                    step=50,
                    placeholder=str(params.cpu_disk_gib) if params else "",
                )
                .classes("flex-1")
                .props("dense")
            )
        with ui.row().classes("w-full gap-2"):
            gpu_timeout_in = (
                ui.number(
                    "GPU Timeout (s, 300-604800)",
                    min=300,
                    max=604800,
                    step=300,
                    placeholder=str(params.gpu_timeout_seconds or "Disabled") if params else "",
                )
                .classes("flex-1")
                .props("dense")
            )
            cpu_timeout_in = (
                ui.number(
                    "CPU Timeout (s, 300-604800)",
                    min=300,
                    max=604800,
                    step=300,
                    placeholder=str(params.cpu_timeout_seconds or "Disabled") if params else "",
                )
                .classes("flex-1")
                .props("dense")
            )
        capacity_in = (
            ui.select(
                {"": "GPU capacity: keep", **GPU_CAPACITY_LABELS},
                value="",
                label=f"GPU Capacity (now {params.gpu_capacity})" if params else "GPU Capacity",
            )
            .classes("w-full")
            .props("dense")
            .mark("gate1-capacity-input")
        )
        drop_papers_cb = ui.checkbox("Drop all attached papers (paper_artifacts = [])").props(
            "dense"
        )

    def _collect() -> dict[str, JsonValue]:
        cap = str(capacity_in.value or "")
        return build_gate1_amendment(
            reference_genome=str(ref_in.value or ""),
            targets_text=str(targets_in.value or ""),
            h100_disk_gib=h100_disk_in.value,
            cpu_disk_gib=cpu_disk_in.value,
            gpu_timeout_seconds=gpu_timeout_in.value,
            cpu_timeout_seconds=cpu_timeout_in.value,
            gpu_capacity=_GPU_CAPACITY_ADAPTER.validate_python(cap) if cap else None,
            drop_papers=bool(drop_papers_cb.value),
            reset_execution_choices=bool(reset.value),
        )

    return _collect


def _render_gate2_body(g2: Gate2Subject) -> None:
    with ui.column().classes("w-full gap-2 mt-2"):
        if g2.initiators:
            labels = {
                "researcher": "You requested review",
                "agent": "Astra raised a question",
                "policy": "Review rule",
            }
            with ui.row().classes("gap-2 flex-wrap"):
                for initiator in g2.initiators:
                    ui.badge(labels[initiator], color="teal-8")
        if g2.review_checkpoint:
            ui.label(g2.review_checkpoint).classes("text-sm font-medium whitespace-pre-wrap").mark(
                "gate2-checkpoint"
            )
        for reason in g2.policy_reasons:
            ui.label(reason).classes("text-xs text-grey-8")
        for consultation in g2.consultations:
            show_consultation(consultation)
        if g2.earlier_questions:
            ui.label(
                f"Earlier questions on {g2.earlier_questions} remaining item(s) are in item history."
            ).classes("text-sm text-slate-800")
        if g2.table_summary.status_counts:
            with ui.row().classes("gap-2 flex-wrap"):
                for status_key, count in sorted(g2.table_summary.status_counts.items()):
                    ui.badge(f"{finding_label(status_key)} · {count}", color="blue-grey-7")
        show_findings(g2.findings, g2.investigation_summary, comparisons=g2.comparisons)
        if g2.ambiguous_finding_rows:
            with ui.card().classes("w-full p-2 bg-amber-50 border border-amber-300 shadow-none"):
                ui.label("Ambiguous Findings (multi-ALT record — shown, never chosen)").classes(
                    "text-xs font-bold text-amber-10"
                )
                for row in g2.ambiguous_finding_rows:
                    alleles = format_entry_alleles(row)
                    metrics = format_locus_metrics(row)
                    ui.label(f"• {row.label} ({row.target_id}) · {alleles} · {metrics}").classes(
                        "text-xs text-grey-9"
                    )
        elif g2.ambiguous_finding_targets:
            ui.label(
                f"Ambiguous findings (multi-ALT record): {', '.join(g2.ambiguous_finding_targets)}"
            ).classes("text-xs text-amber-10 font-medium")
        if g2.flagged_targets:
            ui.label(f"Flagged targets: {', '.join(g2.flagged_targets)}").classes(
                "text-xs text-orange-9"
            )
        if g2.allele_anomaly_targets:
            ui.label(f"Allele anomalies: {', '.join(g2.allele_anomaly_targets)}").classes(
                "text-xs text-deep-orange-9"
            )
        if g2.no_coverage_targets:
            ui.label(f"No usable call · {', '.join(g2.no_coverage_targets)}").classes(
                "text-xs text-grey-8"
            )
        for group in g2.unverified_groups:
            diff_text = ", ".join(group.differences) if group.differences else "none"
            with ui.card().classes("w-full p-2 bg-red-50 border border-red-200 shadow-none"):
                ui.label(f"Unverified · {group.verdict} ({diff_text})").classes(
                    "text-xs font-bold text-red-9"
                )
                for member in group.targets:
                    note = f" — {member.note}" if member.note else ""
                    ui.label(f"• {member.label} ({member.target_id}){note}").classes(
                        "text-[11px] text-grey-9"
                    )


def _render_gate2_amendment_editor(
    review: PendingReviewView, *, g2: Gate2Subject | None = None, expanded: bool = False
) -> Callable[[], dict[str, JsonValue]]:
    questions = (
        question_editor(g2.items if g2 else ()) if "reconsider" in review.amendable_fields else None
    )
    with ui.expansion("Amend Gate 2 Investigation", icon="tune", value=expanded).classes(
        "w-full mt-2 border rounded"
    ):
        with ui.row().classes("gap-4 flex-wrap"):
            drop_all_cb = ui.checkbox("Drop all unresolved (drop_all_unresolved)").props("dense")
            retry_all_cb = ui.checkbox("Retry all unresolved (retry_targets=True)").props("dense")
        drop_targets_in = (
            ui.input(
                "Drop specific target IDs / labels (comma-separated)",
                placeholder=", ".join(g2.all_target_ids[:3]) if g2 else "",
            )
            .classes("w-full")
            .props("dense")
        )
        retry_targets_in = (
            ui.input("Retry specific target IDs / labels (comma-separated)")
            .classes("w-full")
            .props("dense")
        )
        replace_in = (
            ui.textarea(
                "Replace targets (one per line: target_id=new_hint)",
                placeholder="t1=rs4149056",
            )
            .mark("replacements")
            .classes("w-full")
            .props("dense rows=2")
        )
        add_hints_in = (
            ui.textarea("Add new target hints (one per line)")
            .classes("w-full")
            .props("dense rows=2")
        )
        with ui.row().classes("w-full gap-2"):
            dp_in = (
                ui.number("Minimum Depth (DP >= 1)", min=1, step=1)
                .mark("minimum-depth")
                .classes("flex-1")
                .props("dense")
            )
            gq_in = (
                ui.number("Minimum GQ (GQ >= 1)", min=1, step=1)
                .mark("minimum-quality")
                .classes("flex-1")
                .props("dense")
            )

    def _build() -> dict[str, JsonValue]:
        drops = [x.strip() for x in str(drop_targets_in.value or "").split(",") if x.strip()]
        retries = [x.strip() for x in str(retry_targets_in.value or "").split(",") if x.strip()]
        replacements = replacement_lines(str(replace_in.value or ""), g2.items if g2 else ())
        return build_gate2_amendment(
            reconsider=questions() if questions else None,
            drop_all_unresolved=bool(drop_all_cb.value),
            retry_all=bool(retry_all_cb.value),
            retry_targets=retries,
            drop_targets=drops,
            replace_targets=replacements,
            add_hints_text=str(add_hints_in.value or ""),
            minimum_depth=dp_in.value,
            minimum_genotype_quality=gq_in.value,
        )

    return _build


def _render_gate3_body(
    g3: Gate3Subject, *, run_id: str, client: ControlPlaneClient, on_verified: Callable[[], None]
) -> None:
    with ui.column().classes("w-full gap-2 mt-2"):
        with ui.row().classes("gap-2 flex-wrap"):
            ui.badge(f"Report: {g3.report_id[:8]}", color="teal-8")
            ui.badge(f"Entries: {g3.entry_count}", color="blue-8")
            if g3.excluded_count:
                ui.badge(f"Excluded: {g3.excluded_count}", color="orange-8")
            if g3.thresholds_amended:
                ui.badge("Thresholds Amended", color="amber-8")
        ui.label(f"Basis digest: {g3.basis_digest[:16]}…").classes("text-xs text-grey-7")

        if g3.boundary:
            show_boundary(g3.boundary)
            ui.label("This request and your decision will be recorded after the freeze.").classes(
                "text-xs text-grey-8"
            )
        if g3.run_metadata and g3.thresholds:
            meta = g3.run_metadata
            for warning in coverage_warnings(meta.paper_coverage):
                ui.label(warning).classes("text-sm text-amber-10")
            ui.label(meta.research_question).classes("text-base font-medium whitespace-pre-wrap")
            ui.label(
                f"Sample · {meta.sample_id} · file column {meta.file_sample or 'unrecorded'}"
            ).classes("text-sm")
            ui.label(
                f"Reviewed minima · DP {g3.thresholds.minimum_depth} · GQ {g3.thresholds.minimum_genotype_quality}"
            ).classes("text-sm")
            show_comparison(g3.preferences.comparison)
        show_preferences(g3.preferences)
        show_findings(g3.findings, comparisons=g3.comparisons)
        if g3.explanatory_synthesis is not None:
            show_explanation(g3.explanatory_synthesis, draft=True)
        elif g3.synthesis_skipped_reason:
            ui.label(f"Synthesis skipped: {g3.synthesis_skipped_reason}").classes(
                "text-xs text-grey-7"
            )
        ref = g3.grounded_report_markdown_artifact
        with (
            ui.expansion(
                "Frozen Draft Report (plain text)",
                icon="description",
                value=True,
            )
            .classes("w-full border rounded bg-white")
            .mark("gate3-draft-report")
        ):
            preview = ui.column().classes("w-full max-h-80 overflow-y-auto p-2")

            async def load() -> None:
                if preview.is_deleted:
                    return
                preview.clear()
                with preview:
                    ui.label("Loading frozen draft report…").classes("text-xs text-grey-6 italic")

                def failed(msg: str) -> None:
                    if preview.is_deleted:
                        return
                    preview.clear()
                    with preview:
                        ui.label(msg).classes("text-xs text-red-8")
                        ui.button("Retry loading this draft", on_click=load).mark("retry-draft")

                async def display() -> None:
                    raw = await client.get_artifact(run_id, ref)
                    if preview.is_deleted:
                        return
                    preview.clear()
                    with preview:
                        show_document(raw)
                    on_verified()

                await run_ui_action(
                    display, on_error=failed, error_prefix="Could not load draft report artifact"
                )

            background_tasks.create(load(), name=f"gate3-draft-{ref.source_event_id[:8]}")


def _render_agent_work_body(review: PendingReviewView) -> None:
    ap = parse_agent_pause_subject(review)
    with ui.column().classes("w-full gap-2 mt-2"):
        with ui.row().classes("gap-2 flex-wrap"):
            ui.badge(f"Role: {ap.role}", color="indigo-8")
            ui.badge(f"Cause: {ap.cause}", color="amber-9")
            ui.badge(f"Continue count: {ap.continue_count}", color="grey-7")
        if ap.question is not None:
            with ui.card().classes("w-full p-2 bg-amber-50 border border-amber-300 shadow-none"):
                ui.label("Agent Question").classes("text-xs font-bold text-amber-10")
                ui.label(f"Found so far: {ap.question.found_so_far}").classes("text-xs text-grey-8")
                ui.label(f"Conflict: {ap.question.conflict}").classes("text-xs text-grey-8")
                ui.label(ap.question.question).classes("text-xs text-grey-9")
        if ap.journey_digest:
            with ui.expansion(
                f"Agent Journey Digest ({len(ap.journey_digest)} steps)", icon="history"
            ).classes("w-full border rounded"):
                for entry in ap.journey_digest:
                    ui.label(entry.format_line()).classes("text-xs text-grey-8")
                if ap.omitted_digest_lines:
                    ui.label(f"({ap.omitted_digest_lines} earlier steps omitted)").classes(
                        "text-[11px] italic text-grey-6"
                    )


def _render_generic_subject(review: PendingReviewView) -> None:
    if not review.subject:
        return
    with ui.expansion("Review Details", icon="info").classes("w-full mt-2 border rounded"):
        for key, value in review.subject.items():
            ui.label(f"{key}: {value}").classes("text-xs text-grey-8")
