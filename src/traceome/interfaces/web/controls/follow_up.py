"""Create a linked request from a pinned selection and navigate between related runs."""

from collections.abc import Awaitable, Callable, Sequence

from nicegui import ui

from traceome.domain.lineage import FollowUpOrigin, ParentComparison, label_difference
from traceome.interfaces.commands import FollowUpCommand, FollowUpOptions, RunStatusView, RunSummary
from traceome.interfaces.web.client import ControlPlaneClient
from traceome.interfaces.web.controls.actions import Inspector, run_ui_action
from traceome.interfaces.web.controls.launcher import LaunchIntent, OnRunStarted, paper_inputs

_SMALL = "text-xs text-slate-600 break-words"


def _compare(view: ParentComparison) -> None:
    origin = view.origin
    with (
        ui.dialog() as dialog,
        ui.card().classes("gap-3 p-5").style("width: 700px; max-width: 96vw; max-height: 90vh"),
    ):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Compare with parent").classes("text-xl font-bold")
            ui.button("Close", on_click=dialog.close).props("flat dense")
        ui.label(
            f"Verified against {origin.kind} · {origin.parent_run_id[:8]} through event {origin.through_count}"
        ).classes("text-sm text-teal-10")
        ui.label(f"Lookup source · {origin.lookup_bucket or 'off'}").classes(_SMALL)
        if view.parent_advanced:
            ui.label("Later parent events are outside this comparison.").classes(_SMALL)
        for title, text in (
            ("Parent question", view.parent_question),
            ("New question", view.research_question),
        ):
            with ui.column().classes("w-full gap-1 p-3 rounded-lg bg-slate-50"):
                ui.label(title).classes("text-xs font-semibold text-slate-600")
                ui.label(text).classes("text-sm whitespace-pre-wrap")
        ui.label(
            "These are the proposed labels at intake. Open item history for subsequent checks and decisions."
        ).classes(_SMALL)
        for title, labels in (
            ("Added", view.added),
            ("Left out", view.left_out),
            ("Source items", view.source_labels),
            ("New proposal", view.proposed_labels),
        ):
            with (
                ui.expansion(
                    f"{title} · {len(labels)}",
                    value=title in {"Added", "Left out"} and 0 < len(labels) <= 8,
                )
                .props("dense")
                .classes("w-full border rounded")
            ):
                ui.label("\n".join(labels) or "None").classes("text-sm whitespace-pre-wrap")
        ui.label(f"Source event · {origin.source.source_event_id}").classes(_SMALL)
    dialog.on("hide", dialog.delete)
    dialog.open()


def show_links(
    run_id: str,
    origin: FollowUpOrigin | None,
    runs: Sequence[RunSummary],
    open_run: Callable[[str], Awaitable[None]],
    client: ControlPlaneClient,
    inspector: Inspector,
) -> None:
    if origin:

        async def compare() -> None:
            await inspector.open(
                lambda: client.get_parent_comparison(run_id),
                _compare,
                error="Could not verify parent",
            )

        with ui.row().classes("w-full gap-1 items-center"):
            ui.button(
                f"Parent {origin.parent_run_id[:8]}",
                icon="arrow_back",
                on_click=lambda: open_run(origin.parent_run_id),
            ).props("flat dense no-caps color=teal-9").mark("follow-parent")
            ui.label(
                f"{origin.kind.capitalize()} · {origin.source_count} source items · "
                + ("selection edited" if origin.selection_changed else "original selection")
            ).classes(_SMALL)
            ui.button("Compare with parent", on_click=compare, icon="difference").props(
                "dense flat no-caps color=teal-9"
            )
        with ui.expansion("Source revision", icon="link").props("dense").classes("w-full"):
            ui.label(f"Source event · {origin.source.source_event_id}").classes(_SMALL)
            ui.label(f"Published report · {origin.report_id}").classes(_SMALL)
            ui.label(
                f"Parent through event {origin.through_count} · {origin.through.source_event_id}"
            ).classes(_SMALL)
            ui.label(f"Selection fingerprint · {origin.selection_digest}").classes(
                "text-xs font-mono break-all"
            )
            ui.label(f"Original papers copied · {origin.copied_paper_count}").classes(_SMALL)
            ui.label("All approvals belong to this run.").classes(_SMALL)
    children = [s for s in runs if s.parent_run_id == run_id]
    if children:
        with (
            ui.expansion(f"Linked follow-ups · {len(children)}", icon="account_tree")
            .classes("w-full")
            .props("dense")
        ):
            for child in children:
                ui.button(
                    f"{child.run_id[:8]} · {child.state} · {child.research_question[:90]}",
                    on_click=lambda _e, rid=child.run_id: open_run(rid),
                ).props("flat dense no-caps align=left color=teal-9").classes("w-full")


def _editor(
    options: FollowUpOptions,
    client: ControlPlaneClient,
    inspector: Inspector,
    requested_by: Callable[[], str],
    on_started: OnRunStarted,
) -> None:
    choices = {choice.source.source_event_id: choice for choice in options.choices}
    names: dict[str, str] = {}
    revision = 0
    for uid, choice in choices.items():
        if choice.kind == "investigation":
            revision += 1
            label = f"Investigation revision {revision}"
        elif choice.kind == "intake":
            label = "Named at intake"
        else:
            label = "Published selection"
        names[uid] = f"{label} · {len(choice.labels)} items"
    with (
        ui.dialog().props("persistent") as dialog,
        ui.card().classes("p-5 gap-3").style("width: 700px; max-width: 96vw; max-height: 92vh"),
    ):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Start a linked follow-up").classes("text-xl font-bold")
            ui.badge(options.mode, color="teal-8")
        ui.label(
            f"Parent {options.parent_run_id[:8]} · {options.sample_id} · through event {options.through_count}"
        ).classes(_SMALL)
        ui.label(
            "Keep the input files and start a new Journey. The selected labels become proposed items. "
            "The original report stays frozen. Decisions and findings require fresh review."
        ).classes("text-sm")
        if options.mode == "live":
            ui.label(
                "This starts live planning and may incur provider charges. Execution requires a new plan approval."
            ).classes("text-sm text-amber-10")
        picker = (
            ui.select(names, value=next(reversed(names)), label="Starting point")
            .props("outlined dense")
            .classes("w-full")
            .mark("follow-source")
        )
        source_id = ui.label().classes(_SMALL)
        question = (
            ui.textarea("Question for this new run", value=options.research_question)
            .props("outlined dense rows=2")
            .classes("w-full")
            .mark("follow-question")
        )
        targets = (
            ui.textarea("Proposed items, one per line")
            .props("outlined dense rows=4")
            .classes("w-full")
            .mark("follow-items")
        )
        change = ui.label().classes("text-xs text-teal-10")
        caution = ui.label().classes("text-sm text-amber-10")
        edits: dict[str, str] = {}
        active = str(picker.value)

        def lines(raw: str) -> tuple[str, ...]:
            return tuple(s.strip() for s in raw.splitlines() if s.strip())

        def preview() -> None:
            point = choices[active]
            edit = lines(targets.value or "")
            removed = label_difference(point.labels, edit)
            added = label_difference(edit, point.labels)
            change.set_text(
                f"{len(edit)} proposed · {len(added)} new · {len(removed)} left out"
                + (" · edited" if edit != point.labels else "")
            )
            needs_edit = set(point.needs_edit).intersection(edit)
            caution.set_text(
                "Edit labels that cannot be used as intake hints · " + ", ".join(sorted(needs_edit))
                if needs_edit
                else ""
            )

        def load() -> None:
            nonlocal active
            if active != str(picker.value):
                edits[active] = targets.value or ""
            active = str(picker.value)
            point = choices[active]
            source_id.set_text(f"Source event · {active}")
            targets.set_value(edits.get(active, "\n".join(point.labels)))
            preview()

        picker.on_value_change(load)
        targets.on_value_change(preview)
        load()
        checkpoint = (
            ui.textarea("Optional pause before reporting")
            .classes("w-full")
            .props("outlined dense rows=2 maxlength=1024")
        )
        original_papers = ui.checkbox(
            f"Attach {options.paper_count} original intake papers", value=False
        ).props("dense")
        original_papers.set_visibility(bool(options.paper_count))
        reuse = ui.checkbox(
            "Check for reusable outputs under the existing matching rules", value=False
        ).props("dense")
        lookup = ui.input(
            "Trusted source bucket", value=options.default_reuse_bucket or ""
        ).classes("w-full")
        lookup.bind_visibility_from(reuse, "value")
        error = ui.label().classes("text-sm text-red-9 break-words")

        def show_error(message: str) -> None:
            error.set_text(message)

        with ui.expansion("Attach new papers", icon="attach_file").props("dense").classes("w-full"):
            new_papers = paper_inputs(client, show_error)

        sending = False
        intent = LaunchIntent()

        async def start() -> None:
            nonlocal sending
            if sending or not inspector.current():
                return
            sending = True
            submit.disable()
            cancel.disable()
            error.set_text("")
            try:

                async def send() -> RunStatusView:
                    cmd = FollowUpCommand(
                        through=options.through,
                        source=choices[active].source,
                        requested_by=requested_by() or None,
                        research_question=(question.value or "").strip(),
                        review_checkpoint=(checkpoint.value or "").strip() or None,
                        target_hints=lines(targets.value or ""),
                        include_original_papers=bool(original_papers.value),
                        paper_paths=lines(new_papers.value or ""),
                        reuse=bool(reuse.value),
                        reuse_bucket=(str(lookup.value or "").strip() or None)
                        if reuse.value
                        else None,
                    )
                    return await intent.send(
                        cmd, lambda request: client.start_follow_up(options.parent_run_id, request)
                    )

                child = await run_ui_action(
                    send, on_error=show_error, error_prefix="Could not start the follow-up"
                )
                if child:
                    dialog.close()
                    if inspector.current():
                        await on_started(child)
            finally:
                sending = False
                if not dialog.is_deleted:
                    submit.enable()
                    cancel.enable()

        with ui.row().classes("w-full justify-end gap-2"):
            cancel = ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
            submit = (
                ui.button("Start new run", on_click=start, icon="call_split")
                .props("no-caps color=teal-9")
                .mark("follow-start")
            )
    dialog.on("hide", dialog.delete)
    dialog.open()


def follow_up_button(
    client: ControlPlaneClient,
    run_id: str,
    inspector: Inspector,
    requested_by: Callable[[], str],
    on_started: OnRunStarted,
) -> None:
    async def show() -> None:
        await inspector.open(
            lambda: client.get_follow_up_options(run_id),
            lambda options: _editor(options, client, inspector, requested_by, on_started),
            error="Could not verify the parent",
        )

    ui.button("Start follow-up", icon="call_split", on_click=show).props(
        "dense outline no-caps color=teal-9"
    ).classes("px-2").mark("follow-open")
