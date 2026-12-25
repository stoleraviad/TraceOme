"""FastAPI readers and the NiceGUI action surface share one HTTP control-plane client."""

from __future__ import annotations

import asyncio
import contextlib
import secrets
import time
from dataclasses import dataclass
from uuid import UUID

from nicegui import app, background_tasks, ui
from starlette.requests import Request
from starlette.responses import Response

from traceome.domain.contracts import is_digest, is_uuid
from traceome.domain.ports import JobObservation
from traceome.interfaces.api.models import ReviewDecisionBody
from traceome.interfaces.commands import (
    TERMINAL_RUN_STATES,
    ReportView,
    RunOptions,
    RunStatusView,
    RunSummary,
)
from traceome.interfaces.listener import Listener, WebIngress
from traceome.interfaces.web.client import (
    DEFAULT_API_URL,
    ApiError,
    ClientFactory,
    ControlPlaneClient,
    FeedSseEvent,
    HeartbeatSseEvent,
    StatusSseEvent,
)
from traceome.interfaces.web.controls.actions import Inspector, run_ui_action
from traceome.interfaces.web.controls.briefs import brief_button
from traceome.interfaces.web.controls.feed_panel import FeedPanel
from traceome.interfaces.web.controls.follow_up import follow_up_button, show_links
from traceome.interfaces.web.controls.item_trace import open_item_history
from traceome.interfaces.web.controls.launcher import build_launcher
from traceome.interfaces.web.controls.report_sections import render_run_path
from traceome.interfaces.web.controls.report_view import render_report_view
from traceome.interfaces.web.controls.reviews import ReviewDraft, render_review_card
from traceome.interfaces.web.pages.findings import report_browser
from traceome.interfaces.web.pages.workspace import (
    asset,
    exploration_browser,
    runs_browser,
    workspace_browser,
)
from traceome.interfaces.web.view_models import (
    format_heartbeat,
    should_show_setup_guide,
)

PRIMARY_COLOR = "#204d3e"


def _read_stored_user(default: str) -> str:
    try:
        stored = app.storage.user.get("decided_by")
        return str(stored) if stored else default
    except (RuntimeError, KeyError):
        return default


def _write_stored_user(value: str) -> None:
    with contextlib.suppress(RuntimeError, KeyError):
        app.storage.user["decided_by"] = value


def register_pages(client_factory: ClientFactory) -> None:
    """Register the workspace on NiceGUI's FastAPI application."""

    @app.get("/", include_in_schema=False)
    async def runs(request: Request) -> Response:
        return await runs_browser(request, client_factory)

    @app.get("/workspace/{run_id}", include_in_schema=False)
    @app.post("/workspace/{run_id}", include_in_schema=False)
    async def workspace_page(request: Request, run_id: str) -> Response:
        return await workspace_browser(request, run_id, client_factory)

    @app.get("/workspace/{run_id}/explore", include_in_schema=False)
    @app.post("/workspace/{run_id}/explore", include_in_schema=False)
    async def explore_page(request: Request, run_id: str) -> Response:
        return await exploration_browser(request, run_id, client_factory)

    @app.get("/workspace-assets/{name}", include_in_schema=False)
    def workspace_asset(name: str) -> Response:
        return asset(name)

    @app.get("/reports/{run_id}", include_in_schema=False)
    @app.post("/reports/{run_id}", include_in_schema=False)
    async def findings(request: Request, run_id: str) -> Response:
        return await report_browser(request, run_id, client_factory)

    @ui.page("/controls")
    async def index(
        run: str | None = None,
        event: UUID | None = None,
        anchor: str | None = None,
        claim: str | None = None,
        omitted: bool = False,
        workspace: bool = False,
        review: UUID | None = None,
    ) -> None:
        await _Controls(client_factory(), workspace, review).open(
            run, event, anchor, claim, omitted
        )


@dataclass(eq=False, slots=True)
class _Run:
    """Each selection owns its stream, edit and report, even after reopening the same run."""

    run_id: str
    status: RunStatusView | None = None
    active: bool = False
    loading: bool = True
    heartbeat: JobObservation | None = None
    draft: ReviewDraft | None = None
    report: ReportView | None = None
    report_error: str | None = None
    loading_report: bool = False
    stream: asyncio.Task[None] | None = None
    resuming: bool = False

    @property
    def request_id(self) -> str | None:
        pending = self.status.pending_review if self.status else None
        return pending.request_event_id if pending else None

    @property
    def anchor(self) -> str | None:
        if self.report and self.report.kind == "published":
            return self.report.report_id
        return self.request_id

    @property
    def revision(self) -> tuple[str | None, str | None]:
        return self.status.state if self.status else None, self.request_id

    @property
    def terminal(self) -> bool:
        return self.status is not None and self.status.state in TERMINAL_RUN_STATES

    def update(self, status: RunStatusView | None, active: bool) -> bool:
        """A delayed stream snapshot cannot reopen an answered review or a finished run."""
        if self.status and status:
            known, incoming = self.status.milestones.reviews, status.milestones.reviews
            if (
                len(incoming.receipts) < len(known.receipts)
                or len(incoming.requests) < len(known.requests)
                or (self.terminal and status.state != self.status.state)
            ):
                return False
        previous = self.revision, self.active
        if status is not None:
            self.status = status
        self.active = active
        if not active:
            self.heartbeat = None
        return previous != (self.revision, self.active)


def _drawer_controls(drawer: ui.drawer, toggle: ui.button, name: str) -> None:
    """Give a covering drawer its own dismissal and return focus to the opener."""
    toggle.on_click(drawer.toggle)
    close = (
        ui.button(f"Close {name}", icon="close", on_click=drawer.hide)
        .props("flat dense no-caps")
        .classes("drawer-close")
    )
    drawer.on("show", js_handler=f"() => getHtmlElement({close.id})?.focus()")
    drawer.on(
        "hide",
        js_handler=f"""() => document.activeElement.matches('body, .q-drawer *')
            && getHtmlElement({toggle.id})?.focus()""",
    )


class _Controls:
    """One browser page. Delayed reads and actions belong only to the selection that started them."""

    def __init__(self, client: ControlPlaneClient, workspace: bool, review: UUID | None) -> None:
        self.client = client
        self.workspace = workspace
        self.review = str(review) if review else None
        self.page = ui.context.client
        self.options: RunOptions | None = None
        self.runs: list[RunSummary] = []
        self.selected: _Run | None = None
        self.reconnecting = False
        self.disposed = False
        # External constraint: NiceGUI fires on_disconnect on transient drops. Only on_delete ends this page.
        self.page.on_delete(self._cleanup)

    async def open(
        self,
        run_id: str | None,
        event: UUID | None,
        anchor: str | None,
        claim: str | None,
        omitted: bool,
    ) -> None:
        async def load() -> None:
            self.options = await self.client.get_options()
            self.runs = await self.client.list_runs()

        errors: list[str] = []
        await run_ui_action(load, on_error=errors.append, error_prefix="Control plane unreachable")
        if self.disposed:
            return
        self._frame(starting=self.workspace and not run_id)
        if errors:
            self._set_error(errors[0])
        self._render_runs()
        if not run_id:
            self._render_center()
        else:
            await self._select_run(run_id)
            if event and self.selected and self.selected.status:
                self.feed.focus(str(event))
                self.right_drawer.show()
        if anchor is not None or claim is not None or omitted:
            await self._linked_item(run_id, anchor, claim, omitted)

    def _frame(self, *, starting: bool) -> None:
        ui.colors(primary=PRIMARY_COLOR)
        ui.add_css("""
            .q-drawer:not(.q-drawer--mobile) .drawer-close { display: none }
            .q-body--prevent-scroll:has(.q-drawer__backdrop:not(.hidden))
                :is(.q-header, .q-page-container) {
                interactivity: inert;
                @supports not (interactivity: inert) { visibility: hidden }
            }
            .journey-stream .q-scrollarea__content {
                width: 100%; padding: 0; overflow-wrap: anywhere;
            }
            .journey-stream .nicegui-expansion-content { padding: .5rem; gap: .5rem; }
            .report-document { min-width: 0; overflow-wrap: anywhere; font-size: 0.875rem; }
        """)
        self.page.layout.on(
            "keydown.esc",
            js_handler="""e => e.target.closest('.q-drawer--mobile')
                ?.querySelector('.drawer-close')?.click()""",
        )
        with ui.header().classes("bg-white text-grey-10 border-b px-4 py-2 items-center gap-3"):
            left_btn = ui.button(icon="menu").props(
                'flat round dense aria-label="Toggle runs and launcher"'
            )
            ui.link("TraceOme", "/").classes("text-h6 font-bold text-teal-10 no-underline")
            self.back = ui.link("All runs", "/").classes("text-sm font-bold text-teal-9")

            self.chips_row = ui.row().classes("gap-1 flex-wrap items-center mx-2")

            ui.space()
            self.by_input = (
                ui.input(
                    label="Answering as",
                    value=_read_stored_user(self.options.requested_by if self.options else ""),
                    on_change=lambda e: _write_stored_user(str(e.value or "").strip()),
                )
                .props("dense outlined")
                .classes("w-44")
                .mark("answering-as")
            )
            right_btn = ui.button(icon="timeline", text="Feed").props(
                'flat dense color=primary aria-label="Feed"'
            )
            left_btn.set_visibility(not self.workspace)
            right_btn.set_visibility(not starting)

        drawer_value = False if self.workspace else None
        with ui.left_drawer(value=drawer_value, bordered=True).classes(
            "bg-grey-1 p-3 w-80"
        ) as left_drawer:
            _drawer_controls(left_drawer, left_btn, "runs")
            self.runs_container = ui.column().classes("w-full gap-1 mb-3").mark("runs-list")
            ui.separator().classes("my-2")
            launcher_container = ui.column().classes("w-full")

        with ui.right_drawer(value=drawer_value, bordered=True).classes(
            "bg-white w-96"
        ) as self.right_drawer:
            _drawer_controls(self.right_drawer, right_btn, "feed")
            self.feed = FeedPanel()

        with ui.column().classes("w-full max-w-4xl mx-auto p-4 gap-3"):
            self.error_banner = (
                ui.row()
                .classes(
                    "w-full p-3 bg-red-50 border border-red-300 rounded items-center justify-between"
                )
                .props("role=alert")
                .mark("error-banner")
            )
            self.error_banner.set_visibility(False)
            with self.error_banner:
                self.error_label = ui.label("").classes("text-xs text-red-9 font-medium")
                ui.button(icon="close", on_click=lambda: self._set_error(None)).props(
                    'flat round dense aria-label="Dismiss error"'
                )

            self.heartbeat_bar = (
                ui.row()
                .classes(
                    "w-full p-2 px-3 bg-teal-50 border border-teal-200 rounded items-center gap-2"
                )
                .props("role=status")
                .mark("heartbeat-bar")
            )
            self.heartbeat_bar.set_visibility(False)
            with self.heartbeat_bar:
                ui.spinner(size="xs", color="primary")
                self.heartbeat_label = ui.label("").classes("text-xs text-teal-10")

            if starting:
                launcher_container = ui.column().classes("w-full max-w-2xl mx-auto")
            self.center_container = ui.column().classes("w-full gap-3").mark("workspace-center")

        if starting or not self.workspace:
            with launcher_container:
                build_launcher(
                    self.client,
                    self.options,
                    requested_by=self._decided_by,
                    on_started=self._on_run_started,
                    on_error=self._set_error,
                )

    def _decided_by(self) -> str:
        return str(self.by_input.value or "").strip()

    def _set_error(self, msg: str | None, *, reconnecting: bool = False) -> None:
        self.reconnecting = reconnecting
        self.error_label.set_text(msg or "")
        self.error_banner.set_visibility(bool(msg))

    def _heartbeat(self, run: _Run | None) -> None:
        self.heartbeat_bar.set_visibility(bool(run and run.active))
        if run and run.active:
            self.heartbeat_label.set_text(
                f"Stage 2 Heartbeat: {format_heartbeat(run.heartbeat)}"
                if run.heartbeat
                else "Run advancing in background…"
            )

    def _render_runs(self) -> None:
        if self.workspace:
            return
        self.runs_container.clear()
        with self.runs_container:
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Runs").classes("text-subtitle1 font-bold")
                ui.button(icon="refresh", on_click=self._refresh_runs).props(
                    'flat round dense aria-label="Refresh runs"'
                )
            if not self.runs:
                ui.label("No runs available.").classes("text-xs text-grey-6 italic")
                return
            for summary in self.runs[:20]:
                selected = summary.run_id == (self.selected.run_id if self.selected else None)
                bg = "bg-teal-100 border-teal-400" if selected else "bg-white border-grey-3"
                with (
                    ui.card()
                    .classes(f"w-full p-2 border cursor-pointer shadow-none {bg}")
                    .props("role=button tabindex=0")
                    .mark(f"run-card-{summary.run_id}")
                    .on(
                        "keydown.enter.prevent",
                        lambda _e, rid=summary.run_id: self._select_run(rid),
                    )
                    .on(
                        "keydown.space.prevent",
                        lambda _e, rid=summary.run_id: self._select_run(rid),
                    )
                    .on("click", lambda _e, rid=summary.run_id: self._select_run(rid))
                ):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(summary.sample_id).classes("text-xs font-bold")
                        with ui.row().classes("gap-1 items-center"):
                            if summary.active:
                                ui.spinner(size="xs", color="primary")
                            ui.badge(
                                summary.state, color="primary" if selected else "grey-7"
                            ).props("dense")
                    if summary.parent_run_id:
                        ui.label(f"Follow-up of {summary.parent_run_id[:8]}").classes(
                            "text-xs text-teal-9"
                        )
                    ui.label(summary.research_question[:70]).classes("text-[11px] text-grey-7")

    def _welcome(self) -> None:
        if not self.workspace:
            with ui.card().classes("w-full p-6 text-center shadow-none border"):
                ui.label("Welcome to TraceOme").classes("text-h5 font-bold text-teal-10")
                ui.label(
                    "Start a demo or custom run from the left panel to watch "
                    "the Journey feed, execution progress and review decisions."
                ).classes("text-body2 text-grey-8 mt-2")
        if should_show_setup_guide(self.options, self.runs):
            assert self.options is not None
            setup = self.options.setup
            with ui.card().classes("w-full p-4 shadow-none border bg-grey-1").mark("setup-guide"):
                ui.label("First-Run Setup Guide (Live Nebius Mode)").classes(
                    "text-subtitle1 font-bold text-teal-10"
                )
                ui.label(
                    "Zero-GPU Demo mode is ready now. To enable live Nebius GPU runs, "
                    "configure the remaining items in .env / Docker secrets and restart:"
                ).classes("text-xs text-grey-8 mb-2")
                checks = (
                    ("LLM API key (TRACEOME_NEBIUS_API_KEY)", setup.nebius_api_key_set),
                    (
                        "Host S3 credentials (TRACEOME_S3_ACCESS_KEY_ID / SECRET)",
                        setup.s3_credentials_set,
                    ),
                    ("Nebius CLI installed in container", setup.nebius_cli_available),
                    (
                        "Nebius CLI profile (run `nebius init --no-browser` or mount SA)",
                        setup.nebius_profile_configured,
                    ),
                    ("Worker image (TRACEOME_WORKER_IMAGE)", setup.worker_image_set),
                    (
                        "Worker SecretStash selectors (default or per-run)",
                        setup.worker_secret_selectors_set,
                    ),
                )
                for label, ok in checks:
                    with ui.row().classes("items-center gap-2 py-0.5"):
                        ui.icon(
                            "check_circle" if ok else "radio_button_unchecked",
                            color="teal-8" if ok else "amber-8",
                        ).classes("text-sm")
                        ui.label(label).classes("text-xs text-grey-9")

    def _discard(self, run: _Run) -> None:
        if self.selected is run and run.draft and not run.draft.sending:
            run.draft = None
            self._set_error(None)
            self._render_center()

    def _render_center(self) -> None:
        run = self.selected
        self.chips_row.clear()
        self._heartbeat(run)
        if run and run.status:
            self.back.set_text("Open workspace")
            self.back.props(f'href="/workspace/{run.run_id}"')
            with self.chips_row:
                render_run_path(run.status.run_path, active=run.active, compact=True)
        else:
            self.back.set_text("All runs")
            self.back.props('href="/"')
        if run and run.draft and run.draft.dirty():
            run.draft.refresh(run.request_id, run.active)
            return
        self.center_container.clear()
        with self.center_container:
            if run and run.loading:
                with ui.card().classes("w-full p-6 text-center shadow-none border"):
                    ui.spinner(size="sm", color="primary")
                    ui.label("Loading run…").classes("text-body2 text-grey-8 mt-2")
            elif run is None or run.status is None:
                self._welcome()
            elif self.review is not None and run.request_id != self.review:
                with ui.card().classes("w-full p-6 shadow-none border"):
                    ui.label("This review has already changed.").classes("text-lg font-bold")
                    ui.label(
                        "Return to the Journey to see the latest decision and any open review."
                    )
                    ui.link("View current run", f"/workspace/{run.run_id}")
            else:
                self._render_run(run, run.status)

    def _render_run(self, run: _Run, st: RunStatusView) -> None:
        revision = run.revision
        inspector = Inspector(lambda: self.selected is run and run.revision == revision)
        self._details(run, st, inspector)
        run.draft = None
        if st.state == "ready":
            with (
                ui.card().classes("w-full p-3 border shadow-none"),
                ui.row().classes("w-full items-center justify-between"),
            ):
                ui.label("Run is ready to advance to its next stage.").classes("text-xs")
                button = (
                    ui.button("Resume Run", icon="play_arrow", on_click=lambda: self._mutate(run))
                    .props("color=primary unelevated dense")
                    .mark("btn-resume-run")
                )
                button.set_enabled(not run.active and not run.resuming)
        if st.pending_review is not None:
            run.draft = render_review_card(
                st,
                client=self.client,
                inspector=inspector,
                active=run.active,
                decided_by=self._decided_by,
                on_submit=lambda body: self._mutate(run, body),
                on_error=self._set_error,
                on_discard=lambda: self._discard(run),
            )
        if run.report:
            render_report_view(run.report, self.client, inspector)
        elif run.report_error:
            ui.label(run.report_error).classes("text-red-9").props("role=alert")
            ui.button("Retry report", on_click=lambda: self._present(run, retry=True)).mark(
                "retry-report"
            )
        elif run.terminal:
            ui.label(
                "Loading the published report…"
                if st.state == "completed"
                else "Loading the closing report…"
            ).classes("text-xs text-grey-7 italic")

    def _details(self, run: _Run, st: RunStatusView, inspector: Inspector) -> None:
        req = st.milestones.run_request
        published = run.report is not None and run.report.kind == "published"
        with ui.card().classes("w-full p-3 bg-grey-1 border shadow-none gap-1"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                if published:
                    with ui.row().classes("items-center gap-2"):
                        ui.badge(st.mode, color="teal-8")
                        with ui.expansion("Run details", icon="info").props("dense"):
                            ui.label(f"Run {st.run_id}").classes("text-xs break-all")
                            if st.bucket:
                                ui.label(f"Bucket {st.bucket}").classes("text-xs break-all")
                else:
                    sample_text = req.sample_id if req else st.run_id[:8]
                    ui.label(f"Sample {sample_text} · Run {st.run_id[:8]}").classes(
                        "text-subtitle2 font-bold"
                    )
                with ui.row().classes("gap-2 items-center"):
                    brief_button(self.client, run.run_id, inspector)
                    if published:
                        follow_up_button(
                            self.client,
                            st.run_id,
                            inspector,
                            self._decided_by,
                            self._on_run_started,
                        )
                    else:
                        ui.badge(st.mode, color="teal-8").props("dense")
                        ui.badge(
                            st.state, color="amber-8" if st.state == "paused" else "primary"
                        ).props("dense")
                        if st.bucket:
                            ui.badge(f"bucket: {st.bucket}", color="grey-7").props("dense outline")
            if req is not None:
                if not published:
                    ui.label(req.research_question).classes("text-body2 text-grey-9 mt-1")
                show_links(
                    st.run_id, req.origin, self.runs, self._select_run, self.client, inspector
                )

        if st.state == "stopped" and st.stop is not None and run.report is None:
            with ui.card().classes("w-full p-4 bg-red-50 border-l-4 border-red-700 shadow-none"):
                ui.label(
                    f"Run Stopped ({st.stop.fault_class}) at {st.stop.stage}/{st.stop.step}"
                ).classes("text-subtitle2 font-bold text-red-10")
                ui.label(st.stop.detail).classes("text-xs text-grey-9 mt-1")

    async def _refresh_runs(self) -> None:
        if self.workspace or self.disposed:
            return
        runs = await run_ui_action(
            self.client.list_runs, on_error=self._set_error, error_prefix="Could not refresh runs"
        )
        if runs is not None and not self.disposed:
            self.runs = runs
            self._render_runs()

    async def _present(self, run: _Run, *, retry: bool = False) -> None:
        """Show a transition and fetch a closing report once until an explicit retry."""
        if self.selected is not run:
            return
        if retry:
            run.report_error = None
        self._render_center()
        if not run.terminal or run.report or run.report_error or run.loading_report:
            return
        run.loading_report = True
        try:
            run.report = await self.client.get_report(run.run_id)
        except ApiError as exc:
            run.report_error = f"Report load failed ({exc.code}): {exc.detail}"
        finally:
            run.loading_report = False
        if self.selected is run:
            self._render_center()

    async def _status(self, run: _Run, message: StatusSseEvent) -> None:
        event = message.event
        if event.error:
            self._set_error(event.error)
        if run.update(event.status, event.active):
            await self._present(run)
        if self.selected is run:
            await self._refresh_runs()

    async def _watch(self, run: _Run) -> None:
        """Resume after the last original sequence, so an update cannot skip intervening events."""
        backoff = 0.25
        while self.selected is run:
            started = time.monotonic()
            try:
                async for event in self.client.stream_events(
                    run.run_id,
                    levels=("key", "step", "quiet", "noise"),
                    after_seq=self.feed.last_seq,
                ):
                    if self.selected is not run:
                        return
                    if self.reconnecting:
                        self._set_error(None)
                    progress = False
                    if isinstance(event, FeedSseEvent):
                        progress = self.feed.add_item(event.item)
                    elif isinstance(event, HeartbeatSseEvent) and run.active:
                        progress = True
                        run.heartbeat = event.observation
                        self._heartbeat(run)
                    elif isinstance(event, StatusSseEvent):
                        await self._status(run, event)
                    if progress or time.monotonic() - started >= 2.0:
                        backoff = 0.25
            except ApiError as exc:
                if self.selected is not run:
                    return
                if not exc.retry_stream:
                    self._set_error(f"Event stream error ({exc.code}): {exc.detail}")
                    return
                self._set_error(
                    f"Event stream interrupted ({exc.code}). Reconnecting…", reconnecting=True
                )
            if self.selected is not run or (run.terminal and not run.active):
                return
            await asyncio.sleep(backoff)
            backoff = min(2 * backoff, 5.0)

    def _detach(self) -> asyncio.Task[None] | None:
        old, self.selected = self.selected, None
        if old and old.stream and not old.stream.done():
            old.stream.cancel()
            return old.stream
        return None

    async def _select_run(self, run_id: str) -> None:
        if self.disposed:
            return
        draft = self.selected.draft if self.selected else None
        if draft and (draft.sending or draft.dirty()):
            self._set_error(
                "Finish submitting or discard the unsent review before opening another run."
            )
            return
        self._detach()
        self._set_error(None)
        run = self.selected = _Run(run_id)
        self.feed.reset()
        self._render_runs()
        self._render_center()
        try:
            status, active = await self.client.get_run(run_id)
        except ApiError as exc:
            if self.selected is run:
                run.loading = False
                self._set_error(f"Could not open run ({exc.code}): {exc.detail}")
                self._render_center()
            return
        if self.selected is not run:
            return
        run.loading = False
        run.update(status, active)
        await self._present(run)
        if self.selected is run:
            run.stream = background_tasks.create(self._watch(run), name=f"sse-{run_id[:8]}")

    async def _linked_item(
        self, run_id: str | None, anchor: str | None, claim: str | None, omitted: bool
    ) -> None:
        focus_valid = claim is None if omitted else is_digest(claim)
        if not run_id or not anchor or not is_uuid(anchor) or not focus_valid:
            self._set_error("This item link is incomplete. Open item history from the current run.")
            return
        run = self.selected
        if run is None or run.run_id != run_id or not run.status:
            return
        pending = run.status.pending_review
        report_active = (run.report is not None and run.report.kind == "published") or (
            pending and pending.kind == "gate3"
        )
        if run.anchor != anchor or (omitted and not report_active):
            self._set_error(
                "This item link belongs to an earlier review or a different publication. Open item history from the current run."
            )
            return
        inspector = Inspector(lambda: self.selected is run and run.anchor == anchor)
        await open_item_history(
            self.client, run_id, anchor, inspector=inspector, claim_id=claim, omitted=omitted
        )

    async def _on_run_started(self, status: RunStatusView) -> None:
        if self.disposed:
            return
        if self.workspace:
            self.page.open(f"/workspace/{status.run_id}")
            return
        await self._refresh_runs()
        await self._select_run(status.run_id)

    async def _busy(self, run: _Run) -> None:
        """Check current ownership. A refused writer may already have released this run."""
        previous = run.status
        try:
            status, active = await self.client.get_run(run.run_id)
        except ApiError as exc:
            if self.selected is run:
                self._set_error(
                    f"Run was busy (409 run_busy). Could not refresh ({exc.code}). Check the Journey before trying again."
                )
            return
        if self.selected is not run:
            return
        self._set_error(
            "Run was busy (409 run_busy). This action was refused. Check the current review before retrying."
        )
        if run.status is previous and run.update(status, active):
            await self._present(run)

    async def _mutate(self, run: _Run, body: ReviewDecisionBody | None = None) -> None:
        """Apply an acknowledgement only to its active decision, preserving any later edit."""
        if self.selected is not run or run.loading or run.active or run.resuming:
            return
        if body is not None:
            if body.request_event_id != run.request_id or (
                self.review and self.review != run.request_id
            ):
                return
        elif run.revision[0] != "ready":
            return
        self._set_error(None)
        before = run.revision
        draft = run.draft if body else None
        sent = draft.contents() if draft else None
        try:
            if body:
                status = await self.client.submit_review(run.run_id, body)
            else:
                run.resuming = True
                try:
                    status = await self.client.resume_run(run.run_id)
                finally:
                    run.resuming = False
        except ApiError as exc:
            if self.selected is not run:
                return
            if exc.is_busy:
                await self._busy(run)
            else:
                prefix = "Review refused" if body else "Resume refused"
                self._set_error(f"{prefix} ({exc.code}): {exc.detail}")
            return
        if self.selected is not run:
            return
        if draft and run.draft is draft and sent is not None and draft.contents() == sent:
            run.draft = None
        if self.workspace and not (run.draft and run.draft.dirty()):
            self.page.open(f"/workspace/{run.run_id}")
            return
        if run.revision == before:
            run.update(status, status.state not in TERMINAL_RUN_STATES)
        await self._present(run)
        if body and self.selected is run:
            await self._refresh_runs()

    async def _cleanup(self) -> None:
        self.disposed = True
        if task := self._detach():
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self.client.aclose()


def run_web(
    *,
    api_url: str = DEFAULT_API_URL,
    api_token: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    storage_secret: str | None = None,
    trusted_ingress: str | None = None,
    show: bool = False,
) -> None:
    """Launch the standalone NiceGUI web workspace pointing at ``api_url`` (``show`` opens it)."""
    app.add_middleware(Listener, web=WebIngress.for_bind(host, trusted_ingress))
    register_pages(lambda: ControlPlaneClient(api_url, api_token=api_token))
    ui.run(
        host=host,
        port=port,
        title="TraceOme Workspace",
        reload=False,
        access_log=False,
        proxy_headers=False,
        show=show,
        storage_secret=storage_secret or secrets.token_urlsafe(32),
    )
