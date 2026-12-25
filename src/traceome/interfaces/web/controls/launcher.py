"""Collect a run request and preserve its identity across retries."""

import uuid
from collections.abc import Awaitable, Callable

from nicegui import events, ui

from traceome.domain.contracts import StrictFrozenContract
from traceome.interfaces.api.models import StartDemoRunBody
from traceome.interfaces.commands import (
    BucketMode,
    RunMode,
    RunOptions,
    RunStatusView,
    StartRunCommand,
)
from traceome.interfaces.web.client import ControlPlaneClient
from traceome.interfaces.web.controls.actions import run_ui_action
from traceome.workflows.policies import PAPER_INTAKE_POLICY

OnRunStarted = Callable[[RunStatusView], Awaitable[None]]


class LaunchIntent:
    """Reuse the same key after a lost response until the submitted fields change."""

    def __init__(self) -> None:
        self._pending: StrictFrozenContract | None = None
        self._key = ""

    async def send[T: StrictFrozenContract](
        self, command: T, submit: Callable[[T], Awaitable[RunStatusView]]
    ) -> RunStatusView:
        if command != self._pending:
            self._pending = command
            self._key = str(uuid.uuid4())
        status = await submit(command.validated_copy(update={"intent_id": self._key}))
        self._pending = None
        return status


def _parse_lines(raw: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in raw.splitlines() if line.strip())


def _checkpoint(marker: str) -> ui.textarea:
    with (
        ui.expansion("Pause before the report", icon="pause_circle_outline")
        .classes("w-full border rounded bg-white")
        .props("dense")
    ):
        ui.label(
            "Add a question to review after investigation. Leave it blank for the usual review rules."
        ).classes("text-xs text-grey-8")
        return (
            ui.textarea("My review question")
            .classes("w-full")
            .props("outlined dense rows=2 maxlength=1024")
            .mark(marker)
        )


def paper_inputs(client: ControlPlaneClient, on_error: Callable[[str], None]) -> ui.textarea:
    papers_input = (
        ui.textarea(
            "Uploaded Paper IDs (optional, upload below)",
            placeholder="Upload a paper below to attach its upload_id",
        )
        .classes("w-full")
        .props("dense rows=2")
    )

    async def _handle_upload(e: events.UploadEventArguments) -> None:
        async def _do() -> None:
            limit = PAPER_INTAKE_POLICY.max_paper_bytes
            if e.file.size() > limit:
                on_error(f"Paper upload refused: exceeds {limit} byte limit")
                return
            data = await e.file.read()
            if len(data) > limit:
                on_error(f"Paper upload refused: exceeds {limit} byte limit")
                return
            uploaded = await client.upload_paper(
                e.file.name,
                data,
                e.file.content_type or "application/octet-stream",
            )
            existing = list(_parse_lines(str(papers_input.value or "")))
            existing.append(uploaded.upload_id)
            papers_input.set_value("\n".join(existing))
            ui.notify(f"Uploaded {uploaded.filename}", type="positive")

        await run_ui_action(
            _do,
            on_error=on_error,
            error_prefix="Paper upload failed",
            api_error_prefix="Paper upload refused",
        )

    ui.upload(
        label="Upload Paper (PDF / TXT / MD)",
        auto_upload=True,
        max_file_size=PAPER_INTAKE_POLICY.max_paper_bytes,
        on_upload=_handle_upload,
    ).classes("w-full").props("flat bordered dense accept=.pdf,.xml,.txt,.md,.csv,.tsv")

    return papers_input


def build_launcher(
    client: ControlPlaneClient,
    options: RunOptions | None,
    *,
    requested_by: Callable[[], str],
    on_started: OnRunStarted,
    on_error: Callable[[str], None],
) -> None:
    """Render the New Run launcher (one-click offline Demo Run + custom Live/Demo Run form)."""

    def bind(
        button: ui.button, submit: Callable[[], Awaitable[RunStatusView]], error: str, refused: str
    ) -> None:
        async def start() -> None:
            if not button.enabled:
                return
            button.disable()
            try:

                async def launch() -> None:
                    await on_started(await submit())

                await run_ui_action(
                    launch, on_error=on_error, error_prefix=error, api_error_prefix=refused
                )
            finally:
                button.enable()

        button.on("click", start, throttle=0.5, trailing_events=False)

    default_bucket = options.default_bucket or "" if options else ""
    live_source = (
        options.default_reuse_bucket
        if options and options.default_reuse_bucket
        else "configured bucket"
    )
    default_mode: RunMode = options.default_mode if options else "live"

    with ui.column().classes("w-full gap-3").mark("run-launcher"):
        ui.label("New Run").classes("text-subtitle1 font-bold")
        with ui.card().classes("w-full p-3 bg-teal-50 border border-teal-200 shadow-none"):
            ui.label("Zero-GPU Demo Run (Offline)").classes("text-xs font-bold text-teal-9")
            ui.label(
                "Replays a recorded run through the real 4 stages and 3 gates: "
                "no cloud keys, no GPU, $0."
            ).classes("text-[11px] text-grey-8")
            scenarios = {s.name: s for s in options.demo_scenarios} if options else {}
            scenario_select = (
                ui.select(
                    options={
                        name: f"{name} ({s.target_count} targets)" for name, s in scenarios.items()
                    },
                    value=options.default_demo_scenario if options else None,
                    label="Recorded run",
                )
                .classes("w-full")
                .props("dense")
                .mark("select-demo-scenario")
            )
            source_label = ui.label().classes("text-[11px] text-grey-7")
            source_label.bind_text_from(
                scenario_select,
                "value",
                backward=lambda name: scenarios[name].source if name in scenarios else "",
            )

            demo_checkpoint = _checkpoint("demo-review-checkpoint")
            demo_reuse = ui.checkbox("Reuse previous demo results").mark("demo-reuse")

            demo = LaunchIntent()

            async def launch_demo() -> RunStatusView:
                body = StartDemoRunBody(
                    scenario=scenario_select.value or None,
                    review_checkpoint=str(demo_checkpoint.value or "").strip() or None,
                    reuse=bool(demo_reuse.value),
                    requested_by=requested_by() or None,
                )
                return await demo.send(body, client.start_demo_run)

            demo_button = (
                ui.button("Launch Demo Run", icon="play_arrow")
                .props("color=primary unelevated dense")
                .classes("w-full mt-2")
                .mark("btn-launch-demo")
            )
            bind(demo_button, launch_demo, "Demo launch failed", "Demo launch refused")

        with ui.expansion("Custom Run (Local / s3:// FASTQ)", icon="science").classes(
            "w-full border rounded"
        ):
            sample_input = (
                ui.input("Sample ID", placeholder="e.g. NA12878").classes("w-full").props("dense")
            )
            question_input = (
                ui.textarea(
                    "Research Question",
                    placeholder="What genomic variant or SNV do you want to investigate?",
                )
                .classes("w-full")
                .props("dense rows=2")
            )
            checkpoint = _checkpoint("custom-review-checkpoint")
            fastq_input = (
                ui.textarea(
                    "FASTQ Inputs (local paths or s3:// URIs, one per line — used in place)",
                    placeholder="/data/sample_R1.fastq.gz\n/data/sample_R2.fastq.gz",
                )
                .classes("w-full")
                .props("dense rows=2")
            )
            mode_select = (
                ui.select(
                    options=list(options.modes) if options is not None else ["live", "demo"],
                    value=default_mode,
                    label="Mode",
                )
                .classes("w-full")
                .props("dense")
            )
            bucket_mode_select = (
                ui.select(
                    options={
                        "configured_bucket": "Configured / Target Bucket",
                        "same_as_fastq": "Same Bucket as s3:// FASTQs",
                    },
                    value="configured_bucket",
                    label="Bucket Selection",
                )
                .classes("w-full")
                .props("dense")
            )
            bucket_input = (
                ui.input("Target Bucket", value=default_bucket, placeholder="my-traceome-bucket")
                .classes("w-full")
                .props("dense")
            )
            reuse = ui.checkbox("Look for matching references and results")
            source = (
                ui.input(
                    "Trusted reuse bucket",
                    placeholder=f"Live default {live_source}, demo uses target bucket",
                )
                .classes("w-full")
                .bind_visibility_from(reuse, "value")
            )
            targets_input = (
                ui.textarea(
                    "Target Hints (optional, one per line)",
                    placeholder="rs4149056\nchr12:21178615 T>C",
                )
                .classes("w-full")
                .props("dense rows=2")
            )
            papers_input = paper_inputs(client, on_error)

            custom = LaunchIntent()

            async def submit_custom() -> RunStatusView:
                fastqs = _parse_lines(str(fastq_input.value or ""))
                bmode: BucketMode = (
                    "same_as_fastq"
                    if bucket_mode_select.value == "same_as_fastq"
                    else "configured_bucket"
                )
                rmode: RunMode = "demo" if mode_select.value == "demo" else "live"
                cmd = StartRunCommand(
                    sample_id=str(sample_input.value or "").strip(),
                    research_question=str(question_input.value or "").strip(),
                    review_checkpoint=str(checkpoint.value or "").strip() or None,
                    fastq_inputs=fastqs,
                    paper_paths=_parse_lines(str(papers_input.value or "")),
                    target_hints=_parse_lines(str(targets_input.value or "")),
                    bucket=str(bucket_input.value or "").strip() or None,
                    bucket_mode=bmode,
                    reuse=bool(reuse.value),
                    reuse_bucket=(str(source.value or "").strip() or None) if reuse.value else None,
                    mode=rmode,
                    requested_by=requested_by() or None,
                )
                return await custom.send(cmd, client.start_run)

            custom_button = (
                ui.button("Start Run", icon="rocket_launch")
                .props("color=primary unelevated dense")
                .classes("w-full mt-2")
                .mark("btn-start-custom")
            )
            bind(custom_button, submit_custom, "Invalid run inputs", "Start run refused")
