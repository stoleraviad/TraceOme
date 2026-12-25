"""Capture an offline demo from launch to replay. Only the heartbeat is injected.

Run with uv run --with playwright python scripts/capture_web_screenshots.py [OUT_DIR].
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from playwright.sync_api import Page, expect, sync_playwright

from traceome.domain.ports import JobObservation
from traceome.interfaces.api import background_server, create_app
from traceome.interfaces.runtime import build_runtime
from traceome.settings import Settings
from traceome.workflows.milestones import MilestoneProjectionCursor

OUT_DIR = Path(".traceome/screenshots")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(url: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.is_success:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"Timed out waiting for {url}")


def _find_chromium() -> str | None:
    if explicit := os.environ.get("CHROMIUM"):
        return explicit
    cache = Path(
        os.environ.get("PLAYWRIGHT_BROWSERS_PATH", Path.home() / ".cache" / "ms-playwright")
    )
    if not cache.exists():
        return None
    for pattern in (
        "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell",
        "chromium-*/chrome-linux64/chrome",
    ):
        matches = sorted(cache.glob(pattern), reverse=True)
        if matches:
            return str(matches[0])
    return None


def _heartbeat_runtime_factory(settings: Settings, **kwargs: Any) -> Any:
    """Wrap the demo runtime to emit an observable Stage 2 heartbeat for screenshot 03."""
    on_heartbeat = kwargs.get("on_heartbeat")
    ctx = build_runtime(settings, **kwargs)
    orig_coordinator = ctx.coordinator

    class _WrappedCtx:
        def __getattr__(self, name: str) -> Any:
            return getattr(ctx, name)

        def coordinator(self, store: Any) -> Any:
            coord = orig_coordinator(store)
            orig_advance = coord.advance

            class _WrappedCoord:
                async def advance(
                    self, store_arg: Any, *, cursor: MilestoneProjectionCursor | None = None
                ) -> Any:
                    events = store_arg.events()
                    has_gate1_decision = any(
                        e.event_type == "ReviewDecisionRecorded" for e in events
                    )
                    has_outputs = any(e.event_type == "ExecutionOutputsVerified" for e in events)
                    if has_gate1_decision and not has_outputs and on_heartbeat is not None:
                        on_heartbeat(
                            JobObservation(
                                job_id="pb-demo-h100",
                                name="Simulated demo · parabricks-fq2bam",
                                status="running",
                                detail="aligning SRR7145496 reads on WBcel235",
                            )
                        )
                        await asyncio.sleep(1.5)
                    return await orig_advance(store_arg, cursor=cursor)

            return _WrappedCoord()

    return _WrappedCtx()


def _check_covered_review(page: Page) -> None:
    """Neither panel may leave the pending decision in the keyboard focus order."""
    note = page.get_by_role("textbox", name="Your words / decision note")
    note.focus()
    page.set_viewport_size({"width": 720, "height": 810})
    expect(page.get_by_role("button", name="Launch Demo Run")).to_be_hidden()
    expect(note).to_be_focused()
    approve = page.get_by_role("button", name="Approve", exact=True, include_hidden=True)
    for label, dismiss in (("Toggle runs and launcher", "Close runs"), ("Feed", "Close feed")):
        toggle = page.get_by_role("button", name=label, exact=True)
        close = page.get_by_role("button", name=dismiss, exact=True)
        toggle.press("Enter")
        expect(close).to_be_focused()
        approve.focus()
        expect(close).to_be_focused()
        page.keyboard.press("Escape")
        expect(toggle).to_be_focused()
        approve.focus()
        expect(approve).to_be_focused()
    page.set_viewport_size({"width": 1280, "height": 800})


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    web_port = _free_port()
    web_url = f"http://127.0.0.1:{web_port}"

    with (
        tempfile.TemporaryDirectory(prefix="traceome-shots-") as tmp,
        background_server(
            create_app(
                Settings(data_dir=Path(tmp)),
                runtime_factory=_heartbeat_runtime_factory,
                poll_interval=0.05,
            )
        ) as api_url,
    ):
        env = dict(os.environ)
        env["TRACEOME_DATA_DIR"] = tmp
        web_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "traceome.interfaces.cli",
                "web",
                "--api-url",
                api_url,
                "--host",
                "127.0.0.1",
                "--port",
                str(web_port),
            ],
            env=env,
        )
        try:
            _wait_http(web_url)

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, executable_path=_find_chromium())
                page = browser.new_page(viewport={"width": 1280, "height": 800})
                page.route(
                    "**/*",
                    lambda route: (
                        route.continue_()
                        if route.request.url.startswith(web_url + "/")
                        else route.abort()
                    ),
                )

                def capture(name: str) -> None:
                    page.screenshot(path=out_dir / name, animations="disabled")
                    print(f"captured {name}", flush=True)

                page.goto(f"{web_url}/controls", wait_until="networkidle")
                page.wait_for_selector("text=Launch Demo Run", timeout=15000)
                capture("01-launcher.png")

                page.get_by_role("button", name="Launch Demo Run").click()
                page.wait_for_selector("text=Gate 1 · Execution Plan Review", timeout=20000)
                capture("02-gate1-and-live-feed.png")

                page.get_by_role("button", name="Approve").click()
                page.wait_for_selector(
                    "text=Stage 2 Heartbeat: Simulated demo · parabricks-fq2bam", timeout=15000
                )
                capture("03-live-stage2-heartbeat.png")

                page.wait_for_selector("text=Gate 2 · Investigation Review", timeout=30000)
                capture("04-gate2.png")
                _check_covered_review(page)

                page.get_by_role("button", name="Approve").click()
                page.wait_for_selector("text=Gate 3 · Report Publication Review", timeout=30000)
                page.wait_for_selector("text=TraceOme Grounded Report", timeout=10000)
                capture("05-gate3-frozen-draft.png")

                page.get_by_role("button", name="Approve").click()
                page.wait_for_selector("text=Published ·", timeout=30000)
                page.wait_for_selector("text=Run Actuals", timeout=30000)
                capture("06-grounded-report.png")

                page.get_by_role("link", name="Open workspace").click()
                page.locator('#desk[data-stage="reporting"] .groups').wait_for()
                assert page.locator(".jstage").count() == 4
                capture("07-journey-report.png")
                run_id = page.url.split("/workspace/")[1].split("?")[0]
                page.get_by_role("navigation", name="Saved run").get_by_role(
                    "link", name="Explore"
                ).click()
                page.locator(f'#explore[data-run="{run_id}"]').wait_for()
                assert page.locator("#explore").get_attribute("data-report")
                page.get_by_role("link", name="Journey", exact=True).click()
                page.locator('#desk[data-stage="reporting"] .groups').wait_for()

                page.locator('#journey [data-name="investigation"] .stage-link').click()
                page.locator('#desk[data-stage="investigation"] .finding').first.wait_for()
                capture("08-journey-investigation.png")

                page.locator("#jump-reviews > summary").click()
                page.locator("#jump-reviews a").first.click()
                page.locator('#desk[data-stage="planning"] .replay').wait_for()
                assert not page.locator('a[href^="/controls"]').count()
                capture("09-journey-replay.png")
                browser.close()
        finally:
            web_proc.terminate()
            try:
                web_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                web_proc.kill()
                web_proc.wait()


if __name__ == "__main__":
    main()
