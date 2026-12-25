"""FastAPI control plane and SSE stream contracts."""

import asyncio
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from traceome import __version__
from traceome.domain.activity import FeedItem
from traceome.domain.ports import JobObservation
from traceome.domain.publication import ReportEntryPage
from traceome.interfaces.api import create_app
from traceome.interfaces.api.runner import (
    HeartbeatNotice,
    InProcessRunRunner,
    NoticeStream,
    RunBusyError,
    StatusNotice,
)
from traceome.interfaces.cli import build_parser
from traceome.interfaces.commands import (
    PublishedReportView,
    RunOptions,
    RunStatusView,
    RunSummary,
    StartRunCommand,
    SubmitReviewCommand,
)
from traceome.interfaces.demo import build_demo_fastqs, default_scenario
from traceome.interfaces.runtime import RuntimeContext, build_runtime
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings

MISSING_RUN_ID = "7c14cb89-c6b0-4c2f-b97f-17ab241ddff7"
MISSING_EVENT_ID = "faf6df90-0a85-481c-9b0c-d6ec3b5ebde6"


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", **overrides)  # type: ignore[call-arg]


def _demo_start_payload(tmp_path: Path) -> dict[str, Any]:
    scenario = default_scenario()
    r1, r2 = build_demo_fastqs(tmp_path / "fastqs", scenario)
    cmd = StartRunCommand(
        sample_id=scenario.sample_id,
        research_question=scenario.research_question,
        fastq_inputs=(str(r1), str(r2)),
        mode="demo",
    )
    return cmd.model_dump(mode="json")


@dataclass(frozen=True)
class SseFrame:
    event: str
    data: dict[str, Any]
    event_id: str | None = None


def _parse_sse_lines(lines: list[str]) -> list[SseFrame]:
    frames: list[SseFrame] = []
    event_name = "message"
    event_id: str | None = None
    data_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data_lines:
                frames.append(
                    SseFrame(
                        event=event_name,
                        data=json.loads("\n".join(data_lines)),
                        event_id=event_id,
                    )
                )
            event_name = "message"
            event_id = None
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event_name = value
        elif field == "id":
            event_id = value
        elif field == "data":
            data_lines.append(value)
    return frames


async def _wait_for_state(
    client: httpx.AsyncClient,
    run_id: str,
    wanted: set[str],
    *,
    timeout: float = 10.0,
) -> RunStatusView:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = await client.get(f"/runs/{run_id}")
        assert resp.status_code == 200
        status = RunStatusView.model_validate(resp.json())
        if status.state in wanted and resp.headers.get("x-traceome-active") == "false":
            return status
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach {wanted} within {timeout}s")


def test_health_and_options(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path, s3_bucket="lab-bucket"))

    async def scenario() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok", "version": __version__}

            opts = await client.get("/options")
            assert opts.status_code == 200
            parsed = RunOptions.model_validate(opts.json())
            assert parsed.default_bucket == "lab-bucket"
            assert parsed.version == __version__

    asyncio.run(scenario())


def test_demo_e2e_http_and_sse(tmp_path: Path) -> None:
    from traceome.domain.item_trace import ItemTrace, QuestionIndex

    settings = _settings(tmp_path)
    app = create_app(settings, poll_interval=0.02, keepalive_interval=5.0)
    payload = _demo_start_payload(tmp_path)
    payload["target_hints"] = list(default_scenario().target_hints)

    async def scenario() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            started = await client.post("/runs", json=payload)
            assert started.status_code == 202
            initial = RunStatusView.model_validate(started.json())
            run_id = initial.run_id

            listed = await client.get("/runs")
            assert listed.status_code == 200
            summaries = [RunSummary.model_validate(item) for item in listed.json()]
            assert any(s.run_id == run_id for s in summaries)

            sse_lines: list[str] = []

            async def consume_sse() -> None:
                async with client.stream("GET", f"/runs/{run_id}/events") as resp:
                    assert resp.status_code == 200
                    assert resp.headers["content-type"].startswith("text/event-stream")
                    async for line in resp.aiter_lines():
                        sse_lines.append(line)

            sse_task = asyncio.create_task(consume_sse())

            gate1 = await _wait_for_state(client, run_id, {"paused"})
            assert gate1.pending_review is not None
            assert gate1.pending_review.kind == "gate1"
            trace_path = f"/runs/{run_id}/trace"
            assert (await client.get(trace_path)).status_code == 409
            questions_path = f"{trace_path}/questions"
            assert (await client.get(questions_path)).status_code == 409
            g1_resp = await client.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "approve",
                    "reason": "proceed",
                },
            )
            assert g1_resp.status_code == 202

            reviewed: list[ItemTrace] = []
            while True:
                status = await _wait_for_state(client, run_id, {"paused", "completed", "stopped"})
                if status.state == "completed":
                    break
                assert status.state == "paused"
                assert status.pending_review is not None
                anchor = status.pending_review.request_event_id
                response = await client.get(trace_path, params={"anchor_id": anchor})
                assert response.status_code == 200, response.text
                trace = ItemTrace.model_validate_json(response.text)
                assert trace.anchor_id == anchor and trace.scope == status.pending_review.kind
                assert len(trace.items) == len(default_scenario().target_hints)
                questions = await client.get(questions_path, params={"anchor_id": anchor})
                assert questions.headers["Cache-Control"] == "no-store"
                assert QuestionIndex.model_validate_json(questions.text) == trace.question_index()
                assert not trace.question_history.questions
                reviewed.append(trace)
                rev = await client.post(
                    f"/runs/{run_id}/reviews",
                    json={
                        "request_event_id": status.pending_review.request_event_id,
                        "action": "approve",
                    },
                )
                assert rev.status_code == 202

            await asyncio.wait_for(sse_task, timeout=5.0)
            frames = _parse_sse_lines(sse_lines)
            feed_frames = [f for f in frames if f.event == "feed"]
            status_frames = [f for f in frames if f.event == "status"]

            assert feed_frames
            parsed_items = [FeedItem.model_validate(f.data) for f in feed_frames]
            final_feed = RunService(settings).get_feed(run_id)
            assert [item.event_id for item in parsed_items] == [
                item.event_id for item in final_feed.items
            ]
            assert any(item.event_type == "GroundedReportPublished" for item in parsed_items)
            assert status_frames
            assert any(f.data["active"] is True for f in status_frames)
            assert status_frames[-1].data["status"]["state"] == "completed"
            assert status_frames[-1].data["active"] is False

            report_resp = await client.get(f"/runs/{run_id}/report")
            assert report_resp.status_code == 200
            report = PublishedReportView.model_validate(report_resp.json())
            assert report.markdown_artifact is not None
            assert [view.scope for view in reviewed] == ["gate2", "gate3"]
            trace = reviewed[-1]
            entries_path = f"/runs/{run_id}/report/entries"
            assert (
                await client.get(entries_path, params={"anchor_id": trace.anchor_id})
            ).status_code == 409
            query = {"anchor_id": report.report_id}
            page = await client.get(entries_path, params={**query, "limit": "3", "offset": "2"})
            assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
            parsed = ReportEntryPage.model_validate_json(page.text)
            assert parsed.entries == report.sections.entries[2:5]
            assert parsed.next_offset == 5 and parsed.total == report.sections.entry_count
            assert sum(g.count for g in parsed.groups) == parsed.total
            assert parsed.filters.group_by == "outcome"
            assert (
                parsed.context.research_question == report.sections.run_metadata.research_question
            )
            focus = {**query, "group_by": "target", "outcome": "no_coverage", "limit": "1"}
            narrowed = await client.get(entries_path, params=focus)
            part = ReportEntryPage.model_validate_json(narrowed.text)
            assert part.matched == 6 and part.total == 49 and part.next_offset == 1
            assert [(g.value, g.count) for g in part.groups] == [("position", 6)]
            assert part.entries[0].status == "no_coverage"
            assert part.descriptions[0].target == "position"
            assert part.descriptions[0].origin == "user_request"
            assert part.context.mode == "demo"
            for axis in ("depth", "quality"):
                grouping = {**query, "group_by": axis, "limit": "1"}
                overview = await client.get(entries_path, params=grouping)
                grouped = ReportEntryPage.model_validate_json(overview.text)
                assert grouped.total == 49 and sum(g.count for g in grouped.groups) == 49
                assert {g.value for g in grouped.groups} >= {"below_limit", "meets_limit"}
                for group in grouped.groups:
                    result = await client.get(entries_path, params={**grouping, axis: group.value})
                    selected = ReportEntryPage.model_validate_json(result.text)
                    assert selected.matched == group.count
                    assert len(selected.entries) == 1

            exact = {
                **query,
                "basis_digest": part.basis_digest,
                "claim_id": part.entries[0].claim_id,
            }
            one = await client.get(entries_path, params=exact)
            assert ReportEntryPage.model_validate_json(one.text).entries == part.entries
            mismatch = await client.get(entries_path, params={**exact, "basis_digest": "0" * 64})
            assert mismatch.status_code == 409 and mismatch.json()["error"] == "report_changed"
            repeated = await client.get(
                entries_path, params=[*query.items(), ("target", "position"), ("target", "allele")]
            )
            assert repeated.status_code == 400
            filtered = await client.get(entries_path, params={**focus, "target": "allele"})
            different = ReportEntryPage.model_validate_json(filtered.text)
            assert different.matched == 0 and different.total == 49
            assert {g.value: g.count for g in different.groups} == {"position": 6, "allele": 0}
            for label, count in [
                ("Variant present", 16),
                ("No coverage", 6),
                ("No usable call", 6),
                ("Low confidence", 15),
                ("low_CONFIDENCE", 15),
                ("Reference confirmed", 9),
                ("Different allele or anomaly", 3),
            ]:
                result = await client.get(entries_path, params={**query, "search": label})
                assert ReportEntryPage.model_validate_json(result.text).matched == count
            for bad in ({"group_by": "invented"}, {"outcome": "typo"}, {"oucome": "stated"}):
                rejection = await client.get(entries_path, params={**query, **bad})
                assert rejection.status_code == 422
            assert (
                await client.get(entries_path, params={**query, "limit": "101"})
            ).status_code == 422
            stale = await client.get(trace_path, params={"anchor_id": trace.anchor_id})
            assert stale.status_code == 409
            focused = await client.get(
                trace_path,
                params={"claim_id": trace.items[0].card.claim_id, "anchor_id": report.report_id},
            )
            published = ItemTrace.model_validate_json(focused.text)
            assert published.scope == "published"
            assert published.basis_digest == report.basis_digest
            assert published.items == trace.items[:1]
            assert published.reviews[-1].kind == "gate3"
            assert published.reviews[-1].receipt is not None
            assert published.event_count > trace.event_count

            art_id = report.markdown_artifact.artifact_id
            art_resp = await client.get(f"/runs/{run_id}/artifacts/{art_id}")
            assert art_resp.status_code == 200
            assert art_resp.headers["content-type"].startswith(report.markdown_artifact.media_type)
            assert len(art_resp.content) == report.markdown_artifact.byte_count

            missing_art = await client.get(f"/runs/{run_id}/artifacts/sha256:{'0' * 64}")
            assert missing_art.status_code == 404
            assert missing_art.json()["error"] == "artifact_not_found"

    asyncio.run(scenario())


def test_sse_streams_live_stage2_heartbeats(tmp_path: Path) -> None:
    subscribed = threading.Event()
    expected_obs = JobObservation(
        job_id="job-gpu-1",
        name="parabricks-gpu",
        status="running",
        log_tail="running fq2bam...",
    )

    def hb_runtime_factory(settings: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(settings, **kwargs)
        on_heartbeat = kwargs.get("on_heartbeat")
        orig_coordinator = ctx.coordinator

        class _HbCoordinator:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            async def advance(self, store: Any, **kwargs: Any) -> Any:
                subscribed.wait(timeout=5.0)
                if on_heartbeat is not None:
                    on_heartbeat(expected_obs)
                return await self._inner.advance(store, **kwargs)

        class _WrappedContext:
            def __getattr__(self, name: str) -> Any:
                return getattr(ctx, name)

            def coordinator(self, store: Any) -> Any:
                return _HbCoordinator(orig_coordinator(store))

        return _WrappedContext()  # type: ignore[return-value]

    app = create_app(
        _settings(tmp_path),
        runtime_factory=hb_runtime_factory,
        poll_interval=0.02,
    )
    payload = _demo_start_payload(tmp_path)

    async def scenario() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            started = await client.post("/runs", json=payload)
            assert started.status_code == 202
            run_id = started.json()["run_id"]

            sse_lines: list[str] = []

            async def consume_sse() -> None:
                async with client.stream("GET", f"/runs/{run_id}/events") as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        sse_lines.append(line)

            sse_task = asyncio.create_task(consume_sse())
            # Give the SSE endpoint a moment to register its subscription, then release advance()
            await asyncio.sleep(0.05)
            subscribed.set()

            gate1 = await _wait_for_state(client, run_id, {"paused"})
            assert gate1.pending_review is not None
            aborted = await client.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "abort",
                },
            )
            assert aborted.status_code == 200

            await asyncio.wait_for(sse_task, timeout=5.0)
            frames = _parse_sse_lines(sse_lines)
            hb_frames = [f for f in frames if f.event == "heartbeat"]
            assert len(hb_frames) == 1
            assert JobObservation.model_validate(hb_frames[0].data) == expected_obs

    asyncio.run(scenario())


def test_abort_returns_200_and_locks_ended_run(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), poll_interval=0.02)
    payload = _demo_start_payload(tmp_path)

    async def scenario() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            started = await client.post("/runs", json=payload)
            run_id = started.json()["run_id"]
            gate1 = await _wait_for_state(client, run_id, {"paused"})
            assert gate1.pending_review is not None

            aborted = await client.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "abort",
                    "reason": "stop now",
                },
            )
            assert aborted.status_code == 200
            assert aborted.json()["state"] == "stopped"

            resumed = await client.post(f"/runs/{run_id}/resume")
            assert resumed.status_code == 409
            assert resumed.json()["error"] == "run_ended"

            re_review = await client.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "approve",
                },
            )
            assert re_review.status_code == 409
            assert re_review.json()["error"] == "run_ended"

            closing = await client.get(f"/runs/{run_id}/report")
            assert closing.status_code == 200
            body = closing.json()
            assert body["kind"] == "stopped"
            assert body["sections"]["stop"]["abort"]["reason"] == "stop now"
            assert [n["status"] for n in body["run_path"]] == ["stopped"] + ["not_executed"] * 3

    asyncio.run(scenario())


def test_busy_lock_and_non_blocking_event_loop(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()

    def slow_runtime_factory(settings: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(settings, **kwargs)

        class _SlowCoordinator:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            async def advance(self, store: Any, **kwargs: Any) -> Any:
                entered.set()
                release.wait(timeout=5.0)
                return await self._inner.advance(store, **kwargs)

        orig_coordinator = ctx.coordinator

        class _WrappedContext:
            def __getattr__(self, name: str) -> Any:
                return getattr(ctx, name)

            def coordinator(self, store: Any) -> Any:
                return _SlowCoordinator(orig_coordinator(store))

        return _WrappedContext()  # type: ignore[return-value]

    app = create_app(
        _settings(tmp_path),
        runtime_factory=slow_runtime_factory,
        poll_interval=0.02,
    )
    payload = _demo_start_payload(tmp_path)

    async def scenario() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            started = await client.post("/runs", json=payload)
            assert started.status_code == 202
            run_id = started.json()["run_id"]

            assert await asyncio.to_thread(entered.wait, 5.0)

            health = await client.get("/health")
            assert health.status_code == 200

            listed = await client.get("/runs")
            assert listed.status_code == 200
            summary = next(r for r in listed.json() if r["run_id"] == run_id)
            assert summary["active"] is True

            busy_resume = await client.post(f"/runs/{run_id}/resume")
            assert busy_resume.status_code == 409
            assert busy_resume.json()["error"] == "run_busy"

            busy_review = await client.post(
                f"/runs/{run_id}/reviews",
                json={"request_event_id": MISSING_EVENT_ID, "action": "approve"},
            )
            assert busy_review.status_code == 409
            assert busy_review.json()["error"] == "run_busy"

            release.set()
            paused = await _wait_for_state(client, run_id, {"paused"})
            assert paused.pending_review is not None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_sse_reconnect_and_level_filter(tmp_path: Path, backend: str) -> None:
    settings = _settings(tmp_path, store_backend=backend, executor_backend="in_process")
    svc = RunService(settings)
    scenario = default_scenario()
    r1, r2 = build_demo_fastqs(tmp_path / "fastqs", scenario)
    status = svc.start_run(
        StartRunCommand(
            sample_id=scenario.sample_id,
            research_question=scenario.research_question,
            fastq_inputs=(str(r1), str(r2)),
            mode="demo",
        )
    )
    assert status.pending_review is not None
    svc.submit_review(
        SubmitReviewCommand(
            run_id=status.run_id,
            request_event_id=status.pending_review.request_event_id,
            action="abort",
        )
    )
    run_id = status.run_id
    app = create_app(settings, poll_interval=0.02)

    async def check() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            r_all = await client.get(f"/runs/{run_id}/events?levels=key,step,quiet")
            assert r_all.status_code == 200
            frames_all = _parse_sse_lines(r_all.text.splitlines())
            feed_all = [f for f in frames_all if f.event == "feed"]
            assert any(f.data["event_type"] == "RunConfigured" for f in feed_all)

            r_key = await client.get(f"/runs/{run_id}/events?levels=key")
            assert r_key.status_code == 200
            feed_key = [f for f in _parse_sse_lines(r_key.text.splitlines()) if f.event == "feed"]
            assert feed_key
            assert all(f.data["level"] == "key" for f in feed_key)

            cutoff = int(feed_all[1].event_id or "0")
            r_resume = await client.get(
                f"/runs/{run_id}/events?levels=key,step,quiet",
                headers={"Last-Event-ID": str(cutoff)},
            )
            assert r_resume.status_code == 200
            feed_resumed = [
                f for f in _parse_sse_lines(r_resume.text.splitlines()) if f.event == "feed"
            ]
            assert all(f.data["seq"] > cutoff for f in feed_resumed)
            assert all(
                f.event in {"feed", "status"} for f in _parse_sse_lines(r_resume.text.splitlines())
            )
            rows = [f.data for f in feed_all]
            seqs = [r["seq"] for r in rows]
            final = seqs[-1]
            path = f"/runs/{run_id}/events?levels=key,step,quiet&after_seq=1"
            done = await client.get(path, headers={"Last-Event-ID": str(final)})
            assert [frame.event for frame in _parse_sse_lines(done.text.splitlines())] == ["status"]
            request = next(r for r in rows if r["event_type"] == "ReviewRequested")
            answer = next(r for r in rows if r["event_type"] == "ReviewDecisionRecorded")
            assert request["changed_at"] == answer["seq"]
            for through in (request["seq"], answer["seq"] - 1, answer["seq"], final):
                replay = await client.get(path, headers={"Last-Event-ID": str(through)})
                changes = _parse_sse_lines(replay.text.splitlines())
                assert changes[-1].event == "status"
                assert [f.data for f in changes if f.event == "feed_update"] == (
                    [request] if through < answer["seq"] else []
                )
                assert [f.data for f in changes if f.event == "feed"] == [
                    r for r in rows if r["seq"] > through
                ]
                ids = [int(f.event_id) for f in changes if f.event_id]
                assert ids == sorted(set(ids)) and all(i > through for i in ids)
                if through < answer["seq"]:
                    assert changes[0].event == "feed_update" and changes[0].event_id is None

            r_bad = await client.get(f"/runs/{run_id}/events?levels=bogus")
            assert r_bad.status_code == 400
            assert r_bad.json()["error"] == "invalid_feed_level"

    asyncio.run(check())


@pytest.mark.parametrize(
    ("method", "path", "body", "expected_status", "expected_error"),
    [
        ("GET", "/runs/not-a-uuid", None, 400, "run_id_invalid"),
        ("GET", f"/runs/{MISSING_RUN_ID}", None, 404, "run_not_found"),
        ("GET", f"/runs/{MISSING_RUN_ID}/report", None, 404, "run_not_found"),
        ("GET", f"/runs/{MISSING_RUN_ID}/events", None, 404, "run_not_found"),
        ("POST", f"/runs/{MISSING_RUN_ID}/resume", None, 404, "run_not_found"),
        (
            "POST",
            "/runs/not-a-uuid/reviews",
            {"request_event_id": MISSING_EVENT_ID, "action": "approve"},
            400,
            "run_id_invalid",
        ),
        (
            "POST",
            f"/runs/{MISSING_RUN_ID}/reviews",
            {"request_event_id": MISSING_EVENT_ID, "action": "approve"},
            404,
            "run_not_found",
        ),
        (
            "POST",
            "/runs",
            {
                "sample_id": "S1",
                "research_question": "Q?",
                "fastq_inputs": ["/nonexistent/file.fastq.gz"],
                "mode": "demo",
            },
            400,
            "fastq_input_refused",
        ),
    ],
)
def test_error_mapping(
    tmp_path: Path,
    method: str,
    path: str,
    body: dict[str, Any] | None,
    expected_status: int,
    expected_error: str,
) -> None:
    app = create_app(_settings(tmp_path))

    async def check() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            resp = await client.request(method, path, json=body)
            assert resp.status_code == expected_status
            assert resp.json()["error"] == expected_error

    asyncio.run(check())


def test_review_refusal_and_report_not_published(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), poll_interval=0.02)
    payload = _demo_start_payload(tmp_path)

    async def check() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            started = await client.post("/runs", json=payload)
            run_id = started.json()["run_id"]
            gate1 = await _wait_for_state(client, run_id, {"paused"})
            assert gate1.pending_review is not None

            rep = await client.get(f"/runs/{run_id}/report")
            assert rep.status_code == 409
            assert rep.json()["error"] == "report_not_published"

            unk = await client.post(
                f"/runs/{run_id}/reviews",
                json={"request_event_id": MISSING_EVENT_ID, "action": "approve"},
            )
            assert unk.status_code == 404
            assert unk.json()["error"] == "review_unknown"

            illegal = await client.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "continue",
                },
            )
            assert illegal.status_code == 400
            assert illegal.json()["error"] == "review_decision_illegal"

            bad_body = await client.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "amend",
                },
            )
            assert bad_body.status_code == 422

    asyncio.run(check())


def test_sse_lifecycle_transitions_and_filtered_abort(tmp_path: Path) -> None:
    """A1 + B2: SSE emits initial status, active=True on resume, and closes filtered stream on abort."""
    settings = _settings(tmp_path)
    app = create_app(settings, poll_interval=0.02, keepalive_interval=5.0)
    payload = _demo_start_payload(tmp_path)

    async def scenario() -> None:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            started = await client.post("/runs", json=payload)
            run_id = started.json()["run_id"]
            gate1 = await _wait_for_state(client, run_id, {"paused"})
            assert gate1.pending_review is not None

            sse_lines: list[str] = []

            async def consume_filtered() -> None:
                async with client.stream("GET", f"/runs/{run_id}/events?levels=step") as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        sse_lines.append(line)

            sse_task = asyncio.create_task(consume_filtered())
            await asyncio.sleep(0.05)

            aborted = await client.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "abort",
                },
            )
            assert aborted.status_code == 200
            await asyncio.wait_for(sse_task, timeout=5.0)

            frames = _parse_sse_lines(sse_lines)
            status_frames = [f for f in frames if f.event == "status"]
            assert len(status_frames) >= 2
            assert status_frames[0].data["status"]["state"] == "paused"
            assert status_frames[0].data["active"] is False
            assert status_frames[-1].data["status"]["state"] == "stopped"
            assert status_frames[-1].data["active"] is False

    asyncio.run(scenario())


def test_shutdown_drains_writer_thread_and_caller_cancel_keeps_ownership(tmp_path: Path) -> None:
    """B1: shutdown waits for real thread completion; cancelling a caller never releases ownership."""
    settings = _settings(tmp_path)
    svc = RunService(settings)
    scenario_cfg = default_scenario()
    r1, r2 = build_demo_fastqs(tmp_path / "fastqs", scenario_cfg)
    initial = svc.start_run(
        StartRunCommand(
            sample_id=scenario_cfg.sample_id,
            research_question=scenario_cfg.research_question,
            fastq_inputs=(str(r1), str(r2)),
            mode="demo",
        ),
        advance=False,
    )
    run_id = initial.run_id

    entered = threading.Event()
    release = threading.Event()

    def slow_runtime_factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        orig_coordinator = ctx.coordinator

        class _SlowCoordinator:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            async def advance(self, store: Any, **kwargs: Any) -> Any:
                entered.set()
                release.wait(timeout=5.0)
                return await self._inner.advance(store, **kwargs)

        class _WrappedContext:
            def __getattr__(self, name: str) -> Any:
                return getattr(ctx, name)

            def coordinator(self, store: Any) -> Any:
                return _SlowCoordinator(orig_coordinator(store))

        return _WrappedContext()  # type: ignore[return-value]

    async def check() -> None:
        runner1 = InProcessRunRunner(settings, runtime_factory=slow_runtime_factory)
        fn_entered = threading.Event()
        fn_release = threading.Event()

        def blocking_fn() -> RunStatusView:
            fn_entered.set()
            fn_release.wait(timeout=5.0)
            return initial

        caller = asyncio.create_task(
            runner1.run_and_maybe_advance(run_id, blocking_fn, should_advance=lambda _: False)
        )
        assert await asyncio.to_thread(fn_entered.wait, 5.0)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller

        assert runner1.is_running(run_id) is True
        with pytest.raises(RunBusyError):
            await runner1.submit_advance(run_id)

        fn_release.set()
        await runner1.shutdown()
        assert runner1.is_running(run_id) is False

        runner2 = InProcessRunRunner(settings, runtime_factory=slow_runtime_factory)
        await runner2.submit_advance(run_id, initial_status=initial)
        assert await asyncio.to_thread(entered.wait, 5.0)

        shutdown_task = asyncio.create_task(runner2.shutdown())
        await asyncio.sleep(0.05)
        assert not shutdown_task.done()
        assert runner2.is_running(run_id) is True

        with pytest.raises(RunServiceError) as exc_info:
            await runner2.submit_advance(run_id)
        assert exc_info.value.code == "runtime_unavailable"

        release.set()
        await asyncio.wait_for(shutdown_task, timeout=5.0)
        assert runner2.is_running(run_id) is False

    asyncio.run(check())


def test_sse_flushes_final_feed_items_when_run_ends_between_reads(tmp_path: Path) -> None:
    """B3: if the run ends between initial feed read and status read, RunStopped is still flushed."""
    settings = _settings(tmp_path)
    svc = RunService(settings)
    scenario_cfg = default_scenario()
    r1, r2 = build_demo_fastqs(tmp_path / "fastqs", scenario_cfg)
    paused = svc.start_run(
        StartRunCommand(
            sample_id=scenario_cfg.sample_id,
            research_question=scenario_cfg.research_question,
            fastq_inputs=(str(r1), str(r2)),
            mode="demo",
        )
    )
    assert paused.pending_review is not None
    run_id = paused.run_id
    req_event_id = paused.pending_review.request_event_id

    # Trigger an abort the first time get_status is called (right after the initial feed read).
    aborted_once = False
    orig_get_status = RunService.get_status

    def racing_get_status(self: RunService, rid: str) -> RunStatusView:
        nonlocal aborted_once
        if not aborted_once and rid == run_id:
            aborted_once = True
            self.submit_review(
                SubmitReviewCommand(run_id=run_id, request_event_id=req_event_id, action="abort"),
                resume=False,
            )
        return orig_get_status(self, rid)

    app = create_app(settings, poll_interval=0.02)

    async def check() -> None:
        mp = pytest.MonkeyPatch()
        mp.setattr(RunService, "get_status", racing_get_status)
        try:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client,
            ):
                resp = await client.get(f"/runs/{run_id}/events")
                assert resp.status_code == 200
                frames = _parse_sse_lines(resp.text.splitlines())
                feed_types = [f.data["event_type"] for f in frames if f.event == "feed"]
                status_frames = [f for f in frames if f.event == "status"]
                assert "RunStopped" in feed_types
                assert status_frames[-1].data["status"]["state"] == "stopped"
        finally:
            mp.undo()

    asyncio.run(check())


async def test_slow_sse_reader_cannot_regress_to_a_status_before_its_snapshot(
    tmp_path: Path,
) -> None:
    from contextlib import closing

    from starlette.types import Message, Receive, Scope, Send

    settings = _settings(tmp_path, executor_backend="in_process")
    with closing(RunService(settings)) as service:
        command = service.demo_command(target_hints=service.demo_command().target_hints[:2])
        initial = await asyncio.to_thread(service.start_run, command)
    assert initial.pending_review and initial.pending_review.kind == "gate1"
    app = create_app(settings, poll_interval=0.02, keepalive_interval=0.05)
    started, release, caught_up = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow(scope: Scope, receive: Receive, send: Send) -> None:
        async def hold(message: Message) -> None:
            body = message.get("body", b"")
            if body and not started.is_set():
                started.set()
                await release.wait()
            if b"keepalive" in body:
                caught_up.set()
            await send(message)

        await app(scope, receive, hold)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=slow), base_url="http://test"
        ) as client,
    ):
        path = f"/runs/{initial.run_id}"
        stream = asyncio.create_task(client.get(path + "/events"))
        try:
            await asyncio.wait_for(started.wait(), 5)
            response = await client.post(
                path + "/reviews",
                json={
                    "request_event_id": initial.pending_review.request_event_id,
                    "action": "approve",
                },
            )
            assert response.status_code == 202
            gate = await _wait_for_state(client, initial.run_id, {"paused"})
            assert gate.pending_review and gate.pending_review.kind == "gate3"
            release.set()
            await asyncio.wait_for(caught_up.wait(), 5)
            aborted = await client.post(
                path + "/reviews",
                json={"request_event_id": gate.pending_review.request_event_id, "action": "abort"},
            )
            assert aborted.status_code == 200
            result = await asyncio.wait_for(stream, 5)
        finally:
            release.set()
            if not stream.done():
                stream.cancel()
                await asyncio.gather(stream, return_exceptions=True)
    frames = _parse_sse_lines(result.text.splitlines())
    statuses = [frame.data for frame in frames if frame.event == "status"]
    assert statuses[-1]["status"]["state"] == "stopped"
    paused = next(
        i
        for i, s in enumerate(statuses)
        if (s["status"].get("pending_review") or {}).get("kind") == "gate3"
    )
    assert not any(s["status"]["state"] == "ready" for s in statuses[paused:])


def test_notice_stream_coalesces_heartbeats_and_preserves_statuses() -> None:

    async def check() -> None:
        stream = NoticeStream()
        s1 = StatusNotice(status=None, active=True)
        stream.push(s1)
        for idx in range(10):
            stream.push(
                HeartbeatNotice(
                    observation=JobObservation(
                        job_id=f"job-{idx}", name="parabricks", status="running"
                    )
                )
            )
        s2 = StatusNotice(status=None, active=False)
        stream.push(s2)

        assert await stream.get() == s1
        hb = await stream.get()
        assert isinstance(hb, HeartbeatNotice)
        assert hb.observation.job_id == "job-9"
        assert await stream.get() == s2

    asyncio.run(check())


def test_cli_serve_parser() -> None:
    args = build_parser().parse_args(["serve", "--host", "0.0.0.0", "--port", "9000"])
    assert args.command == "serve"
    assert args.host == "0.0.0.0"
    assert args.port == 9000


@pytest.mark.parametrize("backend", ["file", "sqlite"])
async def test_lost_launch_ack_reopens_one_intent_and_cannot_dispatch_again(
    tmp_path: Path,
    backend: Any,
) -> None:
    import uuid

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    submitted = []

    class IntakeOnly(InProcessRunRunner):
        async def submit_advance(
            self, run_id: str, *, initial_status: RunStatusView | None = None
        ) -> None:
            submitted.append(run_id)

    intent = {"intent_id": str(uuid.uuid4()), "research_question": "Read the recorded panel."}

    async def submit(body: dict[str, str]) -> httpx.Response:
        app = create_app(settings, executor=IntakeOnly(settings))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            return await client.post("/runs/demo", json=body)

    first = await submit(intent)
    assert first.status_code == 202
    replayed = await submit(intent)
    assert replayed.status_code == 202
    assert replayed.json()["run_id"] == first.json()["run_id"]
    assert submitted == [first.json()["run_id"]]
    changed = await submit({**intent, "research_question": "Another question."})
    assert changed.status_code == 409 and changed.json()["error"] == "intent_conflict"
    deliberate = await submit({**intent, "intent_id": str(uuid.uuid4())})
    assert deliberate.status_code == 202
    assert len(set(submitted)) == len(submitted) == 2


async def test_stream_preserves_unicode_line_breaks_and_resumes_at_last_delivered_row(
    tmp_path: Path,
) -> None:
    from contextlib import aclosing, closing

    from traceome.interfaces.web.client import ControlPlaneClient, FeedSseEvent, StatusSseEvent

    settings = _settings(tmp_path, executor_backend="in_process")
    question = "α\u2028β\u2029c\u0085d\ne — 成都"
    with closing(RunService(settings)) as service:
        first = await asyncio.to_thread(
            service.start_run, service.demo_command(research_question=question)
        )
        assert first.pending_review
        state = await asyncio.to_thread(
            service.submit_review,
            SubmitReviewCommand(
                run_id=first.run_id,
                request_event_id=first.pending_review.request_event_id,
                action="abort",
            ),
        )
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        aclosing(ControlPlaneClient(transport=httpx.ASGITransport(app=app))) as client,
    ):
        status, active = await client.get_run(first.run_id)
        assert question in status.model_dump_json().replace("\\n", "\n")
        assert status == state and not active
        events = [ev async for ev in client.stream_events(first.run_id)]
        updates = [ev.event for ev in events if isinstance(ev, StatusSseEvent)]
        assert updates and updates[-1].status == state
        last = max(ev.item.seq for ev in events if isinstance(ev, FeedSseEvent))
        resumed = [ev async for ev in client.stream_events(first.run_id, after_seq=last)]
        assert resumed == [StatusSseEvent(updates[-1])]


@pytest.mark.parametrize("executor", ["in_process", "dbos"])
@pytest.mark.parametrize("surface", ["status", "stream"])
async def test_reader_retries_when_writer_finishes_inside_status_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, executor: str, surface: str
) -> None:
    from contextlib import closing

    from traceome.interfaces.api.runner import build_executor

    settings = _settings(tmp_path, executor_backend=executor)
    with closing(RunService(settings)) as service:
        paused = await asyncio.to_thread(service.start_run, service.demo_command())
        assert paused.pending_review
        run = paused.run_id
        abort = SubmitReviewCommand(
            run_id=run, request_event_id=paused.pending_review.request_event_id, action="abort"
        )
        runner = build_executor(settings)
        app = create_app(settings, executor=runner, poll_interval=0.05)
        entered, copy_done, allow_write, release = (threading.Event() for _ in range(4))
        original = RunService.get_status

        def stalled(self: RunService, rid: str) -> RunStatusView:
            result = original(self, rid)
            if not copy_done.is_set() and self is not service:
                copy_done.set()
                assert release.wait(10)
            return result

        def writer() -> RunStatusView:
            entered.set()
            assert allow_write.wait(10)
            return service.submit_review(abort, resume=False)

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://api"
            ) as http,
        ):
            monkeypatch.setattr(RunService, "get_status", stalled)
            task = asyncio.create_task(
                runner.run_and_maybe_advance(run, writer, should_advance=lambda _: False)
            )
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                url = f"/runs/{run}" + ("/events" if surface == "stream" else "")
                read = asyncio.create_task(http.get(url))
                assert await asyncio.to_thread(copy_done.wait, 5)
                allow_write.set()
                await task
                assert not runner.is_running(run)
            finally:
                allow_write.set()
                release.set()
            response = await asyncio.wait_for(read, 5)
            response.raise_for_status()
            if surface == "stream":
                frames = [
                    f.data
                    for f in _parse_sse_lines(response.text.splitlines())
                    if f.event == "status"
                ]
                assert [(f["status"]["state"], f["active"]) for f in frames] == [("stopped", False)]
            else:
                assert response.json()["state"] == "stopped"
                assert response.headers["x-traceome-active"] == "false"


async def test_stream_releases_controls_after_a_refused_writer(tmp_path: Path) -> None:
    from contextlib import closing

    from starlette.types import Message, Receive, Scope, Send

    settings = _settings(tmp_path, executor_backend="in_process")
    with closing(RunService(settings)) as service:
        initial = await asyncio.to_thread(
            service.start_run, service.demo_command(target_hints=("rs4149056",))
        )
    assert initial.pending_review
    runner = InProcessRunRunner(settings)
    app = create_app(settings, executor=runner, poll_interval=0.01, keepalive_interval=0.05)
    updates: asyncio.Queue[tuple[str | None, bool]] = asyncio.Queue()
    release = threading.Event()
    path = f"/runs/{initial.run_id}"

    def refuse() -> RunStatusView:
        assert release.wait(10)
        raise RunServiceError("review_decision_illegal", "Unrelated decision was rejected")

    async def observe(scope: Scope, receive: Receive, send: Send) -> None:
        async def watch(message: Message) -> None:
            body = message.get("body", b"")
            if b"event: status" in body:
                (status,) = _parse_sse_lines(body.decode().splitlines())
                state = (status.data["status"] or {}).get("state")
                updates.put_nowait((state, status.data["active"]))
            await send(message)

        await app(scope, receive, watch)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=observe), base_url="http://api"
        ) as http,
    ):
        writer = asyncio.create_task(
            runner.run_and_maybe_advance(initial.run_id, refuse, should_advance=lambda _: False)
        )
        await asyncio.sleep(0)
        stream = asyncio.create_task(http.get(path + "/events"))
        try:
            assert await asyncio.wait_for(updates.get(), 5) == ("paused", True)
            release.set()
            with pytest.raises(RunServiceError, match="Unrelated"):
                await writer
            assert await asyncio.wait_for(updates.get(), 5) == ("paused", False)
            closed = await http.post(
                path + "/reviews",
                json={
                    "request_event_id": initial.pending_review.request_event_id,
                    "action": "abort",
                },
            )
            assert closed.status_code == 200
            response = await asyncio.wait_for(stream, 5)
        finally:
            release.set()
            if not stream.done():
                stream.cancel()
            await asyncio.gather(writer, stream, return_exceptions=True)
    statuses = [f.data for f in _parse_sse_lines(response.text.splitlines()) if f.event == "status"]
    assert statuses[-1]["status"]["state"] == "stopped" and not statuses[-1]["active"]
