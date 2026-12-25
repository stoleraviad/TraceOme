"""Durable execution and restart against local DBOS SQLite."""

import asyncio
import dataclasses
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from dbos import DBOS

from traceome.domain.ports import JobObservation, JobSpec
from traceome.interfaces.api import create_app
from traceome.interfaces.api.dbos_runner import DbosRunExecutor
from traceome.interfaces.api.runner import InProcessRunRunner, RunBusyError, build_executor
from traceome.interfaces.commands import RunStatusView, StartRunCommand, SubmitReviewCommand
from traceome.interfaces.demo import build_demo_fastqs, default_scenario
from traceome.interfaces.durable import workflow_run_id
from traceome.interfaces.runtime import RuntimeContext, build_runtime
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings


class _ProcessDied(BaseException):
    """The process is gone: nothing it was running, the stage crash boundary included, goes on."""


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


async def _wait_for_state(
    client: httpx.AsyncClient,
    run_id: str,
    target_states: set[str],
    *,
    timeout: float = 15.0,
) -> RunStatusView:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = await client.get(f"/runs/{run_id}")
        assert resp.status_code == 200
        view = RunStatusView.model_validate(resp.json())
        if view.state in target_states and resp.headers.get("X-TraceOme-Active") == "false":
            return view
        await asyncio.sleep(0.03)
    raise AssertionError(f"run {run_id} did not reach {target_states} within {timeout}s")


def test_build_executor_selection(tmp_path: Path) -> None:
    sqlite_dbos = _settings(tmp_path)
    assert isinstance(build_executor(sqlite_dbos), DbosRunExecutor)

    in_proc = _settings(tmp_path, executor_backend="in_process")
    assert isinstance(build_executor(in_proc), InProcessRunRunner)

    file_store = _settings(tmp_path, store_backend="file", executor_backend="dbos")
    assert isinstance(build_executor(file_store), InProcessRunRunner)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "advance:7c14cb89-c6b0-4c2f-b97f-17ab241ddff7:deadbeef",
            "7c14cb89-c6b0-4c2f-b97f-17ab241ddff7",
        ),
        ("advance:not-a-uuid:1234", None),
        ("other:7c14cb89-c6b0-4c2f-b97f-17ab241ddff7:1234", None),
        ("advance:7c14cb89-c6b0-4c2f-b97f-17ab241ddff7", None),
        ("", None),
    ],
)
def test_workflow_run_id_parsing(raw: str, expected: str | None) -> None:
    assert workflow_run_id(raw) == expected


def test_dbos_executor_per_run_busy_cancellation_and_shutdown_drain(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    svc = RunService(settings)
    scenario = default_scenario()
    r1, r2 = build_demo_fastqs(tmp_path / "fastqs", scenario)
    initial = svc.start_run(
        StartRunCommand(
            sample_id=scenario.sample_id,
            research_question=scenario.research_question,
            fastq_inputs=(str(r1), str(r2)),
            mode="demo",
        ),
        advance=False,
    )
    run_id = initial.run_id
    svc.close()

    entered = threading.Event()
    release = threading.Event()

    def slow_runtime_factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        orig_coordinator = ctx.coordinator

        class _SlowCoordinator:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            async def advance(self, store: Any, **k: Any) -> Any:
                entered.set()
                release.wait(timeout=5.0)
                return await self._inner.advance(store, **k)

        class _WrappedContext:
            def __getattr__(self, name: str) -> Any:
                return getattr(ctx, name)

            def coordinator(self, store: Any) -> Any:
                return _SlowCoordinator(orig_coordinator(store))

        return _WrappedContext()  # type: ignore[return-value]

    async def check() -> None:
        runner1 = DbosRunExecutor(settings, runtime_factory=slow_runtime_factory)
        await runner1.startup()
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

        runner2 = DbosRunExecutor(settings, runtime_factory=slow_runtime_factory)
        await runner2.startup()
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
        await asyncio.wait_for(shutdown_task, timeout=10.0)
        assert runner2.is_running(run_id) is False
        assert settings.resolved_dbos_db_path().is_file()

    asyncio.run(check())


def test_crash_recovery_mid_stage1_resumes_to_gate1_without_duplicates(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    payload = _demo_start_payload(tmp_path)
    entered = threading.Event()
    unblock_crashed = threading.Event()

    def crashing_runtime_factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)

        class _CrashingCoordinator:
            async def advance(self, store: Any, **k: Any) -> Any:
                entered.set()
                unblock_crashed.wait(timeout=5.0)
                raise RuntimeError("simulated_process_crash")

        class _WrappedContext:
            def __getattr__(self, name: str) -> Any:
                return getattr(ctx, name)

            def coordinator(self, store: Any) -> Any:
                return _CrashingCoordinator()

        return _WrappedContext()  # type: ignore[return-value]

    async def scenario() -> None:
        runner1 = DbosRunExecutor(settings, runtime_factory=crashing_runtime_factory)
        app1 = create_app(
            settings, executor=runner1, runtime_factory=crashing_runtime_factory, poll_interval=0.02
        )
        lifespan1 = app1.router.lifespan_context(app1)
        await lifespan1.__aenter__()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://test"
        ) as client1:
            started = await client1.post("/runs", json=payload)
            assert started.status_code == 202
            run_id = RunStatusView.model_validate(started.json()).run_id
            assert await asyncio.to_thread(entered.wait, 5.0)

        # Simulate abrupt crash via DBOS.destroy without draining the in-flight workflow
        await asyncio.to_thread(runner1._destroy)
        unblock_crashed.set()
        await asyncio.sleep(0.05)

        app2 = create_app(settings, poll_interval=0.02)
        async with (
            app2.router.lifespan_context(app2),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app2), base_url="http://test"
            ) as client2,
        ):
            paused = await _wait_for_state(client2, run_id, {"paused"})
            assert paused.pending_review is not None
            assert paused.pending_review.kind == "gate1"

        svc = RunService(settings)
        try:
            events = svc.read_events(run_id)
            types = [ev.event_type for ev in events]
            assert types.count("RunRequested") == 1
            assert types.count("RunConfigured") == 1
            assert types.count("ReviewRequested") == 1
        finally:
            svc.close()

    asyncio.run(scenario())


def test_recovery_holds_busy_ownership_and_shutdown_drain_on_startup(tmp_path: Path) -> None:
    """B1: recovered workflows (including DBOS ENQUEUED) hold 409 run_busy and block shutdown."""
    settings = _settings(tmp_path)
    svc = RunService(settings)
    scenario = default_scenario()
    r1, r2 = build_demo_fastqs(tmp_path / "fastqs", scenario)
    initial = svc.start_run(
        StartRunCommand(
            sample_id=scenario.sample_id,
            research_question=scenario.research_question,
            fastq_inputs=(str(r1), str(r2)),
            mode="demo",
        ),
        advance=False,
    )
    run_id = initial.run_id
    svc.close()

    crash_entered = threading.Event()
    crash_unblock = threading.Event()

    def crashing_factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)

        class _CrashingCoordinator:
            async def advance(self, store: Any, **k: Any) -> Any:
                crash_entered.set()
                crash_unblock.wait(timeout=5.0)
                raise RuntimeError("simulated_crash")

        class _WrappedContext:
            def __getattr__(self, name: str) -> Any:
                return getattr(ctx, name)

            def coordinator(self, store: Any) -> Any:
                return _CrashingCoordinator()

        return _WrappedContext()  # type: ignore[return-value]

    recovered_entered = threading.Event()
    recovered_release = threading.Event()

    def gated_recovery_factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        orig_coordinator = ctx.coordinator

        class _GatedCoordinator:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            async def advance(self, store: Any, **k: Any) -> Any:
                recovered_entered.set()
                recovered_release.wait(timeout=5.0)
                return await self._inner.advance(store, **k)

        class _WrappedContext:
            def __getattr__(self, name: str) -> Any:
                return getattr(ctx, name)

            def coordinator(self, store: Any) -> Any:
                return _GatedCoordinator(orig_coordinator(store))

        return _WrappedContext()  # type: ignore[return-value]

    async def check() -> None:
        runner1 = DbosRunExecutor(settings, runtime_factory=crashing_factory)
        await runner1.startup()
        await runner1.submit_advance(run_id, initial_status=initial)
        assert await asyncio.to_thread(crash_entered.wait, 5.0)

        # Simulate abrupt crash leaving workflow nonterminal in traceome-dbos.sqlite
        await asyncio.to_thread(runner1._destroy)
        crash_unblock.set()
        await asyncio.sleep(0.05)

        runner2 = DbosRunExecutor(settings, runtime_factory=gated_recovery_factory)
        await runner2.startup()

        assert runner2.is_running(run_id) is True
        with pytest.raises(RunBusyError):
            await runner2.submit_advance(run_id)

        assert await asyncio.to_thread(recovered_entered.wait, 5.0)

        shutdown_task = asyncio.create_task(runner2.shutdown())
        await asyncio.sleep(0.05)
        assert not shutdown_task.done()
        assert runner2.is_running(run_id) is True

        recovered_release.set()
        await asyncio.wait_for(shutdown_task, timeout=10.0)
        assert runner2.is_running(run_id) is False

        svc_after = RunService(settings)
        try:
            status = svc_after.get_status(run_id)
            assert status.state == "paused"
            assert status.pending_review is not None
            assert status.pending_review.kind == "gate1"
        finally:
            svc_after.close()

    asyncio.run(check())


def test_crash_recovery_mid_stage2_gpu_poll_reattaches_without_resubmit(tmp_path: Path) -> None:
    """Crash after Stage 2 GPU submit during polling; restart checks the original job ID."""
    settings = _settings(tmp_path)
    payload = _demo_start_payload(tmp_path)

    gpu_poll_entered = threading.Event()
    unblock_crashed = threading.Event()
    crash_enabled = True
    submitted_by_name: dict[str, JobObservation] = {}
    stashed_gpu_specs: dict[str, JobSpec] = {}
    distinct_creates: list[str] = []

    class _ReattachingComputeProxy:
        """Simulates persistent Nebius control plane across API process restarts (ADR 0017)."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def check_identity(self) -> Any:
            return self._inner.check_identity()

        def submit(self, spec: JobSpec) -> JobObservation:
            existing = submitted_by_name.get(spec.name)
            if existing is not None:
                return existing.model_copy(update={"reused": True, "status": "running"})
            if "-gpu-" in spec.name:
                # Simulate an in-flight GPU job whose S3 receipt is not written until completion.
                obs = JobObservation(
                    job_id=f"inflight-gpu-{uuid.uuid4().hex[:8]}",
                    name=spec.name,
                    status="running",
                    resource_count=1,
                    reused=False,
                )
                submitted_by_name[spec.name] = obs
                stashed_gpu_specs[obs.job_id] = spec
                distinct_creates.append(spec.name)
                return obs
            obs = self._inner.submit(spec)
            submitted_by_name[spec.name] = obs
            distinct_creates.append(spec.name)
            return obs

        def observe(self, job_id: str, *, log_tail_lines: int = 100) -> JobObservation:
            gpu_spec = stashed_gpu_specs.get(job_id)
            if gpu_spec is not None:
                if crash_enabled:
                    gpu_poll_entered.set()
                    unblock_crashed.wait(timeout=5.0)
                    raise _ProcessDied("simulated_api_crash_mid_gpu_poll")
                finished = self._inner.submit(gpu_spec)
                return finished.model_copy(update={"job_id": job_id, "status": "succeeded"})
            return self._inner.observe(job_id, log_tail_lines=log_tail_lines)

        def cancel(self, job_id: str) -> None:
            self._inner.cancel(job_id)

    def proxy_runtime_factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        return dataclasses.replace(ctx, compute=_ReattachingComputeProxy(ctx.compute))

    async def scenario() -> None:
        nonlocal crash_enabled
        runner1 = DbosRunExecutor(settings, runtime_factory=proxy_runtime_factory)
        app1 = create_app(
            settings, executor=runner1, runtime_factory=proxy_runtime_factory, poll_interval=0.02
        )
        lifespan1 = app1.router.lifespan_context(app1)
        await lifespan1.__aenter__()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://test"
        ) as client1:
            started = await client1.post("/runs", json=payload)
            assert started.status_code == 202
            run_id = RunStatusView.model_validate(started.json()).run_id
            gate1 = await _wait_for_state(client1, run_id, {"paused"})
            assert gate1.pending_review is not None

            approved = await client1.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "approve",
                    "decided_by": "dr-crash-test",
                },
            )
            assert approved.status_code == 202
            assert await asyncio.to_thread(gpu_poll_entered.wait, 10.0)

        # Simulate abrupt crash mid-GPU poll via DBOS.destroy
        await asyncio.to_thread(runner1._destroy)
        crash_enabled = False
        unblock_crashed.set()
        await asyncio.sleep(0.05)

        app2 = create_app(settings, runtime_factory=proxy_runtime_factory, poll_interval=0.02)
        async with (
            app2.router.lifespan_context(app2),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app2), base_url="http://test"
            ) as client2,
        ):
            after_recovery = await _wait_for_state(client2, run_id, {"paused", "completed"})
            assert after_recovery.pending_review is not None
            assert after_recovery.pending_review.kind in {"gate2", "gate3"}

        gpu_creates = [name for name in distinct_creates if "-gpu-" in name]
        assert len(gpu_creates) == 1

        svc = RunService(settings)
        try:
            events = svc.read_events(run_id)
            gpu_submits = [
                ev
                for ev in events
                if ev.event_type == "ExecutionJobSubmitted"
                and ev.payload.get("operation") == "consume_prepared_reference"
            ]
            assert len(gpu_submits) == 1
            assert gpu_submits[0].payload["job_id"] in stashed_gpu_specs
            assert any(
                ev.event_type == "ExecutionJobObserved"
                and ev.payload["job_id"] == gpu_submits[0].payload["job_id"]
                and ev.payload["status"] == "succeeded"
                for ev in events
            )
            assert sum(1 for ev in events if ev.event_type == "FastqInputsStaged") == 1
        finally:
            svc.close()

    asyncio.run(scenario())


def test_restart_across_hitl_pauses_never_auto_advances_and_resumes_on_decision(
    tmp_path: Path,
) -> None:
    """A1: explicitly restarts and verifies pause survival at all three gates (gate1, gate2, gate3)."""
    settings = _settings(tmp_path)
    payload = _demo_start_payload(tmp_path)

    def all_gates_runtime_factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        return dataclasses.replace(
            ctx,
            investigation_policy=dataclasses.replace(ctx.investigation_policy, require_gate2=True),
        )

    async def scenario() -> None:
        app1 = create_app(settings, runtime_factory=all_gates_runtime_factory, poll_interval=0.02)
        async with (
            app1.router.lifespan_context(app1),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app1), base_url="http://test"
            ) as client1,
        ):
            started = await client1.post("/runs", json=payload)
            assert started.status_code == 202
            run_id = RunStatusView.model_validate(started.json()).run_id
            paused = await _wait_for_state(client1, run_id, {"paused"})
            assert paused.pending_review is not None
            assert paused.pending_review.kind == "gate1"

        expected_gates = ("gate1", "gate2", "gate3")
        for idx, expected_kind in enumerate(expected_gates):
            assert paused.pending_review is not None
            assert paused.pending_review.kind == expected_kind
            expected_req_id = paused.pending_review.request_event_id

            svc_before = RunService(settings)
            try:
                seq_before_restart = svc_before.journey_stat(run_id)
            finally:
                svc_before.close()

            restarted_app = create_app(
                settings, runtime_factory=all_gates_runtime_factory, poll_interval=0.02
            )
            async with (
                restarted_app.router.lifespan_context(restarted_app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=restarted_app), base_url="http://test"
                ) as client,
            ):
                await asyncio.sleep(0.1)
                resp = await client.get(f"/runs/{run_id}")
                assert resp.status_code == 200
                assert resp.headers["X-TraceOme-Active"] == "false"
                still_paused = RunStatusView.model_validate(resp.json())
                assert still_paused.state == "paused"
                assert still_paused.pending_review is not None
                assert still_paused.pending_review.kind == expected_kind
                assert still_paused.pending_review.request_event_id == expected_req_id

                svc_after = RunService(settings)
                try:
                    assert svc_after.journey_stat(run_id) == seq_before_restart
                finally:
                    svc_after.close()

                approved = await client.post(
                    f"/runs/{run_id}/reviews",
                    json={
                        "request_event_id": expected_req_id,
                        "action": "approve",
                        "decided_by": f"dr-restart-{expected_kind}",
                    },
                )
                assert approved.status_code == 202
                target = {"completed"} if idx == len(expected_gates) - 1 else {"paused"}
                paused = await _wait_for_state(client, run_id, target)
                if idx == len(expected_gates) - 1:
                    assert paused.state == "completed"
                    report = await client.get(f"/runs/{run_id}/report")
                    assert report.status_code == 200

    asyncio.run(scenario())


def test_restart_across_spot_interruption_pause_never_auto_resubmits(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    payload = _demo_start_payload(tmp_path)
    gpu_submits = 0

    class _SpotInterruptedCompute:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def check_identity(self) -> Any:
            return self._inner.check_identity()

        def submit(self, spec: JobSpec) -> JobObservation:
            nonlocal gpu_submits
            if "-gpu-" in spec.name:
                gpu_submits += 1
                self.name = spec.name
                return JobObservation(
                    job_id=f"spot-job-{uuid.uuid4().hex[:8]}",
                    name=spec.name,
                    status="queued",
                    resource_count=1,
                    reused=False,
                )
            return self._inner.submit(spec)

        def observe(self, job_id: str, *, log_tail_lines: int = 100) -> JobObservation:
            if job_id.startswith("spot-job-"):
                return JobObservation(
                    job_id=job_id,
                    name=self.name,
                    status="failed",
                    resource_count=1,
                    reused=False,
                    failure_origin="provider",
                    state_code="PREEMPTED",
                    detail="preemptible instance reclaimed",
                )
            return self._inner.observe(job_id, log_tail_lines=log_tail_lines)

        def cancel(self, job_id: str) -> None:
            self._inner.cancel(job_id)

    def spot_runtime_factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        return dataclasses.replace(ctx, compute=_SpotInterruptedCompute(ctx.compute))

    async def scenario() -> None:
        app1 = create_app(settings, runtime_factory=spot_runtime_factory, poll_interval=0.02)
        async with (
            app1.router.lifespan_context(app1),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app1), base_url="http://test"
            ) as client1,
        ):
            started = await client1.post("/runs", json=payload)
            assert started.status_code == 202
            run_id = RunStatusView.model_validate(started.json()).run_id
            gate1 = await _wait_for_state(client1, run_id, {"paused"})
            assert gate1.pending_review is not None

            await client1.post(
                f"/runs/{run_id}/reviews",
                json={
                    "request_event_id": gate1.pending_review.request_event_id,
                    "action": "approve",
                    "decided_by": "dr-spot",
                },
            )
            interrupted = await _wait_for_state(client1, run_id, {"paused"})
            assert interrupted.pending_review is not None
            assert interrupted.pending_review.kind == "execution"
            assert interrupted.pending_review.stage == "execution"
            assert gpu_submits == 1

        app2 = create_app(settings, runtime_factory=spot_runtime_factory, poll_interval=0.02)
        async with (
            app2.router.lifespan_context(app2),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app2), base_url="http://test"
            ) as client2,
        ):
            await asyncio.sleep(0.1)
            resp = await client2.get(f"/runs/{run_id}")
            assert resp.headers["X-TraceOme-Active"] == "false"
            view = RunStatusView.model_validate(resp.json())
            assert view.state == "paused"
            assert view.pending_review is not None
            assert (
                view.pending_review.request_event_id == interrupted.pending_review.request_event_id
            )
            assert gpu_submits == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["in_process", "dbos"])
async def test_decision_predicate_failure_reaches_the_caller_and_releases_ownership(
    tmp_path: Path, kind: str
) -> None:
    settings = _settings(tmp_path, executor_backend=kind)
    service = RunService(settings)
    view = service.start_run(service.demo_command(), advance=False)
    service.close()
    runner = build_executor(settings)
    await runner.startup()

    def invalid(_status: RunStatusView) -> bool:
        raise ValueError("could not decide")

    try:
        with pytest.raises(ValueError, match="could not decide"):
            await asyncio.wait_for(
                runner.run_and_maybe_advance(view.run_id, lambda: view, should_advance=invalid),
                timeout=2,
            )
        assert not runner.is_running(view.run_id)
        assert await runner.run_and_maybe_advance(
            view.run_id, lambda: view, should_advance=lambda _: False
        ) == (view, False)
    finally:
        await runner.shutdown()


async def test_failed_dispatch_cannot_leave_an_active_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = DbosRunExecutor(_settings(tmp_path))
    run_id = str(uuid.uuid4())
    await runner.startup()

    def reject(_workflow: Any, _run_id: str) -> None:
        raise RuntimeError("cannot persist workflow")

    monkeypatch.setattr(DBOS, "start_workflow", reject)
    try:
        async with runner.subscribe(run_id) as stream:
            with pytest.raises(RuntimeError, match="cannot persist"):
                await runner.submit_advance(run_id)
            assert not runner.is_running(run_id)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(stream.get(), timeout=0.05)
    finally:
        await runner.shutdown()


async def test_cancelled_shutdown_leaves_the_writer_owned_until_the_thread_finishes(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    service = RunService(settings)
    view = service.start_run(service.demo_command(), advance=False)
    service.close()
    runner = InProcessRunRunner(settings)
    entered = threading.Event()
    release = threading.Event()

    def block() -> RunStatusView:
        entered.set()
        release.wait(5)
        return view

    operation = asyncio.create_task(
        runner.run_and_maybe_advance(view.run_id, block, should_advance=lambda _: False)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        drain = asyncio.create_task(runner.shutdown())
        await asyncio.sleep(0)
        drain.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drain
        assert runner.is_running(view.run_id)
    finally:
        release.set()
        await runner.shutdown()
        await asyncio.gather(operation, return_exceptions=True)
    assert operation.result() == (view, False)
    assert not runner.is_running(view.run_id)


@pytest.mark.parametrize("cancellations", [0, 1, 3])
async def test_cancelled_startup_leaves_no_durable_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancellations: int
) -> None:
    settings = _settings(tmp_path)
    opening = DbosRunExecutor(settings)
    entered, release = threading.Event(), threading.Event()
    listing = DBOS.list_workflows

    def slow_recovery(**kwargs: Any) -> Any:
        result = listing(**kwargs)
        if kwargs.get("workflow_id_prefix"):
            entered.set()
            assert release.wait(10)
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(DBOS, "list_workflows", slow_recovery)
            launch = asyncio.create_task(opening.startup())
            assert await asyncio.to_thread(entered.wait, 10)
            for _ in range(cancellations):
                launch.cancel()
                await asyncio.sleep(0)
                assert not launch.done()
            if cancellations:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await launch
            else:
                drain = asyncio.create_task(opening.shutdown())
                await asyncio.sleep(0)
                waited = not drain.done()
                release.set()
                await launch
                await drain
                assert waited
        replacement = DbosRunExecutor(settings)
        await replacement.startup()
        try:
            assert not replacement.is_running("unused")
        finally:
            await replacement.shutdown()
        await opening.startup()
    finally:
        release.set()
        await opening.shutdown()


async def test_cancelled_durable_shutdown_does_not_leave_a_native_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    runner = DbosRunExecutor(settings)
    await runner.startup()
    entered, release = threading.Event(), threading.Event()
    destroy = DBOS.destroy

    def slow_destroy(**kwargs: Any) -> None:
        entered.set()
        assert release.wait(10)
        destroy(**kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(DBOS, "destroy", slow_destroy)
            shutdown = asyncio.create_task(runner.shutdown())
            assert await asyncio.to_thread(entered.wait, 10)
            shutdown.cancel()
            await asyncio.sleep(0)
            waited = not shutdown.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await shutdown
            assert waited
        replacement = DbosRunExecutor(settings)
        await replacement.startup()
        await replacement.shutdown()
    finally:
        release.set()
        await runner.shutdown()


async def test_failed_recovery_listing_releases_dbos_and_allows_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    runner = DbosRunExecutor(settings)
    service = RunService(settings)

    def refuse(**kwargs: Any) -> None:
        raise RuntimeError("unavailable recovery list")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(DBOS, "list_workflows", refuse)
            with pytest.raises(RuntimeError, match="unavailable recovery list"):
                await runner.startup()
        initial = service.start_run(service.demo_command(), advance=False)
        with pytest.raises(RunServiceError, match="runtime_unavailable"):
            await runner.submit_advance(initial.run_id)
        await runner.startup()
        await runner.submit_advance(initial.run_id)
        await runner.shutdown()
        review = service.get_status(initial.run_id).pending_review
        assert review and review.kind == "gate1"
    finally:
        service.close()
        await runner.shutdown()


@pytest.mark.parametrize("filename", ["traceome-dbos.sqlite", "worker-previous.sqlite"])
async def test_only_the_matching_durable_executor_can_recover_after_process_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    from traceome.interfaces.api import dbos_runner

    settings = _settings(tmp_path, dbos_db_filename=filename)
    service = RunService(settings)
    initial = service.start_run(service.demo_command(), advance=False)
    script = """
import asyncio, os, sys
from traceome.interfaces.api import dbos_runner
from traceome.settings import Settings

dbos_runner.__version__ = "previous-build"
async def crash():
    runner = dbos_runner.DbosRunExecutor(Settings(_env_file=None, data_dir=sys.argv[1], dbos_db_filename=sys.argv[3]))
    runner._resume = lambda *args: os._exit(44)
    await runner.startup()
    await runner.submit_advance(sys.argv[2])
    await runner.shutdown()
asyncio.run(crash())
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(settings.resolved_data_dir()), initial.run_id, filename],
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 44, result.stderr
    runner = DbosRunExecutor(settings)
    try:
        await runner.startup()
        assert not runner.is_running(initial.run_id)
        with pytest.raises(RunServiceError, match="original executor") as refused:
            await runner.submit_advance(initial.run_id)
        assert refused.value.code == "runtime_unavailable"
        direct = subprocess.run(
            [
                sys.executable,
                "-c",
                "from traceome.interfaces.cli import main; import sys; sys.exit(main(sys.argv[1:]))",
                "run",
                "resume",
                initial.run_id,
                "--json",
            ],
            env={
                **os.environ,
                "TRACEOME_DATA_DIR": str(settings.resolved_data_dir()),
                "TRACEOME_EXECUTOR_BACKEND": "in_process",
            },
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        assert direct.returncode != 0 and "runtime_unavailable" in direct.stderr
        fallback = create_app(_settings(tmp_path, executor_backend="in_process"))
        async with (
            fallback.router.lifespan_context(fallback),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=fallback), base_url="http://test"
            ) as client,
        ):
            path = f"/runs/{initial.run_id}"
            assert (await client.get(path)).status_code == 200
            refused_resume = await client.post(path + "/resume")
            assert refused_resume.status_code == 503
            assert "runtime_unavailable" in refused_resume.text
        assert [e.event_type for e in service.read_events(initial.run_id)] == [
            "RunRequested",
            "RunConfigured",
        ]
        with pytest.raises(RunServiceError, match="already owns"):
            await DbosRunExecutor(settings).startup()
        await asyncio.wait_for(runner.shutdown(), timeout=5)
        for name, present in (("existing.sqlite", True), ("other.sqlite", False)):
            alternate = _settings(tmp_path, dbos_db_filename=name)
            other_db = alternate.resolved_dbos_db_path()
            if present:
                other_db.touch()
            other = DbosRunExecutor(alternate)
            try:
                with pytest.raises(RunServiceError, match="different DBOS database"):
                    await other.startup()
            finally:
                await other.shutdown()
            assert other_db.exists() == present
            if present:
                assert other_db.stat().st_size == 0
        database = settings.resolved_dbos_db_path()
        saved = database.rename(tmp_path / "saved.sqlite")
        with pytest.raises(RunServiceError, match="database is missing"):
            await asyncio.to_thread(service.resume_run, initial.run_id)
        with pytest.raises(RunServiceError, match="database is missing"):
            await runner.startup()
        assert not database.exists()
        saved.rename(database)
        with pytest.raises(RunServiceError, match="original executor"):
            await asyncio.to_thread(service.resume_run, initial.run_id)
        with pytest.raises(RunServiceError, match="original executor"):
            await asyncio.to_thread(
                service.submit_review,
                SubmitReviewCommand(
                    run_id=initial.run_id, request_event_id=str(uuid.uuid4()), action="abort"
                ),
            )
        assert service.get_status(initial.run_id).state == "ready"
        monkeypatch.setattr(dbos_runner, "__version__", "previous-build")
        await runner.startup()
        await asyncio.wait_for(runner.shutdown(), timeout=15)
        assert [e.event_type for e in service.read_events(initial.run_id)].count(
            "ReviewRequested"
        ) == 1
    finally:
        await runner.shutdown()
        service.close()
