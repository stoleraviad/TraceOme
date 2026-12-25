"""One local DBOS owner recovers compatible work and quarantines incompatible runs."""

import asyncio
import os
import threading
from collections.abc import Coroutine
from contextlib import suppress
from functools import partial
from typing import Any, Final

from dbos import DBOS, DBOSConfig, SetWorkflowID, WorkflowHandle

from traceome import __version__
from traceome.interfaces.api.runner import ExecutorCore, StatusNotice, worker_result
from traceome.interfaces.durable import (
    ADVANCE_WORKFLOW_PREFIX,
    UNFINISHED_WORK,
    acquire_database,
    new_workflow_id,
    workflow_run_id,
)
from traceome.interfaces.runtime import build_runtime
from traceome.interfaces.service import RunServiceError, RuntimeFactory
from traceome.settings import Settings

ADVANCE_WORKFLOW_NAME: Final[str] = "traceome.advance_run"

_EXECUTOR_LOCK = threading.Lock()
_ACTIVE_EXECUTOR: "DbosRunExecutor | None" = None


async def _finish_lifecycle(operation: Coroutine[Any, Any, None]) -> None:
    """A cancellation cannot stop a native DBOS thread. Drain it before releasing ownership."""
    task = asyncio.create_task(operation)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            with suppress(asyncio.CancelledError):
                await asyncio.shield(task)
        task.result()
        raise


@DBOS.workflow(name=ADVANCE_WORKFLOW_NAME)
def _advance_run_workflow(run_id: str) -> dict[str, str | None]:
    """Durable DBOS workflow entry point that advances one Journey via ``RunService``."""
    with _EXECUTOR_LOCK:
        executor = _ACTIVE_EXECUTOR
    if executor is None:
        raise RuntimeError("DbosRunExecutor is not active for workflow execution")
    return executor._execute_workflow(run_id)


class DbosRunExecutor(ExecutorCore):
    """Crash-safe DBOS SQLite ``RunExecutor`` with startup recovery and per-run serialization."""

    def __init__(
        self,
        settings: Settings,
        *,
        runtime_factory: RuntimeFactory = build_runtime,
    ) -> None:
        super().__init__(settings, runtime_factory=runtime_factory)
        self._state_lock = threading.Lock()
        self._lifecycle = asyncio.Lock()
        self._inflight: dict[str, int] = {}
        self._results: dict[str, StatusNotice] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._owner: int | None = None
        self._blocked: set[str] = set()

    def is_running(self, run_id: str) -> bool:
        """Return whether ``run_id`` currently has an active writer operation in flight."""
        if super().is_running(run_id):
            return True
        with self._state_lock:
            return self._inflight.get(run_id, 0) > 0

    def _check_accepting(self, run_id: str) -> None:
        super()._check_accepting(run_id)
        if not self._started:
            raise RunServiceError("runtime_unavailable", "durable executor has not started")

        if run_id in self._blocked:
            raise RunServiceError("runtime_unavailable", UNFINISHED_WORK)

    async def startup(self) -> None:
        """Launch DBOS on the configured SQLite system DB and recover ``PENDING`` workflows."""
        async with self._lifecycle:
            if self._started:
                return
            try:
                await _finish_lifecycle(self._recover())
            except asyncio.CancelledError:
                await _finish_lifecycle(self._stop())
                raise

    async def _recover(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._shutting_down = False
        db_path = self._settings.resolved_dbos_db_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        config: DBOSConfig = {
            "name": "traceome",
            "application_version": f"{__version__}-journey-3",
            "system_database_url": f"sqlite:///{db_path}",
            "enable_otlp": False,
            "log_level": self._settings.log_level,
        }

        def _launch() -> dict[str, list[str]]:
            global _ACTIVE_EXECUTOR
            with _EXECUTOR_LOCK:
                busy = "Another executor already owns the durable workflow database"
                if _ACTIVE_EXECUTOR is not None:
                    raise RunServiceError("runtime_unavailable", busy)
                self._owner = acquire_database(db_path)
                _ACTIVE_EXECUTOR = self
            try:
                DBOS(config=config)
                DBOS.launch()
                # External constraint: DBOS 3.7 recovery transitions interrupted PENDING workflows to ENQUEUED.
                nonterminal = DBOS.list_workflows(
                    status=["PENDING", "ENQUEUED"],
                    workflow_id_prefix=ADVANCE_WORKFLOW_PREFIX,
                    load_input=False,
                    load_output=False,
                )
                recovered: dict[str, list[str]] = {}
                for wf in nonterminal:
                    run_id = workflow_run_id(wf.workflow_id)
                    if run_id is None:
                        continue
                    if (
                        wf.name != ADVANCE_WORKFLOW_NAME
                        or wf.app_version != DBOS.application_version
                        or (wf.status == "PENDING" and wf.executor_id != DBOS.executor_id)
                    ):
                        self._blocked.add(run_id)
                        continue
                    recovered.setdefault(run_id, []).append(wf.workflow_id)
                return recovered
            except BaseException:
                self._destroy()
                raise

        recovered = await asyncio.to_thread(_launch)
        for run_id, wf_ids in recovered.items():
            waits = tuple((wf_id, None) for wf_id in wf_ids)
            self._track(run_id, self._finish(run_id, self._wait_for_workflows(run_id, waits)))
        self._started = True

    @staticmethod
    def _wait(workflow_id: str, handle: WorkflowHandle[Any] | None) -> StatusNotice:
        if handle is None:
            handle = DBOS.retrieve_workflow(workflow_id)
        handle.get_result()
        return StatusNotice(status=None, active=False)

    async def _wait_for_workflows(
        self, run_id: str, workflows: tuple[tuple[str, WorkflowHandle[Any] | None], ...]
    ) -> StatusNotice:
        last = StatusNotice(status=None, active=False)
        for workflow_id, handle in workflows:
            pending = partial(self._wait, workflow_id, handle)
            fallback = await asyncio.to_thread(worker_result, run_id, pending)
            with self._state_lock:
                result = self._results.pop(workflow_id, None)
            if result is not None or fallback.error:
                last = result or fallback
        return last

    def _start_dbos_workflow(
        self, run_id: str
    ) -> tuple[str, WorkflowHandle[dict[str, str | None]]]:
        wf_id = new_workflow_id(run_id)
        with SetWorkflowID(wf_id):
            handle = DBOS.start_workflow(_advance_run_workflow, run_id)
        return wf_id, handle

    async def _start_advance(self, run_id: str) -> Coroutine[Any, Any, StatusNotice]:
        workflow = await asyncio.to_thread(self._start_dbos_workflow, run_id)
        return self._wait_for_workflows(run_id, (workflow,))

    def _execute_workflow(self, run_id: str) -> dict[str, str | None]:
        wf_id = DBOS.workflow_id
        with self._state_lock:
            self._inflight[run_id] = self._inflight.get(run_id, 0) + 1
        result: StatusNotice | None = None
        try:
            if self._loop is None:
                raise RuntimeError("DBOS started without a control plane")
            result = self._resume(run_id, self._loop)
            return {"state": result.status.state if result.status else None, "error": result.error}
        finally:
            with self._state_lock:
                if wf_id is not None and result is not None:
                    self._results[wf_id] = result
                remaining = self._inflight[run_id] - 1
                if remaining:
                    self._inflight[run_id] = remaining
                else:
                    self._inflight.pop(run_id)

    def _destroy(self) -> None:
        global _ACTIVE_EXECUTOR
        try:
            DBOS.destroy(destroy_registry=False)
        finally:
            with _EXECUTOR_LOCK:
                if _ACTIVE_EXECUTOR is self:
                    _ACTIVE_EXECUTOR = None
                    if self._owner is not None:
                        os.close(self._owner)
                        self._owner = None
                    self._blocked.clear()
            with self._state_lock:
                self._results.clear()
            self._started = False
            self._loop = None

    async def shutdown(self) -> None:
        async with self._lifecycle:
            await _finish_lifecycle(self._stop())

    async def _stop(self) -> None:
        await super().shutdown()
        if self._started:
            await asyncio.to_thread(self._destroy)
