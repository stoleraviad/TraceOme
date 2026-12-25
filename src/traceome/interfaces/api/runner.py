"""Serialize work per run and notify subscribers of progress and completion."""

import asyncio
import logging
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import AbstractAsyncContextManager, asynccontextmanager, closing
from dataclasses import dataclass
from typing import Any, Protocol

from traceome.domain.ports import JobObservation
from traceome.interfaces.commands import RunStatusView
from traceome.interfaces.durable import require_idle
from traceome.interfaces.runtime import build_runtime
from traceome.interfaces.service import RunService, RunServiceError, RuntimeFactory
from traceome.observability import traced_span
from traceome.settings import Settings

logger = logging.getLogger(__name__)


class RunBusyError(Exception):
    """A run already has an active background operation in flight (HTTP 409 ``run_busy``)."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        super().__init__(f"run {run_id} is currently advancing")


@dataclass(frozen=True, slots=True)
class HeartbeatNotice:
    """Ephemeral Stage 2 job progress snapshot bridged from ``on_heartbeat``."""

    observation: JobObservation


@dataclass(frozen=True, slots=True)
class StatusNotice:
    """Lifecycle transition emitted when background work starts, finishes, or a decision settles."""

    status: RunStatusView | None
    active: bool
    error: str | None = None


RunnerNotice = HeartbeatNotice | StatusNotice


class NoticeStream:
    """Keep transition order and coalesce consecutive heartbeats between transitions."""

    def __init__(self) -> None:
        self._queue: deque[RunnerNotice] = deque()
        self._ready = asyncio.Event()

    def push(self, notice: RunnerNotice) -> None:
        if (
            isinstance(notice, HeartbeatNotice)
            and self._queue
            and isinstance(self._queue[-1], HeartbeatNotice)
        ):
            self._queue.pop()
        self._queue.append(notice)
        self._ready.set()

    def after_snapshot(self, *, active: bool) -> None:
        """Keep only current progress or an error that the persisted snapshot cannot show."""
        if not self._queue:
            return
        latest = self._queue[-1]
        self._queue.clear()
        if isinstance(latest, HeartbeatNotice) and active:
            self.push(latest)
        elif isinstance(latest, StatusNotice) and latest.error and not active:
            self.push(StatusNotice(status=None, active=False, error=latest.error))

    async def get(self) -> RunnerNotice:
        while not self._queue:
            self._ready.clear()
            await self._ready.wait()
        return self._queue.popleft()


class RunExecutor(Protocol):
    """Narrow seam for off-request-path execution and live event fan-out (Phase 6 swap point)."""

    def is_running(self, run_id: str) -> bool:
        """Return whether ``run_id`` currently has an active writer operation in flight."""
        ...

    async def snapshot[T](self, read: Callable[[], T]) -> tuple[T, frozenset[str]]:
        """Read persisted state and active writer ownership at the same point."""
        ...

    async def submit_advance(
        self, run_id: str, *, initial_status: RunStatusView | None = None
    ) -> None:
        """Schedule ``advance()`` for ``run_id``; raise ``RunBusyError`` if already running."""
        ...

    async def run_and_maybe_advance(
        self,
        run_id: str,
        fn: Callable[[], RunStatusView],
        *,
        should_advance: Callable[[RunStatusView], bool],
    ) -> tuple[RunStatusView, bool]:
        """Run ``fn`` under per-run ownership (refusing if busy) and optionally start advancing."""
        ...

    def subscribe(self, run_id: str) -> AbstractAsyncContextManager[NoticeStream]:
        """Subscribe to live heartbeat and status notices for ``run_id``."""
        ...

    async def startup(self) -> None:
        """Initialize the execution backend and recover any interrupted in-flight runs."""
        ...

    async def shutdown(self) -> None:
        """Reject new work and drain all in-flight writer threads cleanly on server shutdown."""
        ...


def worker_result(run_id: str, operation: Callable[[], StatusNotice]) -> StatusNotice:
    """Return only a public failure code for an unexpected background error."""
    try:
        return operation()
    except RunServiceError as exc:
        return StatusNotice(status=None, active=False, error=str(exc))
    # Fault boundary: Resolve the dispatch even when the worker raises.
    except Exception as exc:  # noqa: BLE001
        logger.error("background advance for %s failed with %s", run_id, type(exc).__name__)
        return StatusNotice(
            status=None, active=False, error=f"internal_error: {type(exc).__name__}"
        )


class ExecutorCore(ABC):
    """A single writer owns the decision, dispatch and completion of a run."""

    def __init__(
        self,
        settings: Settings,
        *,
        runtime_factory: RuntimeFactory = build_runtime,
    ) -> None:
        self._settings = settings
        self._runtime_factory = runtime_factory
        self._active: dict[str, asyncio.Task[Any]] = {}
        self._generation = 0
        self._subscribers: dict[str, set[NoticeStream]] = {}
        self._shutting_down = False

    def is_running(self, run_id: str) -> bool:
        task = self._active.get(run_id)
        return task is not None and not task.done()

    async def snapshot[T](self, read: Callable[[], T]) -> tuple[T, frozenset[str]]:
        """Retry when a writer started or finished across the blocking read."""
        for _ in range(4):
            generation = self._generation
            active = frozenset(key for key in self._active if self.is_running(key))
            value = await asyncio.to_thread(read)
            if generation == self._generation and all(self.is_running(key) for key in active):
                return value, active
        raise RunServiceError(
            "runtime_unavailable", "Run activity is changing. Refresh to try again."
        )

    def _check_accepting(self, run_id: str) -> None:
        if self._shutting_down:
            raise RunServiceError("runtime_unavailable", "server is shutting down")
        if self.is_running(run_id):
            raise RunBusyError(run_id)

    def _track[T](self, run_id: str, operation: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        """Transfer ownership before completing the task that accepted the request."""
        task = asyncio.create_task(operation, name=f"traceome-run-{run_id}")
        self._generation += 1
        self._active[run_id] = task

        def release(done: asyncio.Task[T]) -> None:
            if self._active.get(run_id) is done:
                self._active.pop(run_id)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(release)
        return task

    async def submit_advance(
        self, run_id: str, *, initial_status: RunStatusView | None = None
    ) -> None:
        self._check_accepting(run_id)
        await asyncio.shield(self._track(run_id, self._dispatch(run_id, initial_status)))

    async def run_and_maybe_advance(
        self,
        run_id: str,
        fn: Callable[[], RunStatusView],
        *,
        should_advance: Callable[[RunStatusView], bool],
    ) -> tuple[RunStatusView, bool]:
        self._check_accepting(run_id)

        async def decide() -> tuple[RunStatusView, bool]:
            status = await asyncio.to_thread(fn)
            advance = should_advance(status) and not self._shutting_down
            if advance:
                await self._dispatch(run_id, status)
            else:
                self._publish(run_id, StatusNotice(status=status, active=False))
            return status, advance

        return await asyncio.shield(self._track(run_id, decide()))

    async def _dispatch(self, run_id: str, status: RunStatusView | None) -> None:
        completion = await self._start_advance(run_id)
        self._publish(run_id, StatusNotice(status=status, active=True))
        self._track(run_id, self._finish(run_id, completion))

    @abstractmethod
    async def _start_advance(self, run_id: str) -> Coroutine[Any, Any, StatusNotice]:
        """Return the completion operation only after accepting the work."""

    async def _finish(self, run_id: str, completion: Coroutine[Any, Any, StatusNotice]) -> None:
        self._publish(run_id, await completion)

    def _resume(self, run_id: str, loop: asyncio.AbstractEventLoop) -> StatusNotice:
        def heartbeat(obs: JobObservation) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._publish, run_id, HeartbeatNotice(obs))

        def advance() -> StatusNotice:
            with (
                closing(
                    RunService(
                        self._settings,
                        on_heartbeat=heartbeat,
                        runtime_factory=self._runtime_factory,
                    )
                ) as service,
                traced_span("traceome.run.advance", **{"traceome.run_id": run_id}),
            ):
                return StatusNotice(status=service.resume_run(run_id), active=False)

        return worker_result(run_id, advance)

    def _publish(self, run_id: str, notice: RunnerNotice) -> None:
        for stream in list(self._subscribers.get(run_id, ())):
            stream.push(notice)

    @asynccontextmanager
    async def subscribe(self, run_id: str) -> AsyncIterator[NoticeStream]:
        stream = NoticeStream()
        subs = self._subscribers.setdefault(run_id, set())
        subs.add(stream)
        try:
            yield stream
        finally:
            subs.discard(stream)
            if not subs:
                self._subscribers.pop(run_id, None)

    async def startup(self) -> None:
        self._shutting_down = False

    async def shutdown(self) -> None:
        """Stop accepting new work and wait until every in-flight writer thread finishes."""
        self._shutting_down = True
        while True:
            tasks = [task for task in self._active.values() if not task.done()]
            if not tasks:
                break
            await asyncio.gather(*(asyncio.shield(t) for t in tasks), return_exceptions=True)


class InProcessRunRunner(ExecutorCore):
    async def _start_advance(self, run_id: str) -> Coroutine[Any, Any, StatusNotice]:
        await asyncio.to_thread(require_idle, self._settings.resolved_dbos_db_path(), run_id)
        return asyncio.to_thread(self._resume, run_id, asyncio.get_running_loop())


def build_executor(
    settings: Settings,
    *,
    runtime_factory: RuntimeFactory = build_runtime,
) -> RunExecutor:
    """Select the configured ``RunExecutor`` (DBOS SQLite default; in-process fallback)."""
    if settings.executor_backend == "dbos" and settings.store_backend == "sqlite":
        from traceome.interfaces.api.dbos_runner import DbosRunExecutor

        return DbosRunExecutor(settings, runtime_factory=runtime_factory)
    return InProcessRunRunner(settings, runtime_factory=runtime_factory)
