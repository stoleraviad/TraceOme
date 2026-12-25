"""Stream a run's ordered Journey and transient writer status across reconnects."""

import asyncio
import time
from collections.abc import AsyncIterator
from functools import partial
from typing import Annotated, Final

from fastapi import Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from traceome.domain.vocab import FeedLevel
from traceome.interfaces.api.models import RunStatusEvent
from traceome.interfaces.api.runner import HeartbeatNotice, NoticeStream, RunExecutor, StatusNotice
from traceome.interfaces.commands import TERMINAL_RUN_STATES
from traceome.interfaces.service import RunService, RunServiceError

SSE_HEADERS: Final[dict[str, str]] = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

_LEVELS = TypeAdapter(Annotated[tuple[FeedLevel, ...], Field(min_length=1)])


def _parse_levels(raw: str) -> tuple[FeedLevel, ...]:
    tokens = dict.fromkeys(part.strip() for part in raw.split(",") if part.strip())
    try:
        return _LEVELS.validate_python(tuple(tokens))
    except ValidationError as exc:
        raise RunServiceError(
            "invalid_feed_level", "Choose at least one feed level from key, step, quiet and noise."
        ) from exc


def _parse_after_seq(after_seq: int | None, last_event_id: str | None) -> int:
    if after_seq is not None and not 0 <= after_seq <= 2**63 - 1:
        raise RunServiceError("invalid_after_seq", "after_seq must be a valid event number")
    if last_event_id is not None and last_event_id.strip():
        try:
            parsed = int(last_event_id.strip())
        except ValueError as exc:
            raise RunServiceError("invalid_after_seq", "Last-Event-ID must be an integer") from exc
        if not 0 <= parsed <= 2**63 - 1:
            raise RunServiceError("invalid_after_seq", "Last-Event-ID must be a valid event number")
        return parsed
    return after_seq or 0


def _sse_frame(event: str, data: BaseModel, *, event_id: int | None = None) -> str:
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    return f"{prefix}event: {event}\ndata: {data.model_dump_json(ensure_ascii=True)}\n\n"


def _status_key(notice: StatusNotice) -> tuple[str | None, str | None, bool, str | None]:
    status = notice.status
    pending = status.pending_review if status else None
    return (
        status.state if status else None,
        pending.request_event_id if pending else None,
        notice.active,
        notice.error,
    )


class RunEvents:
    """One subscriber. Only the last delivered item can advance past earlier updates."""

    def __init__(
        self,
        service: RunService,
        runner: RunExecutor,
        run_id: str,
        *,
        levels: str,
        after_seq: int | None,
        last_event_id: str | None,
    ) -> None:
        self.service = service
        self.runner = runner
        self.run_id = run_id
        self.levels = _parse_levels(levels)
        self.cursor = _parse_after_seq(after_seq, last_event_id)
        self.stat: tuple[int, int] | None = None

    async def response(
        self, request: Request, *, poll_interval: float, keepalive_interval: float
    ) -> StreamingResponse:
        await asyncio.to_thread(self.service.journey_stat, self.run_id)
        return StreamingResponse(
            self._frames(request, poll_interval, keepalive_interval),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    async def _unread(self, stat: tuple[int, int]) -> AsyncIterator[str]:
        feed = await asyncio.to_thread(
            self.service.get_feed, self.run_id, levels=self.levels, after_seq=self.cursor
        )
        through = max((item.change_seq for item in feed.items), default=self.cursor)
        for item in feed.items:
            updated = item.seq <= self.cursor
            event_id = None if updated else item.seq
            if item is feed.items[-1]:
                event_id = through
            yield _sse_frame("feed_update" if updated else "feed", item, event_id=event_id)
        self.cursor, self.stat = through, stat

    async def _snapshot(self, stream: NoticeStream) -> StatusNotice:
        status, writers = await self.runner.snapshot(partial(self.service.get_status, self.run_id))
        active = self.run_id in writers
        stream.after_snapshot(active=active)
        return StatusNotice(status=status, active=active)

    async def _frames(self, request: Request, poll: float, keepalive: float) -> AsyncIterator[str]:
        last_emit = time.monotonic()
        previous: StatusNotice | None = None
        async with self.runner.subscribe(self.run_id) as stream:
            while not await request.is_disconnected():
                notice = None
                if previous is not None:
                    try:
                        notice = await asyncio.wait_for(stream.get(), timeout=poll)
                    except TimeoutError:
                        notice = None
                if isinstance(notice, HeartbeatNotice):
                    yield _sse_frame("heartbeat", notice.observation)
                    last_emit = time.monotonic()
                    continue

                try:
                    stat = await asyncio.to_thread(self.service.journey_stat, self.run_id)
                    if stat != self.stat:
                        async for frame in self._unread(stat):
                            yield frame
                            last_emit = time.monotonic()
                    elif (
                        notice is None
                        and previous
                        and previous.active == self.runner.is_running(self.run_id)
                    ):
                        if time.monotonic() - last_emit >= keepalive:
                            yield ": keepalive\n\n"
                            last_emit = time.monotonic()
                        continue

                    if notice is None or (
                        notice.status is None and not notice.active and not notice.error
                    ):
                        notice = await self._snapshot(stream)
                    status, active, error = notice.status, notice.active, notice.error
                    done = status is not None and status.state in TERMINAL_RUN_STATES and not active
                    if done:
                        async for frame in self._unread(stat):
                            yield frame
                except RunServiceError as exc:
                    if exc.code != "run_unreadable" or not self.runner.is_running(self.run_id):
                        raise
                    self.stat = None
                    await asyncio.sleep(poll)
                    continue

                if previous is None or _status_key(notice) != _status_key(previous):
                    yield _sse_frame(
                        "status", RunStatusEvent(status=status, active=active, error=error)
                    )
                    previous = notice
                    last_emit = time.monotonic()
                if done:
                    return
