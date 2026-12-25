"""Cut the application immediately after a selected durable event, optionally with a bookmark."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal

import pytest

from traceome.domain.events import JourneyEvent
from traceome.engine.sqlite_store import SqliteJourneyStore
from traceome.engine.store import LocalFileStore

type Backend = Literal["file", "sqlite"]


class PowerLoss(BaseException):
    """Escape the coordinator's ordinary exception handling, like losing the process."""


@contextmanager
def cut_after(
    backend: Backend,
    event_type: str,
    *,
    match: Callable[[JourneyEvent], bool] = lambda e: True,
    bookmark: bool = True,
) -> Iterator[None]:
    store_type = SqliteJourneyStore if backend == "sqlite" else LocalFileStore
    original = store_type.append

    def interrupt(store: Any, *args: Any, **kw: Any) -> JourneyEvent:
        event = original(store, *args, **kw)
        if event.event_type == event_type and match(event):
            if bookmark:
                original(store, "Bookmark", {"about": event.event_id})
            raise PowerLoss
        return event

    with pytest.MonkeyPatch.context() as patch, pytest.raises(PowerLoss):
        patch.setattr(store_type, "append", interrupt)
        yield
