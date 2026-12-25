"""Open one run with the reads and projection cursor that belong to its Journal."""

import fcntl
import os
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

from traceome.domain.activity import JourneyFeed
from traceome.domain.events import JourneyEvent
from traceome.domain.ports import ArtifactStore, JourneyStore
from traceome.domain.vocab import FeedLevel
from traceome.engine.cas import LocalCasArtifactStore
from traceome.engine.errors import JourneyValidationError
from traceome.engine.sqlite_store import SqliteDatabase, SqliteJourneyStore
from traceome.engine.store import LocalFileStore
from traceome.interfaces.commands import (
    RunServiceError,
    RunSummary,
    validated_run_id,
)
from traceome.interfaces.durable import require_idle
from traceome.interfaces.snapshot import RunSnapshot
from traceome.settings import Settings
from traceome.workflows.journey_feed import build_journey_feed
from traceome.workflows.milestones import (
    MilestoneEventValidator,
    MilestoneProjectionCursor,
    project_milestones,
)
from traceome.workflows.read_models.projections import SqliteProjectionStore, derive_run_state

_RECENT_RUN_CACHE_LIMIT = 8


class RunStore(JourneyStore, ArtifactStore, Protocol):
    def check_artifacts(self) -> None: ...
    def initialize(self, events: tuple[JourneyEvent, ...]) -> None: ...


@dataclass(frozen=True)
class OpenRun:
    """Keep the events and all projections of a compound read on one prefix."""

    store: RunStore
    fold: MilestoneEventValidator

    def snapshot(self, through: int | None = None) -> RunSnapshot:
        events = self.store.events()
        available = len(events)
        if through is not None and (type(through) is not int or not 1 <= through <= available):
            raise RunServiceError("invalid_window", "The selected event is outside this Journey.")
        if through is None or through == available:
            state = self.fold.project(events)
        else:
            events = events[:through]
            state = project_milestones(events)
        return RunSnapshot(events, state, available, self.store)

    def feed(self, levels: tuple[FeedLevel, ...] | None, after_seq: int) -> JourneyFeed:
        feed = build_journey_feed(self.store.events())
        if levels is None and after_seq == 0:
            return feed
        items = feed.items if levels is None else feed.at_levels(*levels)
        return JourneyFeed(items=tuple(item for item in items if item.change_seq > after_seq))

    def cursor(self) -> MilestoneProjectionCursor:
        return MilestoneProjectionCursor(self.store, fold=self.fold)


@dataclass(frozen=True)
class _IndexedRun(OpenRun):
    store: SqliteJourneyStore
    projections: SqliteProjectionStore

    def feed(self, levels: tuple[FeedLevel, ...] | None, after_seq: int) -> JourneyFeed:
        return self.projections.get_feed(
            self.store, levels=levels, after_seq=after_seq, include_updates=True
        )


class RunRepository(ABC):
    def __init__(self, settings: Settings) -> None:
        self.runs_dir = settings.resolved_data_dir() / "runs"
        self._durable = settings.resolved_dbos_db_path()
        self._recent: OrderedDict[str, tuple[tuple[object, ...], OpenRun]] = OrderedDict()
        self._recent_lock = threading.Lock()

    def open(self, run_id: str, *, snapshot: bool = True) -> OpenRun:
        try:
            canonical = validated_run_id(run_id)
            if not snapshot:
                return self._connect(canonical, create=False, snapshot=False)
            key = self._snapshot_key(canonical)
            with self._recent_lock:
                entry = self._recent.get(canonical)
                if entry is not None and entry[0] == key:
                    self._recent.move_to_end(canonical)
                    cached_run = entry[1]
                else:
                    cached_run = None
            if cached_run is not None:
                cached_run.store.check_artifacts()
                return cached_run
            run = self._connect(canonical, create=False, snapshot=True)
            with self._recent_lock:
                self._recent[canonical] = (key, run)
                self._recent.move_to_end(canonical)
                while len(self._recent) > _RECENT_RUN_CACHE_LIMIT:
                    self._recent.popitem(last=False)
            return run
        except JourneyValidationError as exc:
            raise RunServiceError("run_unreadable", str(exc)) from exc

    @abstractmethod
    def _snapshot_key(self, run_id: str) -> tuple[object, ...]: ...

    def create(self, run_id: str) -> OpenRun:
        return self._connect(validated_run_id(run_id), create=True, snapshot=False)

    @abstractmethod
    def _connect(self, run_id: str, *, create: bool, snapshot: bool) -> OpenRun: ...

    @abstractmethod
    def summaries(self) -> tuple[RunSummary, ...]: ...

    @abstractmethod
    def version(self, run_id: str) -> tuple[int, int]: ...

    def close(self) -> None:
        with self._recent_lock:
            self._recent.clear()

    @contextmanager
    def writing(self, run_id: str) -> Iterator[None]:
        """Serialize local drivers across CLI, DBOS and direct calls without blocking readers."""
        run_id = validated_run_id(run_id)
        directory = self.runs_dir / run_id
        directory.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RunServiceError("run_busy", f"Run {run_id} already has a writer") from exc
            require_idle(self._durable, run_id)
            yield
        finally:
            os.close(descriptor)


class FileRunRepository(RunRepository):
    def _connect(self, run_id: str, *, create: bool, snapshot: bool) -> OpenRun:
        directory = self.runs_dir / run_id
        if not create and not (directory / "journey.jsonl").is_file():
            raise RunServiceError("run_not_found", f"no run {run_id} under {self.runs_dir}")
        fold = MilestoneEventValidator()
        return OpenRun(
            LocalFileStore(
                directory,
                journey_id=run_id,
                validators=[fold],
                snapshot=snapshot,
            ),
            fold,
        )

    def _snapshot_key(self, run_id: str) -> tuple[object, ...]:
        try:
            st = (self.runs_dir / run_id / "journey.jsonl").lstat()
        except FileNotFoundError as exc:
            raise RunServiceError("run_not_found", "Journey unavailable") from exc
        return run_id, st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns

    def version(self, run_id: str) -> tuple[int, int]:
        log_path = self.runs_dir / validated_run_id(run_id) / "journey.jsonl"
        try:
            st = log_path.stat()
        except FileNotFoundError as exc:
            raise RunServiceError(
                "run_not_found", f"no run {run_id} under {self.runs_dir}"
            ) from exc
        return st.st_size, st.st_mtime_ns

    def summaries(self) -> tuple[RunSummary, ...]:
        if not self.runs_dir.is_dir():
            return ()
        summaries: list[RunSummary] = []
        for entry in self.runs_dir.iterdir():
            if not (entry / "journey.jsonl").is_file():
                continue
            try:
                run = self.open(entry.name)
                snapshot = run.snapshot()
                milestones, events = snapshot.milestones, snapshot.events
                config = snapshot.config
            except RunServiceError:
                continue
            req = milestones.run_request
            if req is None:
                continue
            summaries.append(
                RunSummary(
                    run_id=run.store.journey_id,
                    sample_id=req.sample_id,
                    research_question=req.research_question,
                    parent_run_id=req.origin.parent_run_id if req.origin else None,
                    mode=config.mode,
                    state=derive_run_state(milestones),
                    created_at=events[0].occurred_at,
                    updated_at=events[-1].occurred_at,
                )
            )
        summaries.sort(key=lambda s: (s.updated_at, s.run_id), reverse=True)
        return tuple(summaries)


class SqliteRunRepository(RunRepository):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._path = settings.resolved_db_path()
        self._artifacts = settings.resolved_data_dir() / "artifacts" / "sha256"
        self._connection: tuple[SqliteDatabase, SqliteProjectionStore] | None = None
        self._lock = threading.Lock()

    def _sqlite(self) -> tuple[SqliteDatabase, SqliteProjectionStore]:
        with self._lock:
            if self._connection is None:
                db = SqliteDatabase(self._path)
                try:
                    self._connection = db, SqliteProjectionStore(db)
                except BaseException:
                    db.close()
                    raise
            return self._connection

    def close(self) -> None:
        super().close()
        with self._lock:
            if self._connection is not None:
                self._connection[0].close()
                self._connection = None

    def _missing(self, run_id: str) -> RunServiceError:
        return RunServiceError("run_not_found", f"no run {run_id} in {self._path}")

    def _connect(self, run_id: str, *, create: bool, snapshot: bool) -> OpenRun:
        if not create and not self._path.is_file():
            raise self._missing(run_id)
        db, projections = self._sqlite()
        if not create and not db.has_journey(run_id):
            raise self._missing(run_id)
        fold = MilestoneEventValidator()
        store = SqliteJourneyStore(
            db,
            LocalCasArtifactStore(self._artifacts, read_only=snapshot),
            journey_id=run_id,
            run_dir=self.runs_dir / run_id,
            validators=[fold],
            read_only=snapshot,
        )
        return _IndexedRun(store, fold, projections)

    def _snapshot_key(self, run_id: str) -> tuple[object, ...]:
        if not self._path.is_file():
            raise self._missing(run_id)
        db, _ = self._sqlite()
        try:
            count, last_seq = db.journey_version(run_id)
        except JourneyValidationError as exc:
            raise self._missing(run_id) from exc
        return run_id, count, last_seq, *db.journey_revision(run_id)

    def version(self, run_id: str) -> tuple[int, int]:
        canonical = validated_run_id(run_id)
        if not self._path.is_file():
            raise self._missing(run_id)
        db, _ = self._sqlite()
        try:
            return db.journey_version(canonical)
        except JourneyValidationError as exc:
            raise RunServiceError("run_not_found", str(exc)) from exc

    def summaries(self) -> tuple[RunSummary, ...]:
        if not self._path.is_file():
            return ()
        _, projections = self._sqlite()
        return tuple(
            RunSummary.model_validate(summary, from_attributes=True)
            for summary in projections.list_run_summaries(skip_incompatible=True)
        )


def run_repository(settings: Settings) -> RunRepository:
    if settings.store_backend == "sqlite":
        return SqliteRunRepository(settings)
    return FileRunRepository(settings)
