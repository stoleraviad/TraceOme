"""Validate appends in a write transaction and read each Journey at a consistent WAL snapshot."""

import hashlib
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from pydantic import JsonValue

from traceome.domain.contracts import (
    canonical_json,
    canonical_uuid,
)
from traceome.domain.events import (
    ArtifactReference,
    JourneyBundleIdentity,
    JourneyEvent,
)
from traceome.domain.ports import EventValidator
from traceome.engine.cas import LocalCasArtifactStore
from traceome.engine.errors import (
    EventValidationError,
    JourneyAlreadyExists,
    JourneyChanged,
    JourneyValidationError,
)
from traceome.engine.journal import (
    CasArtifactMixin,
    bundle_identity,
    decode_canonical_event,
    make_event,
    validate_event,
    validate_initial,
    validate_lineage,
)
from traceome.observability import log_event, traced_span

SQLITE_BUSY_TIMEOUT_MS = 5000

_CORE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS journeys (
    journey_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    event_count INTEGER NOT NULL DEFAULT 0,
    last_seq INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS journey_events (
    journey_id TEXT NOT NULL REFERENCES journeys(journey_id),
    seq INTEGER NOT NULL CHECK (seq >= 1),
    event_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    parent_ids_json TEXT NOT NULL,
    artifact_refs_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    canonical_json TEXT NOT NULL,
    PRIMARY KEY (journey_id, seq),
    UNIQUE (journey_id, event_id)
);
"""


def parse_event_row(
    expected_journey_id: str,
    seq: int,
    canonical_text: str,
    *,
    indexed_event_id: str | None = None,
    indexed_event_type: str | None = None,
    indexed_occurred_at: str | None = None,
) -> JourneyEvent:
    """Validate one stored ``journey_events`` row, failing closed on JSON or index corruption."""
    event = decode_canonical_event(
        canonical_text,
        source="DB",
        location=f"seq {seq}",
        expected_journey_id=expected_journey_id,
    )
    if indexed_event_id is not None and event.event_id != indexed_event_id:
        raise JourneyValidationError(
            f"corrupt Journey DB: event_id column disagrees with canonical JSON at seq {seq}"
        )
    if indexed_event_type is not None and event.event_type != indexed_event_type:
        raise JourneyValidationError(
            f"corrupt Journey DB: event_type column disagrees with canonical JSON at seq {seq}"
        )
    if indexed_occurred_at is not None and event.occurred_at != indexed_occurred_at:
        raise JourneyValidationError(
            f"corrupt Journey DB: occurred_at column disagrees with canonical JSON at seq {seq}"
        )
    return event


def _decode(journey_id: str, row: sqlite3.Row) -> JourneyEvent:
    return parse_event_row(
        journey_id,
        int(row["seq"]),
        str(row["canonical_json"]),
        indexed_event_id=str(row["event_id"]),
        indexed_event_type=str(row["event_type"]),
        indexed_occurred_at=str(row["occurred_at"]),
    )


def journey_size(conn: sqlite3.Connection, journey_id: str) -> int:
    """Count the admitted events in this transaction before opening a cursor."""
    row = conn.execute(
        "SELECT event_count, last_seq FROM journeys WHERE journey_id=?", (journey_id,)
    ).fetchone()
    if row is None:
        return 0
    if row["last_seq"] != row["event_count"]:
        raise JourneyValidationError("Journey sequence and event count disagree")
    return int(row["last_seq"])


def event_tail(
    conn: sqlite3.Connection, journey_id: str, *, after: int, size: int
) -> Iterator[JourneyEvent]:
    """Read one contiguous suffix through the admitted end, including the final row."""
    rows = conn.execute(
        "SELECT seq, event_id, event_type, occurred_at, canonical_json "
        "FROM journey_events WHERE journey_id = ? AND seq > ? ORDER BY seq",
        (journey_id, after),
    )
    position = after
    for row in rows:
        position += 1
        if row["seq"] != position:
            raise JourneyValidationError(
                f"corrupt Journey DB: non-contiguous seq {row['seq']} (expected {position})"
            )
        yield _decode(journey_id, row)
    if position != size:
        raise JourneyValidationError("Journey event rows disagree with the admitted count")


def _revision(conn: sqlite3.Connection) -> tuple[int, int, int]:
    """SQLite data_version covers other connections. total_changes covers our own writes."""
    return id(conn), int(conn.execute("PRAGMA data_version").fetchone()[0]), conn.total_changes


class SqliteDatabase:
    """Thread-safe SQLite WAL connection & transaction manager for ``<data_dir>/traceome.db``."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._conn_lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []
        self._accounted_changes: dict[int, int] = {}
        self._journey_epochs: dict[str, int] = {}
        self._closed = False
        self._init_schema()

    @property
    def path(self) -> Path:
        """Resolved path to the SQLite database file."""
        return self._path

    def _open_connection(self) -> sqlite3.Connection:
        # External constraint: sqlite3 defaults to check_same_thread=True and refuses closing a
        # worker-thread connection during event-loop shutdown; normal calls stay thread-local.
        conn = sqlite3.connect(
            self._path,
            timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = FULL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
        return conn

    def connection(self) -> sqlite3.Connection:
        """Return the current thread's configured WAL connection."""
        with self._conn_lock:
            if self._closed:
                raise JourneyValidationError("SqliteDatabase is closed")
            conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
            if conn is None:
                conn = self._open_connection()
                self._local.conn = conn
                self._local.reading = False
                self._connections.append(conn)
            return conn

    def _init_schema(self) -> None:
        with self.write_transaction() as conn:
            for statement in _CORE_SCHEMA_SQL.strip().split(";"):
                stmt = statement.strip()
                if stmt:
                    conn.execute(stmt)

    @contextmanager
    def read_transaction(self) -> Iterator[sqlite3.Connection]:
        """Run a consistent WAL snapshot read transaction."""
        conn = self.connection()
        outer = not conn.in_transaction
        if outer:
            conn.execute("BEGIN DEFERRED")
        previous = self._local.reading
        self._local.reading = True
        try:
            yield conn
        finally:
            self._local.reading = previous
            if outer and conn.in_transaction:
                conn.execute("ROLLBACK")

    @contextmanager
    def write_transaction(
        self, *, accounted: bool = False, journey_id: str | None = None
    ) -> Iterator[sqlite3.Connection]:
        """Run an ACID ``BEGIN IMMEDIATE`` write transaction serialized across threads/processes."""
        conn = self.connection()
        if self._local.reading:
            raise JourneyValidationError("Cannot write inside a read transaction")
        with self._write_lock:
            if conn.in_transaction:
                before = conn.total_changes
                yield conn
                if accounted:
                    self.account_changes(conn, before, journey_id=journey_id)
                return
            conn.execute("BEGIN IMMEDIATE")
            before = conn.total_changes
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            if accounted:
                self.account_changes(conn, before, journey_id=journey_id)

    def has_journey(self, journey_id: str) -> bool:
        """Return whether ``journey_id`` has been recorded in ``journeys``."""
        canonical = canonical_uuid(journey_id, "journey_id")
        with self.read_transaction() as conn:
            row = conn.execute(
                "SELECT 1 FROM journeys WHERE journey_id = ?", (canonical,)
            ).fetchone()
            return row is not None

    def list_journey_ids(self) -> tuple[str, ...]:
        """Return all recorded ``journey_id`` values in creation order."""
        with self.read_transaction() as conn:
            rows = conn.execute(
                "SELECT journey_id FROM journeys ORDER BY created_at ASC, journey_id ASC"
            ).fetchall()
            return tuple(str(row["journey_id"]) for row in rows)

    def account_changes(
        self, conn: sqlite3.Connection, before: int, *, journey_id: str | None = None
    ) -> None:
        """Record known DML changes so unrelated journeys keep their cached reads."""
        delta = conn.total_changes - before
        cid = id(conn)
        self._accounted_changes[cid] = self._accounted_changes.get(cid, 0) + delta
        if journey_id is not None:
            self._journey_epochs[journey_id] = self._journey_epochs.get(journey_id, 0) + 1

    def conn_integrity_token(self, conn: sqlite3.Connection) -> tuple[int, int, int]:
        """Detect external writes (data_version) and raw unaccounted writes on this connection."""
        cid = id(conn)
        unaccounted = conn.total_changes - self._accounted_changes.get(cid, 0)
        return cid, int(conn.execute("PRAGMA data_version").fetchone()[0]), unaccounted

    def journey_revision(self, journey_id: str) -> tuple[int, int, int, int]:
        """Per-journey revision key isolated from writes to other journeys."""
        conn = self.connection()
        return *self.conn_integrity_token(conn), self._journey_epochs.get(journey_id, 0)

    def revision(self) -> tuple[int, int, int]:
        return _revision(self.connection())

    def journey_version(self, journey_id: str) -> tuple[int, int]:
        """Return O(1) ``(event_count, last_seq)`` for ``journey_id``, or raise."""
        canonical = canonical_uuid(journey_id, "journey_id")
        with self.read_transaction() as conn:
            row = conn.execute(
                "SELECT event_count, last_seq FROM journeys WHERE journey_id = ?",
                (canonical,),
            ).fetchone()
            if row is None:
                raise JourneyValidationError(f"no Journey {canonical} in {self._path}")
            return int(row["event_count"]), int(row["last_seq"])

    def close(self) -> None:
        """Close all tracked SQLite connections cleanly (safe across thread boundaries)."""
        with self._write_lock, self._conn_lock:
            self._closed = True
            conns = list(self._connections)
            self._connections.clear()
        for conn in conns:
            conn.close()
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")


class SqliteJourneyStore(CasArtifactMixin):
    """SQLite WAL ``JourneyStore`` + delegated ``LocalCasArtifactStore`` scoped to one ``journey_id``.

    ``read_only=True`` opens a live read-only WAL view: every read sees the latest committed WAL
    snapshot for ``journey_id`` and every write is refused.
    """

    def __init__(
        self,
        db: SqliteDatabase,
        artifacts: LocalCasArtifactStore,
        *,
        journey_id: str | None = None,
        run_dir: Path | None = None,
        validators: Sequence[EventValidator] = (),
        read_only: bool = False,
    ) -> None:
        if journey_id is not None:
            journey_id = canonical_uuid(journey_id, "journey_id")
        elif read_only:
            raise JourneyValidationError("no Journey to open in read-only mode without journey_id")
        else:
            journey_id = str(uuid.uuid4())

        self._db = db
        self._artifacts = artifacts
        self._journey_id = journey_id
        self._run_dir = Path(run_dir) if run_dir is not None else None
        self._validators: tuple[EventValidator, ...] = tuple(validators)
        self._read_only = read_only
        self._lock = threading.RLock()
        self._cache_version: tuple[int, int, int] | None = None
        self._events: tuple[JourneyEvent, ...] = ()
        self._ids: set[str] = set()

        exists = self._db.has_journey(self._journey_id)
        if read_only and not exists:
            raise JourneyValidationError(f"no Journey {self._journey_id} to open")
        if exists:
            with traced_span("traceome.engine.load_journey", journey_id=self._journey_id):
                self.events()

    @property
    def db(self) -> SqliteDatabase:
        """Underlying shared ``SqliteDatabase``."""
        return self._db

    @property
    def artifacts(self) -> LocalCasArtifactStore:
        """Shared content-addressed ``LocalCasArtifactStore``."""
        return self._artifacts

    @property
    def journey_id(self) -> str:
        """Canonical UUID of the Journey managed by this store."""
        return self._journey_id

    @property
    def run_dir(self) -> Path | None:
        """Optional per-run working directory (e.g. for Stage 3 ``biotools/``)."""
        return self._run_dir

    def _refuse_read_only(self) -> None:
        if self._read_only:
            raise JourneyValidationError("a read-only Journey snapshot never writes")

    def _load_events_conn(self, conn: sqlite3.Connection) -> tuple[JourneyEvent, ...]:
        conn_version = self._db.conn_integrity_token(conn)
        count = journey_size(conn, self._journey_id)
        if self._cache_version == conn_version:
            cached = len(self._events)
            if cached == count:
                return self._events
            if count > cached:
                events = list(self._events)
                seen_ids = set(self._ids)
                for event in event_tail(conn, self._journey_id, after=cached, size=count):
                    validate_lineage(event, seen_ids)
                    validate_event(
                        self._validators, tuple(events), event, self._artifacts, reopening=True
                    )
                    seen_ids.add(event.event_id)
                    events.append(event)
                self._events, self._ids = tuple(events), seen_ids
                return self._events
        events = []
        seen_ids = set()
        for event in event_tail(conn, self._journey_id, after=0, size=count):
            validate_lineage(event, seen_ids)
            validate_event(self._validators, tuple(events), event, self._artifacts, reopening=True)
            seen_ids.add(event.event_id)
            events.append(event)
        self._cache_version, self._events, self._ids = conn_version, tuple(events), seen_ids
        return self._events

    def _cas_store(self) -> LocalCasArtifactStore:
        return self._artifacts

    def _guard_artifact_write(self) -> None:
        self._refuse_read_only()

    def _insert(self, conn: sqlite3.Connection, candidate: JourneyEvent, next_seq: int) -> None:
        dumped = candidate.model_dump(mode="json")
        canon = canonical_json(dumped)

        conn.execute(
            "INSERT INTO journeys (journey_id, created_at, event_count, last_seq) "
            "VALUES (?, ?, 1, ?) "
            "ON CONFLICT(journey_id) DO UPDATE SET "
            "event_count = event_count + 1, last_seq = excluded.last_seq",
            (self._journey_id, candidate.occurred_at, next_seq),
        )
        conn.execute(
            "INSERT INTO journey_events ("
            "journey_id, seq, event_id, event_type, occurred_at, "
            "parent_ids_json, artifact_refs_json, payload_json, canonical_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self._journey_id,
                next_seq,
                candidate.event_id,
                candidate.event_type,
                candidate.occurred_at,
                canonical_json(list(candidate.parent_ids)),
                canonical_json(dumped["artifact_references"]),
                canonical_json(dumped["payload"]),
                canon,
            ),
        )

    def initialize(self, events: tuple[JourneyEvent, ...]) -> None:
        """Publish the first events together, including their indexed metadata."""
        self._refuse_read_only()
        with self._db.write_transaction() as conn, self._lock:
            if self._db.has_journey(self.journey_id):
                raise JourneyAlreadyExists("The Journey already exists")
            validate_initial(self.journey_id, events, self._validators, self._artifacts)
            before = conn.total_changes
            for seq, event in enumerate(events, start=1):
                self._insert(conn, event, seq)
            self._db.account_changes(conn, before, journey_id=self._journey_id)
            self._cache_version = self._db.conn_integrity_token(conn)
            self._events = events
            self._ids = {event.event_id for event in events}
        for event in events:
            log_event(event)

    def append(
        self,
        event_type: str,
        payload: Mapping[str, JsonValue],
        *,
        parent_ids: Sequence[str] = (),
        artifact_references: Sequence[ArtifactReference] = (),
        occurred_at: str | None = None,
        event_id: str | None = None,
        expected_count: int | None = None,
    ) -> JourneyEvent:
        """Validate structurally and via injected validators inside an ACID transaction, then insert."""
        self._refuse_read_only()
        candidate = make_event(
            self._journey_id,
            event_type,
            payload,
            event_id=event_id,
            occurred_at=occurred_at,
            parent_ids=parent_ids,
            artifact_references=artifact_references,
        )
        with self._db.write_transaction() as conn, self._lock:
            prefix = self._load_events_conn(conn)
            if expected_count is not None and len(prefix) != expected_count:
                raise JourneyChanged("The Journey changed before append")
            validate_lineage(candidate, self._ids)
            validate_event(self._validators, prefix, candidate, self._artifacts)

            next_seq = len(prefix) + 1
            before = conn.total_changes
            self._insert(conn, candidate, next_seq)
            self._db.account_changes(conn, before, journey_id=self._journey_id)
            self._cache_version = self._db.conn_integrity_token(conn)
            self._events = (*prefix, candidate)
            self._ids.add(candidate.event_id)

        log_event(candidate)
        return candidate

    def events(self) -> tuple[JourneyEvent, ...]:
        """Return all admitted events in exact append order from a consistent WAL snapshot."""
        with self._db.read_transaction() as conn, self._lock:
            return self._load_events_conn(conn)

    def get_event(self, event_id: str) -> JourneyEvent | None:
        """Return the admitted event with ``event_id``, or ``None`` if absent."""
        with self._db.read_transaction() as conn:
            row = conn.execute(
                "SELECT seq, event_id, event_type, occurred_at, canonical_json "
                "FROM journey_events WHERE journey_id = ? AND event_id = ?",
                (self._journey_id, event_id),
            ).fetchone()
            return _decode(self._journey_id, row) if row else None

    def head(self) -> JourneyEvent | None:
        """Return the most recently appended event, or ``None`` if empty."""
        with self._db.read_transaction() as conn:
            row = conn.execute(
                "SELECT seq, event_id, event_type, occurred_at, canonical_json "
                "FROM journey_events WHERE journey_id = ? ORDER BY seq DESC LIMIT 1",
                (self._journey_id,),
            ).fetchone()
            return _decode(self._journey_id, row) if row else None

    def bundle_identity(self) -> JourneyBundleIdentity:
        events = self.events()
        hasher = hashlib.sha256()
        byte_count = 0
        for event in events:
            line = canonical_json(event.model_dump(mode="json")).encode("utf-8") + b"\n"
            byte_count += len(line)
            hasher.update(line)
        return bundle_identity(events, byte_count=byte_count, log_sha=hasher.hexdigest())


__all__ = [
    "EventValidationError",
    "JourneyValidationError",
    "SQLITE_BUSY_TIMEOUT_MS",
    "SqliteDatabase",
    "SqliteJourneyStore",
    "event_tail",
    "journey_size",
    "parse_event_row",
]
