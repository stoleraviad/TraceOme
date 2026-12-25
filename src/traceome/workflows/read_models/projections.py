"""Rebuildable SQLite views of milestones and activity at a validated Journey prefix."""

import sqlite3
from collections.abc import Sequence

from pydantic import ValidationError

from traceome.domain.activity import FeedItem, JourneyFeed, ProjectedRunSummary
from traceome.domain.contracts import canonical_json
from traceome.domain.handoffs import RUN_CONFIGURED_EVENT, RunConfiguration
from traceome.domain.vocab import FeedLevel, RunState
from traceome.engine.sqlite_store import (
    SqliteDatabase,
    SqliteJourneyStore,
    event_tail,
    journey_size,
)
from traceome.workflows.journey_feed import (
    FeedCursorState,
    advance_journey_feed,
)
from traceome.workflows.milestones import (
    RunMilestones,
    apply_milestone_event,
)

MILESTONE_PROJECTION_VERSION = 5
FEED_PROJECTION_VERSION = 12

_PROJECTION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS milestone_projections (
    journey_id TEXT PRIMARY KEY REFERENCES journeys(journey_id),
    last_seq INTEGER NOT NULL,
    version INTEGER NOT NULL,
    sample_id TEXT,
    research_question TEXT,
    mode TEXT,
    state TEXT NOT NULL,
    last_event_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    milestones_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_milestone_projections_updated
    ON milestone_projections(updated_at DESC, journey_id DESC);

CREATE TABLE IF NOT EXISTS feed_projection_state (
    journey_id TEXT PRIMARY KEY REFERENCES journeys(journey_id),
    last_seq INTEGER NOT NULL,
    version INTEGER NOT NULL,
    cursor_state_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feed_items (
    journey_id TEXT NOT NULL REFERENCES journeys(journey_id),
    seq INTEGER NOT NULL,
    event_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    phase TEXT NOT NULL,
    level TEXT NOT NULL,
    needs_you INTEGER NOT NULL,
    you INTEGER NOT NULL,
    item_json TEXT NOT NULL,
    PRIMARY KEY (journey_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_feed_items_level
    ON feed_items(journey_id, level, seq);

CREATE INDEX IF NOT EXISTS idx_feed_items_event_id
    ON feed_items(journey_id, event_id);
"""


def _invalidate_changed_rows(
    conn: sqlite3.Connection, cursor: str, tables: tuple[str, ...]
) -> None:
    """Only a complete sync publishes a cursor. Any other row edit invalidates that cache."""
    for table in ("journey_events", *tables):
        operations = (
            ("UPDATE", "DELETE") if table == "journey_events" else ("INSERT", "UPDATE", "DELETE")
        )
        for action in operations:
            record = "NEW" if action == "INSERT" else "OLD"
            conn.execute(f"""
                CREATE TRIGGER IF NOT EXISTS invalidate_{cursor}_{table}_{action}
                AFTER {action} ON {table} BEGIN
                    DELETE FROM {cursor} WHERE journey_id = {record}.journey_id;
                END
            """)
    conn.execute(f"""
        CREATE TRIGGER IF NOT EXISTS invalidate_changed_{cursor}
        AFTER UPDATE ON {cursor} WHEN NEW.version = OLD.version AND NEW.last_seq = OLD.last_seq
        BEGIN DELETE FROM {cursor} WHERE journey_id = OLD.journey_id; END
    """)


def derive_run_state(milestones: RunMilestones) -> RunState:
    """The run's state, read off its milestones alone (the one rule every backend uses)."""
    if milestones.stop is not None:
        return "stopped"
    if milestones.first_pending_review is not None:
        return "paused"
    if milestones.published_report is not None:
        return "completed"
    return "ready"


class SqliteProjectionStore:
    """Materialized SQLite projections for run listings and the Journey feed."""

    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db
        self._init_schema()

    def _init_schema(self) -> None:
        with self._db.write_transaction(accounted=True) as conn:
            for statement in _PROJECTION_SCHEMA_SQL.strip().split(";"):
                stmt = statement.strip()
                if stmt:
                    conn.execute(stmt)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(feed_items)")}
            if "change_seq" not in columns:
                conn.execute("ALTER TABLE feed_items ADD COLUMN change_seq INTEGER")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_feed_changes ON feed_items(journey_id,change_seq)"
            )
            for cursor, tables in (
                ("milestone_projections", ()),
                ("feed_projection_state", ("feed_items",)),
            ):
                _invalidate_changed_rows(conn, cursor, tables)

    def _sync_milestones_conn(self, conn: sqlite3.Connection, journey_id: str) -> None:
        max_seq = journey_size(conn, journey_id)
        if max_seq == 0:
            return

        row = conn.execute(
            "SELECT last_seq, version, mode, created_at, updated_at, last_event_type, milestones_json "
            "FROM milestone_projections WHERE journey_id = ?",
            (journey_id,),
        ).fetchone()

        if (
            row is not None
            and int(row["version"]) == MILESTONE_PROJECTION_VERSION
            and int(row["last_seq"]) == max_seq
        ):
            return

        if (
            row is not None
            and int(row["version"]) == MILESTONE_PROJECTION_VERSION
            and 0 < int(row["last_seq"]) < max_seq
        ):
            start_seq = int(row["last_seq"])
            state = RunMilestones.model_validate_json(str(row["milestones_json"]))
            mode: str | None = row["mode"]
            created_at: str = str(row["created_at"])
            updated_at: str = str(row["updated_at"])
            last_event_type: str = str(row["last_event_type"])
        else:
            start_seq = 0
            state = RunMilestones()
            mode = None
            created_at = ""
            updated_at = ""
            last_event_type = ""

        new_events = event_tail(conn, journey_id, after=start_seq, size=max_seq)
        for seq, event in enumerate(new_events, start=start_seq + 1):
            if seq == 1:
                created_at = event.occurred_at
            updated_at = event.occurred_at
            last_event_type = event.event_type
            if event.event_type == RUN_CONFIGURED_EVENT and mode is None:
                mode = RunConfiguration.model_validate(event.payload).mode
            state = apply_milestone_event(state, event)

        req = state.run_request
        run_state = derive_run_state(state)
        conn.execute(
            "INSERT INTO milestone_projections ("
            "journey_id, last_seq, version, sample_id, research_question, mode, state, "
            "last_event_type, created_at, updated_at, milestones_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(journey_id) DO UPDATE SET "
            "last_seq = excluded.last_seq, "
            "version = excluded.version, "
            "sample_id = excluded.sample_id, "
            "research_question = excluded.research_question, "
            "mode = excluded.mode, "
            "state = excluded.state, "
            "last_event_type = excluded.last_event_type, "
            "created_at = excluded.created_at, "
            "updated_at = excluded.updated_at, "
            "milestones_json = excluded.milestones_json",
            (
                journey_id,
                max_seq,
                MILESTONE_PROJECTION_VERSION,
                req.sample_id if req is not None else None,
                req.research_question if req is not None else None,
                mode,
                run_state,
                last_event_type,
                created_at,
                updated_at,
                canonical_json(state.model_dump(mode="json")),
            ),
        )

    def list_run_summaries(
        self, *, skip_incompatible: bool = False
    ) -> tuple[ProjectedRunSummary, ...]:
        """Only a current cursor may appear in the listing, even after a failed refresh."""
        current = (
            "milestone_projections mp ON mp.journey_id = j.journey_id "
            "AND mp.version = ? AND mp.last_seq = j.last_seq"
        )
        stale = (
            f"SELECT j.journey_id FROM journeys j LEFT JOIN {current} "
            "WHERE j.event_count != j.last_seq OR (j.last_seq > 0 AND mp.journey_id IS NULL)"
        )
        version = (MILESTONE_PROJECTION_VERSION,)

        def read(conn: sqlite3.Connection) -> tuple[ProjectedRunSummary, ...]:
            rows = conn.execute(
                "SELECT j.journey_id AS run_id, sample_id, research_question, mode, state, "
                "mp.created_at, updated_at, "
                "json_extract(milestones_json, '$.run_request.origin.parent_run_id') AS parent_run_id "
                f"FROM journeys j JOIN {current} "
                "WHERE sample_id IS NOT NULL AND mode IS NOT NULL "
                "ORDER BY updated_at DESC, mp.journey_id DESC",
                version,
            )
            return tuple(ProjectedRunSummary.model_validate(dict(row)) for row in rows)

        with self._db.read_transaction() as conn:
            if conn.execute(stale, version).fetchone() is None:
                return read(conn)
        with self._db.write_transaction(accounted=True) as conn:
            for row in conn.execute(stale, version).fetchall():
                try:
                    self._sync_milestones_conn(conn, str(row["journey_id"]))
                except ValidationError:
                    if not skip_incompatible:
                        raise
            return read(conn)

    def _sync_feed_conn(self, conn: sqlite3.Connection, journey_id: str) -> None:
        max_seq = journey_size(conn, journey_id)
        if max_seq == 0:
            return
        row = conn.execute(
            "SELECT last_seq, version, cursor_state_json "
            "FROM feed_projection_state WHERE journey_id = ?",
            (journey_id,),
        ).fetchone()
        if (
            row is not None
            and int(row["version"]) == FEED_PROJECTION_VERSION
            and int(row["last_seq"]) == max_seq
        ):
            return

        if (
            row is not None
            and int(row["version"]) == FEED_PROJECTION_VERSION
            and 0 < int(row["last_seq"]) < max_seq
        ):
            start_seq = int(row["last_seq"])
            cursor_state = FeedCursorState.model_validate_json(str(row["cursor_state_json"]))
        else:
            start_seq = 0
            cursor_state = FeedCursorState()
            conn.execute("DELETE FROM feed_items WHERE journey_id = ?", (journey_id,))

        new_events = event_tail(conn, journey_id, after=start_seq, size=max_seq)
        advanced = advance_journey_feed(cursor_state, start_seq + 1, new_events)

        conn.executemany(
            "INSERT INTO feed_items ("
            "journey_id, seq, event_id, event_type, phase, level, needs_you, you, item_json,change_seq"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?,?)",
            [
                (
                    journey_id,
                    item.seq,
                    item.event_id,
                    item.event_type,
                    item.phase,
                    item.level,
                    1 if item.needs_you else 0,
                    1 if item.you else 0,
                    canonical_json(item.model_dump(mode="json")),
                    item.change_seq,
                )
                for item in advanced.new_items
            ],
        )

        for target_event_id, change in advanced.updates.items():
            existing = conn.execute(
                "SELECT seq, item_json FROM feed_items WHERE journey_id = ? AND event_id = ?",
                (journey_id, target_event_id),
            ).fetchone()
            if existing is None:
                continue
            item = FeedItem.model_validate_json(str(existing["item_json"]))
            patched = change.apply(item)
            if patched != item:
                conn.execute(
                    "UPDATE feed_items SET change_seq=?, needs_you = ?, item_json = ? "
                    "WHERE journey_id = ? AND seq = ?",
                    (
                        patched.change_seq,
                        1 if patched.needs_you else 0,
                        canonical_json(patched.model_dump(mode="json")),
                        journey_id,
                        int(existing["seq"]),
                    ),
                )

        conn.execute(
            "INSERT INTO feed_projection_state (journey_id, last_seq, version, cursor_state_json) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(journey_id) DO UPDATE SET "
            "last_seq = excluded.last_seq, "
            "version = excluded.version, "
            "cursor_state_json = excluded.cursor_state_json",
            (
                journey_id,
                max_seq,
                FEED_PROJECTION_VERSION,
                canonical_json(advanced.state.model_dump(mode="json")),
            ),
        )

    def get_feed(
        self,
        store: SqliteJourneyStore,
        *,
        levels: Sequence[FeedLevel] | None = None,
        after_seq: int = 0,
        include_updates: bool = False,
    ) -> JourneyFeed:
        """Return up-to-date ``JourneyFeed`` filtered by ``levels`` and ``after_seq``."""
        journey_id = store.journey_id
        cursor = "change_seq" if include_updates else "seq"
        selected = tuple(dict.fromkeys(levels)) if levels is not None else ()
        if levels is not None and not selected:
            return JourneyFeed(items=())
        query = f"SELECT item_json FROM feed_items WHERE journey_id = ? AND {cursor} > ?"
        if selected:
            query += " AND level IN (" + ",".join("?" for _ in selected) + ")"

        def read(conn: sqlite3.Connection) -> JourneyFeed:
            rows = conn.execute(query + " ORDER BY seq", (journey_id, after_seq, *selected))
            return JourneyFeed(
                items=tuple(FeedItem.model_validate_json(r["item_json"]) for r in rows)
            )

        with self._db.read_transaction() as conn:
            size = journey_size(conn, journey_id)
            if not size:
                return JourneyFeed(items=())
            if conn.execute(
                "SELECT 1 FROM feed_projection_state WHERE journey_id=? AND last_seq=? AND version=?",
                (journey_id, size, FEED_PROJECTION_VERSION),
            ).fetchone():
                return read(conn)
        with self._db.write_transaction(accounted=True) as conn:
            self._sync_feed_conn(conn, journey_id)
            return read(conn)

    def rebuild(self, store: SqliteJourneyStore) -> None:
        """Drop and rebuild the listing and feed for ``store.journey_id`` from ``store.events()``."""
        journey_id = store.journey_id
        with self._db.write_transaction(accounted=True) as conn:
            conn.execute("DELETE FROM milestone_projections WHERE journey_id = ?", (journey_id,))
            conn.execute("DELETE FROM feed_projection_state WHERE journey_id = ?", (journey_id,))
            conn.execute("DELETE FROM feed_items WHERE journey_id = ?", (journey_id,))
            self._sync_milestones_conn(conn, journey_id)
            self._sync_feed_conn(conn, journey_id)


__all__ = [
    "FEED_PROJECTION_VERSION",
    "MILESTONE_PROJECTION_VERSION",
    "ProjectedRunSummary",
    "SqliteProjectionStore",
    "derive_run_state",
]
