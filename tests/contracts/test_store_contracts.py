"""Reusable Hexagonal Port conformance suite for JourneyStore & ArtifactStore."""

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from traceome.domain.contracts import ContentId
from traceome.domain.events import ArtifactReference, JourneyEvent
from traceome.domain.ports import ArtifactStore, EventValidator, JourneyStore
from traceome.engine.cas import LocalCasArtifactStore
from traceome.engine.sqlite_store import SqliteDatabase, SqliteJourneyStore
from traceome.engine.store import EventValidationError, JourneyValidationError, LocalFileStore

JOURNEY_ID = "11111111-1111-4111-8111-111111111111"
OTHER_JOURNEY_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
EVT_1 = "22222222-2222-4222-8222-222222222222"
EVT_2 = "33333333-3333-4333-8333-333333333333"
EVT_UNKNOWN = "99999999-9999-4999-8999-999999999999"


class _ForbidEventTypeValidator:
    """Test double EventValidator that refuses one forbidden event_type."""

    def __init__(self, forbidden_type: str) -> None:
        self._forbidden = forbidden_type

    def validate_append(
        self,
        prefix: Sequence[JourneyEvent],
        candidate: JourneyEvent,
    ) -> None:
        if candidate.event_type == self._forbidden:
            raise ValueError(f"forbidden after {len(prefix)} events")


@pytest.fixture(params=["local_file_store", "sqlite_journey_store"])
def store_factory(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[Callable[[Sequence[EventValidator]], Any]]:
    dbs: list[SqliteDatabase] = []
    counter = 0

    if request.param == "local_file_store":

        def _make_file(validators: Sequence[EventValidator] = ()) -> LocalFileStore:
            nonlocal counter
            counter += 1
            return LocalFileStore(
                tmp_path / f"run-{counter}",
                journey_id=JOURNEY_ID,
                validators=validators,
            )

        yield _make_file
    elif request.param == "sqlite_journey_store":

        def _make_sqlite(validators: Sequence[EventValidator] = ()) -> SqliteJourneyStore:
            nonlocal counter
            counter += 1
            db = SqliteDatabase(tmp_path / f"db-{counter}.db")
            dbs.append(db)
            cas = LocalCasArtifactStore(tmp_path / f"artifacts-{counter}")
            return SqliteJourneyStore(
                db,
                cas,
                journey_id=JOURNEY_ID,
                validators=validators,
            )

        yield _make_sqlite
    else:
        raise AssertionError(f"unknown backend: {request.param}")

    for db in dbs:
        db.close()


def test_store_conforms_to_protocols_and_empty_state(
    store_factory: Callable[[Sequence[EventValidator]], Any],
) -> None:
    store = store_factory(())
    assert isinstance(store, JourneyStore)
    assert isinstance(store, ArtifactStore)
    assert store.journey_id == JOURNEY_ID
    assert store.events() == ()
    assert store.head() is None
    assert store.get_event(EVT_1) is None

    with pytest.raises(JourneyValidationError, match="empty"):
        store.bundle_identity()


def test_store_artifact_cas_roundtrip_and_idempotency(
    store_factory: Callable[[Sequence[EventValidator]], Any],
) -> None:
    store = store_factory(())
    payload = b">chr1\nACGTACGT\n"
    cid = ContentId.of(payload)
    assert store.exists(cid) is False

    ref1 = store.put_bytes(
        payload,
        media_type="text/plain",
        journey_id=JOURNEY_ID,
        source_event_id=EVT_1,
    )
    ref2 = store.put_bytes(
        payload,
        media_type="text/plain",
        journey_id=JOURNEY_ID,
        source_event_id=EVT_1,
    )
    assert ref1 == ref2
    assert store.exists(cid) is True
    assert store.get_bytes(ref1) == payload

    bad_ref = ref1.model_copy(update={"byte_count": len(payload) + 1})
    with pytest.raises(JourneyValidationError, match=r"byte count|digest"):
        store.get_bytes(bad_ref)


def test_store_append_lineage_and_write_time_validators(
    store_factory: Callable[[Sequence[EventValidator]], Any],
) -> None:
    store = store_factory((_ForbidEventTypeValidator("ForbiddenEvent"),))

    ref = store.put_bytes(
        b"fastq-bytes",
        media_type="application/octet-stream",
        journey_id=JOURNEY_ID,
        source_event_id=EVT_1,
    )
    e1 = store.append(
        "RunRequested",
        {"sample": "HG001"},
        artifact_references=(ref,),
        event_id=EVT_1,
    )
    e2 = store.append(
        "PlanProposed",
        {"ref": "GRCh38"},
        parent_ids=(EVT_1,),
        event_id=EVT_2,
    )
    assert store.events() == (e1, e2)
    assert store.head() == e2
    assert store.get_event(EVT_1) == e1

    with pytest.raises(JourneyValidationError, match="duplicate event_id"):
        store.append("Duplicate", {}, event_id=EVT_1)

    with pytest.raises(JourneyValidationError, match="unknown parent_id"):
        store.append("Orphan", {}, parent_ids=(EVT_UNKNOWN,))

    missing_ref = ArtifactReference(
        artifact_id="sha256:" + "f" * 64,
        byte_count=10,
        journey_id=JOURNEY_ID,
        media_type="text/plain",
        source_event_id=EVT_UNKNOWN,
    )
    with pytest.raises(JourneyValidationError, match="artifact"):
        store.append("MissingArtifact", {}, artifact_references=(missing_ref,))

    with pytest.raises(EventValidationError, match="forbidden after 2 events"):
        store.append("ForbiddenEvent", {"bad": True})
    assert len(store.events()) == 2

    b1 = store.bundle_identity()
    b2 = store.bundle_identity()
    assert b1 == b2
    assert b1.journey.event_count == 2
    assert b1.journey.head_event_id == EVT_2

    store.append("StepCompleted", {"ok": True}, parent_ids=(EVT_2,))
    b3 = store.bundle_identity()
    assert b3.bundle_sha256 != b1.bundle_sha256


def test_store_concurrent_append_safety(
    store_factory: Callable[[Sequence[EventValidator]], Any],
) -> None:
    store = store_factory(())
    total = 16

    def _append(i: int) -> str:
        ev = store.append("StepRecorded", {"index": i})
        return ev.event_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(_append, range(total)))

    events = store.events()
    assert len(events) == total
    assert {e.event_id for e in events} == set(ids)
    assert {e.payload["index"] for e in events} == set(range(total))


def test_bundle_identity_matches_across_file_and_sqlite_backends(tmp_path: Path) -> None:
    file_store = LocalFileStore(tmp_path / "file-run", journey_id=JOURNEY_ID)
    db = SqliteDatabase(tmp_path / "traceome.db")
    try:
        cas = LocalCasArtifactStore(tmp_path / "artifacts")
        sqlite_store = SqliteJourneyStore(db, cas, journey_id=JOURNEY_ID)

        for store in (file_store, sqlite_store):
            ref = store.put_bytes(
                b"identical-artifact-bytes",
                media_type="text/plain",
                journey_id=JOURNEY_ID,
                source_event_id=EVT_1,
            )
            store.append(
                "RunRequested",
                {"sample": "HG001"},
                artifact_references=(ref,),
                occurred_at="2026-12-07T00:00:00.000000Z",
                event_id=EVT_1,
            )
            store.append(
                "StepCompleted",
                {"ok": True},
                parent_ids=(EVT_1,),
                occurred_at="2026-12-07T00:00:01.000000Z",
                event_id=EVT_2,
            )

        assert sqlite_store.bundle_identity() == file_store.bundle_identity()
    finally:
        db.close()


def test_sqlite_shared_db_isolates_multiple_journeys(tmp_path: Path) -> None:
    db = SqliteDatabase(tmp_path / "shared.db")
    try:
        cas = LocalCasArtifactStore(tmp_path / "artifacts")
        s1 = SqliteJourneyStore(db, cas, journey_id=JOURNEY_ID)
        s2 = SqliteJourneyStore(db, cas, journey_id=OTHER_JOURNEY_ID)

        e1 = s1.append("RunRequested", {"sample": "S1"}, event_id=EVT_1)
        e2 = s2.append("RunRequested", {"sample": "S2"}, event_id=EVT_1)

        assert s1.events() == (e1,)
        assert s2.events() == (e2,)
        assert s1.get_event(EVT_1) == e1
        assert s2.get_event(EVT_1) == e2
        assert s1.head() == e1
        assert s2.head() == e2
        assert set(db.list_journey_ids()) == {JOURNEY_ID, OTHER_JOURNEY_ID}
    finally:
        db.close()


def test_sqlite_independent_handles_concurrent_writes_readers_and_duplicate_race(
    tmp_path: Path,
) -> None:
    """S2: independent SqliteDatabase handles contend via SQLite WAL + BEGIN IMMEDIATE."""
    db_path = tmp_path / "contend.db"
    artifacts_dir = tmp_path / "artifacts"
    db1 = SqliteDatabase(db_path)
    db2 = SqliteDatabase(db_path)
    db_reader = SqliteDatabase(db_path)
    try:
        s1 = SqliteJourneyStore(db1, LocalCasArtifactStore(artifacts_dir), journey_id=JOURNEY_ID)
        s2 = SqliteJourneyStore(db2, LocalCasArtifactStore(artifacts_dir), journey_id=JOURNEY_ID)
        s1.append("RunRequested", {"sample": "S1"}, event_id=EVT_1)
        reader = SqliteJourneyStore(
            db_reader,
            LocalCasArtifactStore(artifacts_dir, read_only=True),
            journey_id=JOURNEY_ID,
            read_only=True,
        )

        def _write(worker: int) -> None:
            target = s1 if worker % 2 == 0 else s2
            for step in range(5):
                target.append("StepRecorded", {"worker": worker, "step": step})
                snap = reader.events()
                assert len(snap) >= 1 and snap[0].event_id == EVT_1

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(_write, range(4)))

        assert len(s1.events()) == 21

        race_id = "44444444-4444-4444-8444-444444444444"

        def _race(handle: SqliteJourneyStore) -> str:
            try:
                handle.append("RaceEvent", {}, event_id=race_id)
                return "ok"
            except JourneyValidationError as exc:
                assert "duplicate event_id" in str(exc)
                return "duplicate"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(_race, (s1, s2)))
        assert sorted(outcomes) == ["duplicate", "ok"]
    finally:
        db_reader.close()
        db2.close()
        db1.close()


@pytest.mark.parametrize("backend", ["local_file_store", "sqlite_journey_store"])
def test_reopen_refuses_when_configured_validator_rejects_stored_event(
    tmp_path: Path, backend: str
) -> None:
    """B2: both backends enforce configured EventValidators on reopen."""
    if backend == "local_file_store":
        run_dir = tmp_path / "run"
        store = LocalFileStore(run_dir, journey_id=JOURNEY_ID)
        store.append("ForbiddenOnReopen", {})
        with pytest.raises(EventValidationError, match="forbidden"):
            LocalFileStore(
                run_dir,
                journey_id=JOURNEY_ID,
                validators=(_ForbidEventTypeValidator("ForbiddenOnReopen"),),
            )
    else:
        db = SqliteDatabase(tmp_path / "reopen.db")
        try:
            cas = LocalCasArtifactStore(tmp_path / "artifacts")
            store_sq = SqliteJourneyStore(db, cas, journey_id=JOURNEY_ID)
            store_sq.append("ForbiddenOnReopen", {})
            with pytest.raises(EventValidationError, match="forbidden"):
                SqliteJourneyStore(
                    db,
                    cas,
                    journey_id=JOURNEY_ID,
                    validators=(_ForbidEventTypeValidator("ForbiddenOnReopen"),),
                )
        finally:
            db.close()


def test_sqlite_snapshot_cannot_commit_a_write_or_upgrade(tmp_path: Path) -> None:
    from contextlib import closing

    path = tmp_path / "transactions.db"
    with closing(SqliteDatabase(path)) as db:
        with db.write_transaction() as conn:
            conn.execute("CREATE TABLE probe (v INTEGER)")
        with pytest.raises(RuntimeError, match="interrupted"), db.read_transaction() as conn:
            conn.execute("INSERT INTO probe VALUES (17)")
            raise RuntimeError("interrupted")
        with db.read_transaction() as conn:
            assert conn.execute("SELECT * FROM probe").fetchall() == []
            with (
                pytest.raises(JourneyValidationError, match="read transaction"),
                db.write_transaction(),
            ):
                pytest.fail("a read snapshot admitted a writer")
        with pytest.raises(RuntimeError, match="interrupted"), db.write_transaction() as conn:
            conn.execute("INSERT INTO probe VALUES (24)")
            with db.read_transaction() as reader:
                assert reader.execute("SELECT v FROM probe").fetchone()[0] == 24
            raise RuntimeError("interrupted")
        with db.write_transaction() as conn:
            conn.execute("INSERT INTO probe VALUES (42)")
    with closing(SqliteDatabase(path)) as db, db.read_transaction() as conn:
        assert [r[0] for r in conn.execute("SELECT v FROM probe")] == [42]


def test_file_append_validates_against_other_writers_and_retains_expected_count(
    tmp_path: Path,
) -> None:
    from traceome.engine.errors import JourneyChanged

    first = LocalFileStore(tmp_path)
    start = first.append("First", {})
    second = LocalFileStore(tmp_path)
    parent = first.append("Second", {}, parent_ids=(start.event_id,))
    child = second.append("Third", {}, parent_ids=(parent.event_id,))
    with pytest.raises(JourneyChanged):
        first.append("Stale", {}, expected_count=2)
    with pytest.raises(JourneyValidationError, match="duplicate event_id"):
        first.append("Duplicate", {}, event_id=child.event_id)
    assert LocalFileStore(tmp_path).events() == (start, parent, child)


def test_artifact_sources_must_belong_to_the_same_journey_and_match_exactly(
    store_factory: Callable[[Sequence[EventValidator]], Any],
) -> None:
    store = store_factory(())
    ref = store.put_bytes(
        b"memo", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
    )
    store.append("Original", {}, event_id=EVT_1, artifact_references=(ref,))
    store.append("Extract", {}, event_id=EVT_2, artifact_references=(ref,))
    for substituted in (
        ref.model_copy(update={"source_event_id": EVT_UNKNOWN}),
        ref.model_copy(update={"source_event_id": EVT_2, "media_type": "application/pdf"}),
        ref.model_copy(update={"journey_id": OTHER_JOURNEY_ID}),
    ):
        with pytest.raises(JourneyValidationError, match="artifact"):
            store.append("Substituted", {}, artifact_references=(substituted,))
    assert len(store.events()) == 2


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_same_size_corruption_cannot_be_admitted_after_reopen(tmp_path: Path, backend: str) -> None:
    db = SqliteDatabase(tmp_path / "traceome.db")

    def open_store():
        if backend == "file":
            return LocalFileStore(tmp_path, journey_id=JOURNEY_ID)
        return SqliteJourneyStore(
            db, LocalCasArtifactStore(tmp_path / "artifacts/sha256"), journey_id=JOURNEY_ID
        )

    try:
        store = open_store()
        ref = store.put_bytes(
            b"old", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
        )
        store.append("Original", {}, event_id=EVT_1, artifact_references=(ref,))
        path = tmp_path / "artifacts/sha256" / ContentId.parse(ref.artifact_id).digest
        path.unlink()
        path.write_bytes(b"new")
        again = open_store()
        with pytest.raises(JourneyValidationError, match="digest"):
            again.append("Extract", {}, artifact_references=(ref,))
        assert len(again.events()) == 1
    finally:
        db.close()
