"""Unit & integration tests for SqliteJourneyStore, SqliteProjectionStore, and RunService SQLite."""

import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue, ValidationError
from tests.support.reviews import gate1_subject

from traceome.domain.contracts import canonical_json
from traceome.domain.evidence import (
    CHECK_BATCH_RAN_EVENT,
    CLAIM_RECORDED_EVENT,
    CheckAnswer,
    CheckBatch,
    Claim,
    ClaimRecordedPayload,
    RunPlacement,
)
from traceome.domain.handoffs import FastqInput, RunRequest, TargetSite
from traceome.domain.review import REVIEW_REQUESTED_EVENT
from traceome.domain.review_subjects import Gate1Subject
from traceome.engine.cas import LocalCasArtifactStore
from traceome.engine.review import ReviewEngine, new_review_request
from traceome.engine.sqlite_store import (
    JourneyValidationError,
    SqliteDatabase,
    SqliteJourneyStore,
)
from traceome.engine.store import LocalFileStore
from traceome.interfaces.commands import RUN_CONFIGURED_EVENT, RunConfiguration
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings
from traceome.workflows.journey_feed import build_journey_feed
from traceome.workflows.milestones import (
    RUN_REQUESTED_EVENT,
    MilestoneEventValidator,
    MilestoneProjectionCursor,
    project_milestones,
)
from traceome.workflows.read_models.projections import SqliteProjectionStore

RUN_A = "11111111-1111-4111-8111-111111111111"
RUN_B = "22222222-2222-4222-8222-222222222222"
EVT_1 = "33333333-3333-4333-8333-333333333333"
EVT_2 = "44444444-4444-4444-8444-444444444444"


def _sample_request(run_id: str, sample_id: str = "S1") -> RunRequest:
    return RunRequest(
        run_id=run_id,
        sample_id=sample_id,
        fastq_inputs=(
            FastqInput(
                location="s3://bucket/r1.fastq.gz",
                byte_count=1024,
                crc32c="AAAAAA==",
            ),
        ),
        research_question=f"Check SNV for {sample_id}",
        requested_by="researcher",
        requested_at="2026-12-07T00:00:00.000000Z",
    )


def test_sqlite_store_reopen_trusts_artifacts_and_refuses_readonly_writes(tmp_path: Path) -> None:
    db = SqliteDatabase(tmp_path / "traceome.db")
    try:
        cas = LocalCasArtifactStore(tmp_path / "artifacts")
        store = SqliteJourneyStore(db, cas, journey_id=RUN_A)
        ref = store.put_bytes(
            b"payload",
            media_type="text/plain",
            journey_id=RUN_A,
            source_event_id=EVT_1,
        )
        store.append("RunRequested", {"k": "v"}, artifact_references=(ref,), event_id=EVT_1)

        reader = SqliteJourneyStore(db, cas, journey_id=RUN_A, read_only=True)
        assert len(reader.events()) == 1
        assert reader.get_bytes(ref) == b"payload"
        with pytest.raises(JourneyValidationError, match="read-only"):
            reader.append("ShouldFail", {})
        with pytest.raises(JourneyValidationError, match="read-only"):
            reader.put_bytes(b"x", media_type="text/plain", journey_id=RUN_A, source_event_id=EVT_2)

        with pytest.raises(JourneyValidationError, match="no Journey"):
            SqliteJourneyStore(db, cas, journey_id=RUN_B, read_only=True)

        with db.write_transaction() as conn:
            conn.execute(
                "UPDATE journey_events SET canonical_json = '{not-json' WHERE journey_id = ?",
                (RUN_A,),
            )
        with pytest.raises(JourneyValidationError, match="invalid JSON"):
            reader.events()
    finally:
        db.close()


def test_sqlite_reopen_refuses_orphan_parent_and_mismatched_indexed_event_id(
    tmp_path: Path,
) -> None:
    """B2: SQLite reopen enforces parent precedence and indexed column/canonical JSON parity."""
    db = SqliteDatabase(tmp_path / "tamper.db")
    try:
        cas = LocalCasArtifactStore(tmp_path / "artifacts")
        store = SqliteJourneyStore(db, cas, journey_id=RUN_A)
        e1 = store.append("RunRequested", {"k": "v"}, event_id=EVT_1)
        e2 = store.append("StepCompleted", {"ok": True}, parent_ids=(EVT_1,), event_id=EVT_2)

        with db.write_transaction() as conn:
            conn.execute(
                "UPDATE journey_events SET event_id = ? WHERE journey_id = ? AND seq = 2",
                ("99999999-9999-4999-8999-999999999999", RUN_A),
            )
        with pytest.raises(JourneyValidationError, match="event_id column disagrees"):
            SqliteJourneyStore(db, cas, journey_id=RUN_A, read_only=True)

        orphan_event = e2.model_copy(
            update={"parent_ids": ("88888888-8888-4888-8888-888888888888",)}
        )
        with db.write_transaction() as conn:
            conn.execute(
                "UPDATE journey_events SET event_id = ?, canonical_json = ? "
                "WHERE journey_id = ? AND seq = 2",
                (
                    e2.event_id,
                    canonical_json(orphan_event.model_dump(mode="json")),
                    RUN_A,
                ),
            )
        assert e1.event_id == EVT_1
        with pytest.raises(JourneyValidationError, match="unknown parent_id"):
            SqliteJourneyStore(db, cas, journey_id=RUN_A, read_only=True)
    finally:
        db.close()


def test_sqlite_database_cross_thread_close_genuinely_closes_worker_connection(
    tmp_path: Path,
) -> None:
    """B1: closing SqliteDatabase from the shutdown thread closes worker-thread connections."""
    db = SqliteDatabase(tmp_path / "close.db")
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker_conn = pool.submit(db.connection).result()
        assert worker_conn.execute("SELECT 1").fetchone()[0] == 1

    db.close()
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        worker_conn.execute("SELECT 1")


def test_feed_projection_advances_incrementally_without_rewriting_unchanged_rows(
    tmp_path: Path,
) -> None:
    """A1: ordinary appends insert only new feed rows; supersession/answers patch only affected rows."""
    db = SqliteDatabase(tmp_path / "inc_feed.db")
    try:
        cas = LocalCasArtifactStore(tmp_path / "artifacts")
        projections = SqliteProjectionStore(db)
        store = SqliteJourneyStore(db, cas, journey_id=RUN_A)
        req = _sample_request(RUN_A, "HG001")
        e1 = store.append(RUN_REQUESTED_EVENT, req.model_dump(mode="json"))
        shared: dict[str, JsonValue] = {
            "organism_name": "Test",
            "taxon_id": 1,
            "reference_bases": 42,
            "rationale": "Verified.",
            "inputs_digest": {"decisions": "a" * 64},
        }
        e2 = store.append(
            "ReferenceSelected",
            {**shared, "accession": "GCF_1", "assembly_name": "ASM1"},
            parent_ids=(e1.event_id,),
        )
        assert projections.get_feed(store) == build_journey_feed(store.events())

        with db.read_transaction() as conn:
            rowids_before = {
                int(r["seq"]): int(r["rowid"])
                for r in conn.execute(
                    "SELECT seq, rowid FROM feed_items WHERE journey_id = ?", (RUN_A,)
                ).fetchall()
            }

        store.append(
            "InputsInspected",
            {
                "fastq_count": 1,
                "paper_count": 0,
                "sample_id": req.sample_id,
                "total_fastq_bytes": 1024,
                "work_id": "c" * 64,
            },
            parent_ids=(e1.event_id,),
        )
        assert projections.get_feed(store) == build_journey_feed(store.events())
        with db.read_transaction() as conn:
            rowids_after = {
                int(r["seq"]): int(r["rowid"])
                for r in conn.execute(
                    "SELECT seq, rowid FROM feed_items WHERE journey_id = ?", (RUN_A,)
                ).fetchall()
            }
        assert rowids_after[1] == rowids_before[1]
        assert rowids_after[2] == rowids_before[2]

        e4 = store.append(
            "ReferenceSelected",
            {
                **shared,
                "accession": "GCF_2",
                "assembly_name": "ASM2",
                "supersedes_event_id": e2.event_id,
                "stale_reason": "researcher changed reference",
            },
            parent_ids=(e2.event_id,),
        )
        feed_after_sup = projections.get_feed(store)
        assert feed_after_sup == build_journey_feed(store.events())
        assert feed_after_sup.items[1].superseded_by_event_id == e4.event_id
    finally:
        db.close()


@pytest.mark.parametrize("read", ["activity", "listing"])
@pytest.mark.parametrize("missing", [3, 4])
def test_sqlite_views_refuse_a_missing_event_in_the_middle_or_at_the_end(
    tmp_path: Path, read: str, missing: int
) -> None:
    settings = Settings(data_dir=tmp_path, store_backend="sqlite")
    with closing(RunService(settings)) as service:
        run_id = service.start_run(service.demo_command(), advance=False).run_id
    with closing(SqliteDatabase(settings.resolved_db_path())) as db:
        store = SqliteJourneyStore(
            db, LocalCasArtifactStore(tmp_path / "artifacts"), journey_id=run_id
        )
        store.append("Bookmark", {"n": 1})
        store.append("Bookmark", {"n": 2})
        views = SqliteProjectionStore(db)
        assert len(views.get_feed(store).items) == 4
        assert len(views.list_run_summaries()) == 1
        with db.write_transaction() as conn:
            conn.execute(
                "DELETE FROM journey_events WHERE journey_id=? AND seq=?", (run_id, missing)
            )
        with pytest.raises(JourneyValidationError, match=r"seq|count"):
            if read == "activity":
                views.get_feed(store)
            else:
                views.list_run_summaries(skip_incompatible=True)


@pytest.mark.parametrize("read", ["activity", "listing"])
def test_a_projection_read_stays_on_the_revision_it_checked(
    tmp_path: Path, read: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path, store_backend="sqlite")
    with closing(RunService(settings)) as service:
        run_id = service.start_run(service.demo_command(), advance=False).run_id
    with closing(SqliteDatabase(settings.resolved_db_path())) as db:
        store = SqliteJourneyStore(
            db, LocalCasArtifactStore(tmp_path / "artifacts"), journey_id=run_id
        )
        views = SqliteProjectionStore(db)
        listing = views.list_run_summaries()
        activity = views.get_feed(store)
        assert listing and activity.items
        snapshot = db.read_transaction
        invalidated = False

        @contextmanager
        def invalidate_after_read() -> Iterator[sqlite3.Connection]:
            nonlocal invalidated
            with snapshot() as conn:
                yield conn
            if not invalidated:
                with db.write_transaction() as conn:
                    conn.execute("DELETE FROM milestone_projections")
                    conn.execute("DELETE FROM feed_items")
                invalidated = True

        monkeypatch.setattr(db, "read_transaction", invalidate_after_read)
        if read == "activity":
            assert views.get_feed(store) == activity
        else:
            assert views.list_run_summaries() == listing
        assert invalidated
        assert views.list_run_summaries() == listing
        assert views.get_feed(store) == activity


def test_list_run_summaries_avoids_scanning_journey_events_when_fresh(tmp_path: Path) -> None:
    """A2: journeys.last_seq/event_count serve freshness & journey_version without scanning events."""
    db = SqliteDatabase(tmp_path / "o1_list.db")
    try:
        cas = LocalCasArtifactStore(tmp_path / "artifacts")
        projections = SqliteProjectionStore(db)
        store = SqliteJourneyStore(db, cas, journey_id=RUN_A)
        e1 = store.append(
            RUN_REQUESTED_EVENT, _sample_request(RUN_A, "HG001").model_dump(mode="json")
        )
        store.append(
            RUN_CONFIGURED_EVENT,
            RunConfiguration(
                mode="demo", bucket="demo-bucket", bucket_mode="configured_bucket", scenario="s"
            ).model_dump(mode="json"),
            parent_ids=(e1.event_id,),
        )
        assert db.journey_version(RUN_A) == (2, 2)
        assert len(projections.list_run_summaries()) == 1

        statements: list[str] = []
        db.connection().set_trace_callback(statements.append)
        try:
            assert len(projections.list_run_summaries()) == 1
        finally:
            db.connection().set_trace_callback(None)
        assert statements and all("journey_events" not in sql.lower() for sql in statements)
    finally:
        db.close()


def test_sqlite_projections_milestones_evidence_feed_and_rebuild(tmp_path: Path) -> None:
    db = SqliteDatabase(tmp_path / "traceome.db")
    try:
        cas = LocalCasArtifactStore(tmp_path / "artifacts")
        projections = SqliteProjectionStore(db)
        store = SqliteJourneyStore(
            db, cas, journey_id=RUN_A, validators=[MilestoneEventValidator()]
        )
        cursor = MilestoneProjectionCursor(store)

        req = _sample_request(RUN_A, "HG001")
        e_req = store.append(RUN_REQUESTED_EVENT, req.model_dump(mode="json"))
        store.append(
            RUN_CONFIGURED_EVENT,
            RunConfiguration(
                mode="demo",
                bucket="demo-bucket",
                bucket_mode="configured_bucket",
                scenario="test",
            ).model_dump(mode="json"),
            parent_ids=(e_req.event_id,),
        )

        ms1 = cursor.current()
        assert ms1 == project_milestones(store.events())
        assert ms1.run_request == req

        review_req = new_review_request(
            kind="gate1",
            stage="planning",
            reason="Approve plan",
            basis_digest="a" * 64,
            actions={"approve": ("stage", "proceed"), "abort": ("stop", "stop")},
            subject=Gate1Subject.model_validate(gate1_subject()),
        )
        review_ev = ReviewEngine(store).request_review(review_req, parent_ids=(e_req.event_id,))

        t1 = TargetSite(
            label="rs123",
            contig="chr1",
            position=100,
            ref="A",
            alt="G",
            stated_assembly="GRCh38",
            source="user_request",
        )
        t2 = TargetSite(
            label="rs456",
            contig="chr2",
            position=200,
            ref="C",
            alt="T",
            stated_assembly="GRCh38",
            source="user_request",
        )
        c1 = Claim.of(t1)
        c2 = Claim.of(t2)
        store.append(
            CLAIM_RECORDED_EVENT,
            {"claims": [c1.model_dump(mode="json"), c2.model_dump(mode="json")]},
            parent_ids=(e_req.event_id,),
        )

        placement = RunPlacement(contig="NC_000001.11", position=100, ref="A", alt="G")
        batch1 = CheckBatch(
            method="dbsnp_current",
            call_id=EVT_1,
            answers=(
                CheckAnswer(claim_id=c1.claim_id, outcome="pass", placement=placement),
                CheckAnswer(claim_id=c2.claim_id, outcome="unresolvable", note="not found"),
            ),
        )
        store.append(
            CHECK_BATCH_RAN_EVENT,
            batch1.model_dump(mode="json"),
            parent_ids=(e_req.event_id,),
        )
        batch2 = CheckBatch(
            method="ref_on_run_fasta",
            call_id=EVT_2,
            answers=(CheckAnswer(claim_id=c1.claim_id, outcome="pass", placement=placement),),
        )
        store.append(
            CHECK_BATCH_RAN_EVENT,
            batch2.model_dump(mode="json"),
            parent_ids=(e_req.event_id,),
        )
        batch3 = CheckBatch(
            method="researcher_approved",
            call_id=RUN_B,
            answers=(
                CheckAnswer(
                    claim_id=c2.claim_id,
                    outcome="not_applicable",
                    removed="dropped_at_gate2",
                    evidence_event_id=review_ev.event_id,
                    note="dropped",
                ),
            ),
        )
        store.append(
            CHECK_BATCH_RAN_EVENT,
            batch3.model_dump(mode="json"),
            parent_ids=(e_req.event_id,),
        )

        settings = Settings(data_dir=tmp_path, store_backend="sqlite")
        with closing(RunService(settings)) as service:
            index = service.get_evidence(RUN_A)
            assert index.claim_ids() == (c1.claim_id, c2.claim_id)
            first, removed = index.cards(index.claim_ids())
            assert first.stated == t1 and first.placement == placement
            assert removed.stated == t2 and removed.claim_at.index == 1
            assert removed.checks[-1].evidence_event_id == review_ev.event_id
            assert removed.checks[-1].removed == "dropped_at_gate2"

        pure_feed = build_journey_feed(store.events())
        db_feed = projections.get_feed(store)
        assert db_feed == pure_feed
        assert projections.get_feed(store, levels=("key",)).items == pure_feed.at_levels("key")
        assert projections.get_feed(store, after_seq=2).items == tuple(
            i for i in pure_feed.items if i.seq > 2
        )

        from traceome.domain.review import ReviewDecision

        ReviewEngine(store).record_decision(
            review_ev.event_id,
            ReviewDecision(
                request_id=review_req.request_id,
                basis_digest=review_req.basis_digest,
                action="approve",
                decided_by="researcher",
            ),
        )
        assert projections.get_feed(store) == build_journey_feed(store.events())
        assert cursor.current() == project_milestones(store.events())
        assert cursor.current().first_pending_review is None

        summaries = projections.list_run_summaries()
        assert len(summaries) == 1
        assert summaries[0].run_id == RUN_A
        assert summaries[0].sample_id == "HG001"
        assert summaries[0].mode == "demo"

        projections.rebuild(store)
        assert MilestoneProjectionCursor(store).current() == project_milestones(store.events())
        assert projections.get_feed(store) == build_journey_feed(store.events())
        with closing(RunService(settings)) as fresh:
            rebuilt = fresh.get_evidence(RUN_A)
            assert rebuilt.cards(rebuilt.claim_ids()) == (first, removed)
    finally:
        db.close()


def test_run_service_demo_end_to_end_on_sqlite_and_file_backends(tmp_path: Path) -> None:
    for backend in ("sqlite", "file"):
        data_dir = tmp_path / f"data-{backend}"
        settings = Settings(data_dir=data_dir, store_backend=backend)  # type: ignore[arg-type]
        service = RunService(settings)
        cmd = service.demo_command()
        status = service.start_run(cmd, advance=True)
        assert status.state == "paused"
        assert status.pending_review is not None

        for _ in range(5):
            if status.state == "completed":
                break
            assert status.pending_review is not None
            from traceome.interfaces.commands import SubmitReviewCommand

            status = service.submit_review(
                SubmitReviewCommand(
                    run_id=status.run_id,
                    request_event_id=status.pending_review.request_event_id,
                    action="approve",
                ),
                resume=True,
            )

        assert status.state == "completed"
        runs = service.list_runs()
        assert len(runs) == 1
        assert runs[0].run_id == status.run_id
        assert runs[0].state == "completed"

        report = service.get_report(status.run_id)
        assert report.run_id == status.run_id
        feed = service.get_feed(status.run_id)
        assert len(feed.items) > 0

        journal = service.runs_dir / status.run_id / "journey.jsonl"
        if backend == "sqlite":
            assert settings.resolved_db_path().is_file()
            assert not journal.exists()
        else:
            assert journal.is_file()
        events = {e.event_id: e for e in service.read_events(status.run_id)}
        index = service.get_evidence(status.run_id)
        cards = index.cards(index.claim_ids())
        assert cards and any(card.checks for card in cards)
        for card in cards:
            event = events[card.claim_at.event_id]
            assert event.event_type == CLAIM_RECORDED_EVENT
            recorded = ClaimRecordedPayload.model_validate(event.payload)
            assert recorded.claims[card.claim_at.index].claim_id == card.claim_id
            for check in card.checks:
                event = events[check.at.event_id]
                assert event.event_type == CHECK_BATCH_RAN_EVENT
                batch = CheckBatch.model_validate(event.payload)
                assert batch.method == check.method
                answer = batch.answers[check.at.index]
                assert answer.claim_id == card.claim_id
                assert answer.outcome == check.outcome
        service.close()


def test_demo_record_honors_custom_sqlite_db_filename(tmp_path: Path) -> None:
    """S1: record_scenario reads a SQLite run from a configured non-default db_filename."""
    from traceome.interfaces.demo_record import ScenarioRecordError, record_scenario

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path / "data",
        store_backend="sqlite",
        db_filename="custom.db",
    )
    service = RunService(settings)
    status = service.start_run(service.demo_command(), advance=False)
    service.close()
    assert settings.resolved_db_path().name == "custom.db"
    with pytest.raises(ScenarioRecordError, match="has no request, target list or investigation"):
        record_scenario(service.runs_dir / status.run_id, db_path=settings.resolved_db_path())


def test_a_later_claim_cannot_authorize_an_earlier_batch(tmp_path: Path) -> None:
    from traceome.domain.evidence import EvidenceIndex

    first, later = (
        Claim.of(TargetSite(label=label, stated_assembly="GRCh38", source="user_request"))
        for label in ("First", "Later")
    )
    batch = CheckBatch(
        method="assembly_on_run",
        call_id=EVT_1,
        answers=tuple(CheckAnswer(claim_id=c.claim_id, outcome="conflict") for c in (first, later)),
    )
    settings = Settings(data_dir=tmp_path, store_backend="sqlite")
    with closing(RunService(settings)) as service:
        run = service.start_run(service.demo_command(), advance=False)
        with closing(SqliteDatabase(settings.resolved_db_path())) as db:
            writer = SqliteJourneyStore(
                db,
                LocalCasArtifactStore(tmp_path / "artifacts" / "sha256"),
                journey_id=run.run_id,
            )
            recorded = writer.append(
                CLAIM_RECORDED_EVENT, {"claims": [first.model_dump(mode="json")]}
            )
            checks = writer.append(
                CHECK_BATCH_RAN_EVENT, batch.model_dump(mode="json"), event_id=batch.call_id
            )
            writer.append(CLAIM_RECORDED_EVENT, {"claims": [later.model_dump(mode="json")]})

    with (
        closing(RunService(settings)) as reopened,
        pytest.raises(RunServiceError, match="run_unreadable"),
    ):
        reopened.get_evidence(run.run_id)

    current = EvidenceIndex.from_events([recorded])
    with pytest.raises(ValueError, match="claim"):
        current.apply(checks)
    assert not current.card(first.claim_id).checks


def test_status_and_evidence_after_an_append_need_no_database_write(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, store_backend="sqlite")
    with closing(RunService(settings)) as service:
        started = service.start_run(service.demo_command(), advance=False)
        with closing(SqliteDatabase(settings.resolved_db_path())) as db:
            writer = SqliteJourneyStore(
                db,
                LocalCasArtifactStore(tmp_path / "artifacts" / "sha256"),
                journey_id=started.run_id,
            )
            mark = writer.append("Bookmark", {"label": "after launch"})
            before = db.revision()
            assert service.get_status(started.run_id) == started
            assert service.get_evidence(started.run_id).claim_ids() == ()
            assert service.read_events(started.run_id)[-1] == mark
            assert db.revision() == before


def test_status_uses_evidence_only_through_its_milestones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traceome.interfaces.commands import SubmitReviewCommand
    from traceome.interfaces.snapshot import RunSnapshot

    settings = Settings(data_dir=tmp_path / "data", store_backend="sqlite")
    service = RunService(settings)
    try:
        view = service.start_run(service.demo_command())
        for _ in range(5):
            if view.state == "completed":
                break
            assert view.pending_review
            view = service.submit_review(
                SubmitReviewCommand(
                    run_id=view.run_id,
                    request_event_id=view.pending_review.request_event_id,
                    action="approve",
                )
            )
        assert view.state == "completed"
        late = Claim.of(
            TargetSite(
                label="Later",
                contig="chr2",
                position=200,
                ref="C",
                alt="T",
                stated_assembly="GRCh38",
                source="user_request",
            )
        )
        from traceome.interfaces.repository import OpenRun

        snapshot = OpenRun.snapshot

        def append_after_snapshot(run: OpenRun) -> RunSnapshot:
            pinned = snapshot(run)
            store = run.store
            assert isinstance(store, SqliteJourneyStore)
            writer = SqliteJourneyStore(
                store.db,
                LocalCasArtifactStore(settings.resolved_data_dir() / "artifacts" / "sha256"),
                journey_id=store.journey_id,
            )
            writer.append(CLAIM_RECORDED_EVENT, {"claims": [late.model_dump(mode="json")]})
            return pinned

        monkeypatch.setattr(OpenRun, "snapshot", append_after_snapshot)
        same = service.get_status(view.run_id)
        assert late.claim_id in service.get_evidence(view.run_id).claim_ids()
        assert same.run_path == view.run_path
    finally:
        service.close()


@pytest.mark.parametrize("backend", ["sqlite", "file"])
def test_missing_reads_do_not_create_a_repository(tmp_path: Path, backend: str) -> None:
    data = tmp_path / "empty"
    settings = Settings.model_validate({"data_dir": data, "store_backend": backend})
    service = RunService(settings)
    try:
        assert service.list_runs() == ()
        for read in (service.get_status, service.journey_stat, service.get_feed):
            with pytest.raises(RunServiceError, match="run_not_found"):
                read(RUN_A)
            with pytest.raises(RunServiceError, match="run_id_invalid"):
                read("../escape")
        assert not data.exists()
    finally:
        service.close()


def test_concurrent_first_reads_share_one_database_and_close_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path / "data", store_backend="sqlite")
    first = RunService(settings)
    status = first.start_run(first.demo_command(), advance=False)
    first.close()

    opened: list[SqliteDatabase] = []
    closed: list[SqliteDatabase] = []
    connect, close = SqliteDatabase.__init__, SqliteDatabase.close

    def track_open(db: SqliteDatabase, path: Path) -> None:
        opened.append(db)
        connect(db, path)

    def track_close(db: SqliteDatabase) -> None:
        closed.append(db)
        close(db)

    monkeypatch.setattr(SqliteDatabase, "__init__", track_open)
    monkeypatch.setattr(SqliteDatabase, "close", track_close)
    service = RunService(settings)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            versions = list(pool.map(service.journey_stat, [status.run_id] * 12))
        assert len(set(versions)) == 1
        assert len(opened) == 1
    finally:
        service.close()
        service.close()
    assert closed == opened


@pytest.mark.parametrize(
    ("backend", "old_version"), [("sqlite", False), ("sqlite", True), ("file", False)]
)
def test_an_incompatible_gate_hides_only_its_own_run(
    tmp_path: Path, backend: str, old_version: bool
) -> None:
    settings = Settings.model_validate({"data_dir": tmp_path, "store_backend": backend})
    with closing(RunService(settings)) as service:
        old = service.start_run(service.demo_command(), advance=False).run_id
        assert [r.run_id for r in service.list_runs()] == [old]

    request = new_review_request(
        kind="gate1",
        stage="planning",
        reason="Approve plan",
        basis_digest="a" * 64,
        actions={"approve": ("stage", "proceed"), "abort": ("stop", "stop")},
        subject=Gate1Subject.model_validate(gate1_subject()),
    )
    payload = request.model_dump(mode="json", exclude={"subject": {"scope", "review_checkpoint"}})
    if backend == "file":
        LocalFileStore(tmp_path / "runs" / old).append(REVIEW_REQUESTED_EVENT, payload)
    else:
        with closing(SqliteDatabase(settings.resolved_db_path())) as db:
            store = SqliteJourneyStore(
                db, LocalCasArtifactStore(tmp_path / "artifacts" / "sha256"), journey_id=old
            )
            store.append(REVIEW_REQUESTED_EVENT, payload)
            if old_version:
                with db.write_transaction() as conn:
                    updated = conn.execute(
                        "UPDATE milestone_projections SET version = version - 1, "
                        "last_seq = last_seq + 1 WHERE journey_id = ?",
                        (old,),
                    )
                    assert updated.rowcount == 1
            with pytest.raises(ValidationError, match="review_checkpoint"):
                SqliteProjectionStore(db).list_run_summaries()

    with closing(RunService(settings)) as service:
        current = service.start_run(service.demo_command(), advance=False).run_id
        assert [r.run_id for r in service.list_runs()] == [current]
    with closing(RunService(settings)) as reopened:
        assert [r.run_id for r in reopened.list_runs()] == [current]
        assert reopened.get_status(current).state == "ready"
        with pytest.raises(RunServiceError, match="run_unreadable"):
            reopened.get_status(old)


def test_sqlite_refuses_a_demo_configuration_with_no_scenario(tmp_path: Path) -> None:
    db = SqliteDatabase(tmp_path / "traceome.db")
    try:
        cas = LocalCasArtifactStore(tmp_path / "artifacts")
        store = SqliteJourneyStore(db, cas, journey_id=RUN_A)
        store.append(RUN_REQUESTED_EVENT, _sample_request(RUN_A, "HG001").model_dump(mode="json"))
        store.append(
            RUN_CONFIGURED_EVENT,
            {"mode": "demo", "bucket": "demo-bucket", "bucket_mode": "configured_bucket"},
        )
        with pytest.raises(ValidationError, match="scenario"):
            SqliteProjectionStore(db).list_run_summaries()
    finally:
        db.close()


def test_reopen_ignores_misleading_cache_rows_at_the_same_sequence(tmp_path: Path) -> None:
    from traceome.interfaces.commands import SubmitReviewCommand

    settings = Settings(data_dir=tmp_path / "data", store_backend="sqlite")
    service = RunService(settings)
    try:
        cmd = service.demo_command(target_hints=service.demo_command().target_hints[:3])
        status = service.start_run(cmd)
        while status.pending_review:
            assert status.pending_review.kind in {"gate1", "gate3"}
            status = service.submit_review(
                SubmitReviewCommand(
                    run_id=status.run_id,
                    request_event_id=status.pending_review.request_event_id,
                    action="approve",
                )
            )
        assert status.state == "completed"
        rid = status.run_id
        service.list_runs()
        expected = service.get_evidence(rid)
        feed = service.get_feed(rid)
    finally:
        service.close()
    with sqlite3.connect(settings.resolved_db_path()) as conn:
        assert (
            conn.execute(
                "UPDATE milestone_projections SET research_question='wrong',milestones_json=json_set(milestones_json, '$.run_request.research_question','wrong') WHERE journey_id=?",
                (rid,),
            ).rowcount
            == 1
        )
        assert (
            conn.execute("DELETE FROM feed_items WHERE journey_id=? AND seq=1", (rid,)).rowcount
            == 1
        )
    conn.close()
    reopened = RunService(settings)
    try:
        request = reopened.get_status(rid).milestones.run_request
        assert request and request.research_question == cmd.research_question
        assert reopened.get_follow_up_options(rid).research_question == cmd.research_question
        assert reopened.list_runs()[0].research_question == cmd.research_question
        actual = reopened.get_evidence(rid)
        assert actual.claim_ids() == expected.claim_ids()
        assert all(actual.card(key) == expected.card(key) for key in expected.claim_ids())
        assert reopened.get_feed(rid) == feed
    finally:
        reopened.close()


def test_append_reuses_a_verified_prefix_and_detects_an_external_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traceome.engine import sqlite_store

    db = SqliteDatabase(tmp_path / "check.db")
    cas = LocalCasArtifactStore(tmp_path / "artifacts")
    try:
        writer = SqliteJourneyStore(db, cas, journey_id=RUN_A)
        count = 0
        original = sqlite_store.parse_event_row

        def measure(*args: Any, **kwargs: Any):
            nonlocal count
            count += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(sqlite_store, "parse_event_row", measure)
        for number in range(100):
            writer.append("Bookmark", {"number": number}, expected_count=number)
        assert len(writer.events()) == 100
        assert count <= 100
        other = SqliteDatabase(db.path)
        try:
            with other.write_transaction() as conn:
                conn.execute(
                    "UPDATE journey_events SET canonical_json='bad' WHERE journey_id=? AND seq=50",
                    (RUN_A,),
                )
            with pytest.raises(JourneyValidationError, match="invalid JSON"):
                writer.append("MustNotCommit", {})
            assert db.journey_version(RUN_A) == (100, 100)
        finally:
            other.close()
    finally:
        db.close()
