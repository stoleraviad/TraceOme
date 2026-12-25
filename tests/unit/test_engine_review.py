"""Unit tests for event-sourced ReviewEngine, project_reviews, and ReviewEventValidator."""

from pathlib import Path

import pytest
from tests.support.reviews import gate1_subject

from traceome.domain.review import (
    REVIEW_DECISION_RECORDED_EVENT,
    REVIEW_REQUESTED_EVENT,
    ReviewDecision,
    ReviewDecisionRefused,
    ReviewProjection,
    ReviewRequest,
    project_reviews,
)
from traceome.engine.review import ReviewEngine
from traceome.engine.store import EventValidationError, LocalFileStore
from traceome.workflows.milestones import MilestoneEventValidator

JOURNEY_ID = "11111111-1111-4111-8111-111111111111"
REQ_ID_1 = "22222222-2222-4222-8222-222222222222"
REQ_ID_2 = "33333333-3333-4333-8333-333333333333"
BASIS_1 = "a" * 64
BASIS_2 = "b" * 64


def _make_request(request_id: str = REQ_ID_1, basis_digest: str = BASIS_1) -> ReviewRequest:
    return ReviewRequest(
        kind="gate1",
        request_id=request_id,
        stage="planning",
        reason="Approve Parabricks execution plan",
        basis_digest=basis_digest,
        legal_actions=("approve", "amend", "abort"),
        action_destinations={"approve": "stage", "amend": "agent", "abort": "stop"},
        consequences={
            "approve": "Run approved GPU job.",
            "amend": "Send amended fields back to planning agent.",
            "abort": "Stop without compute.",
        },
        amendable_fields=("reference_genome",),
        subject=gate1_subject(),
    )


def test_review_engine_exact_binding_idempotent_replay_and_refusals(tmp_path: Path) -> None:
    store = LocalFileStore(
        tmp_path / "run",
        journey_id=JOURNEY_ID,
        validators=(MilestoneEventValidator(),),
    )
    engine = ReviewEngine(store)

    req = _make_request(REQ_ID_1, BASIS_1)
    req_event = engine.request_review(req)
    assert engine.project().has_pending is True
    assert len(engine.project().pending_for_stage("planning")) == 1
    assert engine.project().pending_for_stage("reporting") == ()

    with pytest.raises(ValueError, match="duplicate"):
        engine.request_review(req)
    assert len(store.events()) == 1

    drifted = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_2,
        action="approve",
        decided_by="dr-ada",
    )
    with pytest.raises(ReviewDecisionRefused) as drift_exc:
        engine.record_decision(req_event.event_id, drifted)
    assert drift_exc.value.reason == "basis_mismatch"
    assert len(store.events()) == 1

    approve = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="approve",
        decided_by="dr-ada",
    )
    receipt, is_fresh = engine.record_decision(req_event.event_id, approve)
    assert is_fresh is True
    assert receipt.destination == "stage"
    assert engine.project().has_pending is False
    assert len(store.events()) == 2

    replay_receipt, is_fresh_replay = engine.record_decision(req_event.event_id, approve)
    assert is_fresh_replay is False
    assert replay_receipt == receipt
    assert len(store.events()) == 2

    abort = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="abort",
        decided_by="dr-ada",
    )
    with pytest.raises(ReviewDecisionRefused) as conflict_exc:
        engine.record_decision(req_event.event_id, abort)
    assert conflict_exc.value.reason == "conflict"
    assert len(store.events()) == 2

    reopened = LocalFileStore(tmp_path / "run", validators=(MilestoneEventValidator(),))
    proj = project_reviews(reopened.events())
    assert proj == engine.project()
    assert ReviewProjection.model_validate(proj.model_dump(mode="json")) == proj


def test_review_engine_refuses_duplicate_request_even_without_validator(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "no-validator", journey_id=JOURNEY_ID)
    engine = ReviewEngine(store)
    req = _make_request(REQ_ID_1, BASIS_1)
    engine.request_review(req)

    with pytest.raises(ValueError, match="duplicate"):
        engine.request_review(req)
    assert len(store.events()) == 1
    assert engine.project().has_pending is True


def test_review_engine_amendment_supersedes_with_full_journey_lineage(tmp_path: Path) -> None:
    store = LocalFileStore(
        tmp_path / "run",
        journey_id=JOURNEY_ID,
        validators=(MilestoneEventValidator(),),
    )
    engine = ReviewEngine(store)

    req_v1 = engine.request_review(_make_request(REQ_ID_1, BASIS_1))
    amend_v1 = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="amend",
        decided_by="dr-ada",
        amendments={"reference_genome": "GRCh38.p14"},
    )
    receipt_v1, fresh_v1 = engine.record_decision(req_v1.event_id, amend_v1)
    assert fresh_v1 is True
    assert receipt_v1.destination == "agent"

    req_v2 = engine.request_review(
        _make_request(REQ_ID_2, BASIS_2),
        parent_ids=(receipt_v1.decision_event_id,),
    )
    approve_v2 = ReviewDecision(
        request_id=REQ_ID_2,
        basis_digest=BASIS_2,
        action="approve",
        decided_by="dr-ada",
    )
    receipt_v2, fresh_v2 = engine.record_decision(req_v2.event_id, approve_v2)
    assert fresh_v2 is True
    assert receipt_v2.destination == "stage"

    projection = engine.project()
    assert projection.has_pending is False
    assert len(projection.receipts) == 2
    assert projection.receipts[0].decision.action == "amend"
    assert projection.receipts[1].decision.action == "approve"


def test_review_event_validator_blocks_tampered_and_duplicate_raw_appends(tmp_path: Path) -> None:
    store = LocalFileStore(
        tmp_path / "run",
        journey_id=JOURNEY_ID,
        validators=(MilestoneEventValidator(),),
    )
    engine = ReviewEngine(store)
    req = _make_request(REQ_ID_1, BASIS_1)
    req_event = engine.request_review(req)

    with pytest.raises(EventValidationError, match="duplicate"):
        store.append(REVIEW_REQUESTED_EVENT, req.model_dump(mode="json"))

    approve = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="approve",
        decided_by="dr-ada",
    )
    with pytest.raises(EventValidationError, match="parent_ids"):
        store.append(
            REVIEW_DECISION_RECORDED_EVENT,
            {
                "request_event_id": req_event.event_id,
                "decision": approve.model_dump(mode="json"),
                "destination": "stage",
            },
            parent_ids=(),
        )

    with pytest.raises(EventValidationError, match="destination"):
        store.append(
            REVIEW_DECISION_RECORDED_EVENT,
            {
                "request_event_id": req_event.event_id,
                "decision": approve.model_dump(mode="json"),
                "destination": "stop",
            },
            parent_ids=(req_event.event_id,),
        )
    assert len(store.events()) == 1

    engine.record_decision(req_event.event_id, approve)
    with pytest.raises(EventValidationError, match="replay"):
        store.append(
            REVIEW_DECISION_RECORDED_EVENT,
            {
                "request_event_id": req_event.event_id,
                "decision": approve.model_dump(mode="json"),
                "destination": "stage",
            },
            parent_ids=(req_event.event_id,),
        )
    assert len(store.events()) == 2


@pytest.mark.parametrize("backend", ["file", "sqlite"])
@pytest.mark.parametrize("operation", ["repeat", "conflict", "open", "open_changed", "moved"])
def test_independent_writers_compare_the_admitted_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, operation: str
) -> None:
    """Interleave the second writer directly before insert, after the first made its choice."""
    from typing import Any

    from traceome.domain.events import JourneyEvent
    from traceome.domain.ports import JourneyStore
    from traceome.engine.cas import LocalCasArtifactStore
    from traceome.engine.sqlite_store import SqliteDatabase, SqliteJourneyStore

    databases: list[SqliteDatabase] = []

    def new_handle() -> JourneyStore:
        if backend == "file":
            return LocalFileStore(tmp_path / "run", journey_id=JOURNEY_ID)
        db = SqliteDatabase(tmp_path / "traceome.db")
        databases.append(db)
        return SqliteJourneyStore(
            db, LocalCasArtifactStore(tmp_path / "cas"), journey_id=JOURNEY_ID
        )

    try:
        first = new_handle()
        anchor = first.append("SavedDraft", {})
        engine = ReviewEngine(first)
        request = _make_request()
        parents = (anchor.event_id,)
        event = (
            None
            if operation.startswith("open")
            else engine.request_review(request, parent_ids=parents)
        )
        second = new_handle()
        other = ReviewEngine(second)
        decision = ReviewDecision(
            request_id=request.request_id,
            basis_digest=request.basis_digest,
            action="approve",
            decided_by="Ada",
        )
        original = first.append
        writes: list[str] = []

        def compete(kind: str, *args: Any, **kw: Any) -> JourneyEvent:
            if not writes:
                if event is None:
                    other_request = (
                        request
                        if operation == "open"
                        else request.validated_copy(update={"reason": "Changed choice"})
                    )
                    writes.append(other.request_review(other_request, parent_ids=parents).event_id)
                elif operation == "moved":
                    writes.append(second.append("Bookmark", {}).event_id)
                else:
                    receipt, fresh = other.record_decision(event.event_id, decision)
                    assert fresh
                    writes.append(receipt.decision_event_id)
            return original(kind, *args, **kw)

        monkeypatch.setattr(first, "append", compete)
        if event is None:
            if operation == "open":
                opened = engine.ensure_review(request, parent_ids=parents)
                assert opened.event_id == writes[0]
            else:
                with pytest.raises(ValueError, match="different"):
                    engine.ensure_review(request, parent_ids=parents)
        elif operation == "conflict":
            with pytest.raises(ReviewDecisionRefused) as refused:
                engine.record_decision(
                    event.event_id, decision.validated_copy(update={"action": "abort"})
                )
            assert refused.value.reason == "conflict"
        else:
            result, fresh = engine.record_decision(event.event_id, decision)
            assert fresh == (operation == "moved")
            if not fresh:
                assert result.decision_event_id == writes[0]

        persisted = new_handle().events()
        projection = project_reviews(persisted)
        assert projection == engine.project()
        assert len(projection.requests) == 1
        assert len(projection.receipts) == int(event is not None)
        assert persisted[-1].event_id == writes[0] or operation == "moved"
    finally:
        for database in databases:
            database.close()
