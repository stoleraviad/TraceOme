"""Unit tests for generic ReviewRequest, ReviewDecision, and evaluate_review_decision."""

import pytest
from pydantic import ValidationError
from tests.support.reviews import gate1_subject, gate3_subject

from traceome.domain.review import (
    PendingReview,
    ReviewDecision,
    ReviewDecisionRefused,
    ReviewEvaluation,
    ReviewReceipt,
    ReviewRequest,
    evaluate_review_decision,
    mark_review_answered,
)

REQ_ID_1 = "11111111-1111-4111-8111-111111111111"
REQ_ID_2 = "22222222-2222-4222-8222-222222222222"
EVT_REQ_1 = "33333333-3333-4333-8333-333333333333"
EVT_REQ_2 = "44444444-4444-4444-8444-444444444444"
EVT_DEC_1 = "55555555-5555-4555-8555-555555555555"
BASIS_1 = "a" * 64
BASIS_2 = "b" * 64


def _make_request(
    request_id: str = REQ_ID_1,
    basis_digest: str = BASIS_1,
    *,
    with_amend: bool = True,
) -> ReviewRequest:
    if with_amend:
        return ReviewRequest(
            kind="gate1",
            request_id=request_id,
            stage="planning",
            reason="Approve Parabricks execution plan",
            basis_digest=basis_digest,
            legal_actions=("approve", "amend", "abort"),
            action_destinations={"approve": "stage", "amend": "agent", "abort": "stop"},
            consequences={
                "approve": "Launch approved Parabricks run.",
                "amend": "Return amended fields to planning agent.",
                "abort": "Stop run without paid compute.",
            },
            amendable_fields=("reference_genome", "target_hints"),
            subject=gate1_subject(),
        )
    return ReviewRequest(
        kind="gate3",
        request_id=request_id,
        stage="reporting",
        reason="Approve grounded report",
        basis_digest=basis_digest,
        legal_actions=("approve", "reject"),
        action_destinations={"approve": "stage", "reject": "stop"},
        consequences={
            "approve": "Publish report.",
            "reject": "Reject report.",
        },
        subject=gate3_subject(basis_digest),
    )


def test_review_request_freezes_mappings_and_enforces_declarations() -> None:
    req = _make_request()
    with pytest.raises(TypeError):
        req.action_destinations["approve"] = "stop"
    with pytest.raises(TypeError):
        req.consequences["approve"] = "hacked"
    with pytest.raises(TypeError):
        req.subject["sample"] = "HG002"

    with pytest.raises(ValidationError, match="destination"):
        ReviewRequest(
            kind="gate1",
            request_id=REQ_ID_1,
            stage="planning",
            reason="Test",
            basis_digest=BASIS_1,
            legal_actions=("approve", "abort"),
            action_destinations={"approve": "stage"},
            consequences={"approve": "Go", "abort": "Stop"},
            subject=gate1_subject(),
        )

    with pytest.raises(ValidationError, match="consequence"):
        ReviewRequest(
            kind="gate1",
            request_id=REQ_ID_1,
            stage="planning",
            reason="Test",
            basis_digest=BASIS_1,
            legal_actions=("approve", "abort"),
            action_destinations={"approve": "stage", "abort": "stop"},
            consequences={"approve": "Go"},
            subject=gate1_subject(),
        )

    with pytest.raises(ValidationError, match="amendable_fields"):
        ReviewRequest(
            kind="gate1",
            request_id=REQ_ID_1,
            stage="planning",
            reason="Test",
            basis_digest=BASIS_1,
            legal_actions=("approve", "amend"),
            action_destinations={"approve": "stage", "amend": "agent"},
            consequences={"approve": "Go", "amend": "Edit"},
            subject=gate1_subject(),
        )

    with pytest.raises(ValidationError, match="amendable_fields"):
        ReviewRequest(
            kind="gate1",
            request_id=REQ_ID_1,
            stage="planning",
            reason="Test",
            basis_digest=BASIS_1,
            legal_actions=("approve",),
            action_destinations={"approve": "stage"},
            consequences={"approve": "Go"},
            amendable_fields=("reference_genome",),
            subject=gate1_subject(),
        )

    with pytest.raises(ValidationError, match="duplicates"):
        ReviewRequest(
            kind="gate1",
            request_id=REQ_ID_1,
            stage="planning",
            reason="Test",
            basis_digest=BASIS_1,
            legal_actions=("approve", "approve"),
            action_destinations={"approve": "stage"},
            consequences={"approve": "Go"},
            subject=gate1_subject(),
        )
    with pytest.raises(ValidationError, match="duplicates"):
        ReviewRequest(
            kind="gate1",
            request_id=REQ_ID_1,
            stage="planning",
            reason="Test",
            basis_digest=BASIS_1,
            legal_actions=("amend",),
            action_destinations={"amend": "agent"},
            consequences={"amend": "Edit"},
            amendable_fields=("ref", "ref"),
            subject=gate1_subject(),
        )


def test_review_decision_receipt_and_evaluation_invariants() -> None:
    decision = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="amend",
        decided_by="dr-ada",
        amendments={"reference_genome": "GRCh38.p14", "target_hints": ["BRAF V600E"]},
    )
    with pytest.raises(TypeError):
        decision.amendments["reference_genome"] = "hg19"

    with pytest.raises(ValidationError, match="amendments"):
        ReviewDecision(
            request_id=REQ_ID_1,
            basis_digest=BASIS_1,
            action="amend",
            decided_by="dr-ada",
        )
    with pytest.raises(ValidationError, match="amendments"):
        ReviewDecision(
            request_id=REQ_ID_1,
            basis_digest=BASIS_1,
            action="approve",
            decided_by="dr-ada",
            amendments={"reference_genome": "GRCh38.p14"},
        )

    with pytest.raises(ValidationError, match="distinct"):
        ReviewReceipt(
            request_event_id=EVT_REQ_1,
            decision_event_id=EVT_REQ_1,
            decision=decision,
            destination="agent",
        )

    pending = PendingReview(request_event_id=EVT_REQ_1, request=_make_request())
    receipt = ReviewReceipt(
        request_event_id=EVT_REQ_1,
        decision_event_id=EVT_DEC_1,
        decision=decision,
        destination="agent",
    )
    with pytest.raises(ValidationError, match="fresh evaluation"):
        ReviewEvaluation(
            status="fresh",
            pending_request=pending,
            replay_receipt=receipt,
            destination="agent",
        )
    with pytest.raises(ValidationError, match="replay evaluation"):
        ReviewEvaluation(
            status="replay",
            pending_request=pending,
            replay_receipt=None,
            destination="agent",
        )
    with pytest.raises(ValidationError, match="replay evaluation"):
        ReviewEvaluation(
            status="replay",
            pending_request=pending,
            replay_receipt=receipt,
            destination="agent",
        )


def test_evaluate_review_decision_fresh_and_idempotent_replay() -> None:
    pending = PendingReview(request_event_id=EVT_REQ_1, request=_make_request())
    approve = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="approve",
        decided_by="dr-ada",
    )

    fresh = evaluate_review_decision([pending], [], EVT_REQ_1, approve)
    assert fresh.status == "fresh"
    assert fresh.pending_request == pending
    assert fresh.replay_receipt is None
    assert fresh.destination == "stage"

    receipt = ReviewReceipt(
        request_event_id=EVT_REQ_1,
        decision_event_id=EVT_DEC_1,
        decision=approve,
        destination=fresh.destination,
    )
    answered_requests = mark_review_answered([pending], EVT_REQ_1)
    assert answered_requests[0].pending is False

    replay = evaluate_review_decision(answered_requests, [receipt], EVT_REQ_1, approve)
    assert replay.status == "replay"
    assert replay.replay_receipt == receipt
    assert replay.pending_request is None
    assert replay.destination == "stage"


def test_evaluate_review_decision_refuses_conflict_stale_basis_and_illegal() -> None:
    pending = PendingReview(request_event_id=EVT_REQ_1, request=_make_request())
    approve = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="approve",
        decided_by="dr-ada",
    )
    abort = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="abort",
        decided_by="dr-ada",
    )
    receipt = ReviewReceipt(
        request_event_id=EVT_REQ_1,
        decision_event_id=EVT_DEC_1,
        decision=approve,
        destination="stage",
    )

    with pytest.raises(ReviewDecisionRefused) as conflict:
        evaluate_review_decision([pending], [receipt], EVT_REQ_1, abort)
    assert conflict.value.reason == "conflict"
    assert conflict.value.code == "review_decision_conflict"

    with pytest.raises(ReviewDecisionRefused) as stale_unknown:
        evaluate_review_decision([pending], [], EVT_REQ_2, approve)
    assert stale_unknown.value.reason == "stale"

    closed_without_receipt = pending.model_copy(update={"pending": False})
    with pytest.raises(ReviewDecisionRefused) as stale_closed:
        evaluate_review_decision([closed_without_receipt], [], EVT_REQ_1, approve)
    assert stale_closed.value.reason == "stale"

    drifted = approve.model_copy(update={"basis_digest": BASIS_2})
    with pytest.raises(ReviewDecisionRefused) as drift:
        evaluate_review_decision([pending], [], EVT_REQ_1, drifted)
    assert drift.value.reason == "basis_mismatch"

    wrong_id = approve.model_copy(update={"request_id": REQ_ID_2})
    with pytest.raises(ReviewDecisionRefused) as bad_req:
        evaluate_review_decision([pending], [], EVT_REQ_1, wrong_id)
    assert bad_req.value.reason == "illegal"

    undeclared_action = approve.model_copy(update={"action": "retry"})
    with pytest.raises(ReviewDecisionRefused) as bad_act:
        evaluate_review_decision([pending], [], EVT_REQ_1, undeclared_action)
    assert bad_act.value.reason == "illegal"

    bad_amend = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="amend",
        decided_by="dr-ada",
        amendments={"forbidden_field": "x"},
    )
    with pytest.raises(ReviewDecisionRefused) as bad_field:
        evaluate_review_decision([pending], [], EVT_REQ_1, bad_amend)
    assert bad_field.value.reason == "illegal"

    good_amend = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="amend",
        decided_by="dr-ada",
        amendments={"reference_genome": "unknown-build"},
    )

    def _reject_build(_req: PendingReview, _dec: ReviewDecision) -> None:
        raise ValueError("unsupported genome build")

    with pytest.raises(ReviewDecisionRefused, match="unsupported genome build") as custom:
        evaluate_review_decision(
            [pending], [], EVT_REQ_1, good_amend, custom_validator=_reject_build
        )
    assert custom.value.reason == "illegal"

    def _refuse_custom(_req: PendingReview, _dec: ReviewDecision) -> None:
        raise ReviewDecisionRefused("basis_mismatch", EVT_REQ_1, "custom drift check")

    with pytest.raises(ReviewDecisionRefused) as passthrough:
        evaluate_review_decision(
            [pending], [], EVT_REQ_1, good_amend, custom_validator=_refuse_custom
        )
    assert passthrough.value.reason == "basis_mismatch"
    assert str(passthrough.value) == "review_decision_basis_mismatch: custom drift check"

    with pytest.raises(ValueError, match="duplicate answer receipts"):
        evaluate_review_decision([pending], [receipt, receipt], EVT_REQ_1, approve)
    with pytest.raises(ValueError, match="duplicate pending requests"):
        evaluate_review_decision([pending, pending], [], EVT_REQ_1, approve)


def test_mark_review_answered_keeps_sibling_requests_pending() -> None:
    p1 = PendingReview(request_event_id=EVT_REQ_1, request=_make_request(REQ_ID_1))
    p2 = PendingReview(request_event_id=EVT_REQ_2, request=_make_request(REQ_ID_2))
    updated = mark_review_answered([p1, p2], EVT_REQ_1)
    assert updated[0].pending is False
    assert updated[1].pending is True


def test_replay_cannot_replace_a_boolean_with_an_integer() -> None:
    decision = ReviewDecision(
        request_id=REQ_ID_1,
        basis_digest=BASIS_1,
        action="amend",
        decided_by="reviewer",
        amendments={"include_synthesis": True},
    )
    receipt = ReviewReceipt(
        request_event_id=EVT_REQ_1,
        decision_event_id=EVT_DEC_1,
        decision=decision,
        destination="stage",
    )
    replay = ReviewDecision.model_validate_json(decision.model_dump_json())
    assert evaluate_review_decision([], [receipt], EVT_REQ_1, replay).status == "replay"
    changed = decision.validated_copy(update={"amendments": {"include_synthesis": 1}})
    with pytest.raises(ReviewDecisionRefused) as error:
        evaluate_review_decision([], [receipt], EVT_REQ_1, changed)
    assert error.value.reason == "conflict"
