"""Unit tests for unified Fault/Refusal taxonomy, FailurePolicy, and secret-safe evidence."""

import pytest
from pydantic import ValidationError, field_validator

from traceome.domain.contracts import OneLine, StrictFrozenContract
from traceome.domain.faults import (
    FailurePolicy,
    Fault,
    FaultKind,
    HeldClass,
    InvariantViolation,
    ProviderCode,
    ProviderError,
    ReactionOverride,
    Refusal,
    RetryWindow,
    holds_run,
    reason_evidence,
)


def test_failure_policy_routes_and_bounds() -> None:
    policy = FailurePolicy(
        retry_attempts=4,
        backoff_seconds=2.0,
        max_backoff_seconds=2.0,
        exhausted_route="stop",
        rejected_route="stop",
        worker_failed_route="stop",
    )
    assert policy.route("transient") == "retry"
    assert policy.route("exhausted") == "stop"
    assert policy.route("rejected") == "stop"
    assert policy.route("worker_failed") == "stop"
    assert policy.route("semantic") == "review"
    assert policy.route("invariant") == "stop"

    with pytest.raises(ValueError, match="unknown fault_class"):
        policy.route("interrupted")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown fault_class"):
        policy.route("bogus")  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="max_backoff_seconds"):
        FailurePolicy(backoff_seconds=10.0, max_backoff_seconds=5.0)
    with pytest.raises(ValidationError):
        FailurePolicy(backoff_seconds=-1.0)
    with pytest.raises(ValidationError):
        FailurePolicy(max_backoff_seconds=-1.0)
    with pytest.raises(ValidationError):
        FailurePolicy(backoff_seconds=float("nan"))


def _waits(
    policy: FailurePolicy, fault: FaultKind, retry_after: float | None = None
) -> list[float]:
    """Every wait ``policy`` allows while ``fault`` keeps coming back."""
    window = RetryWindow(policy)
    waits: list[float] = []
    while (wait := window.next_wait(fault, retry_after=retry_after)) is not None:
        waits.append(wait)
    return waits


@pytest.mark.parametrize(
    ("fault", "policy", "retry_after", "expected"),
    [
        pytest.param("server_fault", FailurePolicy(), None, [5.0, 10.0], id="default"),
        pytest.param(
            "overloaded", FailurePolicy(), None, [5.0, 10.0], id="overload-is-no-exception"
        ),
        pytest.param("no_reply", FailurePolicy(), None, [5.0], id="silent-model-one-more"),
        pytest.param("refused", FailurePolicy(), None, [], id="refused-asks-at-once"),
        pytest.param("server_fault", FailurePolicy(retry_attempts=1), None, [], id="one-attempt"),
        pytest.param(
            "connection_failed",
            FailurePolicy(retry_attempts=4, backoff_seconds=5.0, max_backoff_seconds=8.0),
            None,
            [5.0, 8.0, 8.0],
            id="backoff-capped",
        ),
        pytest.param("rate_limited", FailurePolicy(), 40.0, [40.0], id="retry-after-in-full"),
        pytest.param("rate_limited", FailurePolicy(), 61.0, [], id="retry-after-does-not-fit"),
        pytest.param(
            "no_reply",
            FailurePolicy(reactions={"no_reply": ReactionOverride(attempts=3)}),
            None,
            [5.0, 10.0],
            id="surface-override",
        ),
    ],
)
def test_retry_window_follows_the_reaction_to_each_fault(
    fault: FaultKind, policy: FailurePolicy, retry_after: float | None, expected: list[float]
) -> None:
    assert _waits(policy, fault, retry_after) == expected


def test_a_surface_override_keeps_the_known_fields_it_does_not_name() -> None:
    policy = FailurePolicy(reactions={"no_reply": ReactionOverride(attempts=3)})
    reaction = policy.reaction("no_reply")
    assert (reaction.attempts, reaction.max_wait_seconds, reaction.tell_agent) == (3, 60.0, True)


def test_one_fault_does_not_use_up_another_faults_attempts() -> None:
    window = RetryWindow(FailurePolicy())
    assert window.next_wait("overloaded") == 5.0
    assert window.next_wait("overloaded") == 10.0
    assert window.next_wait("no_reply") == 20.0
    assert window.next_wait("no_reply") is None


@pytest.mark.parametrize(
    ("held_class", "expected"),
    [
        pytest.param("invariant", True, id="invariant-holds"),
        pytest.param("interrupted", True, id="interrupted-holds"),
        pytest.param("transient", False, id="transient"),
        pytest.param("exhausted", False, id="exhausted"),
        pytest.param("rejected", False, id="rejected"),
        pytest.param("worker_failed", False, id="worker-failed"),
        pytest.param("semantic", False, id="semantic"),
    ],
)
def test_holds_run(held_class: HeldClass, expected: bool) -> None:
    assert holds_run(held_class) is expected


def test_fault_invariants_and_read_only_evidence() -> None:
    fault = Fault(
        stage="execution",
        step="submit_job",
        fault_class="invariant",
        original_class="invariant",
        route="stop",
        detail="digest mismatch",
        invariant_id="adr-0029-digest",
        evidence={"nested": [1]},
    )
    with pytest.raises(TypeError):
        fault.evidence["x"] = 2
    with pytest.raises(TypeError):
        fault.evidence["nested"].append(2)  # type: ignore[union-attr]

    with pytest.raises(ValidationError, match="invariant_id"):
        Fault(
            stage="planning",
            step="ncbi",
            fault_class="rejected",
            original_class="rejected",
            route="review",
            detail="404",
            invariant_id="should-not-exist",
        )
    with pytest.raises(ValidationError, match="invariant_id"):
        Fault(
            stage="planning",
            step="ncbi",
            fault_class="invariant",
            original_class="invariant",
            route="stop",
            detail="bug",
            invariant_id=None,
        )
    with pytest.raises(ValidationError, match="route to stop"):
        Fault(
            stage="planning",
            step="ncbi",
            fault_class="invariant",
            original_class="invariant",
            route="review",
            detail="bug",
            invariant_id="inv-1",
        )
    with pytest.raises(ValidationError, match="reclassified"):
        Fault(
            stage="planning",
            step="ncbi",
            fault_class="semantic",
            original_class="invariant",
            route="review",
            detail="downgraded bug",
            invariant_id=None,
        )
    with pytest.raises(ValidationError, match="only transient"):
        Fault(
            stage="planning",
            step="ncbi",
            fault_class="exhausted",
            original_class="transient",
            route="retry",
            detail="retries spent",
            invariant_id=None,
        )
    with pytest.raises(ValidationError):
        Fault.model_validate(
            {
                "stage": "planning",
                "step": "ncbi",
                "fault_class": "semantic",
                "original_class": "semantic",
                "route": "review",
                "detail": "missing",
            }
        )


def test_refusal_and_exception_guards() -> None:
    refusal = Refusal(code="bad_input", detail="unknown contig", subject_id=None)
    assert refusal.subject_id is None
    with pytest.raises(ValidationError):
        Refusal.model_validate({"code": "bad_input", "detail": "missing subject_id"})

    err = ProviderError("transient", "timeout", {"http_status": 504}, source_down=True)
    assert err.source_down is True
    assert err.evidence == {"http_status": 504}
    with pytest.raises(ValueError, match="InvariantViolation"):
        ProviderError("invariant", "not allowed")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="detail"):
        ProviderError("transient", "   ")

    inv = InvariantViolation("inv-1", "broken", evidence={"k": "v"})
    assert inv.invariant_id == "inv-1"
    assert inv.evidence == {"k": "v"}
    with pytest.raises(ValueError, match="invariant_id"):
        InvariantViolation("", "broken")
    with pytest.raises(ValueError, match="invariant_id"):
        InvariantViolation("line1\nline2", "broken")
    with pytest.raises(ValueError, match="detail"):
        InvariantViolation("inv-1", "")


def test_reason_evidence_redacts_pydantic_inputs_handles_value_errors_and_truncates() -> None:
    class SecretCommand(StrictFrozenContract):
        api_key: OneLine

    secret = "sk-super-secret-token-999\n"
    with pytest.raises(ValidationError) as exc_info:
        SecretCommand(api_key=secret)

    ev = reason_evidence(exc_info.value)
    assert isinstance(ev["reason"], str)
    assert "api_key" in ev["reason"]
    assert "sk-super-secret-token-999" not in ev["reason"]

    class Checked(StrictFrozenContract):
        token: str
        empty_err: str

        @field_validator("token")
        @classmethod
        def _check_token(cls, _v: str) -> str:
            raise ValueError("invalid token format")

        @field_validator("empty_err")
        @classmethod
        def _check_empty(cls, _v: str) -> str:
            raise ValueError()

    with pytest.raises(ValidationError) as val_exc:
        Checked(token="sk-hidden-123", empty_err="sk-hidden-456")
    val_ev = reason_evidence(val_exc.value)
    assert val_ev["reason"] == "token:invalid token format; empty_err:value_error"
    assert "sk-hidden" not in str(val_ev["reason"])

    assert reason_evidence(RuntimeError("boom"), max_length=1) == {"reason": "b"}
    long_ev = reason_evidence(RuntimeError("x" * 1000), max_length=50)
    assert len(str(long_ev["reason"])) == 50
    empty_ev = reason_evidence(RuntimeError(""))
    assert empty_ev["reason"] == "RuntimeError"
    with pytest.raises(ValueError, match="max_length"):
        reason_evidence(RuntimeError("boom"), max_length=0)


def test_provider_text_cannot_trigger_a_workflow_decision() -> None:
    for code in ProviderCode:
        prose = ProviderError("rejected", code.value)
        classified = ProviderError("rejected", code)
        assert prose.detail == classified.detail
        assert prose.code is None
        assert classified.code is code
