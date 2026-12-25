from typing import get_args

import pytest
from pydantic import JsonValue, ValidationError
from tests.support.reviews import (
    BASIS,
    RUN,
    agent_subject,
    amendment_subject,
    execution_subject,
    fault_subject,
    gate1_subject,
    gate2_subject,
    gate3_subject,
)

from traceome.domain.review import ReviewRequest
from traceome.domain.vocab import AGENT_STAGES, AgentRole, ReviewKind, StageName

CASES: dict[ReviewKind, tuple[StageName, dict[str, JsonValue], str]] = {
    "gate1": ("planning", gate1_subject(), "parameters"),
    "gate2": ("investigation", gate2_subject(), "flagged_count"),
    "gate3": ("reporting", gate3_subject(), "synthesis_digest"),
    "execution": ("execution", execution_subject(), "job_id"),
    "agent_work": ("planning", agent_subject(), "run_event_id"),
    "amendment_validation": ("planning", amendment_subject(), "field_errors"),
    "fault": ("planning", fault_subject(), "step"),
}


def test_every_review_kind_has_a_complete_example() -> None:
    assert set(CASES) == set(get_args(ReviewKind))
    assert set(AGENT_STAGES) == set(get_args(AgentRole))


@pytest.mark.parametrize("kind", CASES)
def test_review_replay_rejects_wrong_or_incomplete_subject(kind: ReviewKind) -> None:
    stage, subject, key = CASES[kind]
    request = ReviewRequest(
        request_id=RUN,
        kind=kind,
        stage=stage,
        reason="Review",
        basis_digest=BASIS,
        legal_actions=("abort",),
        action_destinations={"abort": "stop"},
        consequences={"abort": "Stop."},
        subject=subject,
    )
    assert ReviewRequest.model_validate_json(request.model_dump_json()) == request
    with pytest.raises(ValidationError, match="unknown_field"):
        request.validated_copy(update={"subject": {**subject, "unknown_field": True}})
    partial = dict(subject)
    del partial[key]
    with pytest.raises(ValidationError, match=key):
        request.validated_copy(update={"subject": partial})
    with pytest.raises(ValidationError):
        request.validated_copy(update={"kind": "agent_work" if kind == "fault" else "fault"})
    if kind != "fault":
        with pytest.raises(ValidationError, match="stage"):
            request.validated_copy(
                update={"stage": "reporting" if stage != "reporting" else "planning"}
            )
    if kind in ("gate2", "gate3"):
        with pytest.raises(ValidationError, match="basis"):
            request.validated_copy(update={"basis_digest": "b" * 64})
