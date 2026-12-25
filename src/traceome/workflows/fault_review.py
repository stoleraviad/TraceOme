"""Turn a recoverable stage failure into a review with explicit next actions."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel, JsonValue

from traceome.domain.contracts import canonical_json_digest
from traceome.domain.faults import Fault, ProviderError, reason_evidence
from traceome.domain.handoffs import StagePausedForReview, StageStopped
from traceome.domain.ports import JourneyStore
from traceome.domain.review_subjects import AmendmentValidationSubject, FaultSubject
from traceome.domain.vocab import STAGE_LABELS, FaultClass, StageName
from traceome.engine.review import open_review
from traceome.workflows.amendments import (
    AMENDMENT_VALIDATION_STEP,
    AmendmentInvalid,
    amendable_fields,
)
from traceome.workflows.policies import DEFAULT_WORKFLOW_FAILURE_POLICY

logger = logging.getLogger(__name__)

STAGE_CRASH_STEP: Final = "stage"
"""The ``step`` of a fault no stage step handled: the whole stage crashed."""


@dataclass(frozen=True, slots=True)
class FaultOptions:
    """What one stage offers in a fault review besides ``abort``."""

    change: Literal["amend", "replan"]
    change_consequence: str
    retry_consequence: str
    abort_consequence: str = "Stop the run and retain the recorded work in a closing report."
    amendable_fields: tuple[str, ...] = ()


def route_stage_fault(
    journey: JourneyStore,
    options: FaultOptions,
    *,
    stage: StageName,
    step: str,
    fault_class: FaultClass,
    reason: str,
    detail: str,
    parent_ids: Sequence[str],
    subject: Mapping[str, JsonValue] | None = None,
    retry_consequence: str | None = None,
) -> StagePausedForReview | StageStopped:
    """Open the stage's fault review, or stop the run when ``FailurePolicy`` says so."""
    if DEFAULT_WORKFLOW_FAILURE_POLICY.route(fault_class) != "review":
        return StageStopped(
            fault=Fault(
                stage=stage,
                step=step,
                fault_class=fault_class,
                original_class=fault_class,
                route="stop",
                detail=detail,
                invariant_id=None,
            )
        )
    facts = FaultSubject.model_validate(
        {
            "step": step,
            "fault_class": fault_class,
            "detail": detail,
            **(subject or {}),
        }
    )
    return open_review(
        journey,
        kind="fault",
        stage=stage,
        reason=reason,
        basis_digest=canonical_json_digest(
            {"stage": stage, "parents": list(parent_ids), "subject": facts.model_dump(mode="json")}
        ),
        actions={
            options.change: ("stage", options.change_consequence),
            "retry": ("retry", retry_consequence or options.retry_consequence),
            "abort": ("stop", options.abort_consequence),
        },
        amendable_fields=options.amendable_fields,
        subject=facts,
        parent_ids=parent_ids,
    )


def open_crash_review(
    journey: JourneyStore, options: FaultOptions, *, stage: StageName, error: Exception
) -> StagePausedForReview | StageStopped:
    """Route an unhandled crash without treating it as a confirmed job failure."""
    logger.error("stage %s crashed", stage, exc_info=error)
    detail = f"{type(error).__name__}: {reason_evidence(error)['reason']}"
    head = journey.head()
    return route_stage_fault(
        journey,
        options,
        stage=stage,
        step=STAGE_CRASH_STEP,
        fault_class="worker_failed",
        reason=f"{STAGE_LABELS[stage]} crashed on an unexpected error ({detail})",
        detail=detail,
        parent_ids=(head.event_id,) if head is not None else (),
        retry_consequence=(
            f"{options.retry_consequence} Until the cause is fixed it may crash again."
        ),
        subject=(
            {"original_class": error.fault_class} if isinstance(error, ProviderError) else None
        ),
    )


def open_amendment_validation_review(
    *,
    journey: JourneyStore,
    stage: StageName,
    model: type[BaseModel],
    error: AmendmentInvalid,
    parent_ids: Sequence[str],
    amend_consequence: str,
) -> StagePausedForReview:
    """Open the ``amendment_validation`` review listing ``error``'s Pydantic field errors."""
    detail = str(error)
    return open_review(
        journey,
        kind="amendment_validation",
        stage=stage,
        reason=f"{stage} {AMENDMENT_VALIDATION_STEP} requires researcher input: {detail}",
        basis_digest=canonical_json_digest(
            {
                "stage": stage,
                "step": AMENDMENT_VALIDATION_STEP,
                "detail": detail,
                "parents": list(parent_ids),
            }
        ),
        actions={"amend": ("stage", amend_consequence), "abort": ("stop", "Stop run cleanly.")},
        amendable_fields=amendable_fields(model),
        subject=AmendmentValidationSubject.model_validate(
            {
                "step": AMENDMENT_VALIDATION_STEP,
                "fault_class": "rejected",
                "gate": error.gate,
                "detail": detail,
                "field_errors": error.field_errors,
            }
        ),
        parent_ids=parent_ids,
    )
