"""Classify faults and refusals and choose the permitted reactions."""

from collections.abc import Mapping
from enum import StrEnum, auto
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    ValidationError,
    model_validator,
)

from traceome.domain.contracts import (
    OneLine,
    StrictFrozenContract,
    Text,
    is_one_line,
    is_text,
)
from traceome.domain.immutable import ReadOnlyDict, ReadOnlyJsonObject
from traceome.domain.vocab import FaultClass

HeldClass = FaultClass | Literal["interrupted"]
"""Fault classes plus operator interruption that can hold a Run for explicit resume."""

FaultRoute = Literal["retry", "review", "stop"]
"""Coarse coordinator routing decision for any classified fault."""

FaultKind = Literal[
    "connection_failed",
    "server_fault",
    "rate_limited",
    "overloaded",
    "no_reply",
    "cut_off",
    "unknown",
    "refused",
]
"""What went wrong with one outside call. ``no_reply`` and ``cut_off`` are model calls only."""

HTTP_STATUS_FAULTS: Mapping[int, FaultKind] = MappingProxyType(
    {
        408: "server_fault",
        429: "rate_limited",
        500: "server_fault",
        502: "server_fault",
        503: "server_fault",
        504: "server_fault",
        529: "overloaded",
    }
)
"""The HTTP statuses worth another attempt, by fault."""


class Reaction(StrictFrozenContract):
    """How one fault is handled before the researcher is asked, fully resolved."""

    attempts: StrictInt = Field(ge=1)
    """Attempts at this fault within one call, the first one included."""
    max_wait_seconds: float = Field(ge=0, allow_inf_nan=False)
    """Most seconds spent waiting between attempts at this fault, in total."""
    tell_agent: StrictBool
    """Model calls only: the next attempt tells the agent what failed, so it can answer differently."""


class ReactionOverride(StrictFrozenContract):
    """Sparse ``Reaction``: every ``None`` inherits the layer below."""

    attempts: StrictInt | None = Field(default=None, ge=1)
    max_wait_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    tell_agent: StrictBool | None = None


KNOWN_REACTIONS: Mapping[FaultKind, ReactionOverride] = MappingProxyType(
    {
        "no_reply": ReactionOverride(attempts=2, tell_agent=True),
        "cut_off": ReactionOverride(attempts=2, tell_agent=True),
        "unknown": ReactionOverride(attempts=2, tell_agent=True),
        "refused": ReactionOverride(attempts=1),
    }
)
"""The faults that differ from ``FailurePolicy``'s default reaction; every other fault uses it."""


class FailurePolicy(StrictFrozenContract):
    """Declarative retry and routing policy for one external surface or stage step.

    ``retry_attempts`` and ``max_total_wait_seconds`` are only the default reaction: a fault in
    ``KNOWN_REACTIONS`` keeps its own values. ``reactions`` overrides single fields for this surface.
    """

    retry_attempts: StrictInt = Field(default=3, ge=1)
    max_total_wait_seconds: float = Field(default=60.0, ge=0, allow_inf_nan=False)
    reactions: Annotated[dict[FaultKind, ReactionOverride], AfterValidator(ReadOnlyDict)] = Field(
        default_factory=ReadOnlyDict
    )
    backoff_seconds: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    max_backoff_seconds: float = Field(default=30.0, ge=0, allow_inf_nan=False)
    exhausted_route: Literal["review", "stop"] = "review"
    rejected_route: Literal["review", "stop"] = "review"
    worker_failed_route: Literal["review", "stop"] = "review"
    semantic_route: Literal["review", "stop"] = "review"

    @model_validator(mode="after")
    def _validate_backoff_bounds(self) -> "FailurePolicy":
        if self.max_backoff_seconds < self.backoff_seconds:
            raise ValueError("max_backoff_seconds must be greater than or equal to backoff_seconds")
        return self

    def reaction(self, fault: FaultKind) -> Reaction:
        """Resolve the default → known → surface layers, field by field."""
        resolved: dict[str, object] = {
            "attempts": self.retry_attempts,
            "max_wait_seconds": self.max_total_wait_seconds,
            "tell_agent": False,
        }
        for layer in (KNOWN_REACTIONS.get(fault), self.reactions.get(fault)):
            if layer is not None:
                resolved.update(layer.model_dump(exclude_none=True))
        return Reaction.model_validate(resolved)

    def route(self, fault_class: FaultClass) -> FaultRoute:
        """Return the route for ``fault_class``; invariants always route to ``stop``."""
        if fault_class == "invariant":
            return "stop"
        if fault_class == "transient":
            return "retry"
        if fault_class == "exhausted":
            return self.exhausted_route
        if fault_class == "rejected":
            return self.rejected_route
        if fault_class == "worker_failed":
            return self.worker_failed_route
        if fault_class == "semantic":
            return self.semantic_route
        raise ValueError(f"unknown fault_class: {fault_class!r}")


class RetryWindow:
    """What is left of the reactions for one outside call; pure, so the caller does the sleeping.

    Attempts and waiting are counted per fault: a lost connection must not use up the second
    try of a silent model. The backoff grows with every attempt at the call.
    """

    def __init__(self, policy: FailurePolicy) -> None:
        self._policy = policy
        self._attempts: dict[FaultKind, int] = {}
        self._waited: dict[FaultKind, float] = {}

    def attempts(self, fault: FaultKind) -> int:
        """Attempts at this call that ended in ``fault`` so far."""
        return self._attempts.get(fault, 0)

    def next_wait(self, fault: FaultKind, *, retry_after: float | None = None) -> float | None:
        """Count one failed attempt; return the seconds to wait before the next, or ``None`` to stop.

        A ``retry_after`` the source stated is honoured in full; one that no longer fits in the
        fault's ``max_wait_seconds`` ends the retries, because asking sooner would only be refused.
        """
        self._attempts[fault] = self.attempts(fault) + 1
        reaction = self._policy.reaction(fault)
        if self._attempts[fault] >= reaction.attempts:
            return None
        failed = sum(self._attempts.values())
        wait = min(
            self._policy.backoff_seconds * 2 ** (failed - 1), self._policy.max_backoff_seconds
        )
        if retry_after is not None and retry_after > 0:
            wait = max(wait, retry_after)
        waited = self._waited.get(fault, 0.0) + wait
        if waited > reaction.max_wait_seconds:
            return None
        self._waited[fault] = waited
        return wait


def holds_run(held_class: HeldClass) -> bool:
    """Return whether ``held_class`` must hold the Run for explicit fix/resume."""
    return held_class in {"invariant", "interrupted"}


class Fault(StrictFrozenContract):
    """One classified fault recorded at a stage/step boundary with secret-free evidence."""

    stage: OneLine
    step: OneLine
    fault_class: FaultClass
    original_class: FaultClass
    route: FaultRoute
    detail: Text
    invariant_id: OneLine | None
    evidence: ReadOnlyJsonObject = Field(default_factory=ReadOnlyDict)

    @model_validator(mode="after")
    def _validate_invariant_consistency(self) -> "Fault":
        if (self.fault_class == "invariant") != (self.invariant_id is not None):
            raise ValueError("an invariant fault must name its invariant_id, and no other may")
        if self.original_class == "invariant" and self.fault_class != "invariant":
            raise ValueError("an invariant fault cannot be reclassified to another class")
        if self.fault_class == "invariant" and self.route != "stop":
            raise ValueError("an invariant fault must route to stop")
        if self.route == "retry" and self.fault_class != "transient":
            raise ValueError("only transient faults may route to retry")
        return self


class Refusal(StrictFrozenContract):
    """A structured command or input refusal that does not halt the Run as a fault."""

    code: OneLine
    detail: Text
    subject_id: OneLine | None


class ProviderCode(StrEnum):
    """Only a classified provider result can change a workflow decision."""

    OBJECT_CONTENT_CONFLICT = auto()
    OBJECT_MISSING = auto()
    OBJECT_EXCEEDS_READ_SMALL_LIMIT = auto()
    UPLOAD_NOT_FOUND = auto()
    TRANSFER_SOURCE_MD5_DRIFTED = auto()
    RESOURCE_ALREADY_EXISTS = auto()
    RESOURCE_NOT_FOUND = auto()


class ProviderError(Exception):
    """Classified external provider failure raised at an adapter edge.

    ``fault`` picks the reaction to a ``transient`` failure; ``retry_after`` is the wait the source
    asked for.
    """

    def __init__(
        self,
        fault_class: Literal["transient", "exhausted", "rejected", "worker_failed", "semantic"],
        detail: str,
        evidence: dict[str, JsonValue] | None = None,
        *,
        source_down: bool = False,
        fault: FaultKind = "connection_failed",
        retry_after: float | None = None,
    ) -> None:
        if fault_class not in {"transient", "exhausted", "rejected", "worker_failed", "semantic"}:
            raise ValueError(
                "ProviderError requires a provider fault_class; bugs use InvariantViolation"
            )
        if not isinstance(detail, str) or not is_text(detail):
            raise ValueError("ProviderError detail must be non-empty Text")
        super().__init__(str(detail))
        self.code = detail if isinstance(detail, ProviderCode) else None
        self.fault_class: FaultClass = fault_class
        self.detail = str(detail)
        self.evidence: dict[str, JsonValue] = dict(evidence or {})
        self.source_down = source_down
        self.fault: FaultKind = fault
        self.retry_after = retry_after


class InvariantViolation(Exception):
    """Internal bug or broken contract invariant; always holds the Run for a fix."""

    def __init__(
        self,
        invariant_id: str,
        detail: str,
        *,
        evidence: dict[str, JsonValue] | None = None,
    ) -> None:
        if not isinstance(invariant_id, str) or not is_one_line(invariant_id):
            raise ValueError("InvariantViolation invariant_id must be a non-empty OneLine")
        if not isinstance(detail, str) or not is_text(detail):
            raise ValueError("InvariantViolation detail must be non-empty Text")
        super().__init__(detail)
        self.invariant_id = invariant_id
        self.detail = detail
        self.evidence: dict[str, JsonValue] = dict(evidence or {})


class ObservationSourceError(ValueError):
    """An observation or its review has lost its binding to the Journey."""


def reason_evidence(error: BaseException, *, max_length: int = 500) -> dict[str, JsonValue]:
    """Return secret-safe ``{"reason": ...}`` evidence, stripping raw Pydantic inputs.

    For Pydantic ``ValidationError``, ``include_input=False`` suppresses raw values;
    custom domain validators must raise static, input-free ``ValueError`` messages so
    ``ctx["error"]`` never echoes untrusted input or credentials.
    """
    if max_length < 1:
        raise ValueError("max_length must be at least 1")
    if isinstance(error, ValidationError):
        parts: list[str] = []
        for item in error.errors(include_input=False, include_url=False):
            loc = ".".join(str(segment) for segment in item["loc"])
            ctx = item.get("ctx", {})
            raw_detail = (
                str(ctx["error"])
                if item["type"] in {"value_error", "assertion_error"} and "error" in ctx
                else ""
            )
            detail = raw_detail or item["type"]
            parts.append(":".join(p for p in (loc, detail) if p))
        text = "; ".join(parts)
    else:
        text = str(error)
    return {"reason": (text or type(error).__name__)[:max_length]}
