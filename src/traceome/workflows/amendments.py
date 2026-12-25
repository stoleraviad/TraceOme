"""Parse gate edits and open a correction review for invalid amendments."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from traceome.domain.assembly_names import assembly_name_problem
from traceome.domain.comparison import ComparisonPlan
from traceome.domain.contracts import (
    OneLine,
    StrictFrozenContract,
    coerce_list_to_tuple,
)
from traceome.domain.events import ArtifactRefTuple, JourneyEvent
from traceome.domain.handoffs import TargetHint, target_hint_problem
from traceome.domain.immutable import ReadOnlyDict
from traceome.domain.index_source import IndexRoute
from traceome.domain.review import ReviewProjection
from traceome.domain.review_subjects import AmendmentFieldError
from traceome.domain.steering import MAX_QUESTIONS, QuestionText, label_key
from traceome.domain.vocab import GpuCapacity, StageName
from traceome.workflows.policies import INVESTIGATION_POLICY, InvestigationPolicy

AMENDMENT_VALIDATION_STEP = "amendment_validation"


def rejected_amendments(
    events: Iterable[JourneyEvent], reviews: ReviewProjection, stage: StageName
) -> set[str]:
    """Only a correction already present at this cutoff can reject an amendment."""
    corrections = {
        entry.request_event_id
        for entry in reviews.requests
        if entry.request.kind == AMENDMENT_VALIDATION_STEP and entry.request.stage == stage
    }
    return {
        parent for event in events if event.event_id in corrections for parent in event.parent_ids
    }


def one_or_many(value: Any) -> Any:
    """Accept one string as a one-item list; coerce JSON lists to tuples (strict models)."""
    if isinstance(value, str):
        return (value,)
    return coerce_list_to_tuple(value)


SelectorList = Annotated[tuple[OneLine, ...], Field(min_length=1), BeforeValidator(one_or_many)]
"""Non-empty tuple of ``OneLine`` selectors accepting either a single string or a JSON list."""

TargetHintList = Annotated[
    tuple[TargetHint, ...], Field(min_length=1), BeforeValidator(one_or_many)
]
"""Non-empty tuple of researcher SNV hints, each in a closed ``TARGET_HINT_SHAPES`` shape."""


SELECTORS_CONTEXT = "selectors"
"""``parse_amendment`` context key: ``{selector key: shown id}`` of what the review showed."""

_SHOWN_IDS_CAP = 20


def known_selectors(info: ValidationInfo) -> Mapping[str, str] | None:
    """The selectors the answered review showed (``None`` when the gate supplied none)."""
    context = info.context if isinstance(info.context, Mapping) else {}
    known = context.get(SELECTORS_CONTEXT)
    return known if isinstance(known, Mapping) else None


def unknown_selector_message(unknown: Iterable[str], known: Mapping[str, str]) -> str:
    """One field-error message naming the unknown selectors and (capped) the valid ids."""
    shown = sorted(set(known.values()))
    listed = ", ".join(shown[:_SHOWN_IDS_CAP]) or "none"
    more = f" (+{len(shown) - _SHOWN_IDS_CAP} more)" if len(shown) > _SHOWN_IDS_CAP else ""
    return f"unknown selector(s) {', '.join(unknown)}; the review showed: {listed}{more}"


def require_members(values: Iterable[str], info: ValidationInfo) -> None:
    """ADR 0003 MEMBERSHIP: every selector must name an id or label the answered review showed."""
    known = known_selectors(info)
    if known is None:
        return
    unknown = [v for v in values if label_key(v) not in known]
    if unknown:
        raise ValueError(unknown_selector_message(unknown, known))


class ExecutionChoices(StrictFrozenContract):
    """Optional per-run overrides chosen by the researcher before or at HITL Gate 1."""

    duplicate_metrics: StrictBool | None = None
    logfile: StrictBool | None = None
    bammetrics: StrictBool | None = None
    collectmultiplemetrics: StrictBool | None = None
    bam_download: StrictBool | None = None
    h100_disk_gib: StrictInt | None = Field(default=None, ge=50)
    cpu_disk_gib: StrictInt | None = Field(default=None, ge=50)
    gpu_timeout_seconds: StrictInt | None = Field(default=None, ge=300, le=604800)
    cpu_timeout_seconds: StrictInt | None = Field(default=None, ge=300, le=604800)
    disable_gpu_timeout: StrictBool = False
    disable_cpu_timeout: StrictBool = False
    gpu_capacity: GpuCapacity | None = None

    @model_validator(mode="after")
    def _timeouts(self) -> "ExecutionChoices":
        if self.disable_gpu_timeout and self.gpu_timeout_seconds is not None:
            raise ValueError("Cannot disable a timeout and set gpu_timeout_seconds")
        if self.disable_cpu_timeout and self.cpu_timeout_seconds is not None:
            raise ValueError("Cannot disable a timeout and set cpu_timeout_seconds")
        return self

    def apply_to(self, choices: "ExecutionChoices | None", *, merge: bool) -> "ExecutionChoices":
        """Keep explicit choices across edits while recalculating any unpinned estimates."""
        values = choices.model_dump() if choices else {}
        edits = self.model_dump(exclude_unset=True)
        if merge:
            for job in ("gpu", "cpu"):
                seconds, disabled = f"{job}_timeout_seconds", f"disable_{job}_timeout"
                if edits.get(disabled):
                    edits[seconds] = None
                elif seconds in edits:
                    edits[disabled] = False
        return ExecutionChoices.model_validate({**values, **edits})


class Gate1Amendment(StrictFrozenContract):
    """Change selected plan fields. Reset starts again from the run's initial options."""

    reset_execution_choices: StrictBool | None = None
    reference_genome: OneLine | None = None
    targets: SelectorList | None = None
    execution_choices: ExecutionChoices | None = None
    paper_artifacts: ArtifactRefTuple | None = None
    reuse_stage2_outputs: StrictBool | None = None
    index_route: IndexRoute | None = None

    @field_validator("reference_genome")
    @classmethod
    def _accession_or_assembly_name(cls, value: str | None) -> str | None:
        problem = assembly_name_problem(value) if value is not None else None
        if problem is not None:
            raise ValueError(problem)
        return value

    @field_validator("targets")
    @classmethod
    def _shown_label_or_hint(
        cls, value: tuple[str, ...] | None, info: ValidationInfo
    ) -> tuple[str, ...] | None:
        known = known_selectors(info) or {}
        problems = [
            problem
            for label in value or ()
            if label_key(label) not in known and (problem := target_hint_problem(label)) is not None
        ]
        if problems:
            raise ValueError("; ".join(problems))
        return value

    def as_payload(self) -> dict[str, JsonValue]:
        """Only submit fields selected by the researcher."""
        return self.model_dump(mode="json", exclude_unset=True, exclude_none=True)


def _policy_from(info: ValidationInfo) -> InvestigationPolicy:
    context = info.context if isinstance(info.context, Mapping) else {}
    policy = context.get("policy")
    return policy if isinstance(policy, InvestigationPolicy) else INVESTIGATION_POLICY


class Gate2Amendment(StrictFrozenContract):
    """Gate 2 edits use the IDs and labels displayed in the reviewed table."""

    reconsider: (
        Annotated[
            dict[OneLine, QuestionText],
            Field(min_length=1, max_length=MAX_QUESTIONS),
            AfterValidator(ReadOnlyDict),
        ]
        | None
    ) = None
    target_hints: TargetHintList | None = None
    drop_targets: SelectorList | None = None
    drop_all_unresolved: StrictBool | None = None
    replace_targets: (
        Annotated[dict[OneLine, TargetHint], Field(min_length=1), AfterValidator(ReadOnlyDict)]
        | None
    ) = None
    retry_targets: StrictBool | SelectorList | None = None
    minimum_depth: StrictInt | None = None
    minimum_genotype_quality: StrictInt | None = None

    @field_validator("drop_targets", "replace_targets", "retry_targets", "reconsider")
    @classmethod
    def _selectors_are_members(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, Mapping | tuple):
            require_members(value, info)
        return value

    @field_validator("minimum_depth")
    @classmethod
    def _depth_floor(cls, value: int | None, info: ValidationInfo) -> int | None:
        floor = _policy_from(info).min_allowed_depth
        if value is not None and value < floor:
            raise ValueError(f"must be >= {floor} (DP=0 is strictly unobserved)")
        return value

    @field_validator("minimum_genotype_quality")
    @classmethod
    def _gq_floor(cls, value: int | None, info: ValidationInfo) -> int | None:
        floor = _policy_from(info).min_allowed_genotype_quality
        if value is not None and value < floor:
            raise ValueError(f"must be >= {floor} (GQ=0 is strictly unobserved)")
        return value


class Gate3Amendment(StrictFrozenContract):
    """Apply exclusions, restorations, comparison and explanation settings in one decision."""

    excluded_target_ids: SelectorList | None = None
    restore_target_ids: SelectorList | None = None
    include_synthesis: StrictBool | None = None
    comparison: ComparisonPlan | Literal["clear"] | None = None

    @field_validator("excluded_target_ids", "restore_target_ids")
    @classmethod
    def _excluded_ids_are_members(
        cls, value: tuple[str, ...] | None, info: ValidationInfo
    ) -> tuple[str, ...] | None:
        if value is not None:
            require_members(value, info)
        return value


class AmendmentInvalid(ValueError):
    """A recorded amendment failed its gate's typed model."""

    def __init__(self, gate: str, errors: Sequence[AmendmentFieldError]) -> None:
        self.gate = gate
        self.field_errors: tuple[AmendmentFieldError, ...] = tuple(errors)
        super().__init__(
            f"invalid {gate} amendment — "
            + "; ".join(f"{e.field}: {e.message}" for e in self.field_errors)
        )


def amendable_fields(model: type[BaseModel]) -> tuple[str, ...]:
    """Return the review ``amendable_fields`` declaration derived from ``model``'s fields."""
    return tuple(model.model_fields)


def _field_errors(exc: ValidationError) -> tuple[AmendmentFieldError, ...]:
    errors: list[AmendmentFieldError] = []
    details = exc.errors(include_url=False, include_input=False)
    invalid_items = {e["loc"][:-1] for e in details if e["loc"]}
    for err in details:
        # External constraint: Pydantic counts valid items for min_length, even when the input was nonempty.
        if err["type"] == "too_short" and err["loc"] in invalid_items:
            continue
        loc = ".".join(str(part) for part in err["loc"]) or "amendment"
        message = " ".join(str(err["msg"]).split()) or "invalid value"
        errors.append(AmendmentFieldError(field=loc, message=message, error_type=str(err["type"])))
    return tuple(errors)


def parse_amendment[M: BaseModel](
    model: type[M],
    amendments: Mapping[str, Any],
    *,
    gate: str,
    context: Mapping[str, Any] | None = None,
) -> M:
    """Validate one decision's ``amendments`` object as ``model``; raise ``AmendmentInvalid``."""
    try:
        return model.model_validate(dict(amendments), context=dict(context or {}))
    except ValidationError as exc:
        raise AmendmentInvalid(gate, _field_errors(exc)) from exc


__all__ = [
    "ExecutionChoices",
    "Gate1Amendment",
    "Gate2Amendment",
    "Gate3Amendment",
    "AMENDMENT_VALIDATION_STEP",
    "AmendmentFieldError",
    "AmendmentInvalid",
    "SELECTORS_CONTEXT",
    "SelectorList",
    "TargetHintList",
    "amendable_fields",
    "known_selectors",
    "one_or_many",
    "parse_amendment",
    "require_members",
    "unknown_selector_message",
]
