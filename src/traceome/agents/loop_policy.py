"""Resolve role and tool overrides for request, progress and retry limits."""

from typing import Annotated

from pydantic import AfterValidator, Field, StrictBool, StrictInt
from pydantic_ai import UsageLimits

from traceome.agents.guards import GuardConfig
from traceome.domain.agent import ProgressMode
from traceome.domain.contracts import StrictFrozenContract
from traceome.domain.faults import FailurePolicy
from traceome.domain.immutable import ReadOnlyDict


class LoopSettings(StrictFrozenContract):
    """Fully resolved loop settings for one agent role (the global default layer)."""

    request_limit: StrictInt = Field(default=60, ge=1)
    tool_calls_limit: StrictInt = Field(default=200, ge=1)
    total_tokens_limit: StrictInt | None = Field(default=None, ge=1)
    """Optional token fuse for one agent run; ``None`` sets no budget, so large target sets fit.
    It is checked after each reply: the reply that crosses it finishes but is not used, even when
    it was the final answer."""
    output_retries: StrictInt = Field(default=3, ge=0)
    progress: ProgressMode = "result"
    stuck_warnings: StrictInt = Field(default=1, ge=0)
    empty_result_limit: StrictInt = Field(default=3, ge=0)
    max_consecutive_failed_turns: StrictInt = Field(default=3, ge=1)
    max_total_failed_turns: StrictInt = Field(default=6, ge=1)
    ask_researcher: StrictBool = False
    failure_policy: FailurePolicy = Field(default_factory=FailurePolicy)

    @property
    def usage_limits(self) -> UsageLimits:
        """The high cost fuse handed to Pydantic AI (fresh per run, so fresh per ``continue``)."""
        return UsageLimits(
            request_limit=self.request_limit,
            tool_calls_limit=self.tool_calls_limit,
            total_tokens_limit=self.total_tokens_limit,
        )

    @property
    def guard_config(self) -> GuardConfig:
        return GuardConfig(
            max_consecutive_failed_turns=self.max_consecutive_failed_turns,
            max_total_failed_turns=self.max_total_failed_turns,
        )


class LoopOverride(StrictFrozenContract):
    """Sparse role layer: every ``None`` inherits the global default."""

    request_limit: StrictInt | None = Field(default=None, ge=1)
    tool_calls_limit: StrictInt | None = Field(default=None, ge=1)
    total_tokens_limit: StrictInt | None = Field(default=None, ge=1)
    output_retries: StrictInt | None = Field(default=None, ge=0)
    progress: ProgressMode | None = None
    stuck_warnings: StrictInt | None = Field(default=None, ge=0)
    empty_result_limit: StrictInt | None = Field(default=None, ge=0)
    max_consecutive_failed_turns: StrictInt | None = Field(default=None, ge=1)
    max_total_failed_turns: StrictInt | None = Field(default=None, ge=1)
    ask_researcher: StrictBool | None = None
    failure_policy: FailurePolicy | None = None


class ToolLoopOverride(StrictFrozenContract):
    """Sparse tool layer: only the knobs that are genuinely per tool."""

    empty_result_limit: StrictInt | None = Field(default=None, ge=0)
    """``0`` means this tool's empty results never count toward the empty-result streak."""
    refusal_is_empty: StrictBool | None = None
    """Count refusals of invalid reads toward the empty-result streak."""
    allow_repeat: StrictBool | None = None
    """``True`` exempts the tool from repeat detection (e.g. a status poll)."""
    mutating: StrictBool | None = None
    """Mutating tools always run. Cached reads must be independent of agent working state."""


ToolOverrides = Annotated[dict[str, ToolLoopOverride], AfterValidator(ReadOnlyDict)]


class ToolLoopSettings(StrictFrozenContract):
    """Resolved per-tool loop settings for one role."""

    empty_result_limit: StrictInt = Field(ge=0)
    refusal_is_empty: StrictBool = False
    allow_repeat: StrictBool
    mutating: StrictBool


class RoleLoop(StrictFrozenContract):
    """Resolved loop policy for one role: role-level settings + its sparse tool overrides."""

    role: str = Field(min_length=1)
    settings: LoopSettings
    tools: ToolOverrides = Field(default_factory=ReadOnlyDict)

    def tool(self, tool_name: str) -> ToolLoopSettings:
        """Resolve ``tool_name``'s settings (tool override → this role's settings)."""
        override = self.tools.get(tool_name)
        return ToolLoopSettings(
            empty_result_limit=(
                override.empty_result_limit
                if override is not None and override.empty_result_limit is not None
                else self.settings.empty_result_limit
            ),
            refusal_is_empty=bool(override is not None and override.refusal_is_empty),
            allow_repeat=bool(override is not None and override.allow_repeat),
            mutating=bool(override is not None and override.mutating),
        )

    @property
    def mutating_tools(self) -> frozenset[str]:
        return frozenset(name for name, o in self.tools.items() if o.mutating)


class LoopPolicy(StrictFrozenContract):
    """The three sparse layers. ``for_role`` is the only resolution path."""

    default: LoopSettings = Field(default_factory=LoopSettings)
    roles: Annotated[dict[str, LoopOverride], AfterValidator(ReadOnlyDict)] = Field(
        default_factory=ReadOnlyDict
    )
    tools: ToolOverrides = Field(default_factory=ReadOnlyDict)

    def for_role(self, role: str) -> RoleLoop:
        """Resolve global default → sparse role override; tool overrides ride along."""
        override = self.roles.get(role)
        settings = self.default
        if override is not None:
            settings = self.default.validated_copy(update=override.model_dump(exclude_none=True))
        return RoleLoop(role=role, settings=settings, tools=self.tools)


__all__ = [
    "LoopOverride",
    "LoopPolicy",
    "LoopSettings",
    "ProgressMode",
    "RoleLoop",
    "ToolLoopOverride",
    "ToolLoopSettings",
]
