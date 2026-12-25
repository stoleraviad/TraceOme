"""Detect repeated work and track progress inside one agent attempt."""

import math
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field, JsonValue, StrictInt
from pydantic_core import to_jsonable_python

from traceome.domain.agent import ItemProgress, ProgressMode
from traceome.domain.contracts import (
    OneLine,
    StrictFrozenContract,
    canonical_json,
    canonical_json_digest,
)
from traceome.domain.events import ArtifactReference


class GuardConfig(StrictFrozenContract):
    """Per-unit circuit-breaker thresholds."""

    max_consecutive_failed_turns: StrictInt = Field(default=3, ge=1)
    max_total_failed_turns: StrictInt = Field(default=6, ge=1)


def _safe_jsonable_fallback(value: Any) -> str:
    """Deterministic, secret-safe type placeholder for non-JSONable Python objects."""
    return f"<{type(value).__name__}>"


def _sanitize_non_finite(value: Any) -> Any:
    """Replace non-finite floats with deterministic JSON-safe strings."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {k: _sanitize_non_finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_non_finite(item) for item in value]
    return value


def tool_json(value: object) -> JsonValue:
    """Normalize cached results and fingerprints without exposing opaque object representations."""
    return _sanitize_non_finite(to_jsonable_python(value, fallback=_safe_jsonable_fallback))


def tool_call_key(tool_name: str, args: Mapping[str, Any]) -> tuple[str, str]:
    return tool_name, canonical_json(canonical_tool_args(args))


def canonical_tool_args(args: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize tool arguments to JSON-safe form, stripping omitted (``None`` / ``""``) keys."""
    filtered = {str(k): v for k, v in args.items() if v is not None and v != ""}
    converted = tool_json(filtered)
    return dict(converted) if isinstance(converted, Mapping) else {"value": converted}


@runtime_checkable
class ProgressState(Protocol):
    """A digest distinguishes a real state change from a successful no-op."""

    def progress_digest(self) -> str: ...


@runtime_checkable
class ItemProgressSource(Protocol):
    def item_progress(self, tool_name: str, args: Mapping[str, Any]) -> ItemProgress | None: ...


def result_fingerprint(result: Any) -> str:
    """Deterministic SHA-256 of a tool result's canonical JSON form (secret-safe fallback)."""
    return canonical_json_digest(tool_json(result))


def is_empty_result(result: Any) -> bool:
    """A result carrying nothing: ``None``, blank text, or an empty collection/mapping."""
    jsonable = tool_json(result)
    if jsonable is None:
        return True
    if isinstance(jsonable, str):
        return not jsonable.strip()
    if isinstance(jsonable, (list, dict)):
        return len(jsonable) == 0
    return False


class RepeatedCallGuard:
    """Detect repeated tool calls since the last new result or change in working state."""

    def __init__(self, *, progress: ProgressMode = "result") -> None:
        self._progress: ProgressMode = progress
        self._seen: dict[tuple[str, str], int | ItemProgress] = {}
        self._fingerprints: set[str] = set()
        self._epoch = 0
        self._state: str | None = None

    def baseline(self, state: str | None) -> None:
        """Set the working-state digest a run starts from (``state_epoch`` only)."""
        self._state = state

    def is_repeat(
        self, tool_name: str, args: Mapping[str, Any], *, item: ItemProgress | None = None
    ) -> bool:
        """An explicit item uses its own state. Other calls follow the run epoch."""
        return self._seen.get(tool_call_key(tool_name, args)) == (item or self._epoch)

    def remember_result(self, fingerprint: str) -> None:
        """Allow a reread on resume without counting a known result as progress."""
        self._fingerprints.add(fingerprint)

    def record(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        fingerprint: str | None,
        mutating: bool = False,
        state: str | None = None,
        item: ItemProgress | None = None,
    ) -> bool:
        """A novel result or a mutating call that changes state advances the run."""
        progressed = False
        if self._progress == "result":
            if fingerprint is not None and fingerprint not in self._fingerprints:
                self._fingerprints.add(fingerprint)
                progressed = True
        elif mutating:
            progressed = state is None or state != self._state
            if state is not None:
                self._state = state
        if progressed:
            self._epoch += 1
        self._seen[tool_call_key(tool_name, args)] = item or self._epoch
        return progressed


StuckTrigger = Literal["repeat", "empty_streak"]


class StuckVerdict(StrictFrozenContract):
    """Warn about the trigger or pause the run for review."""

    action: Literal["warn", "pause"]
    trigger: StuckTrigger
    reason: OneLine


class StuckDetector:
    """Warn-then-pause composer for repeat and empty-result-streak triggers."""

    def __init__(self, *, warnings: int = 1) -> None:
        if warnings < 0:
            raise ValueError("warnings must be non-negative")
        self._warnings = warnings
        self._issued = 0
        self._empty_streak = 0

    def trigger(self, trigger: StuckTrigger, reason: str) -> StuckVerdict:
        """Turn one loop trigger into a warning (while warnings remain) or a pause."""
        cleaned = " ".join(reason.split()) or trigger
        if self._issued < self._warnings:
            self._issued += 1
            return StuckVerdict(action="warn", trigger=trigger, reason=cleaned)
        return StuckVerdict(action="pause", trigger=trigger, reason=cleaned)

    def observe_result(self, tool_name: str, *, empty: bool, limit: int) -> StuckVerdict | None:
        """Track the unit-wide empty-result streak; ``limit == 0`` leaves the streak untouched."""
        if limit == 0:
            return None
        if not empty:
            self._empty_streak = 0
            return None
        self._empty_streak += 1
        if self._empty_streak < limit:
            return None
        streak = self._empty_streak
        self._empty_streak = 0
        return self.trigger(
            "empty_streak",
            f"{streak} empty tool results in a row (last: {tool_name!r}); this path is not "
            "producing data",
        )


class UnitCircuitBreaker:
    """Count failed turns once. A mixed turn resets the streak and counts toward the total."""

    def __init__(self, config: GuardConfig | None = None) -> None:
        self._config = config or GuardConfig()
        self._consecutive = 0
        self._total = 0
        self._failure: str | None = None
        self._progressed = False

    def record_progress(self) -> None:
        """Note that a tool call of the current turn succeeded."""
        self._progressed = True

    def record_failure(self, reason: str) -> None:
        """Note that a tool call of the current turn failed."""
        self._failure = reason

    def end_turn(self) -> str | None:
        """Judge the turn that just ended; return its last failure when a limit is reached."""
        failure, progressed = self._failure, self._progressed
        self._failure, self._progressed = None, False
        if progressed:
            self._consecutive = 0
        if failure is None:
            return None
        self._total += 1
        if not progressed:
            self._consecutive += 1
        tripped = (
            self._consecutive >= self._config.max_consecutive_failed_turns
            or self._total >= self._config.max_total_failed_turns
        )
        return failure if tripped else None


LEDGER_METADATA_KEY = "traceome_ledger"


class ToolLedger:
    """Supply recorded and replayed tool results to output validation, loading artifacts on demand."""

    def __init__(self, load: Callable[[ArtifactReference], JsonValue]) -> None:
        self._load = load
        self._entries: list[tuple[str, dict[str, Any], JsonValue | ArtifactReference]] = []
        self._request_cutoff = 0

    def begin_request(self) -> None:
        """Freeze the results available to the model before it proposes any more calls."""
        self._request_cutoff = len(self._entries)

    def add(
        self, tool_name: str, args: Mapping[str, Any], result: JsonValue | ArtifactReference
    ) -> None:
        self._entries.append((tool_name, canonical_tool_args(args), result))

    def calls(
        self, *tool_names: str, delivered_only: bool = False
    ) -> tuple[tuple[Mapping[str, Any], JsonValue], ...]:
        """Every recorded ``(canonical args, result)`` of ``tool_names``, oldest first."""
        out: list[tuple[Mapping[str, Any], JsonValue]] = []
        for index, (name, args, value) in enumerate(self._entries):
            if delivered_only and index >= self._request_cutoff:
                break
            if name not in tool_names:
                continue
            if isinstance(value, ArtifactReference):
                value = self._load(value)
                self._entries[index] = (name, args, value)
            out.append((args, value))
        return tuple(out)

    def results(self, *tool_names: str) -> tuple[JsonValue, ...]:
        """Every recorded result of ``tool_names``, oldest first."""
        return tuple(result for _args, result in self.calls(*tool_names))

    def delivered_results(self, *tool_names: str) -> tuple[JsonValue, ...]:
        """Exclude reads proposed alongside the answer being validated."""
        return tuple(result for _, result in self.calls(*tool_names, delivered_only=True))


def ledger_from_context(ctx: Any) -> ToolLedger | None:
    """Pydantic AI ``validation_context`` factory: read the per-run ledger from run metadata."""
    metadata = getattr(ctx, "metadata", None)
    if isinstance(metadata, Mapping):
        ledger = metadata.get(LEDGER_METADATA_KEY)
        if isinstance(ledger, ToolLedger):
            return ledger
    return None
