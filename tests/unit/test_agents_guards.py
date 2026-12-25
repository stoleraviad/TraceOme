"""Unit tests for traceome.agents.guards (ADR 0044 pure per-unit guards)."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import BaseModel

from traceome.agents.guards import (
    GuardConfig,
    RepeatedCallGuard,
    StuckDetector,
    UnitCircuitBreaker,
    canonical_tool_args,
    is_empty_result,
    result_fingerprint,
    tool_json,
)


class _SampleArg(BaseModel):
    chrom: str
    pos: int


def test_canonical_tool_args_strips_none_and_empty_string_top_level_keys() -> None:
    assert canonical_tool_args({"chrom": "chr1", "filter": None, "note": "", "limit": 0}) == {
        "chrom": "chr1",
        "limit": 0,
    }


def test_canonical_tool_args_handles_non_primitive_python_types_deterministically() -> None:
    class _OpaqueSecret:
        def __repr__(self) -> str:
            return "SECRET_TOKEN_12345"

    normalized = canonical_tool_args(
        {
            "when": date(2026, 12, 1),
            "path": Path("/data/sample.vcf"),
            "af": Decimal("0.25"),
            "model": _SampleArg(chrom="chr1", pos=42),
            "opaque": _OpaqueSecret(),
        }
    )
    assert normalized == {
        "when": "2026-12-01",
        "path": "/data/sample.vcf",
        "af": "0.25",
        "model": {"chrom": "chr1", "pos": 42},
        "opaque": "<_OpaqueSecret>",
    }
    assert "SECRET_TOKEN_12345" not in str(normalized)
    assert tool_json({"result": _OpaqueSecret()}) == {"result": "<_OpaqueSecret>"}


def test_canonical_tool_args_and_repeat_guard_handle_nan_and_infinity_floats() -> None:
    guard = RepeatedCallGuard()
    args = {"score": float("nan"), "limit": float("inf")}

    assert canonical_tool_args(args) == {"score": "NaN", "limit": "Infinity"}
    assert not guard.is_repeat("score_tool", args)
    guard.record("score_tool", args, fingerprint=result_fingerprint("x"))
    assert guard.is_repeat("score_tool", args)


def test_repeated_call_guard_result_mode_treats_only_novel_results_as_progress() -> None:
    guard = RepeatedCallGuard()

    assert guard.record("query_vcf", {"chrom": "chr1", "note": ""}, fingerprint="fp-a")
    assert guard.is_repeat("query_vcf", {"filter": None, "chrom": "chr1"})
    assert not guard.is_repeat("query_vcf", {"chrom": "chr2"})

    assert not guard.record("query_vcf", {"chrom": "chr2"}, fingerprint="fp-a")
    assert guard.is_repeat("query_vcf", {"chrom": "chr1"})

    assert guard.record("query_vcf", {"chrom": "chr3"}, fingerprint="fp-b")
    assert not guard.is_repeat("query_vcf", {"chrom": "chr1"})


def test_repeated_call_guard_state_epoch_mode_advances_only_on_mutating_calls() -> None:
    guard = RepeatedCallGuard(progress="state_epoch")

    guard.record("read", {}, fingerprint="fp-1")
    assert guard.is_repeat("read", {})
    guard.record("other_read", {}, fingerprint="fp-2")
    assert guard.is_repeat("read", {})
    assert guard.record("write", {"v": 1}, fingerprint="fp-1", mutating=True)
    assert not guard.is_repeat("read", {})


@pytest.mark.parametrize(
    ("states", "a_repeats"),
    [
        (("s1", "s1"), True),
        (("s1", "s2"), False),  # B moved rows away: A moving them back is real progress
    ],
)
def test_state_epoch_mutating_call_is_progress_only_when_state_changed(
    states: tuple[str, str], a_repeats: bool
) -> None:
    guard = RepeatedCallGuard(progress="state_epoch")
    guard.baseline("s0")
    assert guard.record("group", {"k": "A"}, fingerprint="fa", mutating=True, state=states[0])
    guard.record("group", {"k": "B"}, fingerprint="fb", mutating=True, state=states[1])
    assert guard.is_repeat("group", {"k": "A"}) is a_repeats


@pytest.mark.parametrize(
    ("result", "empty"),
    [(None, True), ("", True), ("  ", True), ([], True), ({}, True), (0, False), ("x", False)],
)
def test_is_empty_result(result: object, empty: bool) -> None:
    assert is_empty_result(result) is empty


def test_result_fingerprint_is_deterministic_and_order_insensitive() -> None:
    assert result_fingerprint({"a": 1, "b": [1, 2]}) == result_fingerprint({"b": [1, 2], "a": 1})
    assert result_fingerprint({"a": 1}) != result_fingerprint({"a": 2})


def test_stuck_detector_warns_once_then_pauses_and_tracks_empty_streak() -> None:
    detector = StuckDetector(warnings=1)
    assert detector.observe_result("t", empty=True, limit=2) is None
    first = detector.observe_result("t", empty=True, limit=2)
    assert first is not None and (first.action, first.trigger) == ("warn", "empty_streak")
    assert detector.observe_result("t", empty=False, limit=2) is None
    assert detector.observe_result("t", empty=True, limit=2) is None
    assert detector.observe_result("t", empty=True, limit=0) is None
    second = detector.observe_result("t", empty=True, limit=2)
    assert second is not None and second.action == "pause"
    assert detector.trigger("repeat", "again").action == "pause"
    assert StuckDetector(warnings=0).trigger("repeat", "x").action == "pause"


@pytest.mark.parametrize(
    ("turns", "judged"),
    [
        pytest.param(["fff", "f"], [None, "down"], id="many-failures-in-a-turn-count-once"),
        pytest.param(["f", "s", "f", "f"], [None, None, None, "down"], id="success-resets"),
        pytest.param(["fs", "sf", "f"], [None, None, "down"], id="total-still-ends-the-loop"),
        pytest.param(["f", "", "f"], [None, None, "down"], id="a-turn-without-calls-is-neutral"),
    ],
)
def test_circuit_breaker_judges_whole_turns(turns: list[str], judged: list[str | None]) -> None:
    """``f`` is a failed tool call and ``s`` a successful one; each string is one turn."""
    breaker = UnitCircuitBreaker(
        GuardConfig(max_consecutive_failed_turns=2, max_total_failed_turns=3)
    )
    verdicts: list[str | None] = []
    for turn in turns:
        for call in turn:
            if call == "f":
                breaker.record_failure("down")
            else:
                breaker.record_progress()
        verdicts.append(breaker.end_turn())
    assert verdicts == judged
