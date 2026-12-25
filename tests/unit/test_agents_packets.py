"""Unit tests for traceome.agents.packets (ADR 0052 Decision Packet primitives)."""

import pytest
from pydantic import ValidationError

from traceome.agents.packets import PacketCut, check_packet_rows, clip_text_ends


def test_packet_cut_validates_positive_omitted_count_and_optional_tool() -> None:
    cut = PacketCut(
        field="variants",
        omitted_count=42,
        why="packet capped at 20 rows",
        read_with="query_variants",
    )
    assert cut.omitted_count == 42
    assert cut.read_with == "query_variants"

    with pytest.raises(ValidationError):
        PacketCut(field="variants", omitted_count=0, why="none omitted")


@pytest.mark.parametrize(
    ("text", "max_chars", "expected"),
    [
        ("short", 10, "short"),
        ("exact", 5, "exact"),
        ("one rs12345 and GCF_000002985.6 end", 23, "one ... end"),
        ("abcdefghijklmno", 11, "..."),
        ("rs12345", 4, "..."),
    ],
)
def test_clip_text_ends_preserves_head_and_tail_within_limit(
    text: str, max_chars: int, expected: str
) -> None:
    result = clip_text_ends(text, max_chars)
    assert result == expected
    assert len(result) <= max_chars


@pytest.mark.parametrize("bad_limit", [0, -5])
def test_clip_text_ends_rejects_non_positive_limit(bad_limit: int) -> None:
    with pytest.raises(ValueError, match="max_chars"):
        clip_text_ends("hello", bad_limit)


def test_check_packet_rows_accepts_complete_matching_ids_in_any_order() -> None:
    assert check_packet_rows(["v1", "v2", "v3"], ["v3", "v1", "v2"]) == ()


def test_check_packet_rows_detects_unknown_duplicate_and_missing_ids() -> None:
    faults = check_packet_rows(["v1", "v2", "v3"], ["v1", "v1", "v99"])
    assert len(faults) == 3
    assert any("unknown" in f.lower() and "v99" in f for f in faults)
    assert any("duplicate" in f.lower() and "v1" in f for f in faults)
    assert any("missing" in f.lower() and "v2" in f and "v3" in f for f in faults)


def test_check_packet_rows_allows_partial_selection_when_require_all_is_false() -> None:
    assert check_packet_rows(["v1", "v2", "v3"], ["v2"], require_all=False) == ()
    faults = check_packet_rows(["v1", "v2"], ["v2", "v9"], require_all=False)
    assert len(faults) == 1
    assert "v9" in faults[0]


def test_check_packet_rows_rejects_duplicate_expected_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        check_packet_rows(["v1", "v1"], ["v1"])
