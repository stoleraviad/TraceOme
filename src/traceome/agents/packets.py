"""Select bounded evidence for agent decisions and describe omissions."""

from collections.abc import Sequence

from traceome.domain.brief import PacketCut as PacketCut


def whole_token_window(text: str, start: int, end: int) -> tuple[int, int]:
    """Return a subrange that never exposes fragments of whitespace-delimited tokens."""
    while start < end and start > 0 and not (text[start - 1].isspace() or text[start].isspace()):
        start += 1
    while end > start and end < len(text) and not (text[end - 1].isspace() or text[end].isspace()):
        end -= 1
    return start, end


def clip_text_ends(text: str, max_chars: int, *, marker: str = " ... ") -> str:
    """Clip ``text`` to at most ``max_chars`` characters by preserving both head and tail."""
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if len(text) <= max_chars:
        return text
    available = max_chars - len(marker)
    if available < 2:
        return marker.strip()[:max_chars]
    _, head = whole_token_window(text, 0, (available + 1) // 2)
    tail, _ = whole_token_window(text, len(text) - available // 2, len(text))
    return f"{text[:head].rstrip()}{marker}{text[tail:].lstrip()}".strip()


def check_packet_rows(
    expected_ids: Sequence[str],
    returned_ids: Sequence[str],
    *,
    require_all: bool = True,
) -> tuple[str, ...]:
    """Verify ``returned_ids`` against ``expected_ids`` and return deterministic fault sentences."""
    expected_set: set[str] = set()
    for row_id in expected_ids:
        if row_id in expected_set:
            raise ValueError(f"expected_ids contains duplicate row id {row_id!r}")
        expected_set.add(row_id)

    seen: set[str] = set()
    duplicates: list[str] = []
    unknowns: list[str] = []
    for row_id in returned_ids:
        if row_id in seen:
            if row_id not in duplicates:
                duplicates.append(row_id)
        else:
            seen.add(row_id)
        if row_id not in expected_set and row_id not in unknowns:
            unknowns.append(row_id)

    faults: list[str] = []
    if unknowns:
        faults.append(f"unknown row ids not in packet: {', '.join(unknowns)}")
    if duplicates:
        faults.append(f"duplicate row ids in response: {', '.join(duplicates)}")
    if require_all:
        missing = [row_id for row_id in expected_ids if row_id not in seen]
        if missing:
            faults.append(f"missing required packet row ids: {', '.join(missing)}")
    return tuple(faults)
