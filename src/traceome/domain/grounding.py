"""Check identifiers and verbatim citations against their sources."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    Field,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)

from traceome.domain.contracts import (
    ONE_LINE_PATTERN,
    JsonTuple,
    OneLine,
    StrictFrozenContract,
    is_one_line,
    validate_one_line,
)

COORDINATE_RE = re.compile(
    r"^(?P<contig>[A-Za-z0-9._-]+):(?P<pos>[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\s+(?P<ref>[ACGTN]+)\s*>\s*(?P<alt>[ACGTN]+))?$",
    re.IGNORECASE,
)
RSID_RE = re.compile(r"\b(rs[0-9]+)\b", re.IGNORECASE)
HGVS_RE = re.compile(r"\b([A-Z]{2}_[0-9]+\.[0-9]+:[cgmnpr]\.[^\s,;]+)\b")

CITED_LINE_LIMIT = 4_000
"""Maximum length of a copied source line in ``Cited.line``."""

CitedLine = Annotated[
    StrictStr,
    StringConstraints(min_length=1, max_length=CITED_LINE_LIMIT, pattern=ONE_LINE_PATTERN),
    AfterValidator(validate_one_line),
]
"""One-line cited source text bounded to ``CITED_LINE_LIMIT`` characters."""

CitationRefusal = Literal[
    "quote_unobserved", "quote_ungrounded", "not_in_quote", "line_not_one_line"
]
"""Closed set of refusal codes returned when a citation fails membership checks."""

_LINE_BREAK = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True, slots=True)
class IdentifierRule:
    """Named format matcher declared by a domain for checking an identifier against a quote."""

    name: str
    stated: Callable[[str], tuple[str, ...]]
    source: str | None = None
    closing: str = ""

    def matches(self, value: str, text: str) -> bool:
        """Return whether ``text`` states ``value`` in this rule's format."""
        stated = self.stated(text)
        return value in stated or any(value + mark in stated for mark in self.closing)


_NAME_START = r"(?<![\w.-])"
_NAME_END = r"(?![\w-]|\.\w|(?<=\d),\d)"
_START = re.compile(_NAME_START)
_END = re.compile(_NAME_END)


def word_aligned_spans(text: str, quote: str) -> tuple[int, ...]:
    """Match whole source tokens, including hyphenated names and versioned identifiers."""
    if not quote:
        return ()

    starts: list[int] = []
    first = quote[0].isalnum() or quote[0] == "_"
    last = quote[-1].isalnum() or quote[-1] == "_"
    start = text.find(quote)
    while start != -1:
        end = start + len(quote)
        if (not first or _START.match(text, start)) and (not last or _END.match(text, end)):
            starts.append(start)
        start = text.find(quote, start + 1)
    return tuple(starts)


def one_line(text: str) -> str:
    """Normalize line breaks (``\\r\\n``, ``\\r``, ``\\n``) into single spaces."""
    return _LINE_BREAK.sub(" ", text)


def holds(line: str, value: str) -> bool:
    """Return whether ``line`` holds ``value`` on whole-word boundaries."""
    return bool(word_aligned_spans(line, value))


def paper_identifier(label: str, quote: str) -> str | None:
    """Bind a paper target's rsID or HGVS name to one complete identifier in its quote."""
    ids = {value for pattern in (RSID_RE, HGVS_RE) for value in pattern.findall(label)}
    if len(ids) > 1:
        raise ValueError("Cite only one identifier per paper target.")
    identifier = next(iter(ids), None)
    if identifier and not holds(quote, identifier):
        raise ValueError(f"quote must contain the whole identifier {identifier}")
    return identifier


def _subject(names: Sequence[str]) -> str:
    """A single name or adjacent fields such as 'BRAF p.Val600Glu'."""
    terms = r"(?:[ \t]+|[ \t]*\([ \t]*)".join(map(re.escape, names))
    return rf"{_NAME_START}{terms}{_NAME_END}"


_ALLELE_LINK = r"(?: *[>→] *|\t)"
_WRITTEN_PAIR = re.compile(rf"[ \t]*[ACGTN]+{_ALLELE_LINK}[ACGTN]+", re.I)
_WRITTEN_ALT = re.compile(rf"{_ALLELE_LINK}[ACGTN]+", re.I)
_MORE_ALTS = re.compile(r" *[,/] *(?:[ACGTN]+\b|[<*])", re.I)


def site_in_quote(
    text: str,
    contig: str,
    position: int,
    ref: str | None = None,
    alt: str | None = None,
    *,
    names: Sequence[str] = (),
    span: tuple[int, int] | None = None,
) -> bool:
    """Require the whole site inside the quote. A cut cannot hide an adjacent allele."""
    start, end = span or (0, len(text))
    name = re.escape(contig)
    digits = rf"(?:{position}|{position:,})"
    pos = rf"{digits}(?!\d|[,.]\d)"
    if alt and not ref:
        return False
    allele = ""
    if ref:
        ordered = re.escape(ref) + (_ALLELE_LINK + re.escape(alt) if alt else "")
        allele = rf"[ \t]*(?i:{ordered})"
    allele += _NAME_END
    omitted = _MORE_ALTS if alt else _WRITTEN_ALT if ref else _WRITTEN_PAIR
    separator = r"(?i: *[:\t] *| +(?:(?:at +)?position +)?)"
    locus = rf"(?:{_NAME_START}{name}{separator}{pos}{allele}|{_NAME_START}g\.{pos}{allele} +on +{name}{_NAME_END})"
    if names:
        link = r"(?:[ \t]+(?:(?i:at|variant|variant at)[ \t]+)?|[ \t]*\([ \t]*)"
        locus = rf"{_subject(names)}\)?{link}{locus}"
    elif not ref:
        locus += rf"|{_NAME_START}{name}(?<=\W){pos}{_NAME_END}"
        locus += rf"|(?<![\w.,]){digits}(?=\W){name}{_NAME_END}"
    matches = re.compile(locus).finditer(text, start, end)
    return any(not omitted.match(text, match.end()) for match in matches)


def gene_change_in_quote(
    quote: str,
    gene: str,
    change: str | None,
    transcript: str | None = None,
    numbers: tuple[int, ...] = (),
) -> bool:
    """Return whether ``quote`` writes the gene change (and optional transcript/numbers)."""
    names = tuple(value for value in (gene, change, transcript) if value)
    return bool(re.search(_subject(names), quote)) and {str(n) for n in numbers} <= set(
        re.findall(r"[0-9]+", change or "")
    )


class Cited(StrictFrozenContract):
    """A typed value grounded at an exact span and copied line of a source event."""

    value: OneLine
    source_event_id: StrictStr = Field(min_length=1)
    start_offset: StrictInt = Field(ge=0)
    end_offset: StrictInt = Field(gt=0)
    line: CitedLine

    @model_validator(mode="after")
    def _validate_span_and_line(self) -> "Cited":
        if self.end_offset <= self.start_offset:
            raise ValueError("a cited quote must be a non-empty span")
        if not holds(self.line, self.value):
            raise ValueError("a cited line must hold its value on whole words")
        return self


CitedTuple = JsonTuple[Cited]


def _line_at(words: str, start: int, end: int, value: str) -> str:
    first = max(words.rfind("\n", 0, start), words.rfind("\r", 0, start)) + 1
    breaks = [i for i in (words.find("\n", end), words.find("\r", end)) if i != -1]
    last = min(breaks, default=len(words))
    raw = one_line(words[first:last])
    line = raw.strip()
    if len(line) <= CITED_LINE_LIMIT:
        return line
    at = start - first + word_aligned_spans(one_line(words[start:end]), value)[0]
    at -= len(raw) - len(raw.lstrip())
    cut = max(0, min(at - CITED_LINE_LIMIT // 2, len(line) - CITED_LINE_LIMIT))
    return line[cut : cut + CITED_LINE_LIMIT].strip()


def covered_ranges(observed_ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union adjacent or overlapping reads without counting any character twice."""
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(observed_ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def ground_cited(
    words: str,
    source_event_id: str,
    quote: str,
    value: str,
    *,
    observed_ranges: Sequence[tuple[int, int]],
) -> Cited | CitationRefusal:
    """Ground the first whole quote continuously covered by observed source ranges."""
    spans = word_aligned_spans(words, quote)
    if not spans:
        return "quote_ungrounded"
    merged = covered_ranges(observed_ranges)
    for start in spans:
        end = start + len(quote)
        if any(lo <= start and end <= hi for lo, hi in merged):
            return cite_span(words, source_event_id, start, end, value)
    return "quote_unobserved"


def cite_span(
    words: str,
    source_event_id: str,
    start: int,
    end: int,
    value: str,
) -> Cited | CitationRefusal:
    """Ground ``value`` at ``words[start:end]`` or return a closed refusal code.

    Never raises ``ValidationError`` on untrusted LLM ``quote`` or ``value`` inputs:
    values that are not canonical ``OneLine`` strings or cannot remain intact inside the
    windowed ``CitedLine`` return ``"not_in_quote"``.
    """
    quote = words[start:end] if 0 <= start < end <= len(words) else ""
    if not quote or start not in word_aligned_spans(words, quote):
        return "quote_ungrounded"
    if not is_one_line(value) or not holds(quote, value):
        return "not_in_quote"
    line = _line_at(words, start, end, value)
    if not is_one_line(line):
        return "line_not_one_line"
    if not holds(line, value):
        return "not_in_quote"
    return Cited(
        value=value,
        source_event_id=source_event_id,
        start_offset=start,
        end_offset=end,
        line=line,
    )


def cited_in_source(cited: Cited, words: str, source_event_id: str) -> bool:
    """Verify that a recorded ``Cited`` object matches ``words`` and ``source_event_id``."""
    return cited.source_event_id == source_event_id and cited == cite_span(
        words, source_event_id, cited.start_offset, cited.end_offset, cited.value
    )
