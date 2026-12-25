"""Unit tests for ADR 0049 deterministic membership checks and source grounding."""

import re

import pytest
from pydantic import ValidationError

from traceome.domain.grounding import (
    CITED_LINE_LIMIT,
    Cited,
    IdentifierRule,
    cite_span,
    cited_in_source,
    gene_change_in_quote,
    ground_cited,
    holds,
    one_line,
    site_in_quote,
    word_aligned_spans,
)


@pytest.mark.parametrize(
    ("text", "quote", "expected"),
    [
        pytest.param("rs123 and rs1234 and rs123.", "rs123", (0, 21), id="whole-words-only"),
        pytest.param("prefix_rs123 rs123_suffix", "rs123", (), id="underscore-is-word-char"),
        pytest.param("Found (BRCA1) on chr17:43044295.", "BRCA1", (7,), id="punctuation-edges"),
        pytest.param("anything", "", (), id="empty-quote"),
    ],
)
def test_word_aligned_spans(text: str, quote: str, expected: tuple[int, ...]) -> None:
    assert word_aligned_spans(text, quote) == expected


def test_identifier_rule_matches_exact_and_closing_punctuation() -> None:
    token_re = re.compile(r"\bHG\d+\.?")
    rule = IdentifierRule(
        name="sample_id",
        stated=lambda text: tuple(token_re.findall(text)),
        closing=".",
    )
    assert rule.matches("HG001", "We sequenced HG001 today")
    assert rule.matches("HG001", "We sequenced HG001.")
    assert not rule.matches("HG002", "We sequenced HG001.")


@pytest.mark.parametrize(
    ("quote", "contig", "position", "ref", "alt", "expected"),
    [
        ("chr17:100 G>A and chr17:221 C>T", "chr17", 100, "G", "T", False),
        ("chr17 position 100 and chr2 position 221", "chr17", 221, None, None, False),
        ("chr17 position 100 and chr2 position 221", "chr2", 221, None, None, True),
        ("chr17 at position 10,0", "chr17", 100, None, None, False),
        ("chr17:100.5", "chr17", 100, None, None, False),
        ("chr17:100\nG>A elsewhere", "chr17", 100, "G", "A", False),
        ("chr17:100\tG\tA\tother", "chr17", 100, "G", "A", True),
        ("chr17:100G>A", "chr17", 100, "G", "A", True),
        ("chr17:100 G>A", "chr17", 100, None, None, False),
        ("chr17:100 G>A", "chr17", 100, "G", None, False),
        ("chr17:100 G → A", "chr17", 100, "G", None, False),
        ("chr17:100\tG\tA", "chr17", 100, None, None, False),
        ("chr17:100 G", "chr17", 100, "G", None, True),
        ("chr17:100 G>A,T", "chr17", 100, "G", "A", False),
        ("chr17:100 G>A-T", "chr17", 100, "G", "A", False),
        ("g.100 G>A on chr17.99", "chr17", 100, "G", "A", False),
        ("g.100 G>A on chr17-aux", "chr17", 100, "G", "A", False),
        ("chr17:100bp", "chr17", 100, None, None, False),
        ("chr17 at position 100 in group 2²", "chr17", 100, None, None, True),
        ("chr17:100 measured in 221 individuals", "chr17", 221, None, None, False),
        ("chr17:100 G>A and chr17:221 C>T", "chr17", 221, "C", "T", True),
        ("chr17:100 G>A", "chr17", 100, "A", "G", False),
        ("chr17:100 G>A and chr2:221 C>T", "chr17", 221, "C", "T", False),
        pytest.param(
            "Variant at chr1:1,234 C>T observed.",
            "chr1",
            1234,
            "C",
            "T",
            True,
            id="standard-chr-comma-bases",
        ),
        pytest.param(
            "Variant at chr1:1,234 C>T observed.",
            "chr1",
            1234,
            "c",
            "t",
            True,
            id="case-insensitive-typed-bases",
        ),
        pytest.param(
            "Ambiguous base chr1:1234 N>A reported.",
            "chr1",
            1234,
            "N",
            "A",
            True,
            id="ambiguous-n-base-accepted",
        ),
        pytest.param(
            "Variant at chr1:1,234 C>T observed.",
            "chr1",
            1,
            "C",
            "T",
            False,
            id="digit-inside-chr1-is-not-position",
        ),
        pytest.param(
            "Site 1:1,234 is covered.",
            "1",
            1234,
            None,
            None,
            True,
            id="numeric-contig-valid-pos",
        ),
        pytest.param(
            "Site 1:1,234 is covered.",
            "1",
            1,
            None,
            None,
            False,
            id="numeric-contig-not-reused-as-position",
        ),
        pytest.param(
            "NC_000001.11 at position 1234.",
            "1",
            1234,
            None,
            None,
            False,
            id="contig-inside-longer-number-rejected",
        ),
        pytest.param(
            "RefSeq NC_000001 on chr1.",
            "chr1",
            1,
            None,
            None,
            False,
            id="digit-after-underscore-is-not-position",
        ),
        pytest.param(
            "Site 12345 at position 999.",
            "1234",
            999,
            None,
            None,
            False,
            id="numeric-contig-at-number-start-rejected",
        ),
        pytest.param(
            "Site 12345 at position 999.",
            "2345",
            999,
            None,
            None,
            False,
            id="numeric-contig-at-number-end-rejected",
        ),
        pytest.param(
            "Site 1.1234 observed.",
            "1.",
            1234,
            None,
            None,
            True,
            id="position-adjacent-after-contig-accepted",
        ),
        pytest.param(
            "Site 1234.1 observed.",
            ".1",
            1234,
            None,
            None,
            True,
            id="position-adjacent-before-contig-accepted",
        ),
        pytest.param(
            "Aligned to hg38 at chr1:1234.",
            "chr1",
            1234,
            "G",
            None,
            False,
            id="letter-g-inside-hg38-is-not-base",
        ),
        pytest.param(
            "HGVS g.54108297g>t on chr19",
            "chr19",
            54108297,
            "G",
            "T",
            True,
            id="lowercase-hgvs-bases-accepted",
        ),
    ],
)
def test_site_in_quote_membership_invariants(
    quote: str,
    contig: str,
    position: int,
    ref: str | None,
    alt: str | None,
    expected: bool,
) -> None:
    assert site_in_quote(quote, contig, position, ref, alt) is expected


@pytest.mark.parametrize(
    ("quote", "gene", "change", "transcript", "numbers", "expected"),
    [
        pytest.param(
            "BRAF p.Val600Glu (NM_004333.6:c.1799T>A)",
            "BRAF",
            "p.Val600Glu",
            "NM_004333.6",
            (600,),
            True,
            id="full-gene-change-match",
        ),
        pytest.param(
            "TP53BP1 p.Arg175His",
            "TP53",
            "p.Arg175His",
            None,
            (175,),
            False,
            id="gene-prefix-collision-rejected",
        ),
        pytest.param(
            "BRAF p.Val600Glu",
            "BRAF",
            "p.Val600Glu",
            None,
            (601,),
            False,
            id="unwritten-codon-number-rejected",
        ),
    ],
)
def test_gene_change_in_quote(
    quote: str,
    gene: str,
    change: str,
    transcript: str | None,
    numbers: tuple[int, ...],
    expected: bool,
) -> None:
    assert gene_change_in_quote(quote, gene, change, transcript, numbers) is expected


@pytest.mark.parametrize("separator", [" ", "\t", " at ", " variant ", " ("])
def test_only_locally_paired_subjects_can_authorize_a_site(separator: str) -> None:
    paper = f"DEMO A12G{separator}chr17:100 G>A. OTHER Q5T{separator}chr17:221 C>T."
    assert site_in_quote(paper, "chr17", 100, "G", "A", names=("DEMO", "A12G"))
    assert site_in_quote(paper, "chr17", 221, "C", "T", names=("OTHER", "Q5T"))
    assert not site_in_quote(paper, "chr17", 221, "C", "T", names=("DEMO", "A12G"))
    assert not site_in_quote(paper, "chr17", 221, "C", "T", names=("DEMO", "Q5T"))
    assert not gene_change_in_quote(paper, "DEMO", "Q5T")


def test_one_line_and_holds() -> None:
    assert one_line("a\r\nb\rc\nd") == "a b c d"
    assert holds("GRCh38 assembly", "GRCh38")
    assert not holds("GRCh38p14 assembly", "GRCh38")


@pytest.mark.parametrize(
    ("prefix", "quote", "suffix", "anchor"),
    [
        ("X-", "DEMO A12G at chr17:100 G>A", ".", "chr17"),
        ("OTHER.", "DEMO A12G at chr17:100 G>A", ".", "chr17"),
        ("contig-", "chr17:100 G>A", ".", "chr17"),
        ("", "rs123", "-other", "rs123"),
        ("", "chr17:100", ",100 G>A", "chr17"),
        ("", "chr17:100", ".1", "chr17"),
    ],
)
def test_a_cropped_identifier_is_not_evidence_even_if_the_whole_window_was_read(
    prefix: str, quote: str, suffix: str, anchor: str
) -> None:
    source = "GRCh38 " + prefix + quote + suffix
    start = source.index(quote)
    assert (
        ground_cited(source, "evt", quote, anchor, observed_ranges=[(0, len(source))])
        == "quote_ungrounded"
    )
    assert cite_span(source, "evt", start, start + len(quote), anchor) == "quote_ungrounded"
    saved = Cited.model_construct(
        value=anchor,
        source_event_id="evt",
        start_offset=start,
        end_offset=start + len(quote),
        line=source,
    )
    assert not cited_in_source(saved, source, "evt")
    complete = "GRCh38 " + quote + "."
    assert isinstance(
        ground_cited(complete, "evt", quote, anchor, observed_ranges=[(0, len(complete))]), Cited
    )


def test_ground_cited_requires_continuous_coverage_and_preserves_the_source() -> None:
    source = "First RS12345 result."

    def cite(*ranges: tuple[int, int]) -> Cited | str:
        return ground_cited(source, "evt", source, "RS12345", observed_ranges=ranges)

    assert cite((10, len(source)), (0, 7), (5, 10)) == cite((0, len(source)))
    assert isinstance(cite((0, len(source))), Cited)
    assert cite((0, 7), (8, len(source))) == cite() == "quote_unobserved"
    assert (
        ground_cited(source, "evt", "First  RS12345", "RS12345", observed_ranges=[(0, len(source))])
        == "quote_ungrounded"
    )


def test_ground_cited_roundtrip_and_tamper_detection() -> None:
    source = "Header line\n  Reads were aligned to GRCh38 using BWA-MEM.  \nFooter"
    result = ground_cited(
        source, "evt-1", "aligned to GRCh38", "GRCh38", observed_ranges=[(0, len(source))]
    )
    assert isinstance(result, Cited)
    assert result.value == "GRCh38"
    assert result.line == "Reads were aligned to GRCh38 using BWA-MEM."
    assert source[result.start_offset : result.end_offset] == "aligned to GRCh38"
    assert cited_in_source(result, source, "evt-1") is True

    assert cited_in_source(result, source, "evt-2") is False
    assert (
        cited_in_source(result.model_copy(update={"line": "aligned to GRCh38"}), source, "evt-1")
        is False
    )
    assert (
        cited_in_source(
            result.model_copy(update={"start_offset": result.start_offset + 1}), source, "evt-1"
        )
        is False
    )
    assert (
        cited_in_source(
            result.model_copy(update={"end_offset": result.end_offset - 1}), source, "evt-1"
        )
        is False
    )
    assert cited_in_source(result.model_copy(update={"value": "BWA-MEM"}), source, "evt-1") is False


@pytest.mark.parametrize(
    ("source", "quote", "value", "expected_refusal"),
    [
        pytest.param("Aligned to GRCh38.", "GRCh37", "GRCh37", "quote_ungrounded", id="missing"),
        pytest.param(
            "Aligned to GRCh38.", "GRCh3", "GRCh3", "quote_ungrounded", id="mid-word-quote"
        ),
        pytest.param(
            "Aligned to GRCh38.", "Aligned to GRCh38", "hg19", "not_in_quote", id="value-absent"
        ),
        pytest.param(
            "Aligned\x00to GRCh38.",
            "GRCh38",
            "GRCh38",
            "line_not_one_line",
            id="nul-byte-in-line",
        ),
        pytest.param(" b", " b", " b", "not_in_quote", id="leading-space-value-no-crash"),
        pytest.param("a\nb", "a\nb", "a\nb", "not_in_quote", id="multiline-value-no-crash"),
        pytest.param(
            "x" * 2_000 + " " + "v" * 2_500 + " " + "y" * 2_000,
            "v" * 2_500,
            "v" * 2_500,
            "not_in_quote",
            id="overlong-value-cut-by-window-no-crash",
        ),
    ],
)
def test_ground_cited_refusals(source: str, quote: str, value: str, expected_refusal: str) -> None:
    assert (
        ground_cited(source, "evt-1", quote, value, observed_ranges=[(0, len(source))])
        == expected_refusal
    )


@pytest.mark.parametrize(
    ("words", "start", "end", "value", "expected_refusal"),
    [
        pytest.param("GRCh38", 0, 5, "GRCh3", "quote_ungrounded", id="mid-word-span"),
        pytest.param("GRCh38", -1, 6, "GRCh38", "quote_ungrounded", id="negative-start"),
        pytest.param("GRCh38", 0, 99, "GRCh38", "quote_ungrounded", id="end-past-length"),
        pytest.param("GRCh38", 3, 3, "GRCh38", "quote_ungrounded", id="empty-span"),
        pytest.param("GRCh38", 0, 6, "hg19", "not_in_quote", id="value-not-in-span"),
    ],
)
def test_cite_span_direct_refusals(
    words: str, start: int, end: int, value: str, expected_refusal: str
) -> None:
    assert cite_span(words, "evt-1", start, end, value) == expected_refusal


def test_cite_span_windowing_exact_tail_and_leading_whitespace() -> None:
    # Case 1: value near the end of a 9,000-char line exercises cut clamping to len(line)-LIMIT.
    tail_source = "a" * 8_500 + " GRCh38 " + "b" * 400
    tail_start = tail_source.index("GRCh38")
    tail_res = cite_span(tail_source, "evt-1", tail_start, tail_start + len("GRCh38"), "GRCh38")
    assert isinstance(tail_res, Cited)
    expected_tail = tail_source[-CITED_LINE_LIMIT:].strip()
    assert tail_res.line == expected_tail
    assert len(tail_res.line) == CITED_LINE_LIMIT
    assert cited_in_source(tail_res, tail_source, "evt-1") is True

    # Case 2: leading whitespace before a >4,000-char line verifies lstrip offset adjustment.
    lead_spaces = " " * 500
    body = "a" * 2_500 + " GRCh38 " + "b" * 3_000
    ws_source = lead_spaces + body
    ws_start = ws_source.index("GRCh38")
    ws_res = cite_span(ws_source, "evt-1", ws_start, ws_start + len("GRCh38"), "GRCh38")
    assert isinstance(ws_res, Cited)
    at_in_body = body.index("GRCh38")
    cut = at_in_body - CITED_LINE_LIMIT // 2
    assert ws_res.line == body[cut : cut + CITED_LINE_LIMIT].strip()
    assert cited_in_source(ws_res, ws_source, "evt-1") is True


def test_cited_model_invariants_and_character_length_error() -> None:
    with pytest.raises(ValidationError, match="non-empty span"):
        Cited(value="GRCh38", source_event_id="evt-1", start_offset=5, end_offset=5, line="GRCh38")
    with pytest.raises(ValidationError, match="hold its value"):
        Cited(value="GRCh38", source_event_id="evt-1", start_offset=0, end_offset=4, line="hg19")
    with pytest.raises(ValidationError) as exc_info:
        Cited(
            value="GRCh38",
            source_event_id="evt-1",
            start_offset=0,
            end_offset=6,
            line="GRCh38 " + "a" * CITED_LINE_LIMIT,
        )
    err = exc_info.value.errors()[0]
    assert err["type"] == "string_too_long"
    assert f"at most {CITED_LINE_LIMIT} characters" in err["msg"]
