"""The field references available to the investigator and report writer."""

import pytest

from traceome.domain.grounding import Cited
from traceome.domain.observations import InvestigationTable, ObservedTargetRow
from traceome.workflows.evidence import (
    EvidenceChoice,
    InvestigationSummaryOutput,
    bind_flag,
    compare_group,
    finding_reference,
    source_line,
)
from traceome.workflows.investigation.table_query import TableQuery, target_detail


@pytest.fixture
def facts() -> InvestigationTable:
    table = InvestigationTable(
        support_rule="record-v2",
        run_id="example",
        target_list_id="targets",
        reference_genome="example",
        vcf_uri="sample",
        minimum_depth=10,
        minimum_genotype_quality=20,
        window_flank_bases=0,
        rows=(
            ObservedTargetRow(
                target_id="T-0043",
                label="covered",
                claim_id="1" * 64,
                verdict="verified",
                status="no_coverage",
                record_kind="reference_block",
                observed_alt="<NON_REF>",
                block_end=100,
                depth=18,
                genotype_quality=0,
            ),
            ObservedTargetRow(
                target_id="T-0044",
                label="missing",
                claim_id="2" * 64,
                verdict="verified",
                status="no_coverage",
                record_kind="none",
            ),
            ObservedTargetRow(
                target_id="T-0045",
                label="unverified",
                claim_id="3" * 64,
                verdict="conflicted",
                status=None,
                record_kind="none",
            ),
        ),
    )
    return table


def test_missing_measurement_never_becomes_zero_or_hides_a_zero(facts: InvestigationTable) -> None:
    first, absent, unverified = facts.rows
    note = bind_flag(first, "{item.coverage}", facts)
    assert note.references[0].path == "T-0043.coverage"
    assert first.genotype_quality == 0 and absent.genotype_quality is None
    for key, expected in (("depth", "File DP 18"), ("genotype_quality", "File GQ 0")):
        measured = first.validated_copy(update={"status": "low_confidence"})
        assert bind_flag(measured, "{item." + key + "}", facts).text == expected
        with pytest.raises(ValueError):
            bind_flag(absent, "{item." + key + "}", facts)
    assert bind_flag(unverified, "{item.status}", facts).text.startswith("Outcome")


def test_coverage_note_does_not_confuse_a_record_with_a_call(facts: InvestigationTable) -> None:
    for item, expected in [
        (
            "T-0043",
            "A reference block covers this position. No callable support was recorded. DP and GQ describe a reference block. Exact site depth is unknown.",
        ),
        ("T-0044", "No record covers this position."),
    ]:
        assert finding_reference(facts.by_id[item]) == "{item.coverage}"
        note = bind_flag(facts.by_id[item], "{item.coverage}", facts)
        assert note.text == expected
        assert [(r.path, r.value) for r in note.references] == [(f"{item}.coverage", expected)]
    assert finding_reference(facts.by_id["T-0045"]) is None
    with pytest.raises(ValueError, match="Unavailable"):
        bind_flag(facts.by_id["T-0045"], "{item.coverage}", facts)


@pytest.mark.parametrize(
    "note",
    [
        "No covering record. No callable read support at this position.",
        "No covering record. {item.coverage}",
        "{item.record_kind} is missing.",
    ],
)
def test_a_coverage_detail_cannot_countermand_the_observation(
    facts: InvestigationTable, note: str
) -> None:
    with pytest.raises(ValueError, match=r"\{item.coverage\}"):
        bind_flag(facts.by_id["T-0043"], note, facts)


@pytest.fixture
def flagged(facts: InvestigationTable) -> InvestigationTable:
    table = facts
    rows = tuple(
        ObservedTargetRow(
            target_id=tid,
            label=tid,
            claim_id=str(i) * 64,
            verdict="verified",
            status="low_confidence" if i == 1 else "different_allele_or_anomaly",
            record_kind="exact_record",
            expected_ref="C",
            expected_alt="T",
            observed_ref="C",
            observed_alt="*,T,<NON_REF>",
            genotype=gt,
            genotype_quality=gq,
        )
        for i, (tid, gt, gq) in enumerate(
            (("T-0007", "0/0", 6), ("T-0044", "1|2", 66), ("T-0049", "1|0", 99)), 1
        )
    )
    return table.validated_copy(update={"rows": rows})


@pytest.mark.parametrize(
    "reason", ["DP {item.genotype_quality}.", "GT {item.status}.", "{item.genotype_quality} reads."]
)
def test_a_flag_cannot_relabel_a_correct_number_or_status(
    flagged: InvestigationTable, reason: str
) -> None:
    output = InvestigationSummaryOutput(summary=())
    with pytest.raises(ValueError):
        output.bind(flagged, {"T-0007": reason})


@pytest.mark.parametrize(
    "reason",
    [
        "{flagged.genotype_quality.range}",
        "{low_confidence.genotype_quality.min} to {flagged.genotype_quality.max}",
        "{all.count}",
    ],
)
def test_item_flag_cannot_speak_for_a_group(flagged: InvestigationTable, reason: str) -> None:
    with pytest.raises(ValueError):
        bind_flag(flagged.by_id["T-0007"], reason, flagged)


def test_same_flag_reference_distinguishes_listed_and_called(flagged: InvestigationTable) -> None:
    assert finding_reference(flagged.by_id["T-0049"]) == "{item.expected_call}"
    included = bind_flag(flagged.by_id["T-0044"], "{item.expected_call}", flagged)
    excluded = bind_flag(flagged.by_id["T-0049"], "{item.expected_call}", flagged)
    assert included.text == "The record lists the expected ALT T. The file GT includes it."
    assert excluded.text == "The record lists the expected ALT T. The file GT does not include it."
    assert excluded.references[0].path == "T-0049.expected_call"
    with pytest.raises(ValueError, match="expected_call"):
        bind_flag(flagged.by_id["T-0049"], "Expected ALT absent.", flagged)


def test_investigator_can_select_the_statement_from_either_table_view(
    flagged: InvestigationTable,
) -> None:
    table = flagged
    page = TableQuery().page(table)
    rows = page["rows"]
    assert isinstance(rows, list)
    for row, entry in zip(table.rows, rows, strict=True):
        reference = target_detail(row)["statement_ref"]
        assert entry["statement_ref"] == reference
        if row.status == "low_confidence":
            assert reference is None
        else:
            assert reference == "{item.expected_call}"


def test_unlisted_alt_is_distinct_from_an_unusable_record(flagged: InvestigationTable) -> None:
    table = flagged
    row = table.rows[-1].validated_copy(update={"observed_alt": "A"})
    uncovered = row.validated_copy(
        update={
            "target_id": "T-0050",
            "claim_id": "4" * 64,
            "status": "no_coverage",
            "genotype_quality": 0,
        }
    )
    facts = table.validated_copy(update={"rows": (row, uncovered)})
    assert bind_flag(facts.by_id[row.target_id], "{item.expected_call}", facts).text == (
        "The record does not list the expected ALT T. The file GT does not include it."
    )
    assert bind_flag(facts.by_id[uncovered.target_id], "{item.coverage}", facts).text == (
        "An exact record covers this position. No callable support was recorded."
    )
    from traceome.workflows.evidence import expected_call_statement

    assert expected_call_statement(uncovered) is None
    with pytest.raises(ValueError, match=r"\{item.coverage\}"):
        bind_flag(facts.by_id[uncovered.target_id], "{item.expected_call}", facts)


def test_inconclusive_data_cannot_supply_a_negative_call(flagged: InvestigationTable) -> None:
    with pytest.raises(ValueError, match="Unavailable"):
        bind_flag(flagged.by_id["T-0007"], "{item.expected_call}", flagged)
    row = flagged.by_id["T-0049"]
    assert isinstance(row, ObservedTargetRow)
    table = flagged
    for change in ({"genotype": "0/."}, {"observed_ref": "G"}, {"genotype": "0/9"}):
        changed = row.validated_copy(update=change)
        facts = table.validated_copy(update={"rows": (changed,)})
        assert finding_reference(changed) is None
        with pytest.raises(ValueError, match="Unavailable"):
            bind_flag(facts.by_id[changed.target_id], "{item.expected_call}", facts)


def test_flag_field_includes_label_and_current_row(flagged: InvestigationTable) -> None:
    note = bind_flag(flagged.by_id["T-0007"], "{item.genotype_quality}", flagged)
    assert note.text == "File GQ 6"
    assert [(r.path, r.value) for r in note.references] == [
        ("T-0007.genotype_quality", "File GQ 6")
    ]


@pytest.mark.parametrize(
    "text",
    [
        "GQ 6–99",
        "{T-0044.depth}",
        "{item.depth}",
        "{flagged.depth.range}",
        "{thresholds.__class__}",
        "{{all.count}}",
        "{all.count}{flagged.count}",
        pytest.param("GQ ６–９９", marks=pytest.mark.tail),
        pytest.param("GQ ⁶–⁹⁹", marks=pytest.mark.tail),
        pytest.param("GQ 6{all.count}", marks=pytest.mark.tail),
    ],
)
def test_unavailable_malformed_or_unbound_values_are_rejected(
    facts: InvestigationTable, text: str
) -> None:
    with pytest.raises(ValueError):
        bind_flag(facts.by_id["T-0045"], text, facts)


@pytest.mark.tail
@pytest.mark.parametrize(
    "text",
    [
        "{T-0049.depth}",
        "{all.record_kind.min}",
        "{conflicted.genotype_quality.max}",
        "{unknown.count}",
        "{T-0043.label}",
        "{all.count",
        "all.count}",
        "{}",
        "{all.count:03d}",
        "{all.count}.{flagged.count}",
    ],
)
def test_more_invalid_field_and_format_requests(facts: InvestigationTable, text: str) -> None:
    with pytest.raises(ValueError):
        bind_flag(facts.by_id["T-0045"], text, facts)


@pytest.mark.parametrize("text", ["{T-0043.depth}", "{all.count}", "{no_coverage.depth.min}"])
def test_item_notes_cannot_borrow_values(facts: InvestigationTable, text: str) -> None:
    with pytest.raises(ValueError):
        bind_flag(facts.by_id["T-0044"], text, facts)


def test_findings_keep_distinct_evidence_even_when_review_flags_differ(
    facts: InvestigationTable, flagged: InvestigationTable
) -> None:
    from traceome.workflows.evidence import investigation_results

    rows = {f.key: f for f in investigation_results(facts)}
    assert rows["reference_block_without_call"].target_ids == ("T-0043",)
    assert rows["record_missing"].target_ids == ("T-0044",)
    assert rows["conflicted"].target_ids == ("T-0045",)
    assert "reference block" in rows["reference_block_without_call"].statement
    assert "No record" in rows["record_missing"].statement
    assert rows["low_quality"].target_ids == ("T-0043",)
    assert "low_depth" not in rows

    results = {f.key: f for f in investigation_results(flagged)}
    assert results["expected_in_call"].target_ids == ("T-0044",)
    assert results["expected_listed_only"].target_ids == ("T-0049",)
    assert results["depth_missing"].target_ids == ("T-0007", "T-0044", "T-0049")
    assert results["low_quality"].target_ids == ("T-0007",)
    assert "low_depth" not in results
    assert "20" in results["low_quality"].statement


def test_an_allele_anomaly_cannot_hide_low_depth(flagged: InvestigationTable) -> None:
    from traceome.workflows.evidence import investigation_results

    row = flagged.rows[1].validated_copy(update={"depth": 5})
    table = flagged.validated_copy(update={"rows": (row,)})
    results = {f.key: f.target_ids for f in investigation_results(table)}
    assert results == {"expected_in_call": ("T-0044",), "low_depth": ("T-0044",)}


def test_each_limit_cites_its_own_rows_and_the_current_threshold(
    flagged: InvestigationTable,
) -> None:
    from traceome.workflows.evidence import investigation_results

    first = flagged.rows[0].validated_copy(update={"depth": 8})
    second = first.validated_copy(
        update={"claim_id": "f" * 64, "target_id": "B", "genotype_quality": 20}
    )
    table = flagged.validated_copy(update={"rows": (first, second)})
    results = {f.key: f for f in investigation_results(table)}
    assert results["low_depth"].target_ids == ("T-0007", "B")
    assert results["low_quality"].target_ids == ("T-0007",)
    assert "10" in results["low_depth"].statement
    changed = table.validated_copy(update={"minimum_depth": 8})
    assert "low_depth" not in {f.key for f in investigation_results(changed)}


def test_one_exception_is_distinct_from_a_record_listing_the_expected_allele(
    flagged: InvestigationTable,
) -> None:
    table = flagged
    normal, included, other = table.rows
    clone = included.validated_copy(update={"target_id": "T-0047", "claim_id": "4" * 64})
    table = table.validated_copy(update={"rows": (normal, included, clone, other)})
    flags = ("T-0044", "T-0047", "T-0049")
    listing = compare_group(table, flags, EvidenceChoice(group="flagged", check="listed"))
    calls = compare_group(table, flags, EvidenceChoice(group="flagged", check="in_gt"))
    assert listing.members == {"yes": flags}
    assert calls.members == {"yes": flags[:2], "no": ("T-0049",)}
    assert "3 of 3 targets" in listing.reference.value and "2 of 3 targets" in calls.reference.value
    assert "T-0049" in calls.reference.value
    assert compare_group(table, (), EvidenceChoice(group="all", check="in_gt")).members["no"] == (
        "T-0007",
        "T-0049",
    )


def test_missing_zero_and_below_limit_have_separate_support(facts: InvestigationTable) -> None:
    table = facts
    record, missing, unresolved = table.rows
    weak = record.validated_copy(
        update={
            "target_id": "T-0046",
            "claim_id": "6" * 64,
            "status": "low_confidence",
            "genotype_quality": 10,
        }
    )
    blank = weak.validated_copy(
        update={"target_id": "T-0047", "claim_id": "7" * 64, "genotype_quality": None}
    )
    table = table.validated_copy(update={"rows": (record, missing, unresolved, weak, blank)})
    ans = compare_group(table, (), EvidenceChoice(group="all", check="quality"))
    assert ans.members == {
        "zero": ("T-0043",),
        "no_record": ("T-0044",),
        "unchecked": ("T-0045",),
        "below_limit": ("T-0046",),
        "not_recorded": ("T-0047",),
    }
    assert "1 of 5 targets" in ans.reference.value and "0" in ans.reference.value


def test_selected_scope_crosses_statuses_and_keeps_its_own_denominator(
    flagged: InvestigationTable,
) -> None:
    table = flagged
    choice = EvidenceChoice.model_validate(
        {"group": ["T-0049", "T-0007"], "check": "finding.low_quality"}
    )
    result = compare_group(table, (), choice)
    assert result.members == {"supported": ("T-0007",), "other": ("T-0049",)}
    assert "1 of 2 targets" in result.reference.value and "T-0044" not in result.reference.value
    assert (
        compare_group(table, (), EvidenceChoice(group="all", check=choice.check)).reference
        != result.reference
    )
    with pytest.raises(ValueError, match="Unknown"):
        compare_group(table, (), EvidenceChoice(group="all", check="finding.invented"))
    with pytest.raises(ValueError, match="empty"):
        compare_group(table, (), EvidenceChoice(group="flagged", check="depth"))


@pytest.mark.parametrize("group", [[], ["T-0044", "T-0044"], ["T-9999"], "skipped"])
def test_invalid_group_cannot_silently_change_the_denominator(
    facts: InvestigationTable, group: object
) -> None:
    table = facts
    with pytest.raises(ValueError):
        choice = EvidenceChoice.model_validate({"group": group, "check": "depth"})
        compare_group(table, (), choice)


@pytest.mark.parametrize(
    "value",
    [
        {"summary": "All {no_coverage.count} records had zero depth."},
        {"summary": "T-0043 has depth {T-0044.depth}."},
        {"summary": [], "review_reason": "All the flagged records lacked coverage."},
        {"summary": [{"group": "all", "check": "depth", "statement": "All records were missing."}]},
    ],
)
def test_investigator_cannot_supply_a_group_claim_as_text(value: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        InvestigationSummaryOutput.model_validate(value)


def test_group_answer_changes_with_final_flags_but_status_includes_flagged_rows(
    flagged: InvestigationTable,
) -> None:
    table = flagged
    choice = InvestigationSummaryOutput.model_validate(
        {
            "summary": [
                {"group": "flagged", "check": "in_gt"},
                {"group": "different_allele_or_anomaly", "check": "in_gt"},
            ]
        }
    )
    flags = {"T-0044": "{item.expected_call}", "T-0049": "{item.expected_call}"}
    before = choice.bind(table, flags).summary.references
    del flags["T-0044"]
    after = choice.bind(table, flags).summary.references
    assert "1 of 2 targets · no (T-0049)" in before[0].value
    assert "1 of 1 target · no (T-0049)" in after[0].value
    assert before[1] == after[1]
    assert "T-0044" in after[1].value
    with pytest.raises(ValueError, match="empty"):
        choice.bind(table, {})


def test_reordered_selection_is_the_same_comparison_and_cannot_repeat(
    facts: InvestigationTable,
) -> None:
    table = facts
    asked = InvestigationSummaryOutput.model_validate(
        {
            "summary": [
                {"group": ["T-0043", "T-0044"], "check": "record"},
                {"group": ["T-0044", "T-0043"], "check": "record"},
            ]
        }
    )
    with pytest.raises(ValueError, match="only once"):
        asked.bind(table, {})
    empty = InvestigationSummaryOutput(summary=()).bind(table, {})
    assert empty.summary.text == "No comparisons selected." and not empty.summary.references


def test_paged_source_is_a_hint_and_cannot_edit_counts_or_replace_a_file_call(
    facts: InvestigationTable,
) -> None:
    table = facts
    source = Cited(
        value="Pair",
        line="Pair one " + "a" * 300 + " GT 0/1",
        source_event_id="paper",
        start_offset=0,
        end_offset=4,
    )
    row = table.rows[0].validated_copy(update={"citations": (source,)})
    table = table.validated_copy(update={"rows": (row, *table.rows[1:])})
    page = TableQuery(limit=1).page(table)
    assert isinstance(page["rows"], list)
    (snippet,) = page["rows"]
    assert snippet["source_line"] == source.line[:240] and snippet["more_source"]
    detail = target_detail(row)
    assert detail["citations"] == [source.model_dump(mode="json")]
    assert detail["genotype"] is None
    result = compare_group(table, (), EvidenceChoice(group="all", check="record"))
    assert result.members == {
        "reference_block": ("T-0043",),
        "no_record": ("T-0044",),
        "unchecked": ("T-0045",),
    }
    assert "1 of 3 targets" in result.reference.value


def test_weak_call_and_record_listing_have_independent_limits(flagged: InvestigationTable) -> None:
    table = flagged
    _, included, other = table.rows
    weak = included.validated_copy(update={"status": "low_confidence", "genotype_quality": 0})
    mismatch = other.validated_copy(update={"expected_ref": "G"})
    table = table.validated_copy(update={"rows": (weak, mismatch)})
    listed = compare_group(table, (), EvidenceChoice(group="all", check="listed"))
    calls = compare_group(table, (), EvidenceChoice(group="all", check="in_gt"))
    assert listed.members == {"yes": ("T-0044",), "unknown": ("T-0049",)}
    assert calls.members == {"yes": ("T-0044",), "unknown": ("T-0049",)}
    supported = compare_group(table, (), EvidenceChoice(group="all", check="in_supported_gt"))
    assert supported.members == {"unknown": ("T-0044", "T-0049")}
    assert "2 of 2 targets · undetermined" in supported.reference.value


def test_empty_table_can_state_its_size_without_claiming_an_observation(
    facts: InvestigationTable,
) -> None:
    table = facts.validated_copy(update={"rows": ()})
    answer = compare_group(table, (), EvidenceChoice(group="all", check="outcome"))
    assert not answer.members and answer.reference.value == "There are no targets in this table."
    with pytest.raises(ValueError, match="empty"):
        compare_group(table, (), EvidenceChoice(group="all", check="depth"))


def test_model_receives_item_bounds_for_an_explicit_selection() -> None:
    group_schema = InvestigationSummaryOutput.model_json_schema()["$defs"]["EvidenceChoice"][
        "properties"
    ]["group"]
    (selection,) = [s for s in group_schema["anyOf"] if s.get("type") == "array"]
    assert (selection.get("minItems"), selection.get("maxItems")) == (1, 50)
    too_many = [f"T-{i:04d}" for i in range(1, 52)]
    with pytest.raises(ValueError):
        EvidenceChoice.model_validate({"group": too_many, "check": "record"})


def test_file_gt_membership_does_not_certify_a_low_depth_call(flagged: InvestigationTable) -> None:
    table = flagged
    row = table.rows[1].validated_copy(update={"depth": 5})
    table = table.validated_copy(update={"rows": (row,)})
    membership = compare_group(table, (), EvidenceChoice(group="all", check="in_gt"))
    depth = compare_group(table, (), EvidenceChoice(group="all", check="depth"))
    assert membership.members == {"yes": ("T-0044",)}
    assert (
        "recorded file GT" in membership.reference.value
        and "usable" not in membership.reference.value
    )
    assert depth.members == {"below_limit": ("T-0044",)}


def test_an_unavailable_listing_does_not_require_an_unavailable_flag(
    flagged: InvestigationTable,
) -> None:
    table = flagged
    row = table.rows[1].validated_copy(update={"observed_alt": ".", "genotype": "0/0"})
    assert finding_reference(row) is None
    table = table.validated_copy(update={"rows": (row,)})
    assert compare_group(table, (), EvidenceChoice(group="all", check="listed")).members == {
        "unknown": ("T-0044",)
    }
    note = bind_flag(row, "Review the recorded fields.", table)
    assert note.text == "Review the recorded fields."


def test_the_filter_cannot_also_be_the_result(flagged: InvestigationTable) -> None:
    table = flagged
    with pytest.raises(ValueError, match=r"outcome.*all"):
        InvestigationSummaryOutput.model_validate(
            {"summary": [{"group": "low_confidence", "check": "outcome"}]}
        )
    for group in ("all", "flagged", ["T-0007", "T-0044"]):
        choice = EvidenceChoice.model_validate({"group": group, "check": "outcome"})
        assert "low_confidence" in compare_group(table, ["T-0007"], choice).members
    named = EvidenceChoice(group="low_confidence", check="quality")
    assert compare_group(table, (), named).members == {"below_limit": ("T-0007",)}


def test_a_named_finding_states_its_support_before_the_observation(
    flagged: InvestigationTable,
) -> None:
    table = flagged
    choice = EvidenceChoice(group="all", check="finding.low_quality")
    answer = compare_group(table, (), choice)
    assert answer.reference.value.index(
        "1 of 3 targets · supported"
    ) < answer.reference.value.index("GQ")


def _cited(line: str, source: str = "paper") -> Cited:
    start = line.index("chr7")
    return Cited(
        value="chr7", source_event_id=source, start_offset=start, end_offset=start + 4, line=line
    )


def test_source_and_file_are_labeled_and_bound_to_the_same_weak_row(
    flagged: InvestigationTable,
) -> None:
    table = flagged
    line = "North    chr7:128 C>T    0/1"
    row = table.rows[0].validated_copy(
        update={"citations": (_cited(line),), "genotype": "1|1", "depth": 5}
    )
    table = table.validated_copy(update={"rows": (row, *table.rows[1:])})
    assert source_line(row) == line
    assert finding_reference(row) == "{item.evidence}"
    flag = bind_flag(row, "{item.evidence}", table)
    assert all(
        word in flag.text for word in (line, "File GT 1|1", "DP 5", "GQ 6", "Low confidence")
    )
    assert flag.references[0].path == "T-0007.evidence"
    with pytest.raises(ValueError):
        bind_flag(row, "{item.depth} {item.genotype_quality}", table)
    with pytest.raises(ValueError):
        bind_flag(row, "Source 0/1", table)
    with pytest.raises(ValueError):
        bind_flag(table.rows[1], "{T-0007.source}", table)


def test_unchecked_row_keeps_the_recorded_failure(facts: InvestigationTable) -> None:
    table = facts
    reason = "contig chr7 is not in the run's gVCF header"
    row = table.rows[-1].validated_copy(
        update={"resolution_note": reason, "verdict": "unresolvable"}
    )
    table = table.validated_copy(update={"rows": (row,)})
    assert finding_reference(row) == "{item.evidence}"
    flag = bind_flag(row, "{item.evidence}", table)
    answer = compare_group(table, (), EvidenceChoice(group="unresolvable", check="details"))
    assert reason in flag.text and reason in answer.reference.value
    assert "1 of 1 target" in answer.reference.value and "1/1" not in answer.reference.value
    assert "DP" not in flag.text and "File GT" not in flag.text


def test_zero_positive_missing_and_no_record_keep_their_own_members(
    facts: InvestigationTable,
) -> None:
    table = facts
    first = table.rows[0]
    extra = tuple(
        first.validated_copy(update={"target_id": f"R{i}", "claim_id": str(i) * 64, "depth": v})
        for i, v in [(4, 0), (5, None)]
    )
    table = table.validated_copy(update={"rows": (*table.rows, *extra)})
    result = compare_group(table, (), EvidenceChoice(group="no_coverage", check="details"))
    assert set(result.members.values()) == {("R4",), ("R5",), ("T-0043",), ("T-0044",)}
    assert all(
        word in result.reference.value
        for word in ("DP 0", "DP 18", "DP not recorded", "No covering record", "GQ 0")
    )
    assert "T-0045" not in result.reference.value


def _source_table(
    flagged: InvestigationTable,
    labels: tuple[str, ...],
    *,
    separator: str = "    ",
    source: str = "paper",
) -> InvestigationTable:
    base = flagged
    return base.validated_copy(
        update={
            "rows": tuple(
                base.rows[i % 2].validated_copy(
                    update={
                        "target_id": f"R{i}",
                        "claim_id": f"{i:064x}",
                        "citations": (
                            _cited(f"Set A{separator}{label}{separator}chr7:{237 + i} C>T", source),
                        ),
                    }
                )
                for i, label in enumerate(labels)
            )
        }
    )


def test_cited_fields_keep_members_across_outcomes_and_permutations(
    flagged: InvestigationTable,
) -> None:
    table = _source_table(flagged, ("West 2", "West 2", "East 12", "East 12", "Single 1"))
    choice = EvidenceChoice(group="all", check="source_groups")
    result = compare_group(table, (), choice)
    assert result.members == {"West 2": ("R0", "R1"), "East 12": ("R2", "R3"), "Single 1": ("R4",)}
    assert all(
        word in result.reference.value
        for word in ("West 2", "East 12", "Single 1", "R4", "Low confidence")
    )
    subset = table.validated_copy(update={"rows": table.rows[1:]})
    revised = compare_group(subset, (), choice)
    assert "R0" not in revised.reference.value and revised.members["West 2"] == ("R1",)


def test_ambiguous_sources_never_silently_assign_a_group(flagged: InvestigationTable) -> None:
    table = _source_table(flagged, ("Site 2", "Site 2", "Site 7", "Site 7"))
    first, *rest = table.rows
    other = _cited(first.citations[0].line, "another")
    for citations in [(), (other,), (*first.citations, other), (_cited("short chr7"),)]:
        changed = table.validated_copy(
            update={"rows": (first.validated_copy(update={"citations": citations}), *rest)}
        )
        result = compare_group(changed, (), EvidenceChoice(group="all", check="source_groups"))
        assert "unavailable" in result.reference.value
        assert result.members == {"unavailable": tuple(row.target_id for row in table.rows)}


def test_source_comparison_retains_the_selected_field_with_singletons(
    flagged: InvestigationTable,
) -> None:
    from traceome.workflows.evidence import review_comparisons

    table = _source_table(flagged, ("East 9", "West 3", "East 9", "West 3"))
    choice = EvidenceChoice(group="all", check="source_groups")
    note = (
        InvestigationSummaryOutput(summary=(choice,))
        .bind(table, {})
        .summary.note("investigation_agent", "c60621d1-c8dc-441b-95ae-e237b4f9ac15")
    )
    before = review_comparisons(table, note)
    assert before[0].value == note.text
    partial = review_comparisons(table, note, exclude={"R2", "R3"})
    assert partial[0].path == before[0].path and "Cited field 2" in partial[0].value
    assert all("R2" not in ref.value and "R3" not in ref.value for ref in partial)
    assert review_comparisons(table, note, exclude={r.target_id for r in table.rows}) == ()


def test_source_members_can_have_different_outcomes(flagged: InvestigationTable) -> None:
    table = _source_table(flagged, ("North", "North", "South", "South"))
    choice = EvidenceChoice(group="all", check="source_groups")
    text = compare_group(table, (), choice).reference.value
    first, second = text.split("«South»")
    assert "Low confidence 1 of 2 targets (R0)" in first and "1 of 2 targets (R1)" in first
    assert "R1" not in second and "R3" not in first


def test_source_text_is_literal_and_cannot_expand_a_second_pointer(
    flagged: InvestigationTable,
) -> None:
    table = flagged
    line = "Field 4    chr7    {item.depth}"
    citation = _cited(line)
    row = table.rows[0].validated_copy(update={"depth": 13, "citations": (citation,)})
    bound = bind_flag(row, "{item.evidence}", table)
    assert line in bound.text and "DP 13" in bound.text
    assert tuple(r.path for r in bound.references) == ("T-0007.evidence",)
    multiple = row.validated_copy(update={"citations": (citation, _cited(line, "another"))})
    assert source_line(multiple) is None
    assert "See the source lines" in bind_flag(multiple, "{item.evidence}", table).text


def test_large_source_group_reports_omitted_labels_and_keeps_every_member(
    flagged: InvestigationTable,
) -> None:
    table = _source_table(flagged, tuple(f"Field {i // 2}" for i in range(20)))
    comparison = compare_group(table, (), EvidenceChoice(group="all", check="source_groups"))
    assert len(comparison.members) == 10 and "4 additional groups" in comparison.reference.value
    assert {t for ids in comparison.members.values() for t in ids} == {
        r.target_id for r in table.rows
    }


def test_excluding_a_row_cannot_change_the_cited_field_or_invent_a_question(
    flagged: InvestigationTable,
) -> None:
    from traceome.workflows.evidence import review_comparisons

    table = _source_table(
        flagged, ("east\tplate-1", "west\tplate-1", "east\tplate-1", "\tplate-2"), separator="\t"
    )
    choice = EvidenceChoice(group="all", check="source_groups")
    note = (
        InvestigationSummaryOutput(summary=(choice,))
        .bind(table, {})
        .summary.note("investigation_agent", "c60621d1-c8dc-441b-95ae-e237b4f9ac15")
    )
    assert "Cited field 3" in note.text
    after = review_comparisons(table, note, exclude={"R3"})
    assert "Cited field 3" in after[0].value and "plate-1" in after[0].value
    assert "east" not in after[0].value and "plate-2" not in after[0].value
    assert all(
        "source_groups" not in r.path for r in review_comparisons(table, None, exclude={"R3"})
    )


def test_tabular_values_keep_internal_spaces_and_empty_cells(flagged: InvestigationTable) -> None:
    table = _source_table(flagged, ("east  coast", "west  coast", "east  coast"), separator="\t")
    choice = EvidenceChoice(group="all", check="source_groups")
    grouped = compare_group(table, (), choice)
    assert grouped.members == {"east  coast": ("R0", "R2"), "west  coast": ("R1",)}
    assert "Cited field 2" in grouped.reference.value


@pytest.mark.parametrize("changed", ["source", "claim", "column"])
def test_a_selection_cannot_move_to_equal_labels_in_another_field(
    flagged: InvestigationTable, changed: str
) -> None:
    from traceome.workflows.evidence import review_comparisons

    labels = ("east", "west", "east")
    table = _source_table(flagged, labels, separator="\t")
    choice = EvidenceChoice(group="all", check="source_groups")
    note = (
        InvestigationSummaryOutput(summary=(choice,))
        .bind(table, {})
        .summary.note("investigation_agent", "c60621d1-c8dc-441b-95ae-e237b4f9ac15")
    )
    if changed == "source":
        other = _source_table(flagged, labels, separator="\t", source="second paper")
    elif changed == "column":
        other = _source_table(flagged, tuple("batch\t" + label for label in labels), separator="\t")
    else:
        new = table.rows[0].validated_copy(update={"claim_id": "9" * 64})
        other = table.validated_copy(update={"rows": (new, *table.rows[1:])})
    assert compare_group(other, (), choice).members == compare_group(table, (), choice).members
    with pytest.raises(ValueError, match="recorded groups"):
        review_comparisons(other, note, exclude={"R2"})
