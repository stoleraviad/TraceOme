"""Compare the saved sets with direct enumeration over small panels."""

from itertools import product
from typing import Literal

import pytest
from pydantic import ValidationError

from traceome.domain.comparison import (
    ComparisonPlan,
    ComparisonResult,
    CountAssertion,
    LimitRule,
    MembershipAssertion,
    Operation,
    RecordRule,
)
from traceome.domain.observations import InvestigationTable, ObservedTargetRow
from traceome.workflows.comparison import evaluate


def calculate(plan: ComparisonPlan, table: InvestigationTable) -> ComparisonResult:
    return evaluate(plan, table.rows, table.minima)


def panel(*values: tuple[int | None, int | None]) -> InvestigationTable:
    return InvestigationTable(
        support_rule="record-v2",
        run_id="r",
        target_list_id="t",
        reference_genome="ref",
        vcf_uri="file",
        minimum_depth=2,
        minimum_genotype_quality=2,
        window_flank_bases=0,
        rows=tuple(
            ObservedTargetRow(
                target_id=f"T-{i:04d}",
                claim_id=f"{i:064x}",
                label=f"item {i}",
                verdict="verified",
                status="low_confidence",
                contig="1",
                position=i,
                record_kind="exact_record",
                observed_ref="G",
                observed_alt="A,C",
                expected_ref="G",
                expected_alt="C",
                genotype="0/2",
                depth=dp,
                genotype_quality=gq,
            )
            for i, (dp, gq) in enumerate(values, 1)
        ),
    )


BELOW = LimitRule(test="below", minimum_depth="reviewed", minimum_genotype_quality="reviewed")
TOP = RecordRule(test="highest_depth")
COUNT = CountAssertion(measure="count", relation="at_least", number=2)


def test_a_bound_comparison_cannot_follow_a_number_to_another_claim() -> None:
    from traceome.domain.steering import DisplayedClaim

    table = panel((3, 1), (4, 2))
    first, second = table.rows
    plan = ComparisonPlan(
        question="Is the first item the deepest?",
        target_ids="all",
        left=TOP,
        operation="only",
        assertion=MembershipAssertion(
            measure="membership", target_id=first.target_id, expected=True
        ),
        claims=(
            DisplayedClaim(target_id=first.target_id, label=first.label, claim_id=first.claim_id),
        ),
    )
    assert calculate(plan, table).verdict == "contradicted"
    replacement = second.validated_copy(update={"target_id": first.target_id})
    with pytest.raises(ValueError, match="Reselect"):
        evaluate(plan, (replacement,), table.minima)
    with pytest.raises(ValueError, match="unique"):
        evaluate(plan, (replacement, first), table.minima)


def test_low_quality_does_not_erase_literal_call_or_undetermined_membership() -> None:
    table = panel((1, None), (None, 2), (2, 2))
    before = table.model_dump_json()
    plan = ComparisonPlan(
        question="Are at least two named calls below a reviewed minimum?",
        target_ids="all",
        left=RecordRule(test="calls_alt"),
        operation="intersection",
        right=BELOW,
        assertion=COUNT,
    )
    facts = calculate(plan, table)
    assert facts.matches == ("T-0001",)
    assert facts.unresolved == ("T-0002",)
    assert facts.outside == ("T-0003",)
    assert facts.possible_counts == (1, 2) and facts.verdict == "insufficient"
    assert [(gap.target_id, gap.fields) for gap in facts.unavailable] == [
        ("T-0001", ("GQ",)),
        ("T-0002", ("DP",)),
    ]
    assert table.model_dump_json() == before


def test_shared_missing_depth_cannot_meet_and_fail_the_same_minimum() -> None:
    plan = ComparisonPlan(
        question="Which sites pass and fail?",
        target_ids="all",
        left=BELOW,
        operation="intersection",
        right=BELOW.validated_copy(update={"test": "passes"}),
        assertion=COUNT,
    )
    result = calculate(plan, panel((None, None), (0, None)))
    assert result.possible_counts == (0,) and result.verdict == "contradicted"
    assert not result.unresolved


def test_membership_names_the_focal_item_and_preserves_order_and_ties() -> None:
    plan = ComparisonPlan(
        question="Does the second target tie for highest DP?",
        target_ids=("T-0002", "T-0001"),
        left=TOP,
        operation="only",
        assertion=MembershipAssertion(measure="membership", target_id="T-0002", expected=True),
    )
    result = calculate(plan, panel((2, 0), (2, None), (99, 99)))
    assert result.matches == plan.target_ids
    assert result.verdict == "supported" and not result.unavailable


def test_attainable_counts_are_not_a_continuous_interval_for_ranks() -> None:
    plan = ComparisonPlan(
        question="Exactly two highest?",
        target_ids="all",
        left=TOP,
        operation="only",
        assertion=CountAssertion(measure="count", relation="equal", number=2),
    )
    result = calculate(plan, panel((0, 0), (0, 0), (None, 0)))
    assert result.possible_counts == (1, 3)
    assert result.verdict == "contradicted"
    assert result.matches == ("T-0003",)
    assert result.unresolved == ("T-0001", "T-0002")


@pytest.mark.parametrize(
    "operation", ["intersection", "union", "difference", "symmetric_difference"]
)
@pytest.mark.parametrize(
    "right",
    [
        BELOW,
        RecordRule(test="highest_quality"),
        pytest.param(TOP, marks=pytest.mark.tail),
    ],
)
def test_tied_rank_and_missing_fields_agree_with_enumeration(
    operation: Operation,
    right: LimitRule | RecordRule,
) -> None:
    table = panel((None, 1), (2, None), (None, None))
    plan = ComparisonPlan(
        question="Compare the panels", target_ids="all", left=TOP, operation=operation, right=right
    )
    worlds: list[set[str]] = []
    for a, b, c, d in product(range(5), repeat=4):
        matrix = dict(zip(("T-0001", "T-0002", "T-0003"), ((a, 1), (2, b), (c, d)), strict=True))
        top_dp, top_gq = max(a, 2, c), max(1, b, d)
        left = {i for i, (dp, _) in matrix.items() if dp == top_dp}
        other = (
            {i for i, (dp, gq) in matrix.items() if dp < 2 or gq < 2}
            if right == BELOW
            else left
            if right == TOP
            else {i for i, (_, gq) in matrix.items() if gq == top_gq}
        )
        worlds.append(getattr(left, operation)(other))
    result = calculate(plan, table)
    assert set(result.matches) == set.intersection(*worlds)
    assert set(result.outside) == set(result.target_ids) - set.union(*worlds)
    assert set(result.possible_counts) == {len(w) for w in worlds}
    assert result.verdict is None


def test_blank_minima_and_unspecified_quantities_are_not_silently_supplied() -> None:
    for left in (
        {"test": "passes"},
        {"test": "passes", "minimum_depth": True, "minimum_genotype_quality": "off"},
        {"test": "below", "minimum_depth": "off", "minimum_genotype_quality": "off"},
        {"test": "calls_alt", "minimum_depth": 3},
    ):
        with pytest.raises(ValidationError):
            ComparisonPlan.model_validate(
                {"question": "Find a match", "target_ids": "all", "left": left, "operation": "only"}
            )
    with pytest.raises(ValidationError):
        CountAssertion.model_validate({"measure": "count", "relation": "at_least"})


def test_explicit_zero_keeps_a_nonnegative_missing_measurement_in_scope() -> None:
    plan = ComparisonPlan(
        question="DP at least zero?",
        target_ids="all",
        left=LimitRule(test="passes", minimum_depth=0, minimum_genotype_quality="off"),
        operation="only",
    )
    result = calculate(plan, panel((0, 0), (None, None)))
    assert result.matches == ("T-0001", "T-0002") and result.possible_counts == (2,)
    assert [(gap.target_id, gap.fields) for gap in result.unavailable] == [("T-0002", ("DP",))]


def test_ad_requires_a_measured_bin_and_retains_recorded_zero() -> None:
    table = panel((1, 1), (2, 2), (3, 3))
    rows = tuple(
        row.validated_copy(update={"allele_depths": ad})
        for row, ad in zip(table.rows, (None, (None, None, None), (None, 0, None)), strict=True)
    )
    plan = ComparisonPlan(
        question="Which rows provide allele depths?",
        target_ids="all",
        left=RecordRule(test="has_ad"),
        operation="only",
    )
    result = calculate(plan, table.validated_copy(update={"rows": rows}))
    assert result.matches == ("T-0003",) and result.outside == ("T-0001", "T-0002")


def test_two_targets_on_one_block_share_one_unknown_measurement() -> None:
    from traceome.domain.observations import RecordSpan

    table = panel((None, 5), (None, 5))
    rows = tuple(
        row.validated_copy(
            update={
                "record_span": RecordSpan(start=1, end=3, ref="G"),
                "record_kind": "reference_block",
                "block_end": 3,
                "observed_ref": "G" if row.position == 1 else None,
                "observed_alt": "<NON_REF>",
                "genotype": "0/0",
            }
        )
        for row in table.rows
    )
    plan = ComparisonPlan(
        question="Just one target below?",
        target_ids="all",
        left=BELOW,
        operation="only",
        assertion=CountAssertion(measure="count", relation="equal", number=1),
    )
    result = calculate(plan, table.validated_copy(update={"rows": rows}))
    assert result.possible_counts == (0, 2)
    assert result.unresolved == result.target_ids and result.verdict == "contradicted"


def test_duplicate_view_of_one_missing_allele_cannot_count_as_two_independent_calls() -> None:
    table = panel((12, 60), (12, 60))
    rows = tuple(
        row.validated_copy(update={"position": 7, "genotype": "./."}) for row in table.rows
    )
    plan = ComparisonPlan(
        question="Can exactly one claim match the same recorded call?",
        target_ids="all",
        left=RecordRule(test="calls_alt"),
        operation="only",
        assertion=CountAssertion(measure="count", relation="equal", number=1),
    )
    result = calculate(plan, table.validated_copy(update={"rows": rows}))
    assert result.possible_counts == (0, 2) and result.verdict == "contradicted"


@pytest.mark.parametrize(
    ("gt", "possible", "unmatched"),
    [
        ("0/.", (0, 1, 2), (1, 2, 3)),
        pytest.param(".|.", (0, 1, 2, 3), (0, 1, 2, 3), marks=pytest.mark.tail),
        pytest.param(None, (0, 1, 2, 3), (0, 1, 2, 3), marks=pytest.mark.tail),
    ],
)
def test_partial_gt_can_fill_only_its_recorded_slots(
    gt: str | None, possible: tuple[int, ...], unmatched: tuple[int, ...]
) -> None:
    table = panel((4, 4), (4, 4), (4, 4))
    rows = tuple(
        row.validated_copy(update={"position": 1, "genotype": gt, "expected_alt": alt})
        for row, alt in zip(table.rows, ("A", "C", "C"), strict=True)
    )
    shared = table.validated_copy(update={"rows": rows})
    plan = ComparisonPlan(
        question="Can all three target IDs match this call?",
        target_ids="all",
        left=RecordRule(test="calls_alt"),
        operation="only",
        assertion=CountAssertion(measure="count", relation="at_least", number=3),
    )
    result = calculate(plan, shared)
    assert result.possible_counts == possible
    assert result.unresolved == result.target_ids
    assert result.verdict == ("contradicted" if 3 not in possible else "insufficient")
    uncalled = plan.validated_copy(
        update={
            "left": RecordRule(test="lists_alt"),
            "operation": "difference",
            "right": plan.left,
        }
    )
    assert calculate(uncalled, shared).possible_counts == unmatched


def test_literal_gt_requires_an_alt_listed_at_the_same_exact_record() -> None:
    table = panel((3, 4))
    row = table.rows[0].validated_copy(update={"expected_alt": "T", "genotype": "0/."})
    plan = ComparisonPlan(
        question="Can this record name T in GT?",
        target_ids="all",
        left=RecordRule(test="calls_alt"),
        operation="only",
    )
    result = calculate(plan, table.validated_copy(update={"rows": (row,)}))
    assert result.outside == ("T-0001",) and result.possible_counts == (0,)
    assert result.unavailable[0].fields == ("file_gt",)


@pytest.mark.parametrize(
    "left", [TOP, LimitRule(test="passes", minimum_depth=0, minimum_genotype_quality="off")]
)
def test_missing_record_is_in_scope_but_never_supplies_a_measured_zero_or_a_maximum(
    left: RecordRule | LimitRule,
) -> None:
    table = panel((0, 2), (0, 2))
    absent = ObservedTargetRow(
        target_id="T-0003",
        claim_id="3" * 64,
        label="unknown",
        verdict="unresolvable",
        status=None,
        record_kind="none",
    )
    plan = ComparisonPlan(
        question="A match?",
        target_ids="all",
        left=left,
        operation="only",
        assertion=CountAssertion(measure="count", relation="equal", number=1),
    )
    single = calculate(plan, table.validated_copy(update={"rows": (absent,)}))
    assert single.unresolved == ("T-0003",) and single.verdict == "insufficient"
    assert single.possible_counts == (0, 1) and "record" in single.unavailable[0].fields
    mixed = calculate(plan, table.validated_copy(update={"rows": (*table.rows, absent)}))
    assert mixed.matches == ("T-0001", "T-0002") and mixed.unresolved == ("T-0003",)
    assert mixed.possible_counts == (2, 3)


@pytest.mark.parametrize(
    ("left", "operation", "right", "possible"),
    [
        (RecordRule(test="has_ad"), "intersection", BELOW, False),
        (BELOW, "intersection", BELOW.validated_copy(update={"test": "passes"}), False),
        (TOP, "difference", TOP, False),
        (RecordRule(test="calls_alt"), "difference", RecordRule(test="lists_alt"), False),
        (RecordRule(test="calls_alt"), "symmetric_difference", RecordRule(test="calls_alt"), False),
        (BELOW, "union", BELOW.validated_copy(update={"test": "passes"}), True),
        (RecordRule(test="lists_alt"), "difference", RecordRule(test="calls_alt"), True),
    ],
)
def test_no_record_preserves_both_predicates_and_their_relationship(
    left: RecordRule | LimitRule,
    operation: Operation,
    right: RecordRule | LimitRule,
    possible: bool,
) -> None:
    unknown = ObservedTargetRow(
        target_id="T-0003",
        claim_id="3" * 64,
        label="unplaced",
        verdict="stated",
        status=None,
        record_kind="none",
    )
    table = panel((0, 1), (12, 39))
    plan = ComparisonPlan(
        question="Can any target match both constraints?",
        target_ids="all",
        left=left,
        operation=operation,
        right=right,
        assertion=CountAssertion(measure="count", relation="at_least", number=1),
    )
    single = evaluate(plan, (unknown,), table.minima)
    assert single.unavailable[0].fields == ("record",)
    assert single.possible_counts == ((0, 1) if possible else (0,))
    assert single.verdict == ("insufficient" if possible else "contradicted")
    mixed = evaluate(plan, (*table.rows, unknown), table.minima)
    assert (unknown.target_id in mixed.unresolved) is possible
    assert (unknown.target_id in mixed.outside) is not possible
    if not possible:
        assert mixed.possible_counts == (0,) and mixed.verdict == "contradicted"


@pytest.mark.parametrize(
    ("depth", "test", "ties"),
    [(20, "below", False), (0, "passes", False), (10, "passes", True), (0, "below", True)],
)
def test_missing_record_can_only_tie_a_file_maximum_when_the_same_depth_passes_the_rule(
    depth: int, test: Literal["below", "passes"], ties: bool
) -> None:
    from traceome.workflows.comparison_text import missing_lines

    table = panel((depth, 1))
    unknown = ObservedTargetRow(
        target_id="T-0002",
        claim_id="2" * 64,
        label="no record",
        verdict="verified",
        contig="1",
        position=2,
        status="no_coverage",
        record_kind="none",
    )
    plan = ComparisonPlan(
        question="Highest depth with a limit?",
        target_ids="all",
        left=TOP,
        operation="intersection",
        right=LimitRule(test=test, minimum_depth=10, minimum_genotype_quality="off"),
    )
    assert evaluate(plan, (unknown,), table.minima).unresolved == ("T-0002",)
    result = evaluate(plan, (unknown, *table.rows), table.minima)
    if ties:
        assert result.possible_counts == (1, 2) and result.unresolved == ("T-0002",)
    else:
        assert result.possible_counts == (0,) and result.outside == result.target_ids
    assert any("file maximum" in note for _, note in missing_lines(result, plan))


@pytest.mark.parametrize("quality", [False, True])
@pytest.mark.parametrize(
    ("known", "minimum"), [(0, 100), (21, 100), (100, 100), (101, 100), (0, 0)]
)
def test_missing_target_can_pass_a_limit_without_tying_or_setting_the_file_maximum(
    quality: bool, known: int, minimum: int
) -> None:
    table = panel((known, known))
    absent = ObservedTargetRow(
        target_id="T-0002",
        claim_id="2" * 64,
        label="Unplaced",
        verdict="unresolvable",
        record_kind="none",
        status=None,
    )
    passes = LimitRule(
        test="passes",
        minimum_depth="off" if quality else minimum,
        minimum_genotype_quality=minimum if quality else "off",
    )
    top = RecordRule(test="highest_quality") if quality else TOP

    def result(operation: Operation) -> ComparisonResult:
        plan = ComparisonPlan(
            question="Which targets pass the limit and how do they rank?",
            target_ids="all",
            left=passes,
            operation=operation,
            right=None if operation == "only" else top,
            assertion=CountAssertion(measure="count", relation="at_least", number=1),
        )
        mixed = evaluate(plan, (*table.rows, absent), table.minima)
        reversed_order = evaluate(plan, (absent, *table.rows), table.minima)
        assert mixed.possible_counts == reversed_order.possible_counts
        assert mixed.verdict == reversed_order.verdict
        empty = evaluate(plan, (absent,), table.minima)
        assert empty.unresolved == (absent.target_id,) and empty.verdict == "insufficient"
        return mixed

    assert result("only").unresolved == (absent.target_id,)
    overlap = result("intersection")
    assert overlap.possible_counts == ((1, 2) if known >= minimum else (0,))
    assert result("union").possible_counts == (1, 2)
    rest = result("difference")
    assert rest.unresolved == (absent.target_id,)
    assert rest.possible_counts == (0, 1) and rest.verdict == "insufficient"
    assert result("symmetric_difference").possible_counts == (
        (0, 1) if known >= minimum else (1, 2)
    )


@pytest.mark.parametrize("gt", ["0/.", "0|.", None])
@pytest.mark.parametrize("explicit_end", [True, False])
def test_shared_anchor_and_overlap_constrain_the_same_gt_slots_and_missing_dp_in_either_order(
    gt: str | None, explicit_end: bool
) -> None:
    from traceome.domain.observations import RecordSpan

    table = panel((None, 62), (None, 62))
    span = RecordSpan(start=1, end=2, ref="GA")
    first, second = table.rows
    record = {"genotype": gt, "observed_alt": "G", "record_span": span}
    anchor = first.validated_copy(
        update={
            **record,
            "observed_ref": "GA",
            "expected_ref": "GA",
            "expected_alt": "G",
            "record_span": span if explicit_end else None,
        }
    )
    overlap = second.validated_copy(
        update={
            **record,
            "observed_ref": None,
            "expected_ref": "A",
            "record_kind": "overlap",
            "allele_concordance": "overlap",
            "status": "different_allele_or_anomaly",
        }
    )
    called = RecordRule(test="calls_alt")
    for left, right, expected in [
        (called, None, (0, 1, 2)),
        (RecordRule(test="lists_alt"), called, (0, 1, 2)),
        (BELOW, None, (0, 2)),
    ]:
        for rows in ((anchor, overlap), (overlap, anchor)):
            plan = ComparisonPlan(
                question="Any matches?",
                target_ids="all",
                left=left,
                operation="difference" if right else "only",
                right=right,
                assertion=COUNT,
            )
            result = calculate(plan, table.validated_copy(update={"rows": rows}))
            assert result.possible_counts == expected and result.verdict == "insufficient"
            assert result.unresolved == result.target_ids
