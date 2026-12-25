"""The same proposed test, saved facts and qualified conclusion on every report surface."""

from traceome.domain.comparison import (
    ComparisonPlan,
    ComparisonResult,
    CountAssertion,
    LimitRule,
    LimitTest,
    Metric,
    Minimum,
    Operation,
    RecordTest,
    ReviewedComparison,
    Rule,
    active_minimum,
)
from traceome.domain.observations import ObservationThresholds
from traceome.domain.publication import finding_label

RULE_LABELS: dict[LimitTest | RecordTest, str] = {
    "calls_alt": "file GT includes the requested ALT",
    "lists_alt": "file record lists the requested ALT",
    "has_ad": "at least one AD bin was recorded",
    "passes": "meets every active minimum",
    "below": "below any active minimum",
    "highest_depth": "highest DP on file records including ties",
    "highest_quality": "highest GQ on file records including ties",
}
OPERATION_LABELS: dict[Operation, str] = {
    "only": "First rule only",
    "intersection": "Both rules",
    "difference": "First but not second",
    "union": "Either or both",
    "symmetric_difference": "Exactly one rule",
}


def _minimum(metric: str, value: Minimum, reviewed: int) -> str:
    limit = active_minimum(value, reviewed)
    if limit is None:
        return f"{metric} off"
    return f"{metric} {limit}" + (" (reviewed)" if value == "reviewed" else "")


def _rule(rule: Rule, thresholds: ObservationThresholds) -> str:
    if isinstance(rule, LimitRule):
        depth = _minimum("DP", rule.minimum_depth, thresholds.minimum_depth)
        quality = _minimum("GQ", rule.minimum_genotype_quality, thresholds.minimum_genotype_quality)
        return f"{RULE_LABELS[rule.test]} [{depth}, {quality}]"
    return RULE_LABELS[rule.test]


def rule_text(plan: ComparisonPlan, thresholds: ObservationThresholds) -> str:
    left = _rule(plan.left, thresholds)
    if plan.right is None:
        return left
    join = {
        "intersection": "AND",
        "union": "OR",
        "difference": "AND NOT",
        "symmetric_difference": "XOR",
    }
    return f"({left}) {join[plan.operation]} ({_rule(plan.right, thresholds)})"


def assertion_text(plan: ComparisonPlan) -> str:
    assertion = plan.assertion
    if assertion is None:
        return "Facts only"
    if isinstance(assertion, CountAssertion):
        relation = {"at_least": "≥", "below": "<", "equal": "=", "different": "≠"}
        return f"Match count {relation[assertion.relation]} {assertion.number}"
    return f"{plan.describe(assertion.target_id)} {'matches' if assertion.expected else 'does not match'}"


def count_text(values: tuple[int, ...]) -> str:
    groups: list[str] = []
    start = end = values[0]
    for n in values[1:]:
        if n != end + 1:
            groups.append(str(start) if start == end else f"{start}–{end}")
            start = n
        end = n
    groups.append(str(start) if start == end else f"{start}–{end}")
    return ", ".join(groups)


_MISSING: dict[Metric, str] = {
    "record": "No file record for this target",
    "DP": "No DP recorded",
    "GQ": "No GQ recorded",
    "file_gt": "GT cannot establish the requested ALT",
    "alt_list": "File ALT list cannot establish the requested allele",
}


def _assertion_check(plan: ComparisonPlan, result: ComparisonResult) -> str:
    assertion = plan.assertion
    assert assertion is not None
    verdict = result.verdict
    assert verdict is not None
    if isinstance(assertion, CountAssertion):
        reason = {
            "supported": "Every possible count satisfies the assertion.",
            "contradicted": "No possible count satisfies the assertion.",
            "insufficient": "Some possible counts satisfy the assertion and others do not.",
        }[verdict]
    else:
        group = result.memberships()[assertion.target_id]
        reason = f"{plan.describe(assertion.target_id)} · {finding_label(group)}"
    return f"{verdict.capitalize()}. {reason}"


def missing_lines(
    result: ComparisonResult, plan: ComparisonPlan, *, compact: bool = False
) -> tuple[tuple[str, str], ...]:
    """Describe missing fields under the same rules for a saved or temporary calculation."""
    lines: list[tuple[str, str]] = []
    for field, message in _MISSING.items():
        ids = [gap.target_id for gap in result.unavailable if field in gap.fields]
        if ids:
            summary = (
                f"{len(ids)} {'target' if len(ids) == 1 else 'targets'}"
                if compact
                else ", ".join(ids)
            )
            lines.append((message, summary))
    if any("record" in gap.fields for gap in result.unavailable) and any(
        rule and rule.test in {"highest_depth", "highest_quality"}
        for rule in (plan.left, plan.right)
    ):
        lines.append(
            (
                "Rank limits",
                "A missing record cannot set a file maximum. A possible tie must satisfy the rule at that value. A higher hypothetical value can pass a cutoff without tying.",
            )
        )
    if any(metric in ("DP", "GQ") for gap in result.unavailable for metric in gap.fields):
        lines.append(
            (
                "Missing values",
                "Counts allow possible nonnegative values for missing fields on recorded rows.",
            )
        )
    return tuple(lines)


def comparison_lines(
    comparison: ReviewedComparison,
    *,
    compact: bool = False,
    include_decision_id: bool = True,
) -> tuple[tuple[str, str], ...]:
    plan, result = comparison.plan, comparison.result
    if plan.target_ids == "all":
        scope = "All included targets"
        if result:
            scope += f" ({len(result.target_ids)})"
    else:
        labels = (c.description for c in plan.claims) if plan.claims else plan.target_ids
        scope = f"Selected targets ({len(plan.target_ids)}) · " + ", ".join(labels)
    lines = [
        ("Question", plan.question),
        ("Scope", scope),
        ("Rule", rule_text(plan, comparison.reviewed_minima)),
        ("Assertion", assertion_text(plan)),
    ]
    if result is None:
        lines.append(
            (
                "Expired",
                "The evidence or selection changed. A new comparison requires a new decision.",
            )
        )
    else:
        lines.append(("Possible match counts", count_text(result.possible_counts)))
        if not compact:
            lines.extend(
                (f"{finding_label(group)} ({len(items)})", ", ".join(items) or "None")
                for group, items in result.groups().items()
            )
        lines.extend(missing_lines(result, plan, compact=compact))
        if plan.assertion:
            lines.append(("Assertion check", _assertion_check(plan, result)))
    proposer = comparison.decided_by
    if include_decision_id:
        proposer += f" · decision {comparison.decision_event_id}"
    lines.append(("Proposed by", proposer))
    return tuple(lines)


def comparison_highlight(comparison: ReviewedComparison) -> str:
    """The selectable statement contains no unverified wording from the submitted question."""
    result = comparison.result
    if not result:
        raise ValueError("A comparison needs current evidence before it can be highlighted")
    plan = comparison.plan
    scope = "All included targets" if plan.target_ids == "all" else "Selected targets"
    parts = [
        f"{scope} ({len(result.target_ids)})",
        rule_text(plan, comparison.reviewed_minima),
        f"Definite matches {len(result.matches)} · unresolved {len(result.unresolved)}",
        f"Possible match counts {count_text(result.possible_counts)}",
    ]
    if result.verdict:
        parts.extend([assertion_text(plan), result.verdict])
    return " · ".join(parts)
