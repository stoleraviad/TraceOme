"""Exact membership and count evidence for two predicates on a reviewed sample."""

import operator
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product

from traceome.domain.comparison import (
    Assertion,
    ComparisonPlan,
    ComparisonResult,
    LimitRule,
    MembershipAssertion,
    Metric,
    MissingEvidence,
    Operation,
    RecordRule,
    Rule,
    Verdict,
    active_minimum,
)
from traceome.domain.observations import ObservationThresholds, measurement_state
from traceome.workflows.evidence import (
    CalledGenotype,
    Row,
    expected_alt_listed,
    genotype_alleles,
    recorded_genotype,
    unidentified_slots,
)


@dataclass(frozen=True)
class _Limits:
    below: bool
    depth: int | None
    quality: int | None

    def match(self, depth: int, quality: int) -> bool:
        passed = all(
            measurement_state(value, minimum) == "meets_limit"
            for value, minimum in ((depth, self.depth), (quality, self.quality))
            if minimum is not None
        )
        return passed != self.below


def _resolve(rule: Rule, thresholds: ObservationThresholds) -> _Limits | RecordRule:
    if isinstance(rule, LimitRule):
        return _Limits(
            rule.test == "below",
            active_minimum(rule.minimum_depth, thresholds.minimum_depth),
            active_minimum(rule.minimum_genotype_quality, thresholds.minimum_genotype_quality),
        )
    return rule


@dataclass(frozen=True)
class _Axis:
    """Only a cutoff or a tie for maximum can change a numeric predicate."""

    minima: frozenset[int]
    rank: bool

    def maxima(self, values: Sequence[int | None]) -> tuple[int | None, ...]:
        if not self.rank:
            return (None,)
        known = max((x for x in values if x is not None), default=0)
        if values and None not in values:
            return (known,)
        pivots = {known, *self.minima}
        return tuple(sorted({n for x in pivots for n in (x, x + 1) if n >= known}))

    def values(self, value: int | None, maximum: int | None, *, recorded: bool) -> tuple[int, ...]:
        """The file maximum bounds missing fields on its records. Absent targets can miss a tie on either side."""
        if value is not None:
            return (value,)
        pivots = {0, *self.minima}
        if maximum is None:
            return tuple(pivots)
        if not recorded:
            return tuple(pivots | {maximum, maximum + 1})
        return tuple(x for x in pivots | {maximum} if x <= maximum)


@dataclass(frozen=True)
class _Record:
    row: Row
    genotype: CalledGenotype
    listed: bool | None

    @property
    def requested_allele(self) -> tuple[int | None, str, str]:
        return (
            self.row.position,
            (self.row.expected_ref or "").upper(),
            (self.row.expected_alt or self.row.target_id).upper(),
        )

    def missing(self, used: set[Metric]) -> tuple[Metric, ...]:
        if self.row.record_kind == "none":
            return ("record",)
        fields: dict[Metric, object] = {
            "DP": self.row.depth,
            "GQ": self.row.genotype_quality,
            "file_gt": self.genotype.includes_expected,
            "alt_list": self.listed,
        }
        return tuple(k for k, v in fields.items() if k in used and v is None)

    def calls(self) -> Iterable[tuple[bool, bool]]:
        """A named allele in this file GT must also appear in this record's ALT list."""
        called = self.genotype.includes_expected
        calls = (False, True) if called is None else (called,)
        lists = (False, True) if self.listed is None else (self.listed,)
        for present, listed in product(calls, lists):
            if not present or listed:
                yield present, listed


@dataclass(frozen=True)
class _Values:
    depth: int
    quality: int
    highest_depth: bool
    highest_quality: bool
    called: bool
    listed: bool
    has_ad: bool

    def matches(self, rule: _Limits | RecordRule) -> bool:
        if isinstance(rule, _Limits):
            return rule.match(self.depth, self.quality)
        match rule.test:
            case "calls_alt":
                return self.called
            case "lists_alt":
                return self.listed
            case "has_ad":
                return self.has_ad
            case "highest_depth":
                return self.highest_depth
            case "highest_quality":
                return self.highest_quality


def _combine(left: bool, operation: Operation, right: bool) -> bool:
    match operation:
        case "only":
            return left
        case "intersection":
            return left and right
        case "union":
            return left or right
        case "difference":
            return left and not right
        case "symmetric_difference":
            return left != right


def _verdict(
    assertion: Assertion | None,
    counts: tuple[int, ...],
    matches: tuple[str, ...],
    outside: tuple[str, ...],
) -> Verdict | None:
    if assertion is None:
        return None
    if isinstance(assertion, MembershipAssertion):
        if assertion.target_id not in matches and assertion.target_id not in outside:
            return "insufficient"
        supported = (assertion.target_id in matches) == assertion.expected
    else:
        compare = {
            "at_least": operator.ge,
            "below": operator.lt,
            "equal": operator.eq,
            "different": operator.ne,
        }
        answers = {compare[assertion.relation](n, assertion.number) for n in counts}
        if len(answers) != 1:
            return "insufficient"
        supported = answers.pop()
    return "supported" if supported else "contradicted"


@dataclass(frozen=True)
class _Variable:
    """One unresolved allele can affect several targets on the same record."""

    targets: int
    consumes_slot_when: bool | None


@dataclass(frozen=True)
class _Outcomes:
    """Bit i records membership of target i, or feasibility of count i."""

    certain: int = 0
    possible: int = 0
    counts: int = 1

    def alternatives(self, other: "_Outcomes | None") -> "_Outcomes":
        if other is None:
            return self
        return _Outcomes(
            self.certain & other.certain, self.possible | other.possible, self.counts | other.counts
        )

    def extend(self, certain: int, optional: Sequence[_Variable], slots: int) -> "_Outcomes":
        """Keep counts by number of filled GT slots until this record is complete."""
        counts = {0: self.counts << certain.bit_count()}
        possible = self.possible | certain
        for allele in optional:
            following: dict[int, int] = defaultdict(int)
            for used, previous in counts.items():
                for match in (False, True):
                    cost = int(allele.consumes_slot_when is match)
                    if used + cost <= slots:
                        size = allele.targets.bit_count() if match else 0
                        following[used + cost] |= previous << size
            counts = following
            possible |= allele.targets
        combined = 0
        for attainable in counts.values():
            combined |= attainable
        return _Outcomes(self.certain | certain, possible, combined)


type _RecordGroup = tuple[tuple[int, _Record], ...]


def _same_record(records: Sequence[_Record]) -> tuple[_RecordGroup, ...]:
    """Share measurements per file record and a single GT decision per requested allele."""
    groups: dict[object, dict[tuple[int | None, str, str], tuple[int, _Record]]] = defaultdict(dict)
    for i, record in enumerate(records):
        row = record.row
        key: object = row.target_id
        if (span := row.source_span) and row.contig:
            key = (
                row.contig,
                span,
                row.observed_alt,
                row.genotype,
                row.depth,
                row.genotype_quality,
                row.allele_depths,
                row.min_dp,
            )
        group = groups[key]
        allele = record.requested_allele
        prior = group[allele][0] if allele in group else 0
        group[allele] = prior | (1 << i), record
    return tuple(tuple(group.values()) for group in groups.values())


@dataclass(frozen=True)
class _Selection:
    left: _Limits | RecordRule
    operation: Operation
    right: _Limits | RecordRule | None
    depth: _Axis
    quality: _Axis
    used: set[Metric]

    @classmethod
    def resolve(cls, plan: ComparisonPlan, thresholds: ObservationThresholds) -> "_Selection":
        left = _resolve(plan.left, thresholds)
        right = _resolve(plan.right, thresholds) if plan.right else None
        limits = [rule for rule in (left, right) if isinstance(rule, _Limits)]
        tests = {rule.test for rule in (left, right) if isinstance(rule, RecordRule)}
        depth = _Axis(
            frozenset(t.depth for t in limits if t.depth is not None), "highest_depth" in tests
        )
        quality = _Axis(
            frozenset(t.quality for t in limits if t.quality is not None),
            "highest_quality" in tests,
        )
        used: set[Metric] = set()
        if depth.rank or depth.minima:
            used.add("DP")
        if quality.rank or quality.minima:
            used.add("GQ")
        if "calls_alt" in tests:
            used.add("file_gt")
        if "lists_alt" in tests:
            used.add("alt_list")
        return cls(left, plan.operation, right, depth, quality, used)

    def _membership(self, values: _Values) -> bool:
        return _combine(
            values.matches(self.left),
            self.operation,
            self.right is not None and values.matches(self.right),
        )

    def _choices(
        self,
        group: _RecordGroup,
        max_dp: int | None,
        max_gq: int | None,
    ) -> Iterable[tuple[int, int, tuple[_Variable, ...]]]:
        row = group[0][1].row
        recorded = row.record_kind != "none"
        for dp, gq in product(
            self.depth.values(row.depth, max_dp, recorded=recorded),
            self.quality.values(row.genotype_quality, max_gq, recorded=recorded),
        ):
            top_dp, top_gq = dp == max_dp, gq == max_gq
            certain = 0
            optional: list[_Variable] = []
            for targets, record in group:
                choices = {
                    (
                        called,
                        self._membership(
                            _Values(
                                dp,
                                gq,
                                top_dp,
                                top_gq,
                                called,
                                listed,
                                record.row.has_allele_depths,
                            )
                        ),
                    )
                    for called, listed in record.calls()
                }
                hits = {hit for _, hit in choices}
                if not recorded:
                    hits.add(False)
                if hits == {True}:
                    certain |= targets
                elif len(hits) == 2:
                    consumes_slot_when = None
                    if record.listed and unidentified_slots(record.genotype.alleles):
                        consumes_slot_when = (True, True) in choices
                    optional.append(_Variable(targets, consumes_slot_when))
            reached = int(top_dp) + 2 * int(top_gq) if recorded else 0
            yield reached, certain, tuple(optional)

    def possibilities(self, records: Sequence[_Record]) -> _Outcomes:
        """Only file records establish maxima. Missing targets can join feasible sets conditionally."""
        groups = _same_record(records)
        rows = [group[0][1].row for group in groups]
        sources = [row for row in rows if row.record_kind != "none"]
        maxima = product(
            self.depth.maxima([row.depth for row in sources]),
            self.quality.maxima([row.genotype_quality for row in sources]),
        )
        required = int(self.depth.rank) + 2 * int(self.quality.rank) if sources else 0
        result = None
        for top_dp, top_gq in maxima:
            states = {0: _Outcomes()}
            for group, row in zip(groups, rows, strict=True):
                span = row.source_span
                slots = unidentified_slots(
                    genotype_alleles(
                        row.genotype, span.ref if span else row.observed_ref, row.observed_alt
                    )
                )
                following: dict[int, _Outcomes] = {}
                for reached, certain, optional in self._choices(group, top_dp, top_gq):
                    for previous, counts in states.items():
                        mask = previous | reached
                        extended = counts.extend(certain, optional, slots)
                        following[mask] = extended.alternatives(following.get(mask))
                states = following
            if required in states:
                result = states[required].alternatives(result)
        assert result is not None
        return result


def evaluate(
    plan: ComparisonPlan, rows: Sequence[Row], thresholds: ObservationThresholds
) -> ComparisonResult:
    """Evaluate a question against every supplied row, independent of any preview page."""
    selected = plan.select(rows)
    ids = tuple(row.target_id for row in selected)
    selection = _Selection.resolve(plan, thresholds)
    records = tuple(
        _Record(row, recorded_genotype(row), expected_alt_listed(row)) for row in selected
    )
    outcomes = selection.possibilities(records)

    def members(bits: int) -> tuple[str, ...]:
        return tuple(key for i, key in enumerate(ids) if bits & (1 << i))

    matches = members(outcomes.certain)
    outside = members(~outcomes.possible)
    counts = tuple(i for i in range(len(ids) + 1) if outcomes.counts & (1 << i))
    return ComparisonResult(
        target_ids=ids,
        matches=matches,
        outside=outside,
        unresolved=members(outcomes.possible ^ outcomes.certain),
        possible_counts=counts,
        unavailable=tuple(
            MissingEvidence(target_id=record.row.target_id, fields=missing)
            for record in records
            if (missing := record.missing(selection.used))
        ),
        verdict=_verdict(plan.assertion, counts, matches, outside),
    )
