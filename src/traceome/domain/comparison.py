"""A researcher’s proposed test, the evidence it covered and what that evidence settles."""

from collections.abc import Sequence
from typing import Annotated, Literal, Self

from pydantic import Field, StrictBool, StrictInt, model_validator

from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Uuid,
)
from traceome.domain.observations import ObservationThresholds, ObservedTargetRow
from traceome.domain.steering import DisplayedClaim, ReviewItem

Nonnegative = Annotated[StrictInt, Field(ge=0)]
Minimum = Literal["reviewed", "off"] | Nonnegative
LimitTest = Literal["passes", "below"]
RecordTest = Literal["calls_alt", "lists_alt", "has_ad", "highest_depth", "highest_quality"]
Operation = Literal["only", "intersection", "difference", "union", "symmetric_difference"]
Verdict = Literal["supported", "contradicted", "insufficient"]
Metric = Literal["record", "DP", "GQ", "file_gt", "alt_list"]
Membership = Literal["matches", "unresolved", "outside"]


def active_minimum(value: Minimum, reviewed: int) -> int | None:
    if value == "reviewed":
        return reviewed
    return None if value == "off" else value


class LimitRule(StrictFrozenContract):
    """All active minima must be met. Being below any active minimum is the complement."""

    test: LimitTest
    minimum_depth: Minimum
    minimum_genotype_quality: Minimum

    @model_validator(mode="after")
    def _has_limit(self) -> Self:
        if self.minimum_depth == self.minimum_genotype_quality == "off":
            raise ValueError("Choose at least one active minimum")
        return self


class RecordRule(StrictFrozenContract):
    test: RecordTest


Rule = Annotated[LimitRule | RecordRule, Field(discriminator="test")]


class CountAssertion(StrictFrozenContract):
    measure: Literal["count"]
    relation: Literal["at_least", "below", "equal", "different"]
    number: Nonnegative


class MembershipAssertion(StrictFrozenContract):
    measure: Literal["membership"]
    target_id: OneLine
    expected: StrictBool


Assertion = Annotated[CountAssertion | MembershipAssertion, Field(discriminator="measure")]


class ComparisonPlan(StrictFrozenContract):
    """The wording and the executable proposition stay visible together for approval."""

    question: Annotated[OneLine, Field(max_length=600)]
    target_ids: Literal["all"] | NonEmptyTuple[OneLine]
    left: Rule
    operation: Operation
    right: Rule | None = None
    assertion: Assertion | None = None
    claims: JsonTuple[DisplayedClaim] = Field(default=(), exclude_if=lambda v: not v)

    @property
    def explicit_ids(self) -> tuple[str, ...]:
        if self.target_ids != "all":
            return self.target_ids
        return (
            (self.assertion.target_id,) if isinstance(self.assertion, MembershipAssertion) else ()
        )

    def select[T: ReviewItem | ObservedTargetRow](
        self, rows: Sequence[T], *, reassigned: frozenset[str] = frozenset()
    ) -> tuple[T, ...]:
        """Resolve one ordered population for review, expiry checks and calculation."""
        by_id = {row.target_id: row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError("A comparison needs unique target IDs")
        ids = self.scope(tuple(by_id))
        if (not self.claims and reassigned.intersection(self.explicit_ids)) or any(
            by_id[c.target_id].claim_id != c.claim_id or by_id[c.target_id].label != c.label
            for c in self.claims
        ):
            raise ValueError(
                "The item numbers changed. Reselect the current comparison claims with their target_id, claim_id and label."
            )
        return tuple(by_id[key] for key in ids)

    def bind(
        self, included: Sequence[ReviewItem], *, reassigned: frozenset[str] = frozenset()
    ) -> Self:
        """A display number can move to a different claim between drafts."""
        explicit = set(self.explicit_ids)
        selected = self.select(included, reassigned=reassigned)
        identities = tuple(row.identity for row in selected if row.target_id in explicit)
        return self.validated_copy(update={"claims": identities}) if identities else self

    def describe(self, target_id: str) -> str:
        return next((c.description for c in self.claims if c.target_id == target_id), target_id)

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if self.claims and tuple(c.target_id for c in self.claims) != self.explicit_ids:
            raise ValueError("The claims must identify each explicit target in order")
        if (self.operation == "only") != (self.right is None):
            raise ValueError("Only a two-set operation takes a second rule")
        if self.target_ids != "all":
            if len(set(self.target_ids)) != len(self.target_ids):
                raise ValueError("Select each comparison target once")
            if (
                isinstance(self.assertion, MembershipAssertion)
                and self.assertion.target_id not in self.target_ids
            ):
                raise ValueError("The asserted target must belong to the comparison")
        return self

    def scope(self, included: tuple[str, ...]) -> tuple[str, ...]:
        ids = included if self.target_ids == "all" else self.target_ids
        missing = set(ids).difference(included)
        if not ids or missing:
            raise ValueError(
                "Choose current, included target IDs for the comparison"
                + (f" · unavailable {', '.join(sorted(missing)[:20])}" if missing else "")
            )
        if isinstance(self.assertion, MembershipAssertion) and self.assertion.target_id not in ids:
            raise ValueError("The asserted target must be included in the report")
        return ids


class MissingEvidence(StrictFrozenContract):
    target_id: OneLine
    fields: NonEmptyTuple[Metric]


class ComparisonResult(StrictFrozenContract):
    """Unresolved candidates are neither established members nor established nonmembers."""

    target_ids: OneLineTuple = Field(min_length=1)
    matches: OneLineTuple
    unresolved: OneLineTuple
    outside: OneLineTuple
    unavailable: JsonTuple[MissingEvidence]
    possible_counts: NonEmptyTuple[Nonnegative]
    verdict: Verdict | None

    def groups(self) -> dict[Membership, tuple[str, ...]]:
        return {"matches": self.matches, "unresolved": self.unresolved, "outside": self.outside}

    def memberships(self) -> dict[str, Membership]:
        return {key: group for group, ids in self.groups().items() for key in ids}

    @model_validator(mode="after")
    def _accounts_for_scope(self) -> Self:
        partition = self.matches + self.unresolved + self.outside
        if len(set(self.target_ids)) != len(self.target_ids) or sorted(partition) != sorted(
            self.target_ids
        ):
            raise ValueError("Each scoped item belongs to exactly one result group")
        if (
            tuple(sorted(set(self.possible_counts))) != self.possible_counts
            or self.possible_counts[0] < len(self.matches)
            or self.possible_counts[-1] > len(self.matches) + len(self.unresolved)
        ):
            raise ValueError("Attainable counts must agree with the result groups")
        ids = {gap.target_id for gap in self.unavailable}
        if len(ids) != len(self.unavailable) or not ids.issubset(self.target_ids):
            raise ValueError("Missing fields must refer to unique targets in the comparison")
        return self


class ReviewedComparison(StrictFrozenContract):
    """A result expires when the approved inputs or their displayed identities change."""

    plan: ComparisonPlan
    request_event_id: Uuid
    decision_event_id: Uuid
    decided_by: OneLine
    scope_digest: Digest
    reviewed_minima: ObservationThresholds
    result: ComparisonResult | None

    @model_validator(mode="after")
    def _bound(self) -> Self:
        if self.result:
            if self.plan.scope(self.result.target_ids) != self.result.target_ids:
                raise ValueError("The result must cover the proposed scope in order")
            if (self.plan.assertion is None) != (self.result.verdict is None):
                raise ValueError("Only a stated assertion can have a verdict")
        return self
