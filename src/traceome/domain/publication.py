"""The document boundary, publication events and read-only selections from that edition."""

from collections import Counter
from collections.abc import Mapping
from typing import Annotated, Literal, Self, get_args

from pydantic import Field, StrictInt, model_validator

from traceome.domain.comparison import Membership, ReviewedComparison
from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.events import EventPointer, UtcTimestamp
from traceome.domain.observations import MeasurementState
from traceome.domain.report import ReportEntryFact, ReportThresholds
from traceome.domain.vocab import FLAGGED_SECTION, ClaimVerdict, RowKey, RunMode, TargetSource


class ReportEvent(StrictFrozenContract):
    seq: StrictInt = Field(ge=1)
    event: EventPointer
    occurred_at: UtcTimestamp


class ReportBoundary(StrictFrozenContract):
    appendix: ReportEvent
    frozen: ReportEvent

    @model_validator(mode="after")
    def _adjacent(self) -> Self:
        if self.appendix.seq + 1 != self.frozen.seq:
            raise ValueError("The appendix must end just before the document was frozen")
        return self


class PublicationPath(StrictFrozenContract):
    boundary: ReportBoundary
    choice: ReportEvent
    review: ReportEvent
    approval: ReportEvent
    approved_by: OneLine
    note: Text | None
    facts: ReportEvent
    explanation: ReportEvent | None
    explanation_skipped: Text | None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if (self.explanation is None) != (self.explanation_skipped is not None):
            raise ValueError("A publication needs an explanation or a reason it was omitted")
        records = [
            self.boundary.appendix,
            self.boundary.frozen,
            self.choice,
            self.review,
            self.approval,
            self.facts,
        ]
        if self.explanation:
            records.append(self.explanation)
        positions = [r.seq for r in records]
        if positions != sorted(set(positions)) or len(
            {r.event.source_event_id for r in records}
        ) != len(records):
            raise ValueError("Report publication events must be distinct and ordered")
        return self


FindingAxis = Literal[
    "outcome", "target", "origin", "identity", "flag", "depth", "quality", "comparison"
]
FINDING_AXES: tuple[FindingAxis, ...] = get_args(FindingAxis)
TargetDescription = Literal["allele", "position", "partial", "gene", "other"]
ReviewFlag = Literal["flagged", "unflagged"]

AXIS_LABELS: Mapping[FindingAxis, str] = {
    "outcome": "Outcome",
    "target": "Target description",
    "origin": "Origin",
    "identity": "Identity check",
    "flag": "Review flag",
    "depth": "Depth",
    "quality": "Genotype quality",
    "comparison": "Comparison",
}

_FINDING_LABELS: Mapping[str, str] = {
    "allele": "Allele specified",
    "position": "Position only",
    "partial": "Partial allele description",
    "gene": "Gene or change",
    "other": "Other target",
    "user_request": "Researcher",
    "paper_discovered": "Paper",
    "database_resolved": "Database",
    "verified": "Identity verified",
    "stated": "Stated only",
    "flagged": "Flagged for review",
    "unflagged": "No review flag",
    "no_coverage": "No usable call",
    "below_limit": "Below limit",
    "matches": "Matches",
    "unresolved": "Unresolved",
    "outside": "Does not match",
    "not_compared": "Not compared",
    "meets_limit": "Meets limit",
    "not_recorded": "No measurement",
}


def finding_label(value: str) -> str:
    """The same display words for search, groups, filters and individual findings."""
    return _FINDING_LABELS.get(value, value.replace("_", " ").capitalize())


class FindingFilters(StrictFrozenContract):
    """One exact choice per axis. A change of grouping preserves all choices."""

    group_by: FindingAxis = "outcome"
    outcome: RowKey | None = None
    target: TargetDescription | None = None
    origin: TargetSource | None = None
    identity: ClaimVerdict | None = None
    flag: ReviewFlag | None = None
    depth: MeasurementState | None = None
    quality: MeasurementState | None = None
    comparison: Membership | Literal["not_compared"] | None = None
    claim_id: Digest | None = None

    def choices(self) -> dict[FindingAxis, str | None]:
        return {
            "outcome": self.outcome,
            "target": self.target,
            "origin": self.origin,
            "identity": self.identity,
            "flag": self.flag,
            "depth": self.depth,
            "quality": self.quality,
            "comparison": self.comparison,
        }


class FindingDescription(StrictFrozenContract):
    """The original claim supplies these facts, even if a later lookup resolved an allele."""

    claim_id: Digest
    target: TargetDescription
    origin: TargetSource
    comparison: Membership | None = Field(default=None, exclude_if=lambda value: value is None)

    def dimensions(
        self, entry: ReportEntryFact, thresholds: ReportThresholds
    ) -> dict[FindingAxis, str]:
        if self.claim_id != entry.claim_id:
            raise ValueError("Finding description belongs to another claim")
        depth, quality = thresholds.checks(entry)
        return {
            "outcome": entry.status,
            "target": self.target,
            "origin": self.origin,
            "identity": entry.verdict,
            "comparison": self.comparison or "not_compared",
            "flag": "flagged" if entry.section == FLAGGED_SECTION else "unflagged",
            "depth": depth.state,
            "quality": quality.state,
        }


class FindingGroup(StrictFrozenContract):
    value: OneLine
    label: OneLine
    count: StrictInt = Field(ge=0)


class FindingContext(StrictFrozenContract):
    mode: RunMode
    sample_id: OneLine
    research_question: Text
    reference_genome: OneLine
    thresholds: ReportThresholds
    cited_items: StrictInt = Field(ge=0)
    replacements: StrictInt = Field(ge=0)
    finding_summaries: OneLineTuple
    comparisons: OneLineTuple = ()
    comparison: ReviewedComparison | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    file_sample: OneLine | None = Field(default=None, exclude_if=lambda value: value is None)
    removed: StrictInt = Field(ge=0)
    excluded: StrictInt = Field(ge=0)


PageOffset = Annotated[int, Field(ge=0)]
PageLimit = Annotated[int, Field(ge=1, le=100)]
PageSearch = Annotated[str, Field(max_length=256)]


class ReportEntryQuery(StrictFrozenContract):
    anchor_id: Uuid
    offset: PageOffset = 0
    limit: PageLimit = 25
    search: PageSearch = ""
    filters: FindingFilters = FindingFilters()


class ReportEntryPage(ReportEntryQuery):
    """A slice of the verified complete entries. The anchor is the review or publication on screen."""

    run_id: Uuid
    report_id: Uuid
    scope: Literal["review", "published"]
    frozen: ReportEvent
    basis_digest: Digest
    entries_digest: Digest
    context: FindingContext
    groups: JsonTuple[FindingGroup]
    """Counts after text search and other filters, before this axis's selection and paging."""
    descriptions: JsonTuple[FindingDescription]
    total: StrictInt = Field(ge=0)
    matched: StrictInt = Field(ge=0)
    next_offset: StrictInt | None
    entries: JsonTuple[ReportEntryFact]

    def _group_counts(self) -> dict[str, int]:
        axis = self.filters.group_by
        choices = self.filters.choices()
        selected = choices.pop(axis)
        counts: dict[str, int] = {}
        for group in self.groups:
            FindingFilters.model_validate({axis: group.value})
            if group.label != finding_label(group.value) or (
                group.count == 0 and group.value != selected
            ):
                raise ValueError("Invalid group label or count")
            counts[group.value] = group.count
        available = sum(counts.values())
        if (
            not (self.search or self.filters.claim_id or any(choices.values()))
            and available != self.total
        ):
            raise ValueError("The overview must account for the complete report")
        if (
            len(counts) != len(self.groups)
            or available > self.total
            or (self.filters.claim_id and available > 1)
            or self.matched != (available if selected is None else counts.get(selected))
        ):
            raise ValueError("Report groups disagree with the selected entries")
        return counts

    @model_validator(mode="after")
    def _page(self) -> Self:
        counts = self._group_counts()
        axis = self.filters.group_by
        choices = self.filters.choices()
        seen: Counter[str] = Counter()
        selection = self.context.comparison
        memberships = selection.result.memberships() if selection and selection.result else {}
        for entry, description in zip(self.entries, self.descriptions, strict=True):
            values = description.dimensions(entry, self.context.thresholds)
            seen[values[axis]] += 1
            if (
                description.comparison != memberships.get(entry.target_id)
                or (self.filters.claim_id and self.filters.claim_id != entry.claim_id)
                or any(value is not None and values[key] != value for key, value in choices.items())
                or seen[values[axis]] > counts.get(values[axis], 0)
            ):
                raise ValueError("Finding does not match the requested selection")
        end = self.offset + len(self.entries)
        if (
            self.matched > self.total
            or not sum(bool(e.citations) for e in self.entries)
            <= self.context.cited_items
            <= self.total
            or not sum(bool(e.earlier_claims) for e in self.entries)
            <= self.context.replacements
            <= self.total
            or len({e.claim_id for e in self.entries}) != len(self.entries)
            or len(self.entries) != max(0, min(self.limit, self.matched - self.offset))
            or self.next_offset != (end if end < self.matched else None)
            or (self.anchor_id == self.report_id) != (self.scope == "published")
        ):
            raise ValueError("Report page does not match its scope or number of items")
        return self
