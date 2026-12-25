"""Keep sample measurements distinct from placement and threshold decisions."""

import re
from collections import Counter
from collections.abc import Mapping
from functools import cached_property
from typing import Annotated, Literal, NamedTuple

from pydantic import AfterValidator, Field, StrictInt, model_validator

from traceome.domain.contracts import (
    Digest,
    FullCrc32cChecksum,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.events import ArtifactReference
from traceome.domain.grounding import CitedTuple
from traceome.domain.immutable import ReadOnlyDict, read_only_json
from traceome.domain.provenance import AgentNote, ArtifactLineRecord, ArtifactLineRecords
from traceome.domain.vocab import (
    AlleleConcordance,
    ClaimVerdict,
    DifferenceCode,
    ObservationRecordKind,
    ObservationStatus,
    RowKey,
    UnreportedReason,
)

GVCF_INDEX_DOWNLOADED_EVENT = "GvcfIndexDownloaded"
GVCF_OBSERVATION_TABLE_EVENT = "GvcfObservationTableBuilt"
INVESTIGATION_DRAFT_BUILT_EVENT = "InvestigationDraftBuilt"

DifferenceTuple = JsonTuple[DifferenceCode]
MeasurementState = Literal["below_limit", "meets_limit", "not_recorded"]


def same_allele(ref: str | None, alt: str | None) -> bool:
    """An absent sequence is unknown. Empty sequences are explicit alleles."""
    return ref is not None and alt is not None and ref.upper() == alt.upper()


def require_alternatives(
    ref: str | None, alt: str | None, record_alts: tuple[str, ...] = ()
) -> None:
    if same_allele(ref, alt) or any(same_allele(ref, other) for other in record_alts):
        raise ValueError("REF and ALT must differ")


def measurement_state(value: int | None, minimum: int) -> MeasurementState:
    """Compare a recorded number to the reviewed limit, independently of the row status."""
    if value is None:
        return "not_recorded"
    return "below_limit" if value < minimum else "meets_limit"


class ReplacedClaim(StrictFrozenContract):
    """A superseded target and the decision linking it to its successor."""

    claim_id: Digest
    label: OneLine
    decision_event_id: Uuid
    citations: CitedTuple


_TARGET_NUM_RE = re.compile(r"(\d+)")


def target_id_sort_key(target_id: str) -> tuple[int, str]:
    """Keep numbered targets in order beyond four digits."""
    match = _TARGET_NUM_RE.search(target_id)
    return (int(match.group(1)) if match else 10**9, target_id)


ReadCounts = NonEmptyTuple[Annotated[StrictInt, Field(ge=0)] | None]


class SampleFields(StrictFrozenContract):
    """One file column. AD follows REF then each file ALT, including missing bins."""

    genotype: OneLine | None = None
    depth: StrictInt | None = Field(default=None, ge=0)
    genotype_quality: StrictInt | None = Field(default=None, ge=0)
    allele_depths: ReadCounts | None = Field(default=None, exclude_if=lambda value: value is None)
    min_dp: StrictInt | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)

    site_filter: OneLine | None = Field(default=None, exclude_if=lambda v: v is None)
    sample_filter: OneLine | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def failed_filter(self) -> bool:
        return any(f not in {None, ".", "PASS"} for f in (self.site_filter, self.sample_filter))

    @property
    def ad_text(self) -> str | None:
        if self.allele_depths is None:
            return None
        return ",".join("." if n is None else str(n) for n in self.allele_depths)


class RecordSpan(StrictFrozenContract):
    """The record's anchor and inclusive extent when a target alone does not identify it."""

    start: StrictInt = Field(ge=1)
    end: StrictInt = Field(ge=1)
    ref: OneLine

    @model_validator(mode="after")
    def _ordered(self) -> "RecordSpan":
        if self.end < self.start:
            raise ValueError("A file record ends at or after its start")
        return self


class FlankingRecord(SampleFields):
    """One nearby VCF/gVCF record observed within ``±window_flank_bases`` of a target."""

    contig: OneLine
    position: StrictInt = Field(ge=1)
    end_position: StrictInt | None = Field(default=None, ge=1)
    ref: OneLine
    alt: OneLine

    @model_validator(mode="after")
    def _record(self) -> "FlankingRecord":
        if self.span_end < self.position:
            raise ValueError("A file record ends at or after its start")
        require_alternatives(self.ref, None, tuple(self.alt.split(",")))
        return self

    @property
    def span_end(self) -> int:
        """The last base the record covers: a block's ``END``, else ``POS + len(REF) - 1``."""
        if self.end_position is not None:
            return self.end_position
        return self.position + max(len(self.ref) - 1, 0)

    @property
    def is_reference_block(self) -> bool:
        return self.end_position is not None and self.alt in {"<NON_REF>", "<*>"}

    def kind_at(self, position: int) -> ObservationRecordKind:
        if self.is_reference_block:
            return "reference_block"
        return "exact_record" if self.position == position else "overlap"


class TargetPosition(StrictFrozenContract):
    """Only a verified placement supplies a coordinate for a run-file query."""

    verdict: ClaimVerdict
    contig: OneLine | None = None
    position: StrictInt | None = Field(default=None, ge=1)
    stated_assembly: OneLine | None = None

    @property
    def locus(self) -> tuple[str, int] | None:
        if self.verdict != "verified" or self.contig is None or self.position is None:
            return None
        return self.contig, self.position

    @property
    def position_label(self) -> str | None:
        if self.contig is None or self.position is None:
            return None
        coordinate = f"{self.contig}:{self.position}"
        if self.locus is not None:
            return coordinate
        return f"Stated {coordinate} ({self.stated_assembly or 'assembly unstated'}) · unverified for this run"


class TargetEvidence(SampleFields, TargetPosition):
    """File evidence shared by an investigation row and its report entry."""

    expected_ref: OneLine | None = None
    expected_alt: OneLine | None = None
    record_alts: OneLineTuple = ()
    record_kind: ObservationRecordKind
    allele_concordance: AlleleConcordance = "not_applicable"
    observed_ref: OneLine | None = None
    observed_alt: OneLine | None = None
    record_span: RecordSpan | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def is_reference_block(self) -> bool:
        return self.record_kind == "reference_block"

    @property
    def source_span(self) -> RecordSpan | None:
        """An explicit END and the same extent implied by REF identify one record."""
        if self.record_span:
            return self.record_span
        if self.record_kind == "exact_record" and self.position and self.observed_ref:
            return RecordSpan(
                start=self.position,
                end=self.position + len(self.observed_ref) - 1,
                ref=self.observed_ref,
            )
        return None

    @property
    def expected_bins(self) -> int:
        return (
            1 if self.observed_alt in {None, "."} else len((self.observed_alt or "").split(",")) + 1
        )

    @property
    def has_allele_depths(self) -> bool:
        bins = self.allele_depths
        return (
            bins is not None
            and len(bins) == self.expected_bins
            and any(v is not None for v in bins)
        )

    @property
    def has_file_data(self) -> bool:
        return any(
            field is not None
            for field in (
                self.record_span,
                self.observed_ref,
                self.observed_alt,
                self.genotype,
                self.depth,
                self.genotype_quality,
                self.allele_depths,
                self.min_dp,
                self.site_filter,
                self.sample_filter,
            )
        )

    @model_validator(mode="after")
    def _record_identity(self) -> "TargetEvidence":
        require_alternatives(self.expected_ref, self.expected_alt, self.record_alts)
        if self.record_kind == "none" and self.has_file_data:
            raise ValueError("record_kind='none' cannot have a call or block end")
        if self.record_kind == "reference_block" and self.observed_alt not in {"<NON_REF>", "<*>"}:
            raise ValueError(
                "record_kind='reference_block' requires observed_alt='<NON_REF>' or '<*>' and block_end"
            )
        span = self.record_span
        if span is not None:
            if self.record_kind == "none":
                raise ValueError("A missing file record cannot supply a span")
            if self.record_kind == "exact_record" and self.position != span.start:
                raise ValueError("An exact record starts at the target")
            if self.position is None or not span.start <= self.position <= span.end:
                raise ValueError("A file record must cover the target position")
            if self.observed_ref != (span.ref if self.position == span.start else None):
                raise ValueError("Only the start of a record supplies its explicit REF")
        if self.record_kind == "exact_record" and (not self.observed_ref or not self.observed_alt):
            raise ValueError(
                "record_kind='exact_record' requires both observed_ref and observed_alt"
            )
        if self.record_kind == "overlap":
            if (
                span is None
                or span.start == self.position
                or self.observed_alt is None
                or self.allele_concordance != "overlap"
            ):
                raise ValueError("An overlapping record must preserve its earlier anchor")
        elif self.allele_concordance == "overlap":
            raise ValueError("An overlapping call requires the source span")
        return self


class ObservedTargetRow(TargetEvidence):
    """One deterministic observation, with the source records retained for inspection."""

    target_id: OneLine
    label: OneLine
    gene: OneLine | None = None
    change: OneLine | None = None
    claim_id: Digest
    differences: DifferenceTuple = ()
    status: ObservationStatus | None
    block_end: StrictInt | None = Field(default=None, ge=1)
    flanking_records: JsonTuple[FlankingRecord] = ()
    truncated_flanking_count: StrictInt = Field(default=0, ge=0)
    resolution_note: Text | None = None
    translation_note: Text | None = None
    citations: CitedTuple = ()

    @property
    def flanking_total_count(self) -> int:
        return len(self.flanking_records) + self.truncated_flanking_count

    @model_validator(mode="after")
    def _observed_only_when_verified(self) -> "ObservedTargetRow":
        if (self.status is None) != (self.verdict != "verified"):
            raise ValueError("a row has an observation status exactly when its claim is verified")
        if (
            self.record_span
            and self.block_end is not None
            and self.record_span.end != self.block_end
        ):
            raise ValueError("The block end must agree with the file record")
        if self.verdict != "verified" and (
            self.record_kind != "none" or self.flanking_records or self.truncated_flanking_count
        ):
            raise ValueError(
                "an unverified row must have record_kind='none' and no flanking records"
            )
        if self.record_kind == "none":
            if (
                self.status not in (None, "no_coverage")
                or self.block_end is not None
                or self.has_file_data
            ):
                raise ValueError("record_kind='none' cannot have a call or block end")
        elif self.record_kind == "overlap":
            if self.status != "different_allele_or_anomaly":
                raise ValueError("A record starting upstream cannot establish the target call")
        elif self.record_kind == "reference_block" and self.block_end is None:
            raise ValueError(
                "record_kind='reference_block' requires observed_alt='<NON_REF>' or '<*>' and block_end"
            )
        return self

    @property
    def key(self) -> RowKey:
        """Use the verified observation status or the unresolved verdict."""
        if self.status is not None:
            return self.status
        assert self.verdict != "verified"
        return self.verdict


class LimitCheck(NamedTuple):
    """A file value and the limit being applied to it. Neither implies a genotype."""

    field: Literal["DP", "GQ", "MIN_DP"]
    value: int | None
    minimum: int

    @property
    def state(self) -> MeasurementState:
        return measurement_state(self.value, self.minimum)


class ObservationThresholds(StrictFrozenContract):
    minimum_depth: StrictInt = Field(ge=1)
    minimum_genotype_quality: StrictInt = Field(ge=1)

    def checks(self, sample: SampleFields) -> tuple[LimitCheck, LimitCheck]:
        """DP and GQ are separate measurements, even for absent or unsupported calls."""
        return (
            LimitCheck("DP", sample.depth, self.minimum_depth),
            LimitCheck("GQ", sample.genotype_quality, self.minimum_genotype_quality),
        )

    def block_check(self, record: TargetEvidence | FlankingRecord) -> LimitCheck | None:
        """Only recorded block MIN_DP can further restrict a call. It cannot replace DP."""
        if record.is_reference_block and record.min_dp is not None:
            return LimitCheck("MIN_DP", record.min_dp, self.minimum_depth)
        return None

    @property
    def minima(self) -> "ObservationThresholds":
        return ObservationThresholds(
            minimum_depth=self.minimum_depth,
            minimum_genotype_quality=self.minimum_genotype_quality,
        )


class InvestigationTable(ObservationThresholds):
    """Complete deterministic gVCF observation table persisted to ``ArtifactStore``."""

    run_id: OneLine
    target_list_id: OneLine
    reference_genome: OneLine
    vcf_uri: OneLine
    sample_names: OneLineTuple = ()
    selected_sample: OneLine | None = Field(default=None, exclude_if=lambda value: value is None)
    window_flank_bases: StrictInt = Field(ge=0)
    support_rule: Literal["record-v2"]
    rows: JsonTuple[ObservedTargetRow] = ()

    @cached_property
    def by_id(self) -> Mapping[str, ObservedTargetRow]:
        return ReadOnlyDict({row.target_id: row for row in self.rows})

    def matches_sample(self, requested: str | None) -> bool:
        """A one-column file is unambiguous. Multiple columns require the requested name."""
        return len(self.sample_names) <= 1 or (
            self.selected_sample is not None and self.selected_sample == requested
        )

    @model_validator(mode="after")
    def _one_row_per_target_and_claim(self) -> "InvestigationTable":
        if self.selected_sample is not None and self.sample_names.count(self.selected_sample) != 1:
            raise ValueError("The selected sample must identify exactly one file column")
        if len({r.target_id for r in self.rows}) != len(self.rows):
            raise ValueError("each table row has its own target_id")
        if len({r.claim_id for r in self.rows}) != len(self.rows):
            raise ValueError("each table row has its own claim_id")
        return self


class ObservedRange(StrictFrozenContract):
    min: StrictInt = Field(ge=0)
    max: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "ObservedRange":
        if self.min > self.max:
            raise ValueError("The lower bound cannot exceed the upper bound")
        return self


class TableSummary(StrictFrozenContract):
    total_targets: StrictInt = Field(ge=0)
    reference_genome: OneLine
    thresholds: ObservationThresholds
    status_counts: Annotated[
        dict[RowKey, Annotated[StrictInt, Field(gt=0)]], AfterValidator(read_only_json)
    ]
    contigs: OneLineTuple
    depth_range: ObservedRange | None
    gq_range: ObservedRange | None

    @model_validator(mode="after")
    def _totals(self) -> "TableSummary":
        if self.total_targets != sum(self.status_counts.values()):
            raise ValueError("Status counts must account for every target")
        return self


def summarize_table(table: InvestigationTable) -> TableSummary:
    """Summarize the groups present and the bounds of measured DP and GQ."""
    counts: Counter[RowKey] = Counter(row.key for row in table.rows)
    contigs = sorted({locus[0] for row in table.rows if (locus := row.locus)})
    dps = [row.depth for row in table.rows if row.depth is not None]
    gqs = [row.genotype_quality for row in table.rows if row.genotype_quality is not None]
    return TableSummary(
        total_targets=len(table.rows),
        reference_genome=table.reference_genome,
        thresholds=table.minima,
        status_counts=dict(sorted(counts.items())),
        contigs=tuple(contigs),
        depth_range=ObservedRange(min=min(dps), max=max(dps)) if dps else None,
        gq_range=ObservedRange(min=min(gqs), max=max(gqs)) if gqs else None,
    )


class GvcfIndexDownloadedPayload(StrictFrozenContract):
    """The cached copy and its Journey receipt must describe the same download."""

    index_uri: OneLine
    local_path: OneLine
    byte_count: StrictInt = Field(ge=0)
    crc32c: FullCrc32cChecksum | None
    sha256: Digest
    artifact_lines: ArtifactLineRecords

    @model_validator(mode="after")
    def _bind_download(self) -> "GvcfIndexDownloadedPayload":
        expected = ArtifactLineRecord(
            action="downloaded",
            location=self.index_uri,
            actor="host",
            check="crc32c_full" if self.crc32c else "sha256",
            byte_count=self.byte_count,
            crc32c=self.crc32c,
            sha256=self.sha256,
        )
        if self.artifact_lines != (expected,):
            raise ValueError("Index receipt and download disagree")
        return self


class GvcfObservationTablePayload(StrictFrozenContract):
    vcf_uri: OneLine
    source: Digest
    total_targets: StrictInt = Field(ge=0)
    reference_genome: OneLine
    target_list_id: Uuid
    summary: TableSummary
    base_table_event_id: Uuid | None
    retry_decision_ids: JsonTuple[Uuid]
    observed_targets: StrictInt = Field(ge=0)
    reused_rows: StrictInt = Field(ge=0)
    reclassified_rows: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def _accounted(self) -> "GvcfObservationTablePayload":
        if (
            self.total_targets != self.summary.total_targets
            or self.reference_genome != self.summary.reference_genome
            or self.observed_targets + self.reused_rows != self.total_targets
            or self.reclassified_rows > self.reused_rows
            or self.reused_rows
            and self.base_table_event_id is None
        ):
            raise ValueError("Observation counts or reference disagree with the table")
        return self


class FindingSection(StrictFrozenContract):
    """The agent's grouping of the rows under one code-computed key (captions are code's, ADR 0007)."""

    key: RowKey
    target_ids: OneLineTuple = ()


class InvestigationFinding(StrictFrozenContract):
    """A recorded statement that applies to each cited item in this table revision."""

    key: OneLine = Field(pattern=r"^[a-z][a-z_]*$")
    statement: OneLine
    target_ids: OneLineTuple = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct_items(self) -> "InvestigationFinding":
        if len(set(self.target_ids)) != len(self.target_ids):
            raise ValueError("A finding must cite each supporting item only once")
        return self

    @property
    def path(self) -> str:
        return f"finding.{self.key}"

    @property
    def display(self) -> str:
        count = len(self.target_ids)
        return f"{count} {'item' if count == 1 else 'items'} · {self.statement}"


FindingTuple = JsonTuple[InvestigationFinding]


class FlaggedTarget(StrictFrozenContract):
    """One row the investigation agent flagged for researcher review; its reason is its tagged
    ``AgentNote`` (ADR 0007)."""

    target_id: OneLine
    note: AgentNote | None


class DeepDiveNote(StrictFrozenContract):
    """The deep-dive inspection lines on one row, written by the tool code that ran them."""

    target_id: OneLine
    notes: JsonTuple[Text] = ()


class UnreportedTarget(StrictFrozenContract):
    """An approved claim removed or replaced during investigation."""

    label: OneLine
    claim_id: Digest
    reason: UnreportedReason
    decision_event_id: Uuid


class InvestigationFindings(StrictFrozenContract):
    """Stage 3's typed findings: the table pointer, the agent's grouping and the accounting.

    Every table row is in exactly one ``sections`` entry or ``flagged_for_review`` (the agent's
    accounting validator); ``unreported`` lists the approved targets Gate 2 removed.
    """

    table_artifact_ref: ArtifactReference
    summary: AgentNote | None
    """The investigation agent's summary, tagged with the run that wrote it (ADR 0007)."""
    results: FindingTuple = ()
    """An item can support several results. Only the sections and flags account for rows."""
    sections: JsonTuple[FindingSection] = ()
    flagged_for_review: JsonTuple[FlaggedTarget] = ()
    deep_dive_notes: JsonTuple[DeepDiveNote] = ()
    unreported: JsonTuple[UnreportedTarget] = ()

    historical_draft_event_id: Uuid | None = None
    """When the table changed, only the original grouping's draft holds the original prose."""

    @model_validator(mode="after")
    def _annotations_belong_to_their_table(self) -> "InvestigationFindings":
        historical = self.historical_draft_event_id is not None
        if historical != (self.summary is None) or any(
            historical != (f.note is None) for f in self.flagged_for_review
        ):
            raise ValueError("A grouping has either current annotations or one historical source")
        if historical and self.deep_dive_notes:
            raise ValueError("Inspection notes belong to the original table")
        return self

    @property
    def flagged(self) -> dict[str, AgentNote | None]:
        return {f.target_id: f.note for f in self.flagged_for_review}

    def accounted_ids(self) -> list[str]:
        """Every row id the findings place, in order (a repeat is an accounting fault)."""
        return [
            *(t for s in self.sections for t in s.target_ids),
            *(f.target_id for f in self.flagged_for_review),
        ]
