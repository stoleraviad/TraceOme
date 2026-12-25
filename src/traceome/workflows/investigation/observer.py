"""Read one sample column and classify the file record covering each target."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import nsmallest
from typing import Any

from traceome.domain.faults import ProviderError
from traceome.domain.observations import (
    FlankingRecord,
    InvestigationTable,
    ObservationThresholds,
    ObservedTargetRow,
    RecordSpan,
    SampleFields,
)
from traceome.domain.ports import BioToolsPort, VcfHeaderInfo, VcfRegionQuery
from traceome.workflows.evidence import (
    NO_SPAN,
    assess_alleles,
    genotype_indices,
    observation_status,
    select_record,
)
from traceome.workflows.investigation.models import NormalizedTarget
from traceome.workflows.policies import INVESTIGATION_POLICY, InvestigationPolicy

# External constraint: bcftools 1.24 drops first-allele phase in %FORMAT and can use INFO/DP for [%DP].
GVCF_QUERY_FORMAT = "%INFO/END\t%LINE"


def _number(value: str | None) -> int | None:
    if value is None or value == ".":
        return None
    if not value.isascii() or not value.isdecimal():
        raise ValueError("Expected a nonnegative integer or a missing field")
    return int(value)


def select_sample_index(samples: Sequence[str], sample_id: str | None) -> int:
    """Require one matching sample name when the file has multiple columns."""
    if len(samples) <= 1:
        return 0
    if sample_id is not None and samples.count(sample_id) == 1:
        return samples.index(sample_id)
    raise ProviderError(
        "semantic",
        "multisample_vcf_ambiguous_sample",
        {"samples": list(samples), "requested_sample_id": sample_id},
    )


def parse_bcftools_rows(
    stdout: bytes, *, sample_index: int = 0, sample_count: int | None = None
) -> tuple[FlankingRecord, ...]:
    """Read only the selected sample, keeping an absent GT distinct from a missing allele."""
    records: list[FlankingRecord] = []
    for number, line in enumerate(stdout.decode("utf-8").splitlines(), 1):
        if not line:
            continue
        try:
            stop, chrom, start, _, ref, alt, _, site_filter, _, *columns = line.split("\t")
            samples = columns[1:]
            if sample_count is not None and len(samples) != sample_count:
                raise ValueError("Wrong sample count")
            if not 0 <= sample_index < max(1, len(samples)):
                raise ValueError("Wrong sample index")
            fields: dict[str, str] = {}
            if samples:
                names = columns[0].split(":")
                if not all(names) or len(set(names)) != len(names):
                    raise ValueError("Invalid FORMAT keys")
                fields = dict(zip(names, samples[sample_index].split(":"), strict=True))
            pos, end = int(start), _number(stop)
            if alt in {"<NON_REF>", "<*>"} and "LEN" in fields:
                length = _number(fields["LEN"])
                if length == 0:
                    raise ValueError("A reference block cannot be empty")
                end = pos + length - 1 if length is not None else pos
            ad = fields.get("AD", ".")
            records.append(
                FlankingRecord(
                    contig=chrom,
                    position=pos,
                    end_position=end,
                    ref=ref,
                    alt=alt,
                    site_filter=site_filter,
                    sample_filter=fields.get("FT"),
                    genotype=fields.get("GT"),
                    depth=_number(fields.get("DP")),
                    genotype_quality=_number(fields.get("GQ")),
                    allele_depths=None if ad == "." else tuple(_number(v) for v in ad.split(",")),
                    min_dp=_number(fields.get("MIN_DP")),
                )
            )
        except ValueError as exc:
            raise ProviderError("semantic", "malformed_observation_row", {"line": number}) from exc
    return tuple(records)


def read_sample_records(
    biotools: BioToolsPort,
    vcf_uri: str,
    regions: Sequence[VcfRegionQuery],
    *,
    samples: Sequence[str],
    sample_id: str | None,
    index_path: str | None = None,
    s3_env: Mapping[str, str] | None = None,
) -> tuple[FlankingRecord, ...]:
    index = select_sample_index(samples, sample_id)
    if not regions:
        return ()
    result = biotools.query_vcf_regions(
        vcf_uri,
        regions,
        format_spec=GVCF_QUERY_FORMAT,
        index_path=index_path,
        s3_env=s3_env,
    )
    return parse_bcftools_rows(result.stdout, sample_index=index, sample_count=len(samples))


def window_around(locus: tuple[str, int], flank: int) -> VcfRegionQuery:
    contig, position = locus
    return VcfRegionQuery(contig=contig, start=max(1, position - flank), end=position + flank)


def window_records(
    records: Sequence[FlankingRecord], region: VcfRegionQuery
) -> list[FlankingRecord]:
    """A selected sample's span can end before the file's INFO/END."""
    return [
        r
        for r in records
        if r.contig == region.contig and r.position <= region.end and r.span_end >= region.start
    ]


def nearest_records(
    records: Sequence[FlankingRecord],
    position: int,
    limit: int,
) -> tuple[FlankingRecord, ...]:
    """Keep the nearest spans. A conflicting ALT at the site can explain a reference GT."""
    if len(records) <= limit:
        return tuple(records)

    def priority(record: FlankingRecord) -> tuple[int, bool, int]:
        distance = max(0, record.position - position, position - record.span_end)
        calls_alt = record.position == position and any(genotype_indices(record.genotype))
        return distance, not calls_alt, record.position

    nearest = nsmallest(limit, records, key=priority)
    return tuple(sorted(nearest, key=lambda record: record.position))


def classify_target_observation(
    target: NormalizedTarget,
    all_records: Sequence[FlankingRecord],
    *,
    thresholds: ObservationThresholds,
    window_flank_bases: int,
    region_record_limit: int,
) -> ObservedTargetRow:
    """Pure deterministic classifier mapping ``bcftools`` records to an ``ObservedTargetRow``."""
    card: dict[str, Any] = {
        "target_id": target.target_id,
        "label": target.label,
        "gene": target.gene,
        "change": target.change,
        "contig": target.contig,
        "position": target.position,
        "expected_ref": target.ref,
        "expected_alt": target.alt,
        "claim_id": target.claim_id,
        "verdict": target.verdict,
        "differences": target.differences,
        "record_alts": target.record_alts,
        "stated_assembly": target.stated_assembly,
        "translation_note": target.translation_note,
        "citations": target.citations,
    }
    locus = target.locus
    if locus is None:
        return ObservedTargetRow(
            **card, status=None, record_kind="none", resolution_note=target.note
        )

    _, pos = locus
    nearby = window_records(all_records, window_around(locus, window_flank_bases))
    try:
        primary = select_record(nearby, locus, ref=target.ref, alt=target.alt)
    except ValueError as exc:
        raise ProviderError(
            "semantic", "ambiguous_observation", {"target_id": target.target_id}
        ) from exc
    preview = nearby[:region_record_limit]
    card["truncated_flanking_count"] = len(nearby) - len(preview)
    if primary is None:
        return ObservedTargetRow(
            **card,
            status="no_coverage",
            record_kind="none",
            flanking_records=tuple(preview),
            resolution_note=NO_SPAN,
        )
    concordance, concordance_note = assess_alleles(
        primary,
        pos,
        ref=target.ref,
        alt=target.alt,
        record_alts=target.record_alts,
        reference_bases=target.reference_bases,
        nearby=nearby,
    )
    if concordance == "competing_call" and preview and len(preview) < len(nearby):
        (competitor,) = nearest_records(nearby, pos, 1)
        if competitor not in preview:
            preview[-1] = competitor
    notes = [n for n in (target.note, concordance_note) if n]
    merged_note = " | ".join(notes) if notes else None
    status = observation_status(primary, thresholds, concordance=concordance)

    record_kind = primary.kind_at(pos)
    span = (
        RecordSpan(start=primary.position, end=primary.span_end, ref=primary.ref)
        if record_kind != "exact_record" or primary.end_position is not None
        else None
    )

    return ObservedTargetRow(
        **card,
        status=status,
        flanking_records=tuple(preview),
        record_kind=record_kind,
        allele_concordance=concordance,
        observed_ref=primary.ref if primary.position == pos else None,
        record_span=span,
        observed_alt=primary.alt,
        **primary.model_dump(include=set(SampleFields.model_fields)),
        block_end=primary.end_position,
        resolution_note=merged_note,
    )


def _windows(
    targets: Sequence[NormalizedTarget], records: Sequence[FlankingRecord], flank: int
) -> list[list[FlankingRecord]]:
    """Join each record to overlapping target windows, preserving source order."""
    by_contig: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, target in enumerate(targets):
        if locus := target.locus:
            by_contig[locus[0]].append((locus[1], index))
    for sites in by_contig.values():
        sites.sort()
    windows: list[list[FlankingRecord]] = [[] for _ in targets]
    for record in records:
        if sites := by_contig.get(record.contig):
            lo = bisect_left(sites, (record.position - flank, 0))
            hi = bisect_right(sites, (record.span_end + flank, len(targets)))
            for _, index in sites[lo:hi]:
                windows[index].append(record)
    return windows


@dataclass(frozen=True, slots=True)
class ObservationContext:
    """Identity, gVCF location and optional thresholds for one observation pass."""

    run_id: str
    target_list_id: str
    reference_genome: str
    vcf_uri: str
    index_path: str | None = None
    s3_env: Mapping[str, str] | None = None
    minimum_depth: int | None = None
    minimum_genotype_quality: int | None = None
    sample_id: str | None = None
    header: VcfHeaderInfo | None = None


def observe_targets_in_gvcf(
    targets: Sequence[NormalizedTarget],
    context: ObservationContext,
    *,
    biotools: BioToolsPort,
    policy: InvestigationPolicy = INVESTIGATION_POLICY,
) -> InvestigationTable:
    """Deterministically query native C ``bcftools`` for all resolved targets and build table."""
    thresholds = policy.thresholds(context.minimum_depth, context.minimum_genotype_quality)
    flank = policy.window_flank_bases

    header = context.header
    if header is None:
        header = biotools.read_vcf_header(
            context.vcf_uri, index_path=context.index_path, s3_env=context.s3_env
        )

    sample_index = select_sample_index(header.samples, context.sample_id)

    regions = tuple(
        dict.fromkeys(window_around(locus, flank) for target in targets if (locus := target.locus))
    )
    records = read_sample_records(
        biotools,
        context.vcf_uri,
        regions,
        samples=header.samples,
        sample_id=context.sample_id,
        index_path=context.index_path,
        s3_env=context.s3_env,
    )
    rows = tuple(
        classify_target_observation(
            target,
            matching,
            thresholds=thresholds,
            window_flank_bases=flank,
            region_record_limit=policy.region_record_limit,
        )
        for target, matching in zip(targets, _windows(targets, records, flank), strict=True)
    )
    return InvestigationTable(
        run_id=context.run_id,
        target_list_id=context.target_list_id,
        reference_genome=context.reference_genome,
        vcf_uri=context.vcf_uri,
        sample_names=header.samples,
        selected_sample=header.samples[sample_index] if header.samples else None,
        minimum_depth=thresholds.minimum_depth,
        minimum_genotype_quality=thresholds.minimum_genotype_quality,
        window_flank_bases=flank,
        support_rule="record-v2",
        rows=rows,
    )
