"""Facts shared by the investigation table and its frozen report entries."""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from traceome.domain.observations import (
    FlankingRecord,
    InvestigationFinding,
    InvestigationTable,
    ObservationThresholds,
    ObservedTargetRow,
    SampleFields,
)
from traceome.domain.report import ReportEntryFact
from traceome.domain.vocab import AlleleConcordance, ObservationStatus, RowKey

type Row = ObservedTargetRow | ReportEntryFact


def row_status(row: Row) -> RowKey:
    return row.key if isinstance(row, ObservedTargetRow) else row.status


def unidentified_slots(alleles: tuple[str, ...] | None) -> int:
    """Count only the unresolved slots that the file actually supplies."""
    return sum(a.upper() in {".", "<NON_REF>", "<*>"} for a in alleles or ())


@dataclass(frozen=True, slots=True)
class CalledGenotype:
    """The recorded call and what it can establish about the expected ALT."""

    alleles: tuple[str, ...] | None
    includes_expected: bool | None


def called_genotype(row: Row) -> CalledGenotype:
    """Only a usable call can support the reviewed ALT comparison."""
    encoded = recorded_genotype(row)
    if row.status not in {"variant_present", "reference_confirmed", "ambiguous_finding"} and not (
        row.allele_concordance == "different_alt" and row.status == "different_allele_or_anomaly"
    ):
        return CalledGenotype(encoded.alleles, None)
    return encoded


def recorded_genotype(row: Row) -> CalledGenotype:
    """Decode the file's GT independently of the review's support thresholds."""
    slots = genotype_alleles(row.genotype, row.observed_ref, row.observed_alt)
    if (
        slots is None
        or row.record_kind not in ("exact_record", "reference_block")
        or not row.expected_alt
        or not row.expected_ref
        or not row.observed_ref
        or row.expected_ref.upper() != row.observed_ref.upper()
        or row.verdict != "verified"
    ):
        return CalledGenotype(slots, None)
    called = {allele.upper() for allele in slots}
    if row.expected_alt.upper() in called:
        return CalledGenotype(slots, True)
    return CalledGenotype(slots, None if unidentified_slots(slots) else False)


def genotype_indices(genotype: str | None) -> tuple[int | None, ...]:
    """Read GT once per use, retaining phased order, ploidy and uncalled slots."""
    if not genotype:
        return ()
    encoded = genotype.strip()
    slots = re.split(r"[/|]", encoded[1:] if encoded.startswith(("/", "|")) else encoded)
    if not all(slot == "." or (slot.isascii() and slot.isdecimal()) for slot in slots):
        return ()
    return tuple(None if slot == "." else int(slot) for slot in slots)


def genotype_alleles(
    genotype: str | None, ref: str | None, alts: str | None
) -> tuple[str, ...] | None:
    """Map each recorded GT slot to its allele. Keep missing slots and reject unknown indices."""
    if not genotype or ref is None or alts is None:
        return None
    alleles = (ref, *alts.split(","))
    indices = genotype_indices(genotype)
    if not indices or any(index is not None and index >= len(alleles) for index in indices):
        return None
    return tuple("." if index is None else alleles[index] for index in indices)


def _covers_span(
    rec: FlankingRecord,
    contig: str,
    position: int,
    expected_ref: str | None = None,
) -> bool:
    if rec.contig != contig:
        return False
    end = rec.span_end
    target_end = position + max(len(expected_ref or "") - 1, 0)
    indices = genotype_indices(rec.genotype)
    if rec.position == position and (not indices or any(i != 0 for i in indices)):
        return True
    return rec.position <= position and target_end <= end


def select_record(
    records: Sequence[FlankingRecord], locus: tuple[str, int], *, ref: str | None, alt: str | None
) -> FlankingRecord | None:
    """Match the requested site and alleles before considering any measurement."""
    contig, pos = locus
    covering = [record for record in records if _covers_span(record, contig, pos, ref)]
    if not covering:
        return None

    def priority(rec: FlankingRecord) -> tuple[bool, ...]:
        return (
            rec.position == pos,
            not ref or rec.ref.upper() == ref.upper(),
            bool(alt and alt.upper() in rec.alt.upper().split(",")),
            not rec.is_reference_block if rec.position == pos else rec.is_reference_block,
        )

    best = max(covering, key=priority)
    if any(r != best and priority(r) == priority(best) for r in covering):
        raise ValueError("Equally suitable records disagree on the observation")
    return best


def assess_alleles(
    primary: FlankingRecord,
    pos: int,
    *,
    ref: str | None,
    alt: str | None,
    record_alts: tuple[str, ...],
    reference_bases: str | None,
    nearby: Sequence[FlankingRecord],
) -> tuple[AlleleConcordance, str | None]:
    """Compare an ordered file call with the requested site before applying thresholds."""
    if primary.kind_at(pos) == "overlap":
        return (
            "overlap",
            f"The file record starts at {primary.contig}:{primary.position} and covers {pos}. "
            "Its genotype does not establish the requested allele at this position.",
        )
    slots = genotype_alleles(primary.genotype, primary.ref, primary.alt)
    called_alts = tuple(a.upper() for a in slots or () if a != primary.ref)
    if "*" in called_alts:
        return (
            "spanning_deletion",
            f"Spanning deletion '*' allele observed at {primary.contig}:{pos}; inspect flanking indel.",
        )

    if primary.position == pos and (expected := ref or reference_bases):
        exp_ref = expected.upper()
        obs_ref = primary.ref.upper()
        if not ref or primary.is_reference_block:
            common = min(len(exp_ref), len(obs_ref))
            mismatch = any(
                exp != "N" and exp != obs
                for exp, obs in zip(exp_ref[:common], obs_ref[:common], strict=True)
            )
        else:
            mismatch = obs_ref != exp_ref
        if mismatch:
            return (
                "ref_mismatch",
                f"REF mismatch at {primary.contig}:{pos} · expected {exp_ref}, observed {obs_ref}.",
            )

    if slots is None or unidentified_slots(slots):
        return "unresolved_call", "The file GT does not identify every allele at this position."
    if called_alts:
        if not alt and len(record_alts) > 1:
            return (
                "ambiguous",
                f"Ambiguous finding at {primary.contig}:{pos}: the record lists ALTs "
                f"{', '.join(record_alts)}; observed {','.join(called_alts) or primary.alt}; "
                "the claim names no single ALT.",
            )
        if alt:
            exp_alt = alt.upper()
            if exp_alt in called_alts:
                return "exact_match", None
            return (
                "different_alt",
                f"Different ALT allele at {primary.contig}:{pos}: expected {exp_alt}, "
                f"observed {','.join(called_alts) or primary.alt}.",
            )
        return "not_applicable", None

    if any(
        rec.contig == primary.contig and rec.position == pos and any(genotype_indices(rec.genotype))
        for rec in nearby
    ):
        return (
            "competing_call",
            "The selected record calls reference. Another record calls an ALT at this site.",
        )
    return "not_applicable", None


def consistent_alleles(row: ObservedTargetRow, *, reference_bases: str | None = None) -> bool:
    """Recheck the saved file fields even when the flanking preview is incomplete."""
    if row.record_kind == "none":
        return row.allele_concordance == "not_applicable" and (
            not row.locus
            or select_record(
                row.flanking_records, row.locus, ref=row.expected_ref, alt=row.expected_alt
            )
            is None
        )
    span = row.source_span
    if not span or not row.locus or not row.observed_alt:
        return False
    contig, pos = row.locus
    record = FlankingRecord(
        contig=contig,
        position=span.start,
        end_position=row.block_end,
        ref=span.ref,
        alt=row.observed_alt,
        **row.model_dump(include=set(SampleFields.model_fields)),
    )
    if record.kind_at(pos) != row.record_kind or record.span_end != span.end:
        return False
    candidates = row.flanking_records
    if row.truncated_flanking_count:
        candidates = (*candidates, record)
    if select_record(candidates, row.locus, ref=row.expected_ref, alt=row.expected_alt) != record:
        return False
    result, _ = assess_alleles(
        record,
        pos,
        ref=row.expected_ref,
        alt=row.expected_alt,
        record_alts=row.record_alts,
        reference_bases=reference_bases,
        nearby=row.flanking_records,
    )
    if row.allele_concordance == "competing_call" and row.truncated_flanking_count:
        return result in {"not_applicable", "competing_call"} and not any(
            genotype_indices(row.genotype)
        )
    return row.allele_concordance == result


def observation_status(
    sample: FlankingRecord | ObservedTargetRow,
    thresholds: ObservationThresholds,
    *,
    concordance: AlleleConcordance,
) -> ObservationStatus:
    """Apply reviewed limits to a recorded call during initial observation or reclassification."""
    if concordance in {"ref_mismatch", "spanning_deletion", "overlap", "competing_call"}:
        return "different_allele_or_anomaly"
    if sample.depth == 0 or sample.genotype_quality == 0:
        return "no_coverage"
    indices = genotype_indices(sample.genotype)
    block = thresholds.block_check(sample)
    if (
        not indices
        or None in indices
        or concordance == "unresolved_call"
        or sample.failed_filter
        or (block is not None and block.state == "below_limit")
        or any(check.state != "meets_limit" for check in thresholds.checks(sample))
    ):
        return "low_confidence"
    if any(indices):
        if concordance == "ambiguous":
            return "ambiguous_finding"
        return (
            "different_allele_or_anomaly" if concordance == "different_alt" else "variant_present"
        )
    return "reference_confirmed"


def reclassify_row(row: ObservedTargetRow, thresholds: ObservationThresholds) -> ObservedTargetRow:
    """Change reviewed limits without changing the recorded measurement."""
    if row.status is None or row.record_kind == "none":
        return row
    status = observation_status(row, thresholds, concordance=row.allele_concordance)
    return row if status == row.status else row.validated_copy(update={"status": status})


def decoded_gt(genotype: str, alleles: tuple[str, ...]) -> str:
    """Preserve phase separators when displaying decoded alleles."""
    slots = iter(alleles)
    return re.sub(r"[0-9]+|\.", lambda _: next(slots), genotype)


def allele_balance(row: Row) -> tuple[int, int] | None:
    """Return the REF and named ALT bins only for a recorded diploid REF/ALT pair."""
    bins = row.allele_depths
    if not bins or not row.observed_alt or not row.expected_alt or not row.genotype:
        return None
    alts = row.observed_alt.upper().split(",")
    alt = row.expected_alt.upper()
    if (
        recorded_genotype(row).includes_expected is not True
        or len(bins) != len(alts) + 1
        or alts.count(alt) != 1
        or alt.startswith("<")
        or alt in ("*", ".")
    ):
        return None
    index = alts.index(alt) + 1
    if genotype_indices(row.genotype) not in ((0, index), (index, 0)):
        return None
    ref_count, alt_count = bins[0], bins[index]
    if ref_count is None or alt_count is None or ref_count + alt_count == 0:
        return None
    return ref_count, alt_count


def record_location(row: Row) -> str | None:
    if (span := row.record_span) is None:
        return None
    return f"File record {row.contig}:{span.start}–{span.end} (start REF {span.ref})"


def read_counts(row: Row) -> str | None:
    """Describe recorded depths without inferring a denominator from total DP."""
    if row.allele_depths is None and row.min_dp is None:
        return None
    ad = "AD not recorded"
    if values := row.ad_text:
        ref = row.record_span.ref if row.record_span else row.observed_ref
        if len(row.allele_depths or ()) != row.expected_bins:
            ad = f"AD {values} (invalid bin count, expected {row.expected_bins})"
        else:
            ad = f"AD {values} (file allele order {ref or '?'},{row.observed_alt or '?'})"
    minimum = f"MIN_DP {row.min_dp}" if row.min_dp is not None else "MIN_DP not recorded"
    text = f"{ad}. {minimum}."
    if pair := allele_balance(row):
        ref_count, alt_count = pair
        total = ref_count + alt_count
        share = f"{100 * alt_count / total:.2f}".rstrip("0").rstrip(".")
        text += f" ALT {row.expected_alt} share of the two called bins is {alt_count}/{total} ({share}%)."
    return text


def file_filters(row: Row) -> str | None:
    if not row.failed_filter:
        return None
    return f"File filters · FILTER {row.site_filter or 'absent'} · sample FT {row.sample_filter or 'absent'}"


_BLOCK_LIMITS = "DP and GQ describe a reference block. Exact site depth is unknown."


def record_scope(rows: Sequence[Row]) -> tuple[str, ...]:
    """Qualify measurements taken from intervals when showing a group."""
    notes = []
    blocks = sum(row.record_kind == "reference_block" for row in rows)
    if blocks:
        notes.append(
            _BLOCK_LIMITS
            if blocks == len(rows)
            else f"Reference block rows ({blocks}) use block DP and GQ. Exact site depth is unknown for these rows."
        )
    if any(row.record_kind == "overlap" for row in rows):
        notes.append("Overlapping records start elsewhere. Their calls describe that position.")
    return tuple(notes)


def block_limits(row: Row) -> str | None:
    """Reference indices cover the block. Only its anchor supplies an explicit REF."""
    if row.record_kind != "reference_block":
        return None
    text = _BLOCK_LIMITS
    if row.expected_alt and not row.observed_ref:
        text += (
            " The file gives no REF at this site. Whether its GT includes the named ALT is unknown."
        )
    return text


def record_details(row: Row) -> tuple[str, ...]:
    fields = (record_location(row), read_counts(row), block_limits(row), file_filters(row))
    return tuple(detail for detail in fields if detail)


CLAIM_SENTENCES: Mapping[RowKey, str] = MappingProxyType(
    {
        "variant_present": (
            "The selected record calls a non-reference allele and its DP/GQ meet the thresholds."
        ),
        "reference_confirmed": (
            "The selected record calls reference and its DP/GQ meet the thresholds."
        ),
        "different_allele_or_anomaly": (
            "The call here differs from the expected allele or shows an anomaly; compare the "
            "expected and observed alleles."
        ),
        "ambiguous_finding": (
            "A non-reference allele was called here, but the target names no single expected "
            "allele; the record's alleles and the call are shown side by side."
        ),
        "low_confidence": (
            "A record covers this position. The evidence does not support a confident genotype."
        ),
        "no_coverage": ("No usable call was recorded. Check the record kind and the file fields."),
        "stated": (
            "The target was recorded as stated, but no check placed it on the run assembly; "
            "it was not observed and nothing is claimed."
        ),
        "conflicted": (
            "A check found the target contradicts its record (see the check notes); it was not "
            "observed and nothing is claimed."
        ),
        "unresolvable": (
            "The checks could not verify a location in the run file for this target. "
            "No sample observation was made."
        ),
    }
)


def claim_for(status: RowKey) -> str:
    """Use the same claim for this outcome in the investigation and publication."""
    return CLAIM_SENTENCES[status]


NO_SPAN = "No single record covers the full target span."


def coverage_statement(row: Row) -> str | None:
    if row.verdict != "verified":
        return None
    if row.record_kind == "none":
        return NO_SPAN if len(row.expected_ref or "") > 1 else "No record covers this position."
    if row.record_kind == "overlap":
        return (
            f"{record_location(row)} overlaps this position. "
            "Its genotype does not establish the requested allele here."
        )
    kind = "A reference block" if row.record_kind == "reference_block" else "An exact record"
    text = f"{kind} covers this position."
    if row.status == "no_coverage":
        text += " No callable support was recorded."
    if limits := block_limits(row):
        text += " " + limits
    return text


def expected_alt_listed(row: Row) -> bool | None:
    """Check the ALT list independently of whether the sample has a usable call."""
    if (
        row.verdict != "verified"
        or row.record_kind != "exact_record"
        or not row.expected_alt
        or not row.expected_ref
        or not row.observed_ref
        or row.expected_ref.upper() != row.observed_ref.upper()
        or not row.observed_alt
        or row.observed_alt == "."
    ):
        return None
    return row.expected_alt.upper() in row.observed_alt.upper().split(",")


def _expected_call(row: Row, *, name_allele: bool = False) -> tuple[str, str] | None:
    if (
        row.status in {"no_coverage", "low_confidence"}
        or row.failed_filter
        or row.genotype_quality == 0
        or row.depth == 0
    ):
        return None
    included = recorded_genotype(row).includes_expected
    listed = expected_alt_listed(row)
    if included is None or listed is None:
        return None
    key = (
        "expected_in_call"
        if included
        else "expected_listed_only"
        if listed
        else "expected_unlisted"
    )
    record = "lists" if listed else "does not list"
    call = "includes" if included else "does not include"
    allele = f" {row.expected_alt}" if name_allele else ""
    return key, f"The record {record} the expected ALT{allele}. The file GT {call} it."


def expected_call_statement(row: Row) -> str | None:
    result = _expected_call(row, name_allele=True)
    return result[1] if result else None


def _statements(row: ObservedTargetRow, table: InvestigationTable) -> Iterator[tuple[str, str]]:
    if row.record_kind == "overlap":
        yield (
            "overlap",
            "A file record starts earlier and overlaps the target. Its call is for another position.",
        )
    elif row.status == "no_coverage":
        key = "record_missing" if row.record_kind == "none" else f"{row.record_kind}_without_call"
        statement = coverage_statement(row)
        assert statement is not None
        yield key, statement
    elif row.status == "different_allele_or_anomaly" and (result := _expected_call(row)):
        yield result
    else:
        yield row.key, claim_for(row.key)
    if row.record_kind == "reference_block":
        yield "block_depth", _BLOCK_LIMITS
        if (block := table.block_check(row)) and block.state == "below_limit":
            yield "block_minimum", "Block MIN_DP is below the reviewed depth limit."
    if row.failed_filter:
        yield "failed_filter", "The site or sample failed a file filter."
    if row.verdict == "verified" and row.record_kind != "none":
        for check in table.checks(row):
            metric = "depth" if check.field == "DP" else "quality"
            if check.state == "not_recorded":
                yield f"{metric}_missing", f"{check.field} was not recorded."
            elif check.state == "below_limit":
                yield (
                    f"low_{metric}",
                    f"{check.field} is below the recorded minimum of {check.minimum}.",
                )


def investigation_results(table: InvestigationTable) -> tuple[InvestigationFinding, ...]:
    """Record the results and limits of this investigation before review or sampling."""
    support: dict[tuple[str, str], list[str]] = {}
    for row in table.rows:
        for statement in _statements(row, table):
            support.setdefault(statement, []).append(row.target_id)
    return tuple(
        InvestigationFinding(key=key, statement=statement, target_ids=tuple(ids))
        for (key, statement), ids in support.items()
    )
