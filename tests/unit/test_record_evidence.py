"""The file record, target and selected sample have independent identities."""

from pathlib import Path

import pysam
import pytest

from traceome.adapters.biotools import PysamBioToolsAdapter
from traceome.domain.faults import ProviderError
from traceome.domain.observations import FlankingRecord, InvestigationTable, ObservedTargetRow
from traceome.workflows.evidence import (
    expected_alt_listed,
    reclassify_row,
    recorded_genotype,
)
from traceome.workflows.investigation.observer import (
    NormalizedTarget,
    ObservationContext,
    classify_target_observation,
    observe_targets_in_gvcf,
    parse_bcftools_rows,
)
from traceome.workflows.policies import INVESTIGATION_POLICY


@pytest.mark.parametrize(
    "change",
    [
        {"contig": "2"},
        {"position": 102},
        {"ref": "A"},
        {"alt": "C"},
        {"sequence": "NC_999.1"},
        {"record_alts": ("T", "C")},
    ],
)
def test_reference_check_can_supply_a_sequence_but_never_move_the_claim(
    change: dict[str, object],
) -> None:
    from traceome.domain.evidence import CheckAnswer, RunPlacement, derive_verdict

    site = RunPlacement(contig="1", position=101, ref="G", alt="T")
    complete = site.validated_copy(update={"sequence": "NC_001.1"})

    def check(placement: RunPlacement) -> CheckAnswer:
        return CheckAnswer(claim_id="a" * 64, outcome="pass", placement=placement)

    for placed in (site, complete):
        assert derive_verdict(
            {"assembly_on_run": check(placed), "ref_on_run_fasta": check(complete)}
        ) == ("verified", complete)
    altered = complete.validated_copy(update=change)
    assert derive_verdict(
        {"assembly_on_run": check(complete), "ref_on_run_fasta": check(altered)}
    ) == ("unresolvable", None)
    assert derive_verdict(
        {
            "assembly_on_run": check(complete),
            "ref_on_run_fasta": CheckAnswer(claim_id="a" * 64, outcome="pass"),
        }
    ) == ("unresolvable", None)


def test_a_reference_allele_is_not_an_alternative_in_any_placement() -> None:
    from pydantic import ValidationError

    from traceome.adapters.eva import parse_eva_clustered_variants
    from traceome.domain.evidence import RunPlacement
    from traceome.domain.ports import VariantPlacement

    run = "GCF_000001405.40"
    clustered = [{"accession": 123, "assemblyAccession": run, "contig": "1", "start": 101}]
    alleles = {
        "clusteredVariantAccession": 123,
        "referenceSequenceAccession": run,
        "contig": "1",
        "start": 101,
        "referenceAllele": "G",
    }
    (variant,) = parse_eva_clustered_variants(clustered, [{**alleles, "alternateAllele": "T"}])
    assert variant.alt == "T"
    with pytest.raises(ProviderError, match="eva_submitted_entry_malformed"):
        parse_eva_clustered_variants(clustered, [{**alleles, "alternateAllele": "g"}])
    with pytest.raises(ValidationError, match="REF and ALT must differ"):
        VariantPlacement.model_validate({**variant.model_dump(), "alt": "g"})
    with pytest.raises(ValidationError, match="REF and ALT must differ"):
        RunPlacement(contig="1", position=101, ref="G", alt="g")


@pytest.mark.parametrize("via_equivalent", [False, True])
def test_spdi_cannot_place_the_reference_as_its_own_alt(via_equivalent: bool) -> None:
    from traceome.adapters.fakes import InMemoryVariantSource
    from traceome.domain.handoffs import RunAssembly, TargetSite
    from traceome.workflows.investigation.normalizer import place_targets

    expr = "NM_000001.1:c.101G>T"
    site = TargetSite(label=expr, source="user_request", stated_assembly=None)
    seq = "NC_000001.11"
    same = f"{seq}:100:G:g"
    contextual = "NM_000001.1:100:G:T" if via_equivalent else same
    variants = InMemoryVariantSource(
        hgvs_contextuals={expr: (contextual,)},
        spdi_equivalents={contextual: (same,) if via_equivalent else ()},
        reference_spans={(seq, 101, 1): "G"},
    )
    (target,) = place_targets(
        (site,),
        run_assembly=RunAssembly(accession="GCF_000001405.40"),
        header_contigs=(seq,),
        variants=variants,
    ).targets
    assert target.verdict == "unresolvable" and target.locus is None
    assert target.note and "invalid SPDI" in target.note


def _target(position: int) -> NormalizedTarget:
    return NormalizedTarget(
        target_id=f"T-{position:04d}",
        label=f"site {position}",
        contig="1",
        position=position,
        ref="G",
        alt="T",
        claim_id=f"{position:064x}",
        verdict="verified",
    )


def test_adjacent_reference_calls_do_not_supply_a_single_record_for_a_deletion() -> None:
    from traceome.workflows.evidence import coverage_statement

    records = parse_bcftools_rows(
        b".\t1\t100\t.\tA\tT\t.\tPASS\t.\tGT:DP:GQ\t0/0:20:60\n"
        b".\t1\t101\t.\tC\tG\t.\tPASS\t.\tGT:DP:GQ\t0/0:20:60\n"
    )
    for pos, ref, alt in ((100, "A", "T"), (101, "C", "G"), (100, "AC", "A")):
        row = classify_target_observation(
            _target(pos).validated_copy(update={"ref": ref, "alt": alt}),
            records,
            thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
            window_flank_bases=3,
            region_record_limit=5,
        )
        assert row.flanking_records == records
        if len(ref) == 1:
            assert row.status == "reference_confirmed"
            assert coverage_statement(row) == "An exact record covers this position."
        else:
            assert row.status == "no_coverage" and row.genotype is None
            assert (
                coverage_statement(row)
                == row.resolution_note
                == "No single record covers the full target span."
            )


def _observe(*records: FlankingRecord) -> ObservedTargetRow:
    return classify_target_observation(
        _target(101),
        records,
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=0,
        region_record_limit=0,
    )


@pytest.mark.parametrize(
    "changed",
    [
        {"genotype": "0/2"},
        {"observed_ref": "A"},
        {"observed_alt": "C"},
        {"allele_concordance": "not_applicable"},
    ],
)
@pytest.mark.parametrize("tagged", [True, False])
def test_reopening_checks_alleles_even_without_flanking_preview(
    tmp_path: Path, changed: dict[str, str], tagged: bool
) -> None:
    from uuid import uuid4

    from traceome.engine.store import LocalFileStore
    from traceome.workflows.evidence import ObservationSourceError, read_observations

    record = FlankingRecord(
        contig="1", position=101, ref="G", alt="T", genotype="0/1", depth=30, genotype_quality=90
    )
    row = _observe(record)
    assert row.status == "variant_present" and not row.flanking_records
    store = LocalFileStore(tmp_path / "run")

    def reopen(observed: ObservedTargetRow, *, omit_rule: bool = False) -> ObservedTargetRow:
        table = InvestigationTable(
            run_id=store.journey_id,
            target_list_id=str(uuid4()),
            reference_genome="assembly",
            vcf_uri="example.g.vcf",
            minimum_depth=10,
            minimum_genotype_quality=20,
            window_flank_bases=0,
            support_rule="record-v2",
            rows=(observed,),
        )
        ref = store.put_bytes(
            table.model_dump_json(exclude={"support_rule"} if omit_rule else None).encode(),
            media_type="application/json",
            journey_id=store.journey_id,
            source_event_id=str(uuid4()),
        )
        fresh = LocalFileStore(tmp_path / "run")
        return read_observations(ref, fresh, fresh.events()).rows[0]

    assert reopen(row) == row
    with pytest.raises(ObservationSourceError, match="allele" if tagged else "observation table"):
        reopen(row.validated_copy(update=changed), omit_rule=not tagged)


def test_overlapping_record_preserves_its_own_span_even_without_flanks() -> None:
    deletion = FlankingRecord(
        contig="1", position=100, ref="TGG", alt="T", genotype="0/1", depth=10, genotype_quality=30
    )
    row = _observe(deletion)
    assert row.record_kind == "overlap"
    assert row.status == "different_allele_or_anomaly"
    assert row.observed_ref is None and row.observed_alt == "T"
    assert row.record_span is not None
    assert (row.record_span.start, row.record_span.end, row.record_span.ref) == (100, 102, "TGG")
    assert expected_alt_listed(row) is recorded_genotype(row).includes_expected is None
    assert reclassify_row(row, INVESTIGATION_POLICY.thresholds(1, 1)) == row
    exact = deletion.validated_copy(update={"position": 101, "ref": "G"})
    assert _observe(deletion, exact).status == "variant_present"


def test_native_query_selects_ordered_bins_and_block_minimum(tmp_path: Path) -> None:
    vcf = tmp_path / "samples.g.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=1,length=9999>\n"
        '##INFO=<ID=END,Number=1,Type=Integer,Description="Stop">\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">\n'
        '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Quality">\n'
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depth">\n'
        '##FORMAT=<ID=MIN_DP,Number=1,Type=Integer,Description="Minimum depth">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tfirst\tchosen\n"
        "1\t101\t.\tG\tC,T,<NON_REF>\t.\t.\t.\tGT:DP:GQ:AD\t0/0:22:30:22,0,0,0\t2|0:13:2:2,0,8,.\n"
        "1\t200\t.\tA\t<NON_REF>\t.\t.\tEND=205\tGT:DP:GQ:MIN_DP\t0/0:17:55:8\t0/0:12:42:0\n"
        "1\t300\t.\tT\t<NON_REF>\t.\t.\tEND=306\tGT:DP:GQ:MIN_DP\t0/0:21:28:13\t0/0:19:56:8\n",
        encoding="utf-8",
    )
    path = pysam.tabix_index(str(vcf), preset="vcf")
    table = observe_targets_in_gvcf(
        (_target(101), _target(202), _target(302)),
        ObservationContext(
            run_id="run",
            target_list_id="targets",
            reference_genome="example",
            vcf_uri=str(path),
            sample_id="chosen",
        ),
        biotools=PysamBioToolsAdapter(),
    )
    assert table.selected_sample == "chosen"
    first, second, third = table.rows
    assert first.status == "low_confidence"
    assert (first.genotype, first.depth, first.genotype_quality) == ("2|0", 13, 2)
    assert first.allele_depths == (2, 0, 8, None) and first.min_dp is None
    assert first.observed_alt == "C,T,<NON_REF>"
    assert first.expected_alt == "T" and recorded_genotype(first).includes_expected is True
    assert second.record_span is not None and second.record_span.start == 200
    assert second.min_dp == 0 and second.allele_depths is None
    assert (second.depth, second.genotype_quality) == (12, 42) and second.observed_ref is None
    assert (third.depth, third.genotype_quality, third.min_dp) == (19, 56, 8)
    assert third.record_span and third.record_span.start == 300 and third.observed_ref is None
    assert second.status == third.status == "low_confidence"
    assert InvestigationTable.model_validate_json(table.model_dump_json()) == table


def test_native_record_keeps_the_first_phase_and_ignores_info_depth(tmp_path: Path) -> None:
    from traceome.workflows.evidence import decoded_gt

    vcf = tmp_path / "phase.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.5\n"
        "##contig=<ID=1,length=9999>\n"
        '##INFO=<ID=DP,Number=1,Type=Integer,Description="Across samples">\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Quality">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tfirst\tchosen\n"
        "1\t101\t.\tG\tC,T\t.\tPASS\tDP=99\tGT:GQ\t0/0:20\t|0/1/2:35\n"
        "1\t102\t.\tG\tC,T\t.\tPASS\tDP=88\tGT:GQ\t0/0:20\t/2|1:44\n",
        encoding="utf-8",
    )
    table = observe_targets_in_gvcf(
        (_target(101), _target(102)),
        ObservationContext(
            run_id="run",
            target_list_id="targets",
            reference_genome="example",
            vcf_uri=str(pysam.tabix_index(str(vcf), preset="vcf")),
            sample_id="chosen",
        ),
        biotools=PysamBioToolsAdapter(),
    )
    read = InvestigationTable.model_validate_json(table.model_dump_json())
    for row, gt, decoded in zip(read.rows, ("|0/1/2", "/2|1"), ("|G/C/T", "/T|C"), strict=True):
        assert row.genotype is not None and row.genotype == gt and row.depth is None
        call = recorded_genotype(row)
        assert call.alleles and call.includes_expected
        assert decoded_gt(row.genotype, call.alleles) == decoded


@pytest.mark.parametrize("alt", ["G", "g,T", "C,G"])
def test_neither_case_nor_a_later_bin_can_turn_the_file_ref_into_an_alt(alt: str) -> None:
    line = f".\t1\t101\t.\tG\t{alt}\t.\tPASS\t.\tGT:DP:GQ\t0/1:30:40\n"
    with pytest.raises(ProviderError, match="malformed_observation_row"):
        parse_bcftools_rows(line.encode())


def test_truncated_sample_cannot_be_read_as_another_sample() -> None:
    with pytest.raises(ProviderError, match="malformed_observation_row"):
        parse_bcftools_rows(
            b".\t1\t101\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:12:15\t0/0:39\n", sample_index=1
        )


@pytest.mark.parametrize(("gt", "encoded"), [("0/2", None), ("0/3", None), ("1/.", True)])
def test_partial_or_unidentified_call_has_no_definitive_status(
    gt: str, encoded: bool | None
) -> None:
    from traceome.workflows.evidence import called_genotype

    record = FlankingRecord(
        contig="1",
        position=101,
        ref="G",
        alt="T,<NON_REF>",
        genotype=gt,
        depth=30,
        genotype_quality=50,
    )
    row = _observe(record)
    assert row.status == "low_confidence"
    assert row.genotype == gt
    assert recorded_genotype(row).includes_expected is encoded
    assert called_genotype(row).includes_expected is None
    assert reclassify_row(row, INVESTIGATION_POLICY.thresholds(1, 1)) == row


def test_split_records_are_selected_by_the_named_allele_before_file_order() -> None:
    other = FlankingRecord(
        contig="1",
        position=101,
        ref="G",
        alt="C",
        genotype="0/1",
        depth=30,
        genotype_quality=50,
        allele_depths=(14, 16),
    )
    named = other.validated_copy(update={"alt": "T", "depth": 3, "allele_depths": (1, 2)})
    for records in ((other, named), (named, other)):
        row = _observe(*records)
        assert row.observed_alt == "T" and row.status == "low_confidence"
        assert (row.depth, row.allele_depths) == (3, (1, 2))
        assert recorded_genotype(row).includes_expected is True


def test_reopening_rejects_an_omitted_or_lower_priority_record() -> None:
    from traceome.workflows.evidence import consistent_alleles

    other = FlankingRecord(
        contig="1", position=101, ref="G", alt="C", genotype="0/1", depth=30, genotype_quality=50
    )
    named = other.validated_copy(update={"alt": "T", "depth": 3})
    for available in ((other, named), (named, other)):
        saved = {"flanking_records": available, "truncated_flanking_count": 0}
        assert consistent_alleles(_observe(named).validated_copy(update=saved))
        assert not consistent_alleles(_observe(other).validated_copy(update=saved))
        assert not consistent_alleles(_observe().validated_copy(update=saved))


def test_spans_cannot_relabel_an_overlap_or_change_a_recorded_block_end() -> None:
    from pydantic import ValidationError

    record = FlankingRecord(
        contig="1", position=100, ref="T", alt="<NON_REF>", end_position=120, genotype="0/0"
    )
    with pytest.raises(ValidationError, match="end"):
        record.validated_copy(update={"end_position": 99})
    block = _observe(record)
    with pytest.raises(ValidationError, match="end"):
        block.validated_copy(update={"block_end": 119})
    with pytest.raises(ValidationError, match="start"):
        block.validated_copy(update={"record_kind": "exact_record", "observed_alt": "C"})


def test_sample_fields_never_borrow_site_counts_or_another_sample_block(tmp_path: Path) -> None:
    from traceome.workflows.evidence import called_genotype, read_counts

    vcf = tmp_path / "fields.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.5\n"
        "##contig=<ID=1,length=2000>\n"
        '##INFO=<ID=DP,Number=1,Type=Integer,Description="Total">\n'
        '##INFO=<ID=AD,Number=R,Type=Integer,Description="Site counts">\n'
        '##INFO=<ID=END,Number=1,Type=Integer,Description="Index end">\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Quality">\n'
        '##FORMAT=<ID=LEN,Number=1,Type=Integer,Description="Length">\n'
        '##FORMAT=<ID=FT,Number=1,Type=String,Description="Sample filter">\n'
        '##FILTER=<ID=Bias,Description="Biased">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n"
        "1\t101\t.\tG\tT\t.\tPASS\tDP=98;AD=90,8\tGT:GQ\t0/0:99\t0/1:44\n"
        "1\t110\t.\tG\tT,C\t.\tBias\t.\tGQ:FT\t88:PASS\t77:Bias\n"
        "1\t120\t.\tG\tT,C\t.\t.\t.\tGT:GQ\t.:88\t.:77\n"
        "1\t130\t.\tG\t<NON_REF>\t.\t.\tEND=138\tGT:GQ:LEN\t0/0:60:9\t0/0:66:2\n"
        "1\t150\t.\tG\t<*>\t.\tPASS\tEND=158\tGT:GQ:LEN\t0/0:60:2\t0/0:66:9\n",
        encoding="utf-8",
    )
    table = observe_targets_in_gvcf(
        tuple(_target(i) for i in (101, 110, 120, 131, 132, 138, 158, 159)),
        ObservationContext(
            run_id="demo",
            target_list_id="targets",
            reference_genome="example",
            vcf_uri=pysam.tabix_index(str(vcf), preset="vcf"),
            sample_id="B",
        ),
        biotools=PysamBioToolsAdapter(),
    )
    counts, absent, explicit, end, after, beyond, alias, out = table.rows
    assert (counts.genotype, counts.depth, counts.allele_depths) == ("0/1", None, None)
    assert counts.genotype_quality == 44 and counts.status == "low_confidence"
    assert not read_counts(counts)
    assert absent.genotype is None and explicit.genotype == "."
    assert absent.site_filter == absent.sample_filter == "Bias"
    assert called_genotype(absent).includes_expected is None
    assert end.block_end == 131 and alias.block_end == 158
    assert end.record_kind == alias.record_kind == "reference_block"
    assert after.record_kind == beyond.record_kind == out.record_kind == "none"


@pytest.mark.parametrize(("site", "sample"), [("Bias", "PASS"), ("PASS", "Bias"), ("Bias", "Bias")])
def test_failed_filters_remain_visible_and_disqualify_an_otherwise_supported_gt(
    site: str, sample: str
) -> None:
    from traceome.workflows.evidence import called_genotype, record_details

    record = parse_bcftools_rows(
        f".\t1\t101\t.\tG\tT\t.\t{site}\t.\tGT:DP:GQ:FT\t0/1:26:62:{sample}\n".encode()
    )[0]
    row = _observe(record)
    assert row.status == "low_confidence"
    assert (row.site_filter, row.sample_filter) == (site, sample)
    assert "Bias" in " ".join(record_details(row))
    assert recorded_genotype(row).includes_expected is True
    assert called_genotype(row).includes_expected is None
    assert reclassify_row(row, INVESTIGATION_POLICY.thresholds(1, 1)) == row


def test_competing_records_cannot_support_a_site_wide_reference_call() -> None:
    from traceome.workflows.evidence import called_genotype

    other = FlankingRecord(
        contig="1", position=101, ref="G", alt="C", genotype="0/1", depth=33, genotype_quality=88
    )
    named = other.validated_copy(update={"alt": "T", "genotype": "0/0", "depth": 19})
    for order in ((other, named), (named, other)):
        row = _observe(*order)
        assert row.observed_alt == "T" and row.genotype == "0/0" and row.depth == 19
        assert row.status == "different_allele_or_anomaly"
        assert "other record" in (row.resolution_note or "")
        assert called_genotype(row).includes_expected is None
        assert reclassify_row(row, INVESTIGATION_POLICY.thresholds(1, 1)) == row
        with pytest.raises(ProviderError, match="ambiguous_observation"):
            classify_target_observation(
                _target(101).validated_copy(update={"alt": None}),
                order,
                thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
                window_flank_bases=0,
                region_record_limit=1,
            )


def test_small_window_keeps_the_file_call_that_rules_out_reference() -> None:
    upstream, named, competing = parse_bcftools_rows(
        b".\t1\t99\t.\tA\tC\t.\tPASS\t.\tGT:DP:GQ\t0/1:12:21\n"
        b".\t1\t101\t.\tG\tT\t.\tPASS\t.\tGT:DP:GQ\t0/0:20:60\n"
        b".\t1\t101\t.\tG\tC\t.\tPASS\t.\tGT:DP:GQ\t0/1:32:71\n"
    )
    for order in ((upstream, named, competing), (upstream, competing, named)):
        row = classify_target_observation(
            _target(101),
            order,
            thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
            window_flank_bases=3,
            region_record_limit=1,
        )
        assert (row.observed_alt, row.genotype) == ("T", "0/0")
        assert row.allele_concordance == "competing_call"
        assert row.flanking_records == (competing,)
        assert row.truncated_flanking_count == 2


def test_bad_bin_shape_and_zero_quality_anomalies_are_not_usable_calls() -> None:
    from traceome.workflows.evidence import called_genotype, read_counts

    row = _observe(
        FlankingRecord(
            contig="1",
            position=101,
            ref="G",
            alt="*,T",
            genotype="0/1",
            depth=22,
            genotype_quality=0,
            allele_depths=(9, 9),
        )
    )
    assert row.allele_depths == (9, 9)
    assert not row.has_allele_depths
    assert "expected 3" in str(read_counts(row))
    assert called_genotype(row).includes_expected is None


def test_block_minimum_is_not_a_site_depth() -> None:
    from traceome.workflows.evidence import coverage_statement

    row = _observe(
        FlankingRecord(
            contig="1",
            position=96,
            end_position=106,
            ref="G",
            alt="<NON_REF>",
            genotype="0/0",
            depth=30,
            genotype_quality=80,
            min_dp=1,
        )
    )
    assert (row.depth, row.min_dp) == (30, 1)
    assert row.status == "low_confidence"
    assert "block" in str(coverage_statement(row)) and "site" in str(coverage_statement(row))
    assert (
        reclassify_row(row, INVESTIGATION_POLICY.thresholds(1, 1)).status == "reference_confirmed"
    )
