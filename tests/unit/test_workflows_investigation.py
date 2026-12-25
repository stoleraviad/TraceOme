"""Unit, offline E2E, and real C bcftools tests for Stage 3 (``workflows.investigation``) — Slice 4D."""

import asyncio
import json
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import pysam
import pytest
from pydantic import JsonValue
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.support.execution import (
    approve_proposal,
    execution_summary,
)
from tests.support.fakes import Faulty, InMemoryBioTools
from tests.support.investigation import trace_from_events
from tests.support.reviews import gate3_subject

from traceome.adapters.biotools import PysamBioToolsAdapter
from traceome.adapters.fakes import (
    InMemoryObjectStore,
    InMemoryVariantSource,
)
from traceome.domain.agent import ItemProgress
from traceome.domain.agent_records import ToolCallRecordedPayload
from traceome.domain.contracts import (
    ArtifactIdentity,
    ArtifactProof,
    canonical_json_digest,
    crc32c_base64,
)
from traceome.domain.evidence import Claim, EvidenceIndex
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import (
    RunAssembly,
    RunRequest,
    StageCompleted,
    StagePausedForReview,
    StageStopped,
    TargetList,
    TargetSite,
    VerifiedExecutionOutputs,
)
from traceome.domain.observations import (
    GVCF_OBSERVATION_TABLE_EVENT,
    FlankingRecord,
    InvestigationFindings,
    InvestigationTable,
    ObservedTargetRow,
    summarize_table,
)
from traceome.domain.ports import VariantPlacement, VcfHeaderInfo
from traceome.domain.review import ReviewDecision, ReviewReceipt, ReviewRequest
from traceome.domain.vocab import CONFIDENT_STATUSES, ReviewAction
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.workflows.evidence import GATE2_NOT_REQUIRED_EVENT
from traceome.workflows.fault_review import route_stage_fault
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.investigation import (
    INVESTIGATION_FAULT_OPTIONS,
    InvestigationDeps,
    ObservationContext,
    normalize_targets,
    observe_targets_in_gvcf,
    run_investigation,
)
from traceome.workflows.investigation.agents import (
    InvestigationAgentDeps,
    restore_investigation_deps,
)
from traceome.workflows.investigation.models import NormalizedTarget
from traceome.workflows.investigation.observer import classify_target_observation
from traceome.workflows.investigation.table_query import TableQuery, target_detail
from traceome.workflows.milestones import (
    EXECUTION_OUTPUTS_VERIFIED_EVENT,
    RUN_REQUESTED_EVENT,
    MilestoneEventValidator,
    project_milestones,
)
from traceome.workflows.policies import INVESTIGATION_POLICY, InvestigationPolicy

UTC_STR = "2026-12-01T12:00:00.000000Z"
_RUN38 = RunAssembly(accession="GCF_000001405.40", assembly_name="GRCh38.p14")
_CHR = {"NC_000001.11": "chr1", "NC_000017.11": "chr17", "NC_012920.1": "chrM"}
"""EVA's contig aliases for GRCh38 ({RefSeq sequence: name}): how ref_on_run_fasta finds a sequence."""


def _spans(*sites: tuple[str, int, str]) -> dict[tuple[str, int, int], str]:
    """The run sequence's bases as NCBI's reference span returns them: (sequence, pos, bases)."""
    return {(seq, pos, len(bases)): bases for seq, pos, bases in sites}


def _agreeing_kw(targets: Sequence[TargetSite] = (), **kw: Any) -> dict[str, Any]:
    """Variant-source fixtures on GRCh38 whose run sequence agrees with every stated or dbSNP REF.

    For tests whose subject is not the REF check (``ref_on_run_fasta``): it seeds EVA's contig
    aliases and the bases each target's (or rsID's) placement asks for.
    """
    seq = {name: acc for acc, name in _CHR.items()}
    sites: list[tuple[str, int, str]] = [
        (seq.get(t.contig, t.contig), t.position, t.ref or "N")
        for t in targets
        if t.contig is not None and t.position is not None
    ]
    placements: list[VariantPlacement] = [p for ps in kw.get("refsnp", {}).values() for p in ps]
    sites += [(seq.get(p.contig, p.contig), p.position, p.ref or "N") for p in placements]
    kw["reference_spans"] = {**_spans(*sites), **kw.get("reference_spans", {})}
    kw.setdefault("eva_aliases", {_GRCH38: _CHR})
    return kw


def _agreeing_source(targets: Sequence[TargetSite] = (), **kw: Any) -> InMemoryVariantSource:
    return InMemoryVariantSource(**_agreeing_kw(targets, **kw))


def _place(
    targets: Sequence[TargetSite], *, variants: dict[str, Any] | None = None, **kw: Any
) -> tuple[NormalizedTarget, ...]:
    """``normalize_targets`` on GRCh38 with a run sequence that agrees with every stated REF."""
    kw.setdefault("run_assembly", _RUN38)
    return normalize_targets(targets, variants=_agreeing_source(targets, **(variants or {})), **kw)


STAGE2_LOCAL_INDEX = "/stage2/sample.g.vcf.gz.tbi"
"""Stage 2 always proves a gVCF index (``gvcf_index`` is a required output); a local one here
keeps these tests off the remote-index path, which ``test_stage3_refuses_an_unverifiable_index``
covers."""


def _seed_stage1_and_2(
    tmp_path: Path,
    *,
    targets: tuple[TargetSite, ...],
    gvcf_location: str,
    index_location: str | None = STAGE2_LOCAL_INDEX,
    index_identity: ArtifactIdentity | None = None,
    gvcf_identity: ArtifactIdentity | None = None,
) -> tuple[LocalFileStore, VerifiedExecutionOutputs, TargetList]:
    store = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
    run_id = store.journey_id
    src_ev = str(uuid4())
    fq_path = tmp_path / "fq_R1.fastq"
    fq_path.write_bytes(b"@r1\nACGT\n+\nIIII\n")
    fq = inspect_fastq_input(str(fq_path))
    req = RunRequest(
        run_id=run_id,
        sample_id="NA12878",
        fastq_inputs=(fq,),
        research_question="Inspect target panel on GRCh38",
        requested_by="researcher@lab.org",
        requested_at=UTC_STR,
    )
    store.append(
        RUN_REQUESTED_EVENT,
        req.model_dump(mode="json"),
        event_id=src_ev,
    )
    plan, tlist = approve_proposal(store, targets)
    plan_id, plan_digest = plan.plan_id, plan.plan_digest

    ident = gvcf_identity or ArtifactIdentity(byte_count=2048, crc32c="4waSgw==")
    proofs = [
        ArtifactProof(
            identity=ident,
            location=gvcf_location,
            producer="parabricks-worker",
            expected_identity=ident,
        )
    ]
    if index_location == STAGE2_LOCAL_INDEX:
        index_location = (
            "/stage2/" + gvcf_location.rsplit("/", 1)[-1] + ".tbi"
            if gvcf_location.startswith("s3://")
            else gvcf_location + ".tbi"
        )
    if index_location is not None:
        ident = index_identity or ident
        proofs.append(
            ArtifactProof(
                identity=ident,
                location=index_location,
                producer="parabricks-worker",
                expected_identity=ident,
            )
        )
    outputs = VerifiedExecutionOutputs(
        execution_summary=execution_summary().validated_copy(
            update={"output_roles": ("gvcf", "gvcf_index") if index_location else ("gvcf",)}
        ),
        run_id=run_id,
        plan_id=plan_id,
        plan_digest=plan_digest,
        reference_genome="GCF_000001405.40",
        run_assembly=RunAssembly(accession="GCF_000001405.40", assembly_name="GRCh38.p14"),
        outputs=tuple(proofs),
    )
    store.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, outputs.model_dump(mode="json"))
    return store, outputs, tlist


def test_stage3_least_privilege_has_no_compute_job_port() -> None:
    assert "compute" not in InvestigationDeps.__dataclass_fields__


def test_target_detail_shows_the_nearest_flanking_records_and_cuts_the_rest() -> None:
    """An overlapping deletion has distance zero even when its start is upstream."""

    def record(position: int, ref: str = "A") -> FlankingRecord:
        return FlankingRecord(contig="chr1", position=position, ref=ref, alt="G")

    positions = (97, 98, 99, 101, 102, 103, 130)
    row = ObservedTargetRow(
        target_id="T-0001",
        label="chr1:100 A>G",
        contig="chr1",
        position=100,
        claim_id="a" * 64,
        verdict="verified",
        status="reference_confirmed",
        record_kind="reference_block",
        observed_alt="<NON_REF>",
        block_end=101,
        flanking_records=(*map(record, positions), record(96, ref="GATCAG")),
    )
    detail = target_detail(row)
    assert [r["position"] for r in detail["flanking_records"]] == [96, 97, 98, 99, 101, 102]  # type: ignore[union-attr]
    assert detail["flanking_total_count"] == 8
    assert detail["cut"]["omitted_count"] == 2  # type: ignore[index]
    assert "include_all_flanking=True" in detail["cut"]["read_with"]  # type: ignore[index]

    full = target_detail(row, include_all_flanking=True)
    assert len(full["flanking_records"]) == 8 and full["cut"] is None  # type: ignore[arg-type]

    capped = row.validated_copy(update={"truncated_flanking_count": 5})
    for include_all, omitted in [(True, 5), (False, 7)]:
        detail = target_detail(capped, include_all_flanking=include_all)
        assert detail["flanking_total_count"] == 13
        cut = detail["cut"]
        assert isinstance(cut, dict) and cut["omitted_count"] == omitted
        assert "5" in cut["why"] and "inspect_gvcf_window" in cut["read_with"]
        assert ("include_all_flanking" in cut["read_with"]) != include_all


def test_deterministic_normalization_bcftools_observation_and_query_paging() -> None:
    variants = InMemoryVariantSource(
        refsnp={
            "rs100": (
                VariantPlacement(
                    variant_id="rs100",
                    assembly_accession="GCF_000001405.40",
                    contig="NC_000017.11",
                    position=43094464,
                    ref="G",
                    alt="A",
                    source="ncbi_dbsnp",
                ),
            ),
        },
        eva_aliases={"GCF_000001405.40": {"NC_000017.11": "chr17"}},
        reference_spans=_spans(
            ("NC_000017.11", 43094464, "G"),
            ("NC_000017.11", 43095050, "C"),
            ("NC_000017.11", 43096000, "T"),
        ),
    )
    targets = (
        TargetSite(label="rs100", source="user_request", stated_assembly="GRCh38", gene="BRCA1"),
        TargetSite(
            label="homref-block-site",
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr17",
            position=43095050,
            gene="BRCA1",
        ),
        TargetSite(
            label="low-dp-site",
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr17",
            position=43096000,
            gene="BRCA1",
        ),
        TargetSite(label="mystery-gene-X", source="user_request", stated_assembly="GRCh38"),
    )

    normalized = normalize_targets(
        targets,
        run_assembly=_RUN38,
        header_contigs=("chr17",),
        variants=variants,
        policy=InvestigationPolicy(lookups_in_flight=3),
    )
    assert [n.target_id for n in normalized] == ["T-0001", "T-0002", "T-0003", "T-0004"]
    assert normalized[0].contig == "chr17"
    assert normalized[0].position == 43094464
    assert [n.verdict for n in normalized] == ["verified", "verified", "verified", "stated"]

    bcftools_stdout = (
        b".\tchr17\t43094464\t.\tG\tA,<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/1:35:99\n"
        b"43095100\tchr17\t43095000\t.\tC\t<NON_REF>\t.\tPASS\tEND=43095100\tGT:DP:GQ\t0/0:28:60\n"
        b".\tchr17\t43096000\t.\tT\t<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/0:4:12\n"
    )
    biotools = InMemoryBioTools(
        headers={
            "s3://runs/sample.g.vcf.gz": VcfHeaderInfo(
                samples=("NA12878",), contigs=("chr17",), raw_header="##fileformat=VCFv4.2\n"
            )
        },
        region_outputs={"s3://runs/sample.g.vcf.gz": bcftools_stdout},
    )

    table = observe_targets_in_gvcf(
        normalized,
        ObservationContext(
            run_id=str(uuid4()),
            target_list_id=str(uuid4()),
            reference_genome="GCF_000001405.40",
            vcf_uri="s3://runs/sample.g.vcf.gz",
        ),
        biotools=biotools,
    )
    by_id = {r.target_id: r for r in table.rows}
    assert by_id["T-0001"].status == "variant_present"
    assert by_id["T-0001"].genotype == "0/1"
    assert by_id["T-0002"].status == "reference_confirmed"
    assert by_id["T-0002"].block_end == 43095100
    assert by_id["T-0003"].status == "low_confidence"
    assert (by_id["T-0004"].status, by_id["T-0004"].key) == (None, "stated")

    summary = summarize_table(table)
    assert summary.status_counts == {
        "variant_present": 1,
        "reference_confirmed": 1,
        "low_confidence": 1,
        "stated": 1,
    }
    page = TableQuery(gene="BRCA1", sort_by="dp_asc", limit=2).page(table)
    assert page["total_matched"] == 3
    assert page["returned_count"] == 2
    assert page["cut"] is not None
    assert page["cut"]["omitted_count"] == 1  # type: ignore[index]
    assert isinstance(page["cut"], dict)
    assert (
        page["cut"]["read_with"] == "query_table(gene='BRCA1', sort_by='dp_asc', offset=2, limit=2)"
    )
    assert TableQuery(max_dp=0).page(table)["total_matched"] == 0
    assert TableQuery(max_gq=12).page(table)["total_matched"] == 1


def test_stage3_bulk_grouping_batch_of_1_deep_dive_adr0051_guard_and_gate2_amendment(
    tmp_path: Path,
) -> None:
    routine_targets = tuple(
        TargetSite(
            label=f"homref-{i}",
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr17",
            position=43095010 + i,
        )
        for i in range(30)
    )
    all_targets = (
        TargetSite(
            label="BRCA1-alt",
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr17",
            position=43094464,
            ref="G",
            alt="A",
        ),
        TargetSite(
            label="low-cov-site",
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr17",
            position=43096000,
        ),
        TargetSite(label="ambiguous-site", source="user_request", stated_assembly="GRCh38"),
        *routine_targets,
    )

    gvcf_uri = "s3://traceome-runs/sample.g.vcf.gz"
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path, targets=all_targets, gvcf_location=gvcf_uri
    )

    bcftools_stdout = (
        b".\tchr17\t43094464\t.\tG\tA,<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/1:35:99\n"
        b"43095200\tchr17\t43095000\t.\tC\t<NON_REF>\t.\tPASS\tEND=43095200\tGT:DP:GQ\t0/0:32:75\n"
        b".\tchr17\t43096000\t.\tT\t<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/0:6:25\n"
        b".\tchr17\t43097000\t.\tA\tG,<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t1/1:40:99\n"
    )
    biotools = InMemoryBioTools(
        headers={
            gvcf_uri: VcfHeaderInfo(
                samples=("NA12878",), contigs=("chr17",), raw_header="##fileformat=VCFv4.2\n"
            )
        },
        region_outputs={gvcf_uri: bcftools_stdout},
    )
    variants = _agreeing_source(
        all_targets,
        refsnp={
            "rs999": (
                VariantPlacement(
                    variant_id="rs999",
                    assembly_accession="GCF_000001405.40",
                    contig="chr17",
                    position=43097000,
                    ref="A",
                    alt="G",
                    source="ncbi_dbsnp",
                ),
            )
        },
    )

    tried_clinical_verdict = {"done": False}

    def fake_investigation_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        called = [
            (p.tool_name, str(p.args))
            for m in messages
            if isinstance(m, ModelResponse)
            for p in m.parts
            if isinstance(p, ToolCallPart)
        ]
        if not any(n == "get_target_detail" for n, _ in called):
            return ModelResponse(parts=[ToolCallPart("get_target_detail", {"target_id": "T-0002"})])
        if not any(n == "load_capability" and "bcftools_window_inspect" in a for n, a in called):
            return ModelResponse(
                parts=[ToolCallPart("load_capability", {"id": "bcftools_window_inspect"})]
            )
        if not any(n == "inspect_gvcf_window" for n, _ in called):
            return ModelResponse(
                parts=[
                    ToolCallPart("inspect_gvcf_window", {"target_id": "T-0002", "flank_bases": 150})
                ]
            )
        if not any(n == "group_rows_by_filter" for n, _ in called):
            return ModelResponse(
                parts=[ToolCallPart("group_rows_by_filter", {"statuses": ["low_confidence"]})]
            )
        if not any(n == "flag_for_researcher_review" for n, _ in called):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "flag_for_researcher_review",
                        {
                            "target_ids": ["T-0003"],
                            "reason": "Target label could not be placed unambiguously on GRCh38.",
                        },
                    )
                ]
            )
        has_adr0051_retry = any(
            isinstance(p, ToolReturnPart) and "ADR 0051" in str(p.content)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
        )
        if not tried_clinical_verdict["done"] and not has_adr0051_retry:
            tried_clinical_verdict["done"] = True
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {
                            "summary": "BRCA1-alt is likely pathogenic.",
                            "review_reason": "BRCA1-alt needs a look.",
                        },
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "summary": [{"group": "all", "check": "outcome"}],
                        "review_reason": {"group": "flagged", "check": "outcome"},
                    },
                )
            ]
        )

    deps = InvestigationDeps(
        biotools=biotools,
        variants=variants,
        artifacts=store,
        model=FunctionModel(fake_investigation_model),
        policy=InvestigationPolicy(lookups_in_flight=3),
    )

    out1 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(out1, StagePausedForReview)
    assert out1.review_request.stage == "investigation"
    assert out1.review_request.subject["flagged_targets"] == ["T-0003"]
    assert any(ev.event_type == GVCF_OBSERVATION_TABLE_EVENT for ev in store.events())

    engine = ReviewEngine(store)
    p1 = engine.project().pending_for_stage("investigation")[0]
    engine.record_decision(
        p1.request_event_id,
        ReviewDecision(
            request_id=p1.request.request_id,
            basis_digest=p1.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"target_hints": ["rs999"], "minimum_depth": 5},
        ),
    )
    out2 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(out2, StagePausedForReview)
    tbl_summary = out2.review_request.subject["table_summary"]
    assert tbl_summary["total_targets"] == 34  # type: ignore[index]
    assert tbl_summary["status_counts"]["variant_present"] == 2  # type: ignore[index]
    assert tbl_summary["status_counts"]["reference_confirmed"] == 31  # type: ignore[index]

    p2 = engine.project().pending_for_stage("investigation")[0]
    engine.record_decision(
        p2.request_event_id,
        ReviewDecision(
            request_id=p2.request.request_id,
            basis_digest=p2.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    out3 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(out3, StageCompleted)
    assert out3.handoff.approval_receipt is not None
    assert project_milestones(store.events()).investigation_outcome == out3.handoff


def test_stage3_real_native_c_bcftools_preserves_gvcf_info_end_blocks(tmp_path: Path) -> None:
    """Real C bcftools/htslib 1.24 integration test against a bgzip+tabix gVCF with INFO/END."""
    vcf_plain = tmp_path / "sample.g.vcf"
    vcf_plain.write_text(
        "##fileformat=VCFv4.2\n"
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End position">\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">\n'
        '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">\n'
        "##contig=<ID=chr17,length=83257441>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\n"
        "chr17\t1000\t.\tG\tA,<NON_REF>\t99\tPASS\t.\tGT:DP:GQ\t0/1:35:99\n"
        "chr17\t2000\t.\tC\t<NON_REF>\t.\t.\tEND=2500\tGT:DP:GQ\t0/0:28:60\n",
        encoding="utf-8",
    )
    vcf_gz = tmp_path / "sample.g.vcf.gz"
    pysam.tabix_compress(str(vcf_plain), str(vcf_gz), force=True)
    pysam.tabix_index(str(vcf_gz), preset="vcf", force=True)

    adapter = PysamBioToolsAdapter()
    normalized = _place(
        (
            TargetSite(
                label="alt-1000",
                source="user_request",
                stated_assembly="GRCh38",
                contig="chr17",
                position=1000,
                ref="G",
                alt="A",
            ),
            TargetSite(
                label="homref-mid-block-2250",
                source="user_request",
                stated_assembly="GRCh38",
                contig="chr17",
                position=2250,
            ),
        ),
        run_assembly=_RUN38,
        header_contigs=("chr17",),
        variants={},
    )
    table = observe_targets_in_gvcf(
        normalized,
        ObservationContext(
            run_id=str(uuid4()),
            target_list_id=str(uuid4()),
            reference_genome="GCF_000001405.40",
            vcf_uri=str(vcf_gz),
        ),
        biotools=adapter,
    )
    by_label = {row.label: row for row in table.rows}
    assert by_label["alt-1000"].status == "variant_present"
    assert by_label["alt-1000"].genotype == "0/1"
    assert by_label["homref-mid-block-2250"].status == "reference_confirmed"
    assert by_label["homref-mid-block-2250"].block_end == 2500
    assert by_label["homref-mid-block-2250"].depth == 28
    assert by_label["homref-mid-block-2250"].genotype_quality == 60


def test_stage3_adr0051_guardrails_block_snake_case_acmg_terms() -> None:
    """B1: the shared ADR 0051 guard catches snake_case/ACMG verdict terms in agent prose."""
    from traceome.domain.provenance import find_clinical_verdict_violation

    for forbidden in (
        "pathogenic_variants",
        "likely_pathogenic",
        "pathogenicVariants",
        "likelypathogenic",
        "Pathogenic1",
        "benign_calls",
        "pathogenicity is high",
        "VUS",
        "variant of uncertain significance",
        "deleterious",
        "disease-associated",
        "causative mutation",
        "ACMG class 4",
    ):
        assert find_clinical_verdict_violation(forbidden) is not None, forbidden

    for allowed in (
        "high_confidence_variants",
        "confirmed_reference",
        "low_coverage_uncertain",
        "Observed 0/1 at chr17:43094464 with DP=38, GQ=99.",
    ):
        assert find_clinical_verdict_violation(allowed) is None, allowed


def test_stage3_allele_concordance_multisample_and_contig_chr_aliasing() -> None:
    """B3 + B7 + D4 + Q-1 + S8 + S9: allele concordance, chr/chrM aliasing, multi-sample fail-closed."""

    from traceome.domain.observations import FlankingRecord
    from traceome.workflows.investigation.observer import classify_target_observation

    rec_wrong_alt = FlankingRecord(
        contig="chr1",
        position=100,
        ref="A",
        alt="G,<NON_REF>",
        genotype="0/1",
        depth=40,
        genotype_quality=99,
    )
    row_alt = classify_target_observation(
        NormalizedTarget(
            target_id="T-0001",
            label="rs1",
            contig="chr1",
            position=100,
            ref="A",
            alt="T",
            claim_id="0" * 64,
            verdict="verified",
        ),
        (rec_wrong_alt,),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=100,
        region_record_limit=50,
    )
    assert row_alt.status == "different_allele_or_anomaly"
    assert row_alt.allele_concordance == "different_alt"

    rec_ref_bad = FlankingRecord(
        contig="chr1", position=100, ref="C", alt="T", genotype="0/1", depth=40, genotype_quality=99
    )
    row_ref = classify_target_observation(
        NormalizedTarget(
            target_id="T-0002",
            label="rs2",
            contig="chr1",
            position=100,
            ref="A",
            alt="T",
            claim_id="0" * 64,
            verdict="verified",
        ),
        (rec_ref_bad,),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=100,
        region_record_limit=50,
    )
    assert row_ref.status == "different_allele_or_anomaly"
    assert row_ref.allele_concordance == "ref_mismatch"

    rec_star = FlankingRecord(
        contig="chr1", position=100, ref="A", alt="*", genotype="1/1", depth=40, genotype_quality=99
    )
    row_star = classify_target_observation(
        NormalizedTarget(
            target_id="T-0003",
            label="rs3",
            contig="chr1",
            position=100,
            ref="A",
            alt="T",
            claim_id="0" * 64,
            verdict="verified",
        ),
        (rec_star,),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=100,
        region_record_limit=50,
    )
    assert row_star.status == "different_allele_or_anomaly"
    assert row_star.allele_concordance == "spanning_deletion"

    homref_target = NormalizedTarget(
        target_id="T-0004",
        label="chr1:250",
        contig="chr1",
        position=250,
        claim_id="0" * 64,
        verdict="verified",
    )
    rec_exact_boundary = FlankingRecord(
        contig="chr1",
        position=200,
        end_position=300,
        ref="A",
        alt="<NON_REF>",
        genotype="0/0",
        depth=10,
        genotype_quality=20,
    )
    row_exact = classify_target_observation(
        homref_target,
        (rec_exact_boundary,),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=100,
        region_record_limit=50,
    )
    assert row_exact.status == "reference_confirmed"

    rec_zero_dp_high_gq = FlankingRecord(
        contig="chr1",
        position=200,
        end_position=300,
        ref="A",
        alt="<NON_REF>",
        genotype="0/0",
        depth=0,
        genotype_quality=50,
    )
    row_zero = classify_target_observation(
        homref_target,
        (rec_zero_dp_high_gq,),
        thresholds=INVESTIGATION_POLICY.thresholds(0, 0),
        window_flank_bases=100,
        region_record_limit=50,
    )
    assert row_zero.status == "no_coverage"

    variants = {
        "refsnp": {
            "rs10": (
                VariantPlacement(
                    variant_id="rs10",
                    assembly_accession="GCF_000001405.40",
                    contig="NC_000017.11",
                    position=1234,
                    ref="G",
                    alt="A",
                    source="ncbi_variation",
                ),
            )
        },
    }
    norm = _place(
        (
            TargetSite(label="rs10", source="user_request", stated_assembly="GRCh38"),
            TargetSite(
                label="chrM:100",
                source="user_request",
                stated_assembly="GRCh38",
                contig="chrM",
                position=100,
            ),
        ),
        run_assembly=_RUN38,
        header_contigs=("17", "MT"),
        variants=variants,
    )
    assert norm[0].verdict == "verified" and norm[0].contig == "17"
    assert norm[1].verdict == "verified" and norm[1].contig == "MT"

    # Reverse EVA alias lookup: EVA returns {"NC_003283.11": "V"}, mapping "V"/"chrV" -> RefSeq header.
    celegans_variants = {
        "eva_aliases": {"GCF_000002985.6": {"NC_003283.11": "V", "NC_003284.9": "X"}},
        "reference_spans": _spans(("NC_003283.11", 2129317, "C"), ("NC_003284.9", 765242, "C")),
    }
    ce_norm = _place(
        (
            TargetSite(
                label="V:2129317 C>T",
                source="user_request",
                stated_assembly="WBcel235",
                contig="V",
                position=2129317,
                ref="C",
                alt="T",
            ),
            TargetSite(
                label="chrX:765242 C>A",
                source="user_request",
                stated_assembly="WBcel235",
                contig="chrX",
                position=765242,
                ref="C",
                alt="A",
            ),
        ),
        run_assembly=RunAssembly(accession="GCF_000002985.6", assembly_name="WBcel235"),
        header_contigs=("NC_003283.11", "NC_003284.9"),
        variants=celegans_variants,
    )
    assert ce_norm[0].verdict == "verified" and ce_norm[0].contig == "NC_003283.11"
    assert ce_norm[1].verdict == "verified" and ce_norm[1].contig == "NC_003284.9"

    multi_bio = InMemoryBioTools(
        headers={
            "s3://b/multi.g.vcf.gz": VcfHeaderInfo(
                contigs=("17",),
                samples=("S1", "S2"),
                raw_header="#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n",
            )
        },
        region_outputs={
            "s3://b/multi.g.vcf.gz": b".\t17\t1234\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/0:30:90\t1/1:42:99\n"
        },
    )
    with pytest.raises(ProviderError, match="multisample_vcf_ambiguous_sample"):
        observe_targets_in_gvcf(
            (norm[0],),
            ObservationContext(
                run_id=str(uuid4()),
                target_list_id=str(uuid4()),
                reference_genome="GCF_000001405.40",
                vcf_uri="s3://b/multi.g.vcf.gz",
                sample_id="UNKNOWN",
            ),
            biotools=multi_bio,
        )
    tbl_s2 = observe_targets_in_gvcf(
        (norm[0],),
        ObservationContext(
            run_id=str(uuid4()),
            target_list_id=str(uuid4()),
            reference_genome="GCF_000001405.40",
            vcf_uri="s3://b/multi.g.vcf.gz",
            sample_id="S2",
        ),
        biotools=multi_bio,
    )
    assert tbl_s2.rows[0].genotype == "1/1"
    assert tbl_s2.rows[0].status == "variant_present"


def test_stage3_per_target_lookup_fault_isolation_non_sticky_amend_and_claim_check(
    tmp_path: Path,
) -> None:
    from traceome.domain.contracts import canonical_json

    source = _agreeing_source(
        refsnp={
            "rs100": (
                VariantPlacement(
                    variant_id="rs100",
                    assembly_accession="GCF_000001405.40",
                    contig="chr1",
                    position=500,
                    ref="G",
                    alt="A",
                    source="ncbi_variation",
                ),
            )
        },
    )
    # rs999999999 is not in dbSNP, and EVA times out on the fallback lookup.
    timeout = ProviderError("transient", "eva_timeout")
    variants = Faulty(source, {("fetch_eva_variant", 0): timeout}).port
    gvcf_uri = "s3://bucket/sample.g.vcf.gz"
    bio = InMemoryBioTools(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",),
                samples=("NA12878",),
                raw_header="#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\n",
            )
        },
        region_outputs={gvcf_uri: b".\tchr1\t500\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:35:99\n"},
    )
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path,
        targets=(
            TargetSite(label="rs100", source="user_request", stated_assembly="GRCh38"),
            TargetSite(label="rs999999999", source="user_request", stated_assembly="GRCh38"),
        ),
        gvcf_location=gvcf_uri,
    )

    def _group_all(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        done = sum(
            1
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart)
        )
        if done == 0:
            return ModelResponse(
                parts=[ToolCallPart("group_rows_by_filter", {"statuses": ["unresolvable"]})]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "summary": [{"group": "all", "check": "outcome"}],
                    },
                )
            ]
        )

    deps = InvestigationDeps(
        biotools=bio,
        variants=variants,
        artifacts=store,
        model=FunctionModel(_group_all),
    )

    paused1 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(paused1, StagePausedForReview)
    groups = paused1.review_request.subject["unverified_groups"]
    assert isinstance(groups, list) and len(groups) == 1
    assert groups[0]["verdict"] == "unresolvable"  # type: ignore[index]
    assert [t["target_id"] for t in groups[0]["targets"]] == ["T-0002"]  # type: ignore[index]
    assert "eva_timeout" in groups[0]["targets"][0]["note"]  # type: ignore[index]

    draft_ev = [ev for ev in store.events() if ev.event_type == "InvestigationDraftBuilt"][-1]
    assert "table_artifact_ref" in draft_ev.payload["findings"]  # type: ignore[operator]
    assert "flanking_records" not in canonical_json(draft_ev.payload["findings"])

    engine = ReviewEngine(store)
    p1 = engine.project().pending_for_stage("investigation")[0]
    engine.record_decision(
        p1.request_event_id,
        ReviewDecision(
            request_id=p1.request.request_id,
            basis_digest=p1.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"minimum_depth": 0},
        ),
    )
    paused_err = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(paused_err, StagePausedForReview)
    assert "retry" not in paused_err.review_request.legal_actions
    assert paused_err.review_request.legal_actions == ("amend", "abort")

    p_err = engine.project().pending_for_stage("investigation")[0]
    drop_receipt, _ = engine.record_decision(
        p_err.request_event_id,
        ReviewDecision(
            request_id=p_err.request.request_id,
            basis_digest=p_err.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"drop_all_unresolved": True},
        ),
    )
    completed = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(completed, StageCompleted)
    findings = completed.handoff.findings
    assert [(f.key, f.target_ids) for f in findings.sections] == [("variant_present", ("T-0001",))]
    assert findings.unreported and {
        (u.reason, u.decision_event_id) for u in findings.unreported
    } == {("dropped_at_gate2", drop_receipt.decision_event_id)}


def test_stage3_multi_round_gate2_selectors_and_gate3_replan_never_oscillate_or_resurrect(
    tmp_path: Path,
) -> None:
    """R1 regression: multi-round drop_targets / drop_all_unresolved + Gate 3 replan stay monotonic."""
    from traceome.domain.observations import InvestigationTable

    variants = _agreeing_source(  # rs2 has no dbSNP or EVA record: unresolvable
        refsnp={
            "rs1": (
                VariantPlacement(
                    variant_id="rs1",
                    assembly_accession="GCF_000001405.40",
                    contig="chr1",
                    position=100,
                    ref="G",
                    alt="A",
                    source="ncbi_variation",
                ),
            ),
            "rs3": (
                VariantPlacement(
                    variant_id="rs3",
                    assembly_accession="GCF_000001405.40",
                    contig="chr1",
                    position=300,
                    ref="C",
                    alt="T",
                    source="ncbi_variation",
                ),
            ),
        },
    )
    gvcf_uri = "s3://bucket/sample.g.vcf.gz"
    bio = InMemoryBioTools(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",),
                samples=("NA12878",),
                raw_header="#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\n",
            )
        },
        region_outputs={
            gvcf_uri: (
                b".\tchr1\t100\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:35:99\n.\tchr1\t300\t.\tC\tT\t.\tPASS\t.\tGT:DP:GQ\t0/1:40:99\n"
            )
        },
    )
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path,
        targets=(
            TargetSite(label="rs1", source="user_request", stated_assembly="GRCh38"),
            TargetSite(label="rs2", source="user_request", stated_assembly="GRCh38"),
            TargetSite(label="rs3", source="user_request", stated_assembly="GRCh38"),
        ),
        gvcf_location=gvcf_uri,
    )

    def _group_by_status(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        done = sum(
            1
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart)
        )
        if done == 0:
            return ModelResponse(
                parts=[ToolCallPart("group_rows_by_filter", {"statuses": ["unresolvable"]})]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {"summary": [{"group": "all", "check": "outcome"}]},
                )
            ]
        )

    deps = InvestigationDeps(
        biotools=bio,
        variants=variants,
        artifacts=store,
        model=FunctionModel(_group_by_status),
        policy=InvestigationPolicy(require_gate2=True),
    )

    def pause() -> list[tuple[str, str]]:
        assert isinstance(
            asyncio.run(run_investigation(outputs, tlist, store, deps)), StagePausedForReview
        )
        ev = next(
            e for e in reversed(store.events()) if e.event_type == GVCF_OBSERVATION_TABLE_EVENT
        )
        tbl = InvestigationTable.model_validate_json(store.get_bytes(ev.artifact_references[0]))
        return [(r.target_id, r.label) for r in tbl.rows]

    assert pause() == [("T-0001", "rs1"), ("T-0002", "rs2"), ("T-0003", "rs3")]
    _amend_gate2(store, {"drop_targets": ["T-0001"]})
    assert pause() == [("T-0001", "rs2"), ("T-0002", "rs3")]
    _amend_gate2(store, {"minimum_depth": 12})
    assert pause() == [("T-0001", "rs2"), ("T-0002", "rs3")]
    _amend_gate2(store, {"drop_all_unresolved": True})
    assert pause() == [("T-0001", "rs3")]
    _amend_gate2(store, {"minimum_genotype_quality": 25})
    assert pause() == [("T-0001", "rs3")]
    _decide_investigation(store, "approve")
    done = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(done, StageCompleted)
    _return_to_investigation(store, done.handoff.basis_digest)
    assert pause() == [("T-0001", "rs3")]


class _CountingBio(InMemoryBioTools):
    """Records every native bcftools call (header reads and region queries)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls: list[tuple[str, tuple[tuple[str, int, int], ...]]] = []

    def read_vcf_header(self, *args: Any, **kwargs: Any) -> VcfHeaderInfo:
        self.calls.append(("header", ()))
        return super().read_vcf_header(*args, **kwargs)

    def query_vcf_regions(self, *args: Any, **kwargs: Any) -> Any:
        regions = kwargs.get("regions", args[1] if len(args) > 1 else ())
        self.calls.append(("query", tuple((r.contig, r.start, r.end) for r in regions)))
        return super().query_vcf_regions(*args, **kwargs)


class _CountingVariants(InMemoryVariantSource):
    """Records every EVA / dbSNP lookup the normalizer makes."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls: list[tuple[str, str]] = []

    def fetch_refsnp(self, rsid: str) -> tuple[VariantPlacement, ...]:
        self.calls.append(("refsnp", rsid))
        return super().fetch_refsnp(rsid)

    def fetch_eva_variant(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("eva_variant", str(args[2] if len(args) > 2 else kwargs)))
        return super().fetch_eva_variant(*args, **kwargs)

    def fetch_eva_contig_aliases(self, assembly: str) -> Any:
        self.calls.append(("eva_aliases", assembly))
        return super().fetch_eva_contig_aliases(assembly)


_STATUS_ORDER = (
    "different_allele_or_anomaly",
    "ambiguous_finding",
    "variant_present",
    "reference_confirmed",
    "low_confidence",
    "no_coverage",
    "stated",
    "conflicted",
    "unresolvable",
)


def _group_every_status_model(log: list[str] | None = None) -> FunctionModel:
    """Groups each status present in the table summary (one section per status), then finishes."""
    import re

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions = info.instructions or ""
        if log is not None:
            log.append(instructions)
        needed = [
            s
            for s in _STATUS_ORDER
            if s not in CONFIDENT_STATUSES and re.search(rf'"{s}": \d+', instructions)
        ]
        done = any(
            isinstance(p, ToolCallPart) and p.tool_name == "group_rows_by_filter"
            for m in messages
            if isinstance(m, ModelResponse)
            for p in m.parts
        )
        if needed and not done:
            return ModelResponse(parts=[ToolCallPart("group_rows_by_filter", {"statuses": needed})])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"summary": [{"group": "all", "check": "outcome"}]},
                )
            ]
        )

    return FunctionModel(fn)


def _agent_runs(store: LocalFileStore) -> int:
    return sum(1 for e in store.events() if e.event_type == "AgentRunStarted")


def _return_to_investigation(store: LocalFileStore, basis: str) -> ReviewReceipt:
    review = ReviewEngine(store)
    question = ReviewRequest(
        kind="gate3",
        request_id=str(uuid4()),
        stage="reporting",
        reason="Review findings",
        basis_digest=basis,
        legal_actions=("approve", "replan", "abort"),
        action_destinations={"approve": "stage", "replan": "stage", "abort": "stop"},
        consequences={"approve": "Publish.", "replan": "Reconsider.", "abort": "Stop."},
        subject=gate3_subject(basis),
    )
    ask = review.request_review(question)
    receipt, _ = review.record_decision(
        ask.event_id,
        ReviewDecision(
            request_id=question.request_id,
            basis_digest=basis,
            action="replan",
            decided_by="researcher",
            reason="Revisit the missing evidence.",
        ),
    )
    return receipt


def _decide_investigation(
    store: LocalFileStore,
    action: ReviewAction,
    amendments: dict[str, JsonValue] | None = None,
    *,
    reason: str | None = None,
) -> ReviewReceipt:
    engine = ReviewEngine(store)
    p = engine.project().pending_for_stage("investigation")[0]
    receipt, _ = engine.record_decision(
        p.request_event_id,
        ReviewDecision(
            request_id=p.request.request_id,
            basis_digest=p.request.basis_digest,
            action=action,
            decided_by="researcher@lab.org",
            amendments=amendments or {},
            reason=reason,
        ),
    )
    return receipt


def _amend_gate2(store: LocalFileStore, amendments: dict[str, JsonValue]) -> ReviewReceipt:
    return _decide_investigation(store, "amend", amendments)


def test_gate2_dp_gq_reclassifies_in_memory_and_scopes_drop_add_retry(tmp_path: Path) -> None:
    from traceome.domain.observations import InvestigationTable
    from traceome.workflows.amendments import Gate2Amendment
    from traceome.workflows.selection import STAGE3_AMENDABLE_FIELDS

    gvcf_uri = "s3://bucket/scoped.g.vcf.gz"
    bio = _CountingBio(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",), samples=("NA12878",), raw_header="##fileformat=VCFv4.2\n"
            )
        },
        region_outputs={
            gvcf_uri: (
                b".\tchr1\t100\t.\tA\t<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/0:30:50\n"
                b".\tchr1\t200\t.\tG\tA,<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/1:15:99\n"
                b".\tchr1\t300\t.\tC\tT,<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/1:40:99\n"
                b".\tchr1\t400\t.\tT\t<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/0:30:60\n"
            )
        },
    )
    variants = _CountingVariants(
        **_agreeing_kw(
            reference_spans=_spans(*(("NC_000001.11", p, "N") for p in (100, 200, 400))),
            refsnp={
                "rs1": (
                    VariantPlacement(
                        variant_id="rs1",
                        assembly_accession="GCF_000001405.40",
                        contig="chr1",
                        position=300,
                        ref="C",
                        alt="T",
                        source="ncbi_variation",
                    ),
                )
            },
        )
    )
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path,
        targets=(
            TargetSite(
                label="site-a",
                source="user_request",
                stated_assembly="GRCh38",
                contig="chr1",
                position=100,
            ),
            TargetSite(
                label="site-b",
                source="user_request",
                stated_assembly="GRCh38",
                contig="chr1",
                position=200,
            ),
            TargetSite(label="rs1", source="user_request", stated_assembly="GRCh38"),
            TargetSite(label="rs777", source="user_request", stated_assembly="GRCh38"),
        ),
        gvcf_location=gvcf_uri,
    )
    deps = InvestigationDeps(
        biotools=bio,
        variants=variants,
        artifacts=store,
        model=_group_every_status_model(),
        policy=InvestigationPolicy(require_gate2=True),
    )

    def latest_table() -> InvestigationTable:
        ev = [e for e in store.events() if e.event_type == GVCF_OBSERVATION_TABLE_EVENT][-1]
        return InvestigationTable.model_validate_json(store.get_bytes(ev.artifact_references[0]))

    def statuses() -> list[tuple[str, str, str]]:
        return [(r.target_id, r.label, r.key) for r in latest_table().rows]

    r1 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r1, StagePausedForReview)
    assert r1.review_request.amendable_fields == tuple(Gate2Amendment.model_fields)
    assert tuple(Gate2Amendment.model_fields) == STAGE3_AMENDABLE_FIELDS
    assert statuses() == [
        ("T-0001", "site-a", "reference_confirmed"),
        ("T-0002", "site-b", "variant_present"),
        ("T-0003", "rs1", "variant_present"),
        ("T-0004", "rs777", "unresolvable"),
    ]
    assert _agent_runs(store) == 1
    bio_before, variants_before = len(bio.calls), len(variants.calls)
    assert bio.calls.count(("header", ())) == 1
    assert bio_before > 0 and ("refsnp", "rs1") in variants.calls

    _amend_gate2(store, {"minimum_depth": 12})
    r2 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r2, StagePausedForReview)
    assert (len(bio.calls), len(variants.calls)) == (bio_before, variants_before)
    assert _agent_runs(store) == 1
    assert latest_table().minimum_depth == 12
    draft = [e for e in store.events() if e.event_type == "InvestigationDraftBuilt"][-1]
    assert draft.payload["agent_rerun"] is False
    assert draft.payload["stale_reason"] is None
    assert r2.review_request.subject["agent_rerun"] is False

    _amend_gate2(store, {"minimum_depth": 20})
    r3 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r3, StagePausedForReview)
    assert (len(bio.calls), len(variants.calls)) == (bio_before, variants_before)
    assert statuses()[1] == ("T-0002", "site-b", "low_confidence")
    assert _agent_runs(store) == 2
    table_ev = [e for e in store.events() if e.event_type == GVCF_OBSERVATION_TABLE_EVENT][-1]
    assert (table_ev.payload["observed_targets"], table_ev.payload["reclassified_rows"]) == (0, 1)

    drop = _amend_gate2(store, {"drop_targets": ["T-0001"]})
    r4 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r4, StagePausedForReview)
    assert (len(bio.calls), len(variants.calls)) == (bio_before, variants_before)
    assert [s[1] for s in statuses()] == ["site-b", "rs1", "rs777"]
    assert _agent_runs(store) == 2
    carried = [e for e in store.events() if e.event_type == "InvestigationDraftBuilt"][-1]
    findings = InvestigationFindings.model_validate(carried.payload["findings"])
    assert {f.key: f.target_ids for f in findings.sections} == {
        "variant_present": ("T-0002",),
        "low_confidence": ("T-0001",),
        "unresolvable": ("T-0003",),
    }
    assert [(u.label, u.reason, u.decision_event_id) for u in findings.unreported] == [
        ("site-a", "dropped_at_gate2", drop.decision_event_id)
    ]

    _amend_gate2(store, {"target_hints": ["chr1:400"]})
    r5 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r5, StagePausedForReview)
    new_bio = bio.calls[bio_before:]
    assert [c for c in new_bio if c[0] == "query"] == [("query", (("chr1", 300, 500),))]
    assert [c for c in variants.calls[variants_before:] if c[0] == "refsnp"] == []
    assert statuses()[-1] == ("T-0004", "chr1:400", "reference_confirmed")
    assert _agent_runs(store) == 3

    def checked() -> list[tuple[object, object]]:
        return [
            (e.payload["method"], a["claim_id"])  # type: ignore[index]
            for e in store.events()
            if e.event_type == "CheckBatchRan" and e.payload["method"] != "researcher_approved"
            for a in e.payload["answers"]  # type: ignore[union-attr]
        ]

    assert len(checked()) == len(set(checked()))

    variants_mark = len(variants.calls)
    _amend_gate2(store, {"retry_targets": True})
    r6 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r6, StagePausedForReview)
    retried = [c for c in variants.calls[variants_mark:] if c[0] == "refsnp"]
    assert retried == [("refsnp", "rs777")]
    assert len(checked()) == len(set(checked())) + 1
    assert _agent_runs(store) == 3

    variants_mark, checked_mark = len(variants.calls), len(checked())
    _amend_gate2(store, {"minimum_depth": 13})
    r7 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r7, StagePausedForReview)
    assert [c for c in variants.calls[variants_mark:] if c[0] == "refsnp"] == []
    assert len(checked()) == checked_mark

    old_rs1 = next(r for r in latest_table().rows if r.label == "rs1")
    replace = _amend_gate2(store, {"replace_targets": {"rs1": "rs1"}})
    r8 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r8, StagePausedForReview)
    new_rs1 = next(r for r in latest_table().rows if r.label == "rs1")
    assert new_rs1.claim_id != old_rs1.claim_id
    assert ("dbsnp_current", new_rs1.claim_id) in checked()
    draft = [e for e in store.events() if e.event_type == "InvestigationDraftBuilt"][-1]
    accounted = InvestigationFindings.model_validate(draft.payload["findings"]).unreported
    assert [(u.label, u.claim_id, u.reason, u.decision_event_id) for u in accounted] == [
        ("rs1", old_rs1.claim_id, "replaced_at_gate2", replace.decision_event_id),
        ("site-a", accounted[1].claim_id, "dropped_at_gate2", drop.decision_event_id),
    ]
    cards = EvidenceIndex.from_events(store.events())

    def decision(claim_id: str) -> tuple[object, object]:
        (check,) = (c for c in cards.card(claim_id).checks if c.method == "researcher_approved")
        return check.removed, check.evidence_event_id

    assert [decision(u.claim_id) for u in accounted] == [
        ("replaced_at_gate2", replace.decision_event_id),
        ("dropped_at_gate2", drop.decision_event_id),
    ]
    assert decision(new_rs1.claim_id) == (None, replace.decision_event_id)

    _amend_gate2(store, {"replace_targets": {"rs777": "rs1"}})
    refused = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(refused, StagePausedForReview)
    assert refused.review_request.subject["step"] == "amendment_validation"
    assert "replacement rs1 would duplicate a target" in refused.review_request.reason

    bulk = _amend_gate2(
        store, {"drop_all_unresolved": True, "replace_targets": {"site-b": "rs777"}}
    )
    r9 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(r9, StagePausedForReview)
    assert r9.review_request.subject.get("step") != "amendment_validation"
    assert [r.label for r in latest_table().rows] == ["rs777", "rs1", "chr1:400"]
    new_rs777 = latest_table().rows[0].claim_id

    gone = _amend_gate2(store, {"drop_targets": ["rs777"]})
    asyncio.run(run_investigation(outputs, tlist, store, deps))
    cards = EvidenceIndex.from_events(store.events())
    assert decision(new_rs777) == ("dropped_at_gate2", gone.decision_event_id)
    back = _amend_gate2(store, {"target_hints": ["rs777"]})
    asyncio.run(run_investigation(outputs, tlist, store, deps))
    cards = EvidenceIndex.from_events(store.events())
    assert decision(new_rs777) == (None, back.decision_event_id)
    (row,) = [r for r in latest_table().rows if r.claim_id == new_rs777]
    assert "dropped" not in (row.resolution_note or "")
    draft = [e for e in store.events() if e.event_type == "InvestigationDraftBuilt"][-1]
    final = InvestigationFindings.model_validate(draft.payload["findings"]).unreported
    assert new_rs777 not in {u.claim_id for u in final}
    assert bulk.decision_event_id in {u.decision_event_id for u in final}


def test_gate2_invalid_typed_amendment_routes_pydantic_field_errors(tmp_path: Path) -> None:
    gvcf_uri = "s3://bucket/invalid.g.vcf.gz"
    bio = InMemoryBioTools(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",), samples=("NA12878",), raw_header="##fileformat=VCFv4.2\n"
            )
        },
        region_outputs={
            gvcf_uri: b".\tchr1\t100\t.\tA\t<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/0:30:50\n"
        },
    )
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path,
        targets=(
            TargetSite(
                label="site-a",
                source="user_request",
                stated_assembly="GRCh38",
                contig="chr1",
                position=100,
            ),
        ),
        gvcf_location=gvcf_uri,
    )
    deps = InvestigationDeps(
        biotools=bio,
        variants=InMemoryVariantSource(),
        artifacts=store,
        model=_group_every_status_model(),
        policy=InvestigationPolicy(require_gate2=True),
    )
    assert isinstance(
        asyncio.run(run_investigation(outputs, tlist, store, deps)), StagePausedForReview
    )
    _amend_gate2(
        store,
        {
            "minimum_genotype_quality": 0,
            "drop_all_unresolved": "yes",
            "replace_targets": {},
            "drop_targets": ["T-9999"],
            "target_hints": ["chr1:100 X>Q"],
        },
    )
    paused = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(paused, StagePausedForReview)
    req = paused.review_request
    assert req.subject["step"] == "amendment_validation"
    assert req.legal_actions == ("amend", "abort")
    fields = {e["field"]: e["error_type"] for e in req.subject["field_errors"]}  # type: ignore[union-attr,index]
    assert fields == {
        "drop_all_unresolved": "bool_type",
        "replace_targets": "too_short",
        "minimum_genotype_quality": "value_error",
        "drop_targets": "value_error",
        "target_hints.0": "value_error",
    }
    assert "GQ=0 is strictly unobserved" in req.reason
    assert "unknown selector(s) T-9999; the review showed: T-0001" in req.reason


def test_gate2_selectors_before_any_table_are_checked_against_the_target_list(
    tmp_path: Path,
) -> None:
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path,
        targets=(TargetSite(label="site-a", source="user_request", stated_assembly="GRCh38"),),
        gvcf_location="s3://bucket/unseeded.g.vcf.gz",
    )
    deps = InvestigationDeps(
        biotools=InMemoryBioTools(),
        variants=InMemoryVariantSource(),
        artifacts=store,
        model=_group_every_status_model(),
    )
    fault = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(fault, StagePausedForReview) and fault.review_request.kind == "fault"

    _amend_gate2(store, {"drop_targets": ["T-9999"]})
    refused = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(refused, StagePausedForReview)
    assert "unknown selector(s) T-9999; the review showed: site-a" in refused.review_request.reason


def test_target_dropped_before_any_placement_is_recorded_on_its_card_and_conserved(
    tmp_path: Path,
) -> None:
    from traceome.workflows.reporting import ReportingDeps, run_reporting
    from traceome.workflows.reporting.reader import REPORT_BASIS_FROZEN_EVENT

    gvcf_uri = "s3://bucket/late-header.g.vcf.gz"
    bio = Faulty(
        InMemoryBioTools(
            headers={
                gvcf_uri: VcfHeaderInfo(
                    contigs=("chr1",), samples=("NA12878",), raw_header="##fileformat=VCFv4.2\n"
                )
            },
            region_outputs={
                gvcf_uri: b".\tchr1\t200\t.\tG\t<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/0:30:60\n"
            },
        ),
        {("read_vcf_header", 0): ProviderError("rejected", "vcf_unreadable")},
    )
    sites = tuple(
        TargetSite(
            label=label,
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr1",
            position=pos,
        )
        for label, pos in (("site-a", 100), ("site-b", 200))
    )
    store, outputs, tlist = _seed_stage1_and_2(tmp_path, targets=sites, gvcf_location=gvcf_uri)
    deps = InvestigationDeps(
        biotools=bio.port,
        variants=InMemoryVariantSource(),
        artifacts=store,
        model=_group_every_status_model(),
    )
    fault = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(fault, StagePausedForReview) and fault.review_request.kind == "fault"
    assert not any(e.event_type == "ClaimRecorded" for e in store.events())

    drop = _amend_gate2(store, {"drop_targets": ["site-a"]})
    gate2 = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert bio.unfired == () and isinstance(gate2, StagePausedForReview)
    engine = ReviewEngine(store)
    pending = engine.project().pending_for_stage("investigation")[0]
    engine.record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    done = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(done, StageCompleted)
    site_a = Claim.of(sites[0]).claim_id
    check = next(
        c
        for c in EvidenceIndex.from_events(store.events()).card(site_a).checks
        if c.method == "researcher_approved"
    )
    assert (check.removed, check.evidence_event_id) == ("dropped_at_gate2", drop.decision_event_id)

    report = asyncio.run(
        run_reporting(done.handoff, store, ReportingDeps(artifacts=store, include_synthesis=False))
    )
    assert isinstance(report, StagePausedForReview)
    (frozen,) = [e for e in store.events() if e.event_type == REPORT_BASIS_FROZEN_EVENT]
    sections = frozen.payload["sections"]
    assert [r["label"] for r in sections["entries"]] == ["site-b"]  # type: ignore[index]
    assert [(u["label"], u["claim_id"], u["reason"]) for u in sections["unreported"]] == [  # type: ignore[index]
        ("site-a", site_a, "dropped_at_gate2")
    ]

    from io import StringIO

    from traceome.interfaces.cli import render_trace

    trace = trace_from_events(store.events(), store, claim_id=site_a)
    (item,) = trace.items
    assert item.card.stated.label == "site-a" and item.current_target_id is None
    assert item.versions == () and item.pauses == ()
    assert item.checks[-1].answer.evidence_event_id == drop.decision_event_id
    rendered = StringIO()
    render_trace(trace, rendered)
    assert "No recorded observation" in rendered.getvalue()
    assert type(trace).model_validate_json(trace.model_dump_json()) == trace


def test_gate2_free_text_only_amend_reruns_agent_with_the_researcher_note(tmp_path: Path) -> None:
    """S2: a note-only amend (no structured field set) is first-class, never a silent carry."""
    gvcf_uri = "s3://bucket/note.g.vcf.gz"
    bio = _CountingBio(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",), samples=("NA12878",), raw_header="##fileformat=VCFv4.2\n"
            )
        },
        region_outputs={
            gvcf_uri: b".\tchr1\t100\t.\tA\t<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/0:30:50\n"
        },
    )
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path,
        targets=(
            TargetSite(
                label="site-a",
                source="user_request",
                stated_assembly="GRCh38",
                contig="chr1",
                position=100,
            ),
        ),
        gvcf_location=gvcf_uri,
    )
    log: list[str] = []
    deps = InvestigationDeps(
        biotools=bio,
        variants=_agreeing_source(tlist.targets),
        artifacts=store,
        model=_group_every_status_model(log),
        policy=InvestigationPolicy(require_gate2=True),
    )
    assert isinstance(
        asyncio.run(run_investigation(outputs, tlist, store, deps)), StagePausedForReview
    )
    calls_before = len(bio.calls)
    engine = ReviewEngine(store)
    p = engine.project().pending_for_stage("investigation")[0]
    engine.record_decision(
        p.request_event_id,
        ReviewDecision(
            request_id=p.request.request_id,
            basis_digest=p.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"drop_targets": None},
            reason="Re-check the hom-ref block boundaries.",
        ),
    )
    log.clear()
    paused = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert _agent_runs(store) == 2
    assert any("Researcher amendment: Re-check the hom-ref block boundaries." in t for t in log)
    assert len(bio.calls) == calls_before
    draft = [e for e in store.events() if e.event_type == "InvestigationDraftBuilt"][-1]
    assert draft.payload["agent_rerun"] is True
    assert draft.payload["stale_reason"] == "the researcher added a Gate 2 note"


_GRCH37 = "GCF_000001405.25"
_GRCH38 = "GCF_000001405.40"
_GRCH38_GCA = "GCA_000001405.29"


def _placement(
    asm: str, name: str | None, pos: int, ref: str, alt: str, index: int, rsid: str = "rs80357906"
) -> VariantPlacement:
    return VariantPlacement(
        variant_id=rsid,
        assembly_accession=asm,
        assembly_name=name,
        allele_index=index,
        contig="chr17",
        position=pos,
        ref=ref,
        alt=alt,
        source="ncbi_dbsnp",
    )


_TRANSLATABLE = (
    # one RefSNP, two alleles (index 1: C>T, index 2: C>G) placed on GRCh37 and GRCh38
    _placement(_GRCH37, "GRCh37.p13", 41245466, "C", "T", 1),
    _placement(_GRCH37, "GRCh37.p13", 41245466, "C", "G", 2),
    _placement(_GRCH38, "GRCh38.p14", 43093449, "C", "T", 1),
    _placement(_GRCH38, "GRCh38.p14", 43093449, "C", "G", 2),
)


def test_i2_status_rule_separates_no_coverage_from_low_confidence() -> None:
    from traceome.workflows.evidence import observation_status

    def status(gt: str | None, dp: int | None, gq: int | None) -> str:
        record = FlankingRecord(
            contig="1",
            position=1,
            ref="A",
            alt="C",
            genotype=gt,
            depth=dp,
            genotype_quality=gq,
        )
        return observation_status(
            record, INVESTIGATION_POLICY.thresholds(10, 20), concordance="not_applicable"
        )

    assert status("0/0", 0, 50) == "no_coverage"
    assert status("0/1", 30, 0) == "no_coverage"
    assert status("0/0", 4, 50) == "low_confidence"
    assert status("0/1", 30, 12) == "low_confidence"
    assert status("./.", 30, 50) == "low_confidence"
    assert status("0/0", 30, 50) == "reference_confirmed"
    assert status("0/1", 30, 50) == "variant_present"


def test_i3_translates_stated_grch37_allele_by_index_and_fails_closed_on_mismatch() -> None:
    variants = _agreeing_source(refsnp={"rs80357906": _TRANSLATABLE})
    run = RunAssembly(accession=_GRCH38, assembly_name="GRCh38.p14")

    def site(label: str, alt: str | None, **kw: Any) -> TargetSite:
        return TargetSite(
            label=label,
            source="paper_discovered",
            stated_assembly="GRCh37",
            position=41245466,
            ref="C",
            alt=alt,
            citations=(_citation(),),
            **{"contig": "chr17", **kw},
        )

    norm = normalize_targets(
        (
            site("rs80357906", "T"),  # stated allele found on GRCh37 -> same index on GRCh38
            site("rs80357906", "A"),  # stated allele not among the record's GRCh37 alleles
            site(
                "BRCA1 c.5266dupC", "T", gene="BRCA1", change="c.5266dupC"
            ),  # no rsID: coordinates are never reused
            TargetSite(  # stated on the run's own assembly (alias): no translation
                label="rs80357906 hg38", source="user_request", stated_assembly="hg38"
            ),
            TargetSite(  # gene-only: no stated coordinates to translate -> never "conflicted"
                label="BRCA1", source="user_request", stated_assembly="GRCh37"
            ),
            site("rs80357906", "T", contig="chr1"),  # B3: right position, wrong chromosome
        ),
        run_assembly=run,
        header_contigs=("chr17",),
        variants=variants,
    )
    translated, mismatch, no_rsid, same, gene_only, wrong_contig = norm
    split = (
        _placement(_GRCH37, "GRCh37.p13", 100, "C", "T", 1, rsid="rs81"),
        _placement(_GRCH37, "GRCh37.p13", 200, "C", "T", 1, rsid="rs81").model_copy(
            update={"contig": "chr1"}
        ),
        _placement(_GRCH38, "GRCh38.p14", 500, "C", "T", 1, rsid="rs81"),
    )
    (mixed,) = normalize_targets(
        (
            TargetSite(
                label="rs81",
                source="paper_discovered",
                stated_assembly="GRCh37",
                contig="chr1",
                position=100,
                ref="C",
                alt="T",
                citations=(_citation(),),
            ),
        ),
        run_assembly=run,
        header_contigs=("chr17", "chr1"),
        variants=_agreeing_source(refsnp={"rs81": split}),
    )
    assert mixed.verdict == "unresolvable"

    def rs91(
        ref: str | None, alt: str | None, run: tuple[str | None, str | None] = ("C", "T")
    ) -> tuple[VariantPlacement, ...]:
        return (
            _placement(_GRCH37, "GRCh37.p13", 100, "C", "T", 1, rsid="rs91").model_copy(
                update={"contig": "NC_000017.10", "ref": ref, "alt": alt}
            ),
            _placement(_GRCH38, "GRCh38.p14", 500, "C", "T", 1, rsid="rs91").model_copy(
                update={"ref": run[0], "alt": run[1]}
            ),
        )

    claim91 = TargetSite(
        label="rs91",
        source="paper_discovered",
        stated_assembly="GRCh37",
        contig="chr17",
        position=100,
        ref="A",
        alt="T",
        citations=(_citation(),),
    )
    grch37_names = {_GRCH37: {"NC_000017.10": "17"}}

    def place91(record: tuple[VariantPlacement, ...], **fault: ProviderError) -> NormalizedTarget:
        source = _agreeing_source(
            refsnp={"rs91": record}, eva_aliases={_GRCH38: _CHR, **grch37_names}
        )
        # call 0 reads the run's own contig names; call 1 is the stated assembly's
        port = Faulty(source, {(m, 1): e for m, e in fault.items()}).port if fault else source
        (out,) = normalize_targets(
            (claim91,), run_assembly=run, header_contigs=("chr17",), variants=port
        )
        return out

    assert place91(rs91("A", "T")).verdict == "verified"  # alias NC_000017.10 = 17 = chr17
    assert place91(rs91(None, "T")).verdict == "unresolvable"  # stated A never evidenced
    assert place91(rs91("A", None)).verdict == "unresolvable"  # stated T never evidenced
    for run_alleles in ((None, "T"), ("C", None), (None, None)):
        unplaced = place91(rs91("A", "T", run_alleles))
        assert (unplaced.verdict, unplaced.alt) == ("unresolvable", "T")
    faulted = place91(
        rs91("A", "T"), fetch_eva_contig_aliases=ProviderError("transient", "eva_timeout")
    )
    assert faulted.verdict == "unresolvable"
    assert "eva_timeout" in (faulted.translation_note or "")
    assert gene_only.verdict == "stated"
    assert translated.verdict == "verified"
    assert (translated.contig, translated.position, translated.ref, translated.alt) == (
        "chr17",
        43093449,
        "C",
        "T",
    )
    assert translated.translation_note is not None
    assert translated.translation_note.startswith("stated on GRCh37 (chr17:41245466 C>T)")
    assert "→ translated to GRCh38.p14 (GCF_000001405.40) (chr17:43093449 C>T)" in (
        translated.translation_note
    )
    assert mismatch.verdict == "unresolvable"
    assert "not among rs80357906's placements" in (mismatch.translation_note or "")
    assert no_rsid.verdict == "unresolvable"
    assert "no rsID to translate" in (no_rsid.translation_note or "")
    assert wrong_contig.verdict == "unresolvable"
    assert "not among rs80357906's placements" in (wrong_contig.translation_note or "")
    assert same.verdict == "verified" and same.translation_note is None
    assert same.position == 43093449

    row = classify_target_observation(
        mismatch,
        (),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=100,
        region_record_limit=50,
    )
    assert (row.status, row.key, row.differences) == (None, "unresolvable", ("assembly_differs",))
    assert row.translation_note == mismatch.translation_note
    assert row.stated_assembly == "GRCh37"


def test_i3_paired_gca_gcf_accession_is_accepted_only_when_known() -> None:
    eva_only = VariantPlacement(
        variant_id="rs55",
        assembly_accession=_GRCH38_GCA,  # EVA places on the INSDC (GCA) accession
        contig="17",
        position=500,
        ref="A",
        alt="G",
        source="eva",
    )
    variants = _agreeing_source(
        eva_variants={(_GRCH38, "rs55"): (eva_only,)},
        reference_spans=_spans(("NC_000017.11", 500, "A")),
    )
    target = (TargetSite(label="rs55", source="user_request", stated_assembly=_GRCH38),)
    bare = normalize_targets(
        target,
        run_assembly=RunAssembly(accession=_GRCH38),
        header_contigs=("chr17",),
        variants=variants,
    )
    assert bare[0].verdict == "unresolvable"
    paired = normalize_targets(
        target,
        run_assembly=RunAssembly(accession=_GRCH38, paired_accession=_GRCH38_GCA),
        header_contigs=("chr17",),
        variants=variants,
    )
    assert (paired[0].verdict, paired[0].contig, paired[0].position) == (
        "verified",
        "chr17",
        500,
    )


def _citation() -> Any:
    from traceome.domain.grounding import Cited

    return Cited(
        value="rs80357906",
        source_event_id=str(uuid4()),
        start_offset=0,
        end_offset=39,
        line="rs80357906 (chr17:41245466 C>T, GRCh37)",
    )


def test_stage3_conflicted_and_no_coverage_open_gate2_by_sparse_policy(tmp_path: Path) -> None:
    """I2/I3: the plan's run record supplies the run name; a conflicted row and a no_coverage row
    open Gate 2 by default, a low_confidence-only table does not."""
    gvcf_uri = "s3://bucket/i3.g.vcf.gz"
    bio = _CountingBio(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr17",), samples=("NA12878",), raw_header="##fileformat=VCFv4.2\n"
            )
        },
        region_outputs={
            gvcf_uri: (
                b".\tchr17\t43093449\t.\tC\tT,<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/1:35:99\n"
                b"43100100\tchr17\t43100000\t.\tA\t<NON_REF>\t.\tPASS\tEND=43100100\tGT:DP:GQ\t0/0:0:0\n"
                b".\tchr17\t43200000\t.\tG\tA,<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/1:5:60\n"
            )
        },
    )
    targets = (
        TargetSite(
            label="rs80357906",
            source="user_request",
            stated_assembly="GRCh37",
            contig="chr17",
            position=41245466,
            ref="C",
            alt="T",
        ),
        TargetSite(
            label="BRCA1 legacy site",
            source="user_request",
            stated_assembly="GRCh37",
            contig="chr17",
            position=41200000,
        ),
        TargetSite(
            label="gap",
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr17",
            position=43100050,
        ),
        TargetSite(
            label="thin",
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr17",
            position=43200000,
        ),
    )
    store, outputs, tlist = _seed_stage1_and_2(tmp_path, targets=targets, gvcf_location=gvcf_uri)
    deps = InvestigationDeps(
        biotools=bio,
        variants=_agreeing_source(targets[2:], refsnp={"rs80357906": _TRANSLATABLE}),
        artifacts=store,
        model=_group_every_status_model(),
    )
    paused = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(paused, StagePausedForReview)
    table_ev = [e for e in store.events() if e.event_type == GVCF_OBSERVATION_TABLE_EVENT][-1]
    from traceome.domain.observations import InvestigationTable

    table = InvestigationTable.model_validate_json(store.get_bytes(table_ev.artifact_references[0]))
    by_label = {r.label: r for r in table.rows}
    assert by_label["rs80357906"].status == "variant_present"
    assert (by_label["rs80357906"].translation_note or "").startswith("stated on GRCh37")
    assert by_label["BRCA1 legacy site"].key == "unresolvable"
    assert by_label["gap"].status == "no_coverage"
    assert by_label["thin"].status == "low_confidence"
    subject = paused.review_request.subject
    assert subject["no_coverage_targets"] == ["T-0003"]
    groups: Any = subject["unverified_groups"]
    assert [(g["verdict"], g["differences"]) for g in groups] == [
        ("unresolvable", ["assembly_differs"])
    ]
    assert [t["target_id"] for t in groups[0]["targets"]] == ["T-0002"]
    assert subject["gate2_trigger_targets"] == ["T-0002", "T-0003"]
    assert "1 unverified (0 stated, 0 conflicted, 1 unresolvable)" in paused.review_request.reason


def test_stage3_low_confidence_only_skips_gate2_unless_policy_opts_in(tmp_path: Path) -> None:
    gvcf_uri = "s3://bucket/thin.g.vcf.gz"
    headers = {
        gvcf_uri: VcfHeaderInfo(
            contigs=("chr1",), samples=("NA12878",), raw_header="##fileformat=VCFv4.2\n"
        )
    }
    outputs_map = {gvcf_uri: b".\tchr1\t100\t.\tA\t<NON_REF>\t.\tPASS\t.\tGT:DP:GQ\t0/0:4:50\n"}
    target = (
        TargetSite(
            label="thin",
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr1",
            position=100,
        ),
    )
    for opt_in, expected in ((False, StageCompleted), (True, StagePausedForReview)):
        store, outputs, tlist = _seed_stage1_and_2(
            tmp_path / str(opt_in), targets=target, gvcf_location=gvcf_uri
        )
        policy = (
            InvestigationPolicy(gate2_trigger_keys=frozenset({"low_confidence"}))
            if opt_in
            else InvestigationPolicy()
        )
        deps = InvestigationDeps(
            biotools=InMemoryBioTools(headers=headers, region_outputs=outputs_map),
            variants=_agreeing_source(target),
            artifacts=store,
            model=_group_every_status_model(),
            policy=policy,
        )
        assert isinstance(asyncio.run(run_investigation(outputs, tlist, store, deps)), expected)


def test_source_placement_and_file_contig_are_separate_checks() -> None:
    current = _placement(_GRCH38, "GRCh38", 500, "C", "T", 1, "rs91").validated_copy(
        update={"contig": "NC_000017.11"}
    )
    prior = _placement(_GRCH37, "GRCh37", 100, "C", "T", 1, "rs91")
    bare = TargetSite(label="rs91", source="user_request", stated_assembly=None)
    stated = bare.validated_copy(
        update={"stated_assembly": "GRCh38", "contig": "chr17", "position": 500, "alt": "T"}
    )
    older = stated.validated_copy(update={"stated_assembly": "GRCh37", "position": 100})
    variants = {"refsnp": {"rs91": (prior, current)}, "eva_aliases": {}}
    unresolved = _place((bare, stated, older), header_contigs=("chr17",), variants=variants)
    for item in unresolved:
        assert item.verdict == "unresolvable" and item.reference_bases is None
        assert item.note and "rs91 has a placement on GRCh38" in item.note
        assert "NC_000017.11" in item.note and "gVCF header" in item.note
    assert "NC_000017.11" in (unresolved[2].translation_note or "")

    mapped = _place(
        (bare, stated, older),
        header_contigs=("chr17",),
        variants={"refsnp": {"rs91": (prior, current)}},
    )
    assert all(t.verdict == "verified" and t.position == 500 for t in mapped)


def test_stated_contig_missing_from_header_cannot_prove_a_moved_position() -> None:
    target = TargetSite(
        label="rs91",
        source="user_request",
        stated_assembly="GRCh38",
        contig="NC_000017.11",
        position=500,
        ref="C",
        alt="T",
    )
    record = _placement(_GRCH38, "GRCh38", 500, "C", "T", 1, "rs91")
    (item,) = _place(
        (target,),
        header_contigs=("chr17",),
        variants={"refsnp": {"rs91": (record,)}, "eva_aliases": {}},
    )
    assert item.verdict == "unresolvable" and not item.differences
    assert item.note and "NC_000017.11" in item.note and "gVCF header" in item.note


def test_eva_fallback_preserves_evidence_of_an_unmapped_source_contig() -> None:
    target = TargetSite(label="rs91", source="user_request", stated_assembly=None)
    dbsnp = _placement(_GRCH38, "GRCh38", 500, "C", "T", 1, "rs91").validated_copy(
        update={"contig": "NC_000017.11"}
    )
    eva = dbsnp.validated_copy(update={"source": "eva", "contig": "chr17"})

    def resolve(placement: VariantPlacement) -> NormalizedTarget:
        (item,) = _place(
            (target,),
            header_contigs=("chr17",),
            variants={
                "refsnp": {"rs91": (dbsnp,)},
                "eva_variants": {(_GRCH38, "rs91"): (placement,)},
                "eva_aliases": {_GRCH38: {"CM000679.2": "17"}},
                "reference_spans": _spans(("CM000679.2", 500, "C")),
            },
        )
        return item

    other = resolve(eva.validated_copy(update={"assembly_accession": _GRCH37}))
    assert other.verdict == "unresolvable" and other.note and "NC_000017.11" in other.note
    assert resolve(eva).verdict == "verified"


def test_strict_placement_refuses_cross_assembly_rsid_and_ambiguous_multi_loci() -> None:
    variants = InMemoryVariantSource(
        refsnp={
            "rs370001": (_placement(_GRCH37, None, 41245466, "G", "A", 1, rsid="rs370001"),),
            "rs990002": (
                _placement(_GRCH38, None, 100, "G", "A", 1, rsid="rs990002"),
                _placement(_GRCH38, None, 200, "G", "A", 1, rsid="rs990002"),
            ),
        }
    )
    norm = normalize_targets(
        (
            TargetSite(label="rs370001", source="user_request", stated_assembly="GRCh38"),
            TargetSite(label="rs990002", source="user_request", stated_assembly="GRCh38"),
        ),
        run_assembly=_RUN38,
        header_contigs=("chr17",),
        variants=variants,
    )
    assert [(n.verdict, n.differences) for n in norm] == [
        ("unresolvable", ()),  # only a GRCh37 placement: never moved onto the run
        ("conflicted", ("multiple_placements",)),
    ]
    assert norm[0].note and "gVCF header" not in norm[0].note


@pytest.mark.parametrize("review_requested", [False, True])
def test_gate2_skips_only_when_no_request_remains(tmp_path: Path, review_requested: bool) -> None:
    from dataclasses import replace

    gvcf_uri = "s3://bucket/sample.g.vcf.gz"
    target = TargetSite(
        label="chr1:100 G>A",
        source="user_request",
        stated_assembly="GCF_000001405.40",
        contig="chr1",
        position=100,
        ref="G",
        alt="A",
    )
    store, outputs, tlist = _seed_stage1_and_2(tmp_path, targets=(target,), gvcf_location=gvcf_uri)
    bio = InMemoryBioTools(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",),
                samples=("NA12878",),
                raw_header="#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\n",
            )
        },
        region_outputs={gvcf_uri: b".\tchr1\t100\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:30:99\n"},
    )

    def _clean_agent(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        choice = {"group": "all", "check": "outcome"}
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {"summary": [choice], "review_reason": choice if review_requested else None},
                )
            ]
        )

    deps = InvestigationDeps(
        biotools=bio,
        variants=_agreeing_source((target,)),
        artifacts=store,
        model=FunctionModel(_clean_agent),
    )
    res = asyncio.run(run_investigation(outputs, tlist, store, deps))
    if not review_requested:
        assert isinstance(res, StageCompleted)
        assert any(ev.event_type == GATE2_NOT_REQUIRED_EVENT for ev in store.events())
        return
    assert isinstance(res, StagePausedForReview)
    initial = res.review_request
    assert initial.subject["initiators"] == ["agent"]
    assert initial.agent_notes
    for depth in (15, 16):
        _amend_gate2(store, {"minimum_depth": depth})
        store = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
        revised = asyncio.run(
            run_investigation(outputs, tlist, store, replace(deps, artifacts=store))
        )
        assert isinstance(revised, StagePausedForReview)
        current = revised.review_request
        assert current.kind == "gate2" and current.request_id != initial.request_id
        assert (
            current.subject["initiators"] == ["agent"] and current.subject["agent_rerun"] is False
        )
        assert current.agent_notes == () and "earlier" in current.reason
        assert not any(ev.event_type == GATE2_NOT_REQUIRED_EVENT for ev in store.events())
    _decide_investigation(store, "approve")
    assert isinstance(
        asyncio.run(run_investigation(outputs, tlist, store, replace(deps, artifacts=store))),
        StageCompleted,
    )
    assert _agent_runs(store) == 1


def test_batch_checkers_fail_closed_on_record_states_ref_and_spdi_matches() -> None:
    from tests.support.fakes import refsnp_alleles

    def site(label: str, **kw: Any) -> TargetSite:
        return TargetSite(label=label, source="user_request", stated_assembly="GRCh38", **kw)

    current = refsnp_alleles(
        "rs3", assembly=_GRCH38, contig="chr17", position=500, ref="C", alts=("T",)
    )
    multi_alt = refsnp_alleles(
        "rs4", assembly=_GRCH38, contig="chr17", position=600, ref="A", alts=("C", "G")
    )
    hgvs_one, hgvs_two = "NM_000001.1:c.1A>G", "NM_000002.1:c.2A>G"
    hgvs_alleles = "NM_000003.1:c.3A>G"
    no_ref = (  # a source placement with no REF (allowed by the port; EVA can emit one)
        VariantPlacement(
            variant_id="rs8",
            assembly_accession=_GRCH38,
            contig="chr17",
            position=500,
            alt="T",
            source="eva",
        ),
    )
    no_alt = (  # C1-B1 (A): a same-run source placement that never states an ALT
        VariantPlacement(
            variant_id="rs92",
            assembly_accession=_GRCH38,
            contig="chr17",
            position=700,
            ref="G",
            source="eva",
        ),
    )
    variants = _agreeing_source(
        refsnp={"rs3": current, "rs4": multi_alt, "rs8": no_ref, "rs92": no_alt},
        merged={"rs1": "rs3", "rs5": ("rs3", "rs4"), "rs6": "rs7", "rs7": "rs6"},
        withdrawn=("rs2",),
        reference_spans=_spans(
            ("NC_000017.11", 500, "C"), ("NC_000017.11", 700, "G"), ("NC_000017.11", 800, "A")
        ),
        hgvs_contextuals={
            hgvs_one: ("NM_000001.1:0:A:G",),
            hgvs_two: ("NM_000002.1:0:A:G",),
            hgvs_alleles: ("NM_000003.1:0:A:G",),
        },
        spdi_equivalents={
            "NM_000001.1:0:A:G": ("NC_000017.11:799:A:G", "NC_000099.1:5:A:G"),
            "NM_000002.1:0:A:G": ("NC_000017.11:799:A:G", "NC_000001.11:899:A:G"),
            "NM_000003.1:0:A:G": ("NC_000017.11:799:A:G", "NC_000017.11:799:A:T"),
        },
    )
    cards = normalize_targets(
        (
            site("rs1"),  # merged into rs3: followed
            site("rs2"),  # withdrawn
            site("rs5"),  # merged into two records
            site("rs6"),  # merge cycle rs6 -> rs7 -> rs6
            site("rs4 A>G", contig="chr17", position=600, ref="A", alt="G"),  # multi-ALT record
            site("chr17:700 C>T", contig="chr17", position=700, ref="C", alt="T"),  # run has G
            site("rs3 at 501", contig="chr17", position=501, ref="C", alt="T"),  # paper moved it
            site("BRCA1 " + hgvs_one, gene="BRCA1", change=hgvs_one),  # one run equivalent
            site("BRCA1 " + hgvs_two, gene="BRCA1", change=hgvs_two),  # two run equivalents
            site("BRCA1 " + hgvs_alleles, gene="BRCA1", change=hgvs_alleles),  # two alleles
            # Both records say C. The source claim says A.
            site("rs3 A>T", contig="chr17", position=500, ref="A", alt="T"),
            # The source omits REF. The claim still conflicts with the FASTA.
            site("rs8 A>T", contig="chr17", position=500, ref="A", alt="T"),
            # The run has G and dbSNP supplies no ALT for the stated T.
            site("rs92 G>T", contig="chr17", position=700, ref="G", alt="T"),
        ),
        run_assembly=_RUN38,
        header_contigs=("chr17", "chr1"),
        variants=variants,
    )
    assert [(c.verdict, c.differences) for c in cards] == [
        ("verified", ("rsid_merged",)),
        ("conflicted", ("rsid_withdrawn",)),
        ("conflicted", ("rsid_merged",)),
        ("unresolvable", ("merge_cycle",)),
        ("verified", ()),
        ("conflicted", ("ref_mismatch",)),
        ("conflicted", ("position_moved",)),
        ("verified", ()),
        ("conflicted", ("multiple_placements",)),
        ("conflicted", ("multiple_placements",)),
        ("conflicted", ("rsid_differs",)),
        ("conflicted", ("ref_mismatch",)),
        ("unresolvable", ()),
    ]
    assert "rs92 at chr17:700 states no ALT" in (cards[12].note or "")

    from traceome.domain.evidence import Claim, Pointer, VariantCard

    stated = site("rs3 A>T", contig="chr17", position=500, ref="A", alt="T")
    with pytest.raises(ValueError, match="verified card requires a placement"):
        VariantCard(
            claim_id=Claim.of(stated).claim_id,
            claim_at=Pointer(event_id=str(uuid4()), index=0),
            stated=stated,
            verdict="verified",
        )
    assert "stated chr17:500 A>T; rs3 at chr17:500 is C>T" in (cards[10].note or "")
    assert (cards[0].contig, cards[0].position, cards[0].alt) == ("chr17", 500, "T")
    assert (cards[4].position, cards[4].alt) == (600, "G")
    assert (cards[7].contig, cards[7].position, cards[7].spdi) == (
        "chr17",
        800,
        "NC_000017.11:799:A:G",
    )
    assert "the run sequence has G" in (cards[5].note or "")
    for card in cards:
        row = classify_target_observation(
            card,
            (),
            thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
            window_flank_bases=10,
            region_record_limit=5,
        )
        assert (row.status is None) == (card.verdict != "verified")

    (bare,) = normalize_targets(
        (site("rs4"),), run_assembly=_RUN38, header_contigs=("chr17",), variants=variants
    )
    assert (bare.verdict, bare.position, bare.alt, bare.record_alts) == (
        "verified",
        600,
        None,
        ("C", "G"),
    )
    assert "has REF A and ALTs C, G" in (bare.note or "")

    def observed(target: NormalizedTarget, alt: str, gt: str) -> ObservedTargetRow:
        call = FlankingRecord(
            contig="chr17",
            position=600,
            ref="A",
            alt=alt,
            genotype=gt,
            depth=30,
            genotype_quality=50,
        )
        return classify_target_observation(
            target,
            (call,),
            thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
            window_flank_bases=10,
            region_record_limit=5,
        )

    for alt in ("G", "T"):  # one of the record's ALTs, or neither: both are ambiguous findings
        row = observed(bare, alt, "0/1")
        assert (row.status, row.allele_concordance, row.record_alts) == (
            "ambiguous_finding",
            "ambiguous",
            ("C", "G"),
        )
    assert observed(bare, "<NON_REF>", "0/0").status == "reference_confirmed"
    assert observed(cards[4], "C", "0/1").status == "different_allele_or_anomaly"  # stated A>G

    eva_single = refsnp_alleles(
        "rs3", assembly=_GRCH38, contig="chr17", position=500, ref="C", alts=("T",)
    )
    on_run = "NC_000017.11:799:A:G"
    faulty = Faulty(
        _agreeing_source(
            refsnp={"rs3": current},
            eva_variants={(_GRCH38, "rs3"): eva_single},
            reference_spans=_spans(("NC_000017.11", 500, "C"), ("NC_000017.11", 800, "A")),
            hgvs_contextuals={hgvs_one: (on_run,)},
            spdi_equivalents={on_run: (on_run,)},
        ),
        {
            ("fetch_refsnp", 0): ProviderError("transient", "dbsnp_timeout"),
            ("fetch_spdi_equivalents", 0): ProviderError("transient", "spdi_timeout"),
        },
    )
    faulted = normalize_targets(
        (site("rs3"), site("BRCA1 " + hgvs_one, gene="BRCA1", change=hgvs_one)),
        run_assembly=_RUN38,
        header_contigs=("chr17",),
        variants=faulty.port,
    )
    assert faulty.unfired == ()
    assert [c.verdict for c in faulted] == ["unresolvable", "unresolvable"]
    assert "dbsnp_timeout" in (faulted[0].note or "")
    assert "spdi_timeout" in (faulted[1].note or "")


def test_target_stated_on_an_unverified_assembly_name_fails_closed() -> None:
    """Stage 1 stamps the assembly *name*; nothing proves it is the run accession."""
    target = TargetSite(
        label="chr17:100 G>A",
        source="user_request",
        stated_assembly="GRCh38.p14",
        contig="chr17",
        position=100,
        ref="G",
        alt="A",
    )
    norm = normalize_targets(
        (target,),
        run_assembly=RunAssembly(accession=_GRCH38),  # the record names no assembly
        header_contigs=("chr17",),
        variants=InMemoryVariantSource(),
    )
    assert norm[0].verdict == "unresolvable"


def test_identical_grouping_is_not_repeated_within_one_run(tmp_path: Path) -> None:
    """Live i6e: the same grouping ran again with an identical result in one agent run."""
    gvcf_uri = "s3://bucket/sample.g.vcf.gz"
    target = TargetSite(
        label="chr1:100 G>A",
        source="user_request",
        stated_assembly="GCF_000001405.40",
        contig="chr1",
        position=100,
        ref="G",
        alt="A",
    )
    store, outputs, tlist = _seed_stage1_and_2(tmp_path, targets=(target,), gvcf_location=gvcf_uri)
    bio = InMemoryBioTools(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",),
                samples=("NA12878",),
                raw_header="#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\n",
            )
        },
        region_outputs={gvcf_uri: b".\tchr1\t100\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:30:99\n"},
    )
    group_a = {"statuses": ["variant_present"]}
    group_b = {"statuses": ["no_coverage"]}
    script = [group_a, group_b, group_a]

    def _repeating(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        turn = sum(1 for m in messages if isinstance(m, ModelResponse))
        if turn < len(script):
            return ModelResponse(parts=[ToolCallPart("group_rows_by_filter", script[turn])])
        done = {"summary": [{"group": "all", "check": "outcome"}]}
        return ModelResponse(parts=[ToolCallPart("final_result", done)])

    deps = InvestigationDeps(
        biotools=bio,
        variants=_agreeing_source((target,)),
        artifacts=store,
        model=FunctionModel(_repeating),
    )
    asyncio.run(run_investigation(outputs, tlist, store, deps))
    done = [
        (e.payload["run_event_id"], json.dumps(e.payload["args"]), e.payload["result_fingerprint"])
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["status"] == "succeeded"
    ]
    assert len(done) == len(set(done))
    grouping = [
        e.payload["status"]
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "group_rows_by_filter"
    ]
    assert grouping == ["succeeded", "succeeded", "blocked_repeat"]


def _scripted_investigation(
    tmp_path: Path,
    script: list[tuple[str, dict[str, Any]]],
    *,
    repeated_label: bool = False,
    variants: dict[str, Any] | None = None,
    retries: list[str] | None = None,
    policy: InvestigationPolicy | None = None,
) -> tuple[LocalFileStore, Callable[[], Any]]:
    """Three chr1 targets (100 and 200 observed, 300 not) and a model that plays ``script``."""
    gvcf_uri = "s3://bucket/sample.g.vcf.gz"
    targets = tuple(
        TargetSite(
            label="Kite" if repeated_label and position != 300 else f"chr1:{position} G>A",
            source="user_request",
            stated_assembly="GCF_000001405.40",
            contig="chr1",
            position=position,
            ref="G",
            alt="A",
        )
        for position in (100, 200, 300)
    )
    store, outputs, tlist = _seed_stage1_and_2(tmp_path, targets=targets, gvcf_location=gvcf_uri)
    bio = InMemoryBioTools(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",),
                samples=("NA12878",),
                raw_header="#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\n",
            )
        },
        region_outputs={
            gvcf_uri: b".\tchr1\t100\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:30:66\n.\tchr1\t200\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:30:99\n"
        },
    )
    steps = iter(script)

    def scripted(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if retries is not None:
            from pydantic_ai.messages import RetryPromptPart

            retries.extend(
                str(p.content)
                for p in messages[-1].parts
                if isinstance(p, RetryPromptPart)
                or isinstance(p, ToolReturnPart)
                and p.outcome == "retried"
            )
        return ModelResponse(parts=[ToolCallPart(*next(steps))])

    deps = InvestigationDeps(
        biotools=bio,
        variants=_agreeing_source(targets, **(variants or {})),
        artifacts=store,
        model=FunctionModel(scripted),
        policy=policy or InvestigationPolicy(open_row_turns=2),
    )
    return store, lambda: asyncio.run(run_investigation(outputs, tlist, store, deps))


def _latest_findings(store: LocalFileStore) -> InvestigationFindings:
    draft = next(e for e in reversed(store.events()) if e.event_type == "InvestigationDraftBuilt")
    return InvestigationFindings.model_validate(draft.payload["findings"])


_STUCK = ("report_stuck", {"found_so_far": "Two groups.", "blocker": "One row is unclear."})
_GROUPED = ("final_result", {"summary": [{"group": "all", "check": "outcome"}]})


@pytest.mark.parametrize("attempt_reuse", [True, False])
def test_return_to_investigation_requires_fresh_approval_and_preserves_later_feedback(
    tmp_path: Path, attempt_reuse: bool
) -> None:
    steps = [("group_rows_by_filter", {"statuses": ["no_coverage"]}), _GROUPED]
    store, investigate = _scripted_investigation(tmp_path, steps * 3)
    assert isinstance(investigate(), StagePausedForReview)
    _decide_investigation(store, "approve")
    approved = investigate()
    assert isinstance(approved, StageCompleted)
    replan = _return_to_investigation(store, approved.handoff.basis_digest)
    if attempt_reuse:
        before = store.events()
        state = project_milestones(before)
        assert state.investigation_outcome is None and state.investigation_outcome_event_id
        stale = approved.handoff.validated_copy(
            update={"supersedes_event_id": state.investigation_outcome_event_id}
        )
        with pytest.raises(ValueError, match="approval no longer stands"):
            store.append("InvestigationOutcomeRecorded", stale.model_dump(mode="json"))
        assert store.events() == before
        return

    returned = investigate()
    assert isinstance(returned, StagePausedForReview)
    note = _decide_investigation(
        store, "amend", {"drop_targets": None}, reason="Emphasise the last target."
    )
    assert isinstance(investigate(), StagePausedForReview)
    draft = next(e for e in reversed(store.events()) if e.event_type == "InvestigationDraftBuilt")
    assert draft.payload["stale_reason"] == "the researcher added a Gate 2 note"
    digests = draft.payload["inputs_digest"]
    assert isinstance(digests, dict)
    assert digests["feedback"] == canonical_json_digest(
        [note.decision_event_id, replan.decision_event_id]
    )


@pytest.mark.parametrize(
    ("capability", "tool", "args", "reason"),
    [
        (
            "bcftools_window_inspect",
            "inspect_gvcf_window",
            {"target_id": "T-0003"},
            "no resolved genomic coordinate",
        ),
        ("variant_lookup", "lookup_refsnp", {"rsid": "rs10"}, "21 results exceed"),
        (
            "variant_lookup",
            "lookup_eva_region",
            {"contig": "chr17", "position": 1},
            "21 results exceed",
        ),
        (
            "variant_lookup",
            "lookup_spdi_equivalents",
            {"spdi": "NC_000017.11:0:G:A"},
            "21 results exceed",
        ),
    ],
)
def test_investigator_refuses_an_unplaced_window_or_partial_lookup(
    tmp_path: Path, capability: str, tool: str, args: dict[str, Any], reason: str
) -> None:
    records = tuple(_placement(_GRCH38, "GRCh38", p, "G", "A", 1, "rs10") for p in range(1, 22))
    _, investigate = _scripted_investigation(
        tmp_path,
        [("load_capability", {"id": capability}), (tool, args), _STUCK],
        variants={
            "reference_spans": _spans(("NC_000001.11", 300, "C")),
            "refsnp": {"rs10": records},
            "eva_regions": {(_GRCH38, "chr17", 1): records},
            "spdi_equivalents": {
                "NC_000017.11:0:G:A": [f"NC_000017.11:{i}:G:A" for i in range(21)]
            },
        },
    )
    result = investigate()
    assert isinstance(result, StagePausedForReview)
    fresh = LocalFileStore(tmp_path / "run")
    (call,) = (
        ToolCallRecordedPayload.model_validate(e.payload)
        for e in fresh.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == tool
    )
    assert call.refusal_reason and reason in call.refusal_reason and call.result_ref
    assert not call.progress
    assert json.loads(fresh.get_bytes(call.result_ref)) == {"error": call.refusal_reason}


@pytest.mark.parametrize(
    ("tool", "key", "value"),
    [
        ("query_table", "max_dp", True),
        ("query_table", "min_gq", False),
        ("query_table", "offset", "1"),
        ("query_table", "limit", 1.2),
        ("query_table", "offset", -1),
        ("query_table", "limit", 0),
        ("group_rows_by_filter", "min_dp", True),
        ("group_rows_by_filter", "max_gq", False),
        ("group_rows_by_filter", "max_dp", "1"),
        ("group_rows_by_filter", "max_gq", 1.3),
        ("group_rows_by_filter", "min_dp", -1),
    ],
)
def test_investigator_retries_invalid_filter_before_call_or_assignment(
    tmp_path: Path,
    tool: str,
    key: str,
    value: object,
) -> None:
    retries: list[str] = []
    extra = {"statuses": ["variant_present"]} if tool == "group_rows_by_filter" else {}
    store, investigate = _scripted_investigation(
        tmp_path,
        [(tool, {**extra, key: value}), (tool, {**extra, key: 1}), _STUCK],
        retries=retries,
    )
    assert isinstance(investigate(), StagePausedForReview)
    assert any(
        key in reason and ("integer" in reason or "greater than" in reason) for reason in retries
    )
    calls = [
        ToolCallRecordedPayload.model_validate(e.payload)
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == tool
    ]
    assert len(calls) == 1 and calls[0].status == "succeeded"
    assert type(calls[0].args[key]) is int and calls[0].args[key] == 1
    if extra:
        assert calls[0].args["statuses"] == ["variant_present"]


def test_grouping_cannot_apply_only_the_recognized_subset(tmp_path: Path) -> None:
    store, investigate = _scripted_investigation(
        tmp_path,
        [
            (
                "group_rows_by_filter",
                {"statuses": ["no_coverage"], "target_ids": ["T-0003", "T-0099"]},
            ),
            _STUCK,
        ],
    )
    assert isinstance(investigate(), StagePausedForReview)
    (call,) = (
        ToolCallRecordedPayload.model_validate(e.payload)
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "group_rows_by_filter"
    )
    assert call.refusal_reason and "T-0099" in call.refusal_reason and not call.progress


def test_page_instruction_matches_the_next_filtered_call_and_keeps_its_order(
    tmp_path: Path,
) -> None:
    import ast

    filters = {
        "status": "variant_present",
        "contig": "chr1",
        "min_dp": 0,
        "max_gq": 99,
        "text_grep": "G>A",
        "sort_by": "gq_desc",
        "limit": 1,
    }
    _, investigate = _scripted_investigation(
        tmp_path,
        [
            ("query_table", filters),
            ("query_table", {**filters, "offset": 1}),
            _STUCK,
        ],
    )
    assert isinstance(investigate(), StagePausedForReview)
    fresh = LocalFileStore(tmp_path / "run")
    first, second = (
        ToolCallRecordedPayload.model_validate(e.payload)
        for e in fresh.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "query_table"
    )
    assert first.result_ref and second.result_ref
    page = json.loads(fresh.get_bytes(first.result_ref))
    next_page = json.loads(fresh.get_bytes(second.result_ref))
    call = ast.parse(page["cut"]["read_with"], mode="eval").body
    assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    assert call.func.id == second.tool_name and not call.args
    assert {k.arg: ast.literal_eval(k.value) for k in call.keywords} == dict(second.args)
    assert page["total_matched"] == next_page["total_matched"] == 2
    assert [p["rows"][0]["target_id"] for p in (page, next_page)] == ["T-0002", "T-0001"]
    assert next_page["cut"] is None


def test_unrelated_progress_cannot_reopen_an_item_or_spend_its_warning(tmp_path: Path) -> None:
    read_a = ("get_target_detail", {"target_id": "T-0001"})
    read_b = ("get_target_detail", {"target_id": "T-0002"})
    flag_b = ("flag_for_researcher_review", {"target_ids": ["T-0002"], "reason": "Review B"})
    group_c = ("group_rows_by_filter", {"statuses": ["no_coverage"]})
    store, investigate = _scripted_investigation(
        tmp_path,
        [read_a, flag_b, read_a, read_b, read_b, group_c, read_a, _GROUPED],
        repeated_label=True,
    )
    paused = investigate()
    calls = [e.payload for e in store.events() if e.event_type == "ToolCallRecorded"]
    reads = [c for c in calls if c["tool_name"] == "get_target_detail"]
    assert [(c["status"], c.get("stuck")) for c in reads] == [
        ("succeeded", None),
        ("blocked_repeat", "warn"),
        ("succeeded", None),
        ("blocked_repeat", "warn"),
        ("blocked_repeat", "pause"),
    ]
    assert isinstance(paused, StagePausedForReview)
    assert paused.review_request.kind == "agent_work" and "T-0001" in paused.review_request.reason
    assert calls[-2]["tool_name"] == "group_rows_by_filter" and calls[-2]["progress"]
    item_ids = [ItemProgress.model_validate(c["item_progress"]).item_id for c in reads]
    assert item_ids[0] == item_ids[1] == item_ids[-1]
    assert item_ids[2] == item_ids[3] != item_ids[0]
    _decide_investigation(store, "continue")
    investigate()
    assert [f.target_id for f in _latest_findings(store).flagged_for_review] == ["T-0002"]


def test_a_repeat_pause_points_to_the_exact_calls_on_the_last_item(tmp_path: Path) -> None:

    read_c = ("get_target_detail", {"target_id": "T-0003"})
    flag_b = ("flag_for_researcher_review", {"target_ids": ["T-0002"], "reason": "Review B"})
    store, investigate = _scripted_investigation(
        tmp_path,
        [
            read_c,
            flag_b,
            read_c,
            read_c,
            ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
            _GROUPED,
        ],
        repeated_label=True,
    )
    paused = investigate()
    assert isinstance(paused, StagePausedForReview)
    events = store.events()
    trace = trace_from_events(events, store)
    a, b, c = trace.items
    assert trace.paused_claim_id == c.card.claim_id
    assert a.pauses[0].blocked_repeat is None and b.pauses[0].blocked_repeat is None
    assert trace_from_events(events, store, claim_id=b.card.claim_id).paused_claim_id is None
    repeat = c.pauses[0].blocked_repeat
    first, warning, last = (
        e
        for e in events
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "get_target_detail"
    )
    assert warning.payload["stuck"] == "warn" and last.payload["stuck"] == "pause"
    assert repeat and repeat.tool_name == "get_target_detail"
    assert repeat.previous_event_id == first.event_id and repeat.event_id == last.event_id
    for changed, field, value in (
        (last, "args", {"target_id": "T-0002"}),
        (
            last,
            "item_progress",
            {"item_id": b.card.claim_id, "label": "T-0002", "state_digest": "b" * 64},
        ),
        (first, "item_progress", None),
        (last, "stuck_reason", "Unrelated reason."),
    ):
        altered = changed.validated_copy(update={"payload": {**changed.payload, field: value}})
        with pytest.raises(ValueError, match=r"repeat|digest"):
            trace_from_events([altered if e == changed else e for e in events], store)
    with pytest.raises(ValueError, match="crossed"):
        trace_from_events([e for e in events if e != last], store)

    _decide_investigation(store, "continue")
    investigate()
    resumed = trace_from_events(store.events(), store)
    assert resumed.paused_claim_id is None
    assert resumed.items[2].pauses[0].blocked_repeat == repeat


def test_changed_item_can_be_read_from_cache_after_a_decision(tmp_path: Path) -> None:
    read_a = ("get_target_detail", {"target_id": "T-0001"})
    flag_a = ("flag_for_researcher_review", {"target_ids": ["T-0001"], "reason": "Review A"})
    store, investigate = _scripted_investigation(
        tmp_path,
        [read_a, flag_a, read_a, ("group_rows_by_filter", {"statuses": ["no_coverage"]}), _GROUPED],
    )
    investigate()
    reads = [
        e.payload
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "get_target_detail"
    ]
    assert [r["status"] for r in reads] == ["succeeded", "replayed"]
    first, second = (ItemProgress.model_validate(r["item_progress"]) for r in reads)
    assert first.item_id == second.item_id and first.state_digest != second.state_digest
    assert [f.target_id for f in _latest_findings(store).flagged_for_review] == ["T-0001"]


def test_inspection_uses_inclusive_limits_and_selected_sample_intervals(tmp_path: Path) -> None:
    policy = InvestigationPolicy(region_max_bases=20, window_flank_bases=9)
    store, investigate = _scripted_investigation(
        tmp_path,
        [
            ("load_capability", {"id": "bcftools_window_inspect"}),
            ("inspect_gvcf_window", {"target_id": "T-0001", "flank_bases": 50}),
            _STUCK,
        ],
        policy=policy,
    )
    assert isinstance(investigate(), StagePausedForReview)
    (call,) = (
        e
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "inspect_gvcf_window"
    )
    result = json.loads(store.get_bytes(call.artifact_references[0]))
    assert result["region"] == "chr1:91-109"
    assert [r["position"] for r in result["records"]] == [100]
    assert result["total_records"] == 1 and result["truncated_count"] == 0


@pytest.mark.parametrize("interrupt", [False, True])
def test_continue_keeps_the_grouping_flags_and_deep_dives_of_the_paused_run(
    tmp_path: Path, interrupt: bool
) -> None:
    window = {"target_id": "T-0001", "flank_bases": 10}
    script: list[tuple[str, dict[str, Any]]] = [
        ("query_table", {"status": "variant_present"}),
        ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
        (
            "flag_for_researcher_review",
            {"target_ids": ["T-0002", "T-0003"], "reason": "{item.coverage}"},
        ),
        ("get_target_detail", {"target_id": "T-0001"}),
        ("load_capability", {"id": "bcftools_window_inspect"}),
        ("inspect_gvcf_window", window),
        _STUCK,
        ("query_table", {"status": "variant_present"}),
        ("inspect_gvcf_window", {**window, "flank_bases": 20}),
        _GROUPED,
    ]
    store, investigate = _scripted_investigation(tmp_path, script)
    paused = investigate()
    assert isinstance(paused, StagePausedForReview)
    assert paused.review_request.subject["cause"] == "stuck"
    _decide_investigation(store, "continue")
    if interrupt:
        from tests.support.interruptions import cut_after

        with cut_after("file", "AgentRunFinished"):
            investigate()
    investigate()

    findings = _latest_findings(store)
    assert {s.key: s.target_ids for s in findings.sections} == {"variant_present": ("T-0001",)}
    assert {f.target_id: f.note.text if f.note else None for f in findings.flagged_for_review} == {
        "T-0002": "An exact record covers this position.",
        "T-0003": "No record covers this position.",
    }
    (dive,) = findings.deep_dive_notes
    assert dive.notes == ("Inspected chr1:90-110 via C bcftools -> 1 record(s)",)
    runs = [e.event_id for e in store.events() if e.event_type == "AgentRunStarted"]
    resumed = [
        e
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["run_event_id"] == runs[-1]
    ]
    assert [(e.payload["tool_name"], e.payload["status"]) for e in resumed] == [
        ("query_table", "replayed"),
        ("inspect_gvcf_window", "succeeded"),
    ]
    refused = json.loads(store.get_bytes(resumed[1].artifact_references[0]))
    assert "open_row_turns budget (2) exceeded" in refused["error"]
    assert resumed[1].payload["refusal_reason"] == refused["error"]
    assert not resumed[1].payload["progress"]

    events = store.events()
    trace = trace_from_events(events, store)
    assert trace.items[0].versions[0].inspection_notes == dive.notes
    batch = trace.items[1].versions[0].flag_event_id
    assert batch and batch == trace.items[2].versions[0].flag_event_id
    assert trace.revisions[0].agent_finished_event_id
    start = next(e for e in events if e.event_id == runs[-1])
    for altered in (
        {"continued_from": str(uuid4())},
        {"chain": [runs[0], runs[0]]},
    ):
        changed = start.validated_copy(update={"payload": {**start.payload, **altered}})
        with pytest.raises(ValueError, match="continuation"):
            trace_from_events([changed if e == start else e for e in events], store)
    flag = next(e for e in events if e.event_id == batch)
    for altered in (
        {"result_fingerprint": "d" * 64},
        {"refusal_reason": "The request was refused."},
    ):
        changed = flag.validated_copy(update={"payload": {**flag.payload, **altered}})
        with pytest.raises(
            ValueError, match="digest" if "refusal_reason" in altered else "flag receipt"
        ):
            trace_from_events([changed if e == flag else e for e in events], store)


def test_investigator_selects_values_from_the_rows_and_retries_unbound_numbers(
    tmp_path: Path,
) -> None:
    script: list[tuple[str, dict[str, Any]]] = [
        (
            "flag_for_researcher_review",
            {"target_ids": ["T-0001", "T-0002"], "reason": "{item.genotype_quality}"},
        ),
        ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
        ("compare_group", {"group": ["T-0001", "T-0003"], "check": "quality"}),
        ("final_result", {"summary": "Flagged GQ 6–99."}),
        ("final_result", {"summary": [{"group": ["T-9999"], "check": "depth"}]}),
        (
            "final_result",
            {
                "summary": [{"group": "flagged", "check": "quality"}],
                "review_reason": {"group": "all", "check": "depth"},
            },
        ),
    ]
    store, investigate = _scripted_investigation(tmp_path, script)
    paused = investigate()
    assert isinstance(paused, StagePausedForReview)
    findings = _latest_findings(store)
    assert findings.summary is not None
    (preview,) = [
        ToolCallRecordedPayload.model_validate(e.payload)
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "compare_group"
    ]
    assert preview.result_ref is not None
    saved = json.loads(store.get_bytes(preview.result_ref))
    assert saved["members"]["no_record"] == {"count": 1, "sample_ids": ["T-0003"], "omitted": 0}
    assert "T-0002" not in saved["answer"]
    assert "recorded 66–99" in findings.summary.text
    assert "2 of 2 targets · meets limit (T-0001, T-0002)" in findings.summary.text
    assert [(v.path, v.value) for v in findings.summary.references] == [
        ("comparison.flagged.quality", findings.summary.text)
    ]
    reason, first, second = paused.review_request.agent_notes
    assert reason.references[0].path == "comparison.all.depth"
    assert "1 of 3 targets · no covering record (T-0003)" in reason.text
    assert first.text == "T-0001: File GQ 66"
    assert second.text == "T-0002: File GQ 99"
    assert second.references[0].path == "T-0002.genotype_quality"
    _decide_investigation(store, "approve")
    assert isinstance(investigate(), StageCompleted)


def test_a_missing_value_refuses_the_entire_batch_of_flags(tmp_path: Path) -> None:
    store, investigate = _scripted_investigation(
        tmp_path,
        [
            (
                "flag_for_researcher_review",
                {
                    "target_ids": ["T-0001", "T-0003"],
                    "reason": "{item.genotype_quality}",
                },
            ),
            ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
            _GROUPED,
        ],
    )
    investigate()
    findings = _latest_findings(store)
    assert findings.flagged == {}
    assert set(findings.accounted_ids()) == {"T-0001", "T-0002", "T-0003"}


def test_grouping_a_status_keeps_the_rows_the_agent_flagged(tmp_path: Path) -> None:
    script: list[tuple[str, dict[str, Any]]] = [
        (
            "flag_for_researcher_review",
            {"target_ids": ["T-0003"], "reason": "{item.coverage}"},
        ),
        ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
        _GROUPED,
    ]
    store, investigate = _scripted_investigation(tmp_path, script)
    investigate()

    findings = _latest_findings(store)
    assert [f.target_id for f in findings.flagged_for_review] == ["T-0003"]
    assert {s.key: s.target_ids for s in findings.sections} == {
        "variant_present": ("T-0001", "T-0002")
    }


def test_continue_refuses_a_recorded_call_the_tool_no_longer_takes(tmp_path: Path) -> None:
    table = InvestigationTable(
        support_rule="record-v2",
        run_id=str(uuid4()),
        target_list_id=str(uuid4()),
        reference_genome="GCF_000001405.40",
        vcf_uri="s3://bucket/sample.g.vcf.gz",
        minimum_depth=10,
        minimum_genotype_quality=20,
        window_flank_bases=0,
        rows=(),
    )
    deps = InvestigationAgentDeps(table=table, variants=InMemoryVariantSource())
    old_call = ToolCallRecordedPayload(
        role="investigation_agent",
        request_number=1,
        run_event_id=str(uuid4()),
        tool_name="group_rows_by_filter",
        status="succeeded",
        args={"status": "no_coverage"},
    )
    with pytest.raises(ValueError, match="answer amend to start a fresh investigation run"):
        restore_investigation_deps(deps, [old_call], LocalFileStore(tmp_path))


def test_same_label_different_claims_needs_a_displayed_id(tmp_path: Path) -> None:
    from traceome.domain.review_subjects import Gate2Subject

    store, investigate = _scripted_investigation(
        tmp_path,
        [("group_rows_by_filter", {"statuses": ["no_coverage"]}), _GROUPED],
        repeated_label=True,
    )
    first, second, third = Gate2Subject.model_validate(investigate().review_request.subject).items
    assert first.label == second.label and first.claim_id != second.claim_id
    _amend_gate2(store, {"drop_targets": [first.label]})
    refused = investigate()
    assert refused.review_request.kind == "amendment_validation"
    corrected = _amend_gate2(store, {"drop_targets": [first.target_id]})
    after = Gate2Subject.model_validate(investigate().review_request.subject).items
    assert [r.claim_id for r in after] == [second.claim_id, third.claim_id]
    (removed,) = _latest_findings(store).unreported
    assert removed.claim_id == first.claim_id
    assert removed.decision_event_id == corrected.decision_event_id


@pytest.mark.parametrize("action", ["amend", "approve"])
@pytest.mark.parametrize("break_at", ["parent", "subject", "order", "bytes"])
def test_gate2_receipts_never_move_to_another_question_or_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: ReviewAction, break_at: str
) -> None:
    from traceome.domain.events import ArtifactReference

    store, investigate = _scripted_investigation(
        tmp_path,
        [("group_rows_by_filter", {"statuses": ["no_coverage"]}), _GROUPED],
    )
    pending = investigate()
    assert isinstance(pending, StagePausedForReview)
    assert pending.review_request.kind == "gate2"
    changes: dict[str, JsonValue] = {"drop_targets": ["T-0001"]} if action == "amend" else {}
    receipt = _decide_investigation(store, action, changes)
    events = list(store.events())
    pos = next(i for i, e in enumerate(events) if e.event_id == receipt.request_event_id)
    request = events[pos]
    draft_pos = next(i for i, e in enumerate(events) if e.event_id == request.parent_ids[0])
    source = _latest_findings(store).table_artifact_ref
    if break_at == "parent":
        events[pos] = request.validated_copy(update={"parent_ids": (source.source_event_id,)})
    elif break_at in {"subject", "order"}:
        changed = request.model_dump(mode="json")["payload"]
        changed["subject"]["items"].reverse()
        events[pos] = request.validated_copy(update={"payload": changed})
        if break_at == "order":
            draft = events[draft_pos]
            fields = draft.model_dump(mode="json")["payload"]
            fields["review"] = changed
            events[draft_pos] = draft.validated_copy(update={"payload": fields})
    else:
        get_bytes = store.get_bytes

        def substitute(reference: ArtifactReference) -> bytes:
            return get_bytes(reference) + (b" " if reference == source else b"")

        monkeypatch.setattr(store, "get_bytes", substitute)
    read_disk = store.events
    monkeypatch.setattr(store, "events", lambda: tuple(events) + read_disk()[len(events) :])
    result = investigate()
    assert isinstance(result, StageStopped)
    assert result.fault.fault_class == "invariant"
    assert read_disk()[-1].event_id == receipt.decision_event_id


def test_gate2_correction_belongs_to_invalid_decision_even_after_a_bookmark(tmp_path: Path) -> None:
    store, investigate = _scripted_investigation(
        tmp_path, [("group_rows_by_filter", {"statuses": ["no_coverage"]}), _GROUPED]
    )
    assert investigate().review_request.kind == "gate2"
    for selector in ("unknown", "another"):
        receipt = _amend_gate2(store, {"drop_targets": [selector]})
        store.append("Bookmark", {"about": receipt.decision_event_id})
        assert investigate().review_request.kind == "amendment_validation"
        assert store.events()[-1].parent_ids == (receipt.decision_event_id,)
    fixed = _amend_gate2(store, {"drop_targets": ["T-0001"]})
    assert investigate().review_request.kind == "gate2"
    (removed,) = _latest_findings(store).unreported
    assert removed.label == "chr1:100 G>A" and removed.decision_event_id == fixed.decision_event_id


def test_item_reader_requires_the_matching_completed_pause_before_the_review(
    tmp_path: Path,
) -> None:
    from traceome.workflows.evidence import ObservationSourceError

    store, investigate = _scripted_investigation(tmp_path, [_STUCK])
    assert investigate().review_request.kind == "agent_work"
    events = list(store.events())
    trace = trace_from_events(events, store)
    (pause,) = trace.items[0].pauses
    assert trace.paused_claim_id is None and pause.blocked_repeat is None
    start = next(e for e in events if e.event_id == pause.agent_run_event_id)
    end = next(
        e
        for e in events
        if e.event_type == "AgentRunFinished" and e.payload["run_event_id"] == start.event_id
    )
    question = next(e for e in events if e.event_id == pause.request_event_id)
    assert trace.anchor_id == question.event_id
    extra = end.model_copy(update={"event_id": str(uuid4())})
    earlier = [e for e in events if e != end]
    for invalid in (earlier, [*earlier, end], [*events, extra]):
        with pytest.raises(ObservationSourceError):
            trace_from_events(invalid, store)
    for event, key, field, value in (
        (start, "sources", "table_event_id", str(uuid4())),
        (start, "sources", "table", "unrelated"),
        (end, "pause", "reason", "A different choice"),
        (end, None, "outcome", "completed"),
        (end, None, "role", "paper_reader"),
        (end, None, "pause", None),
        (question, None, "reason", "A different question"),
        (question, "subject", "continue_count", 7),
    ):
        data = event.model_dump(mode="json")
        obj = data["payload"][key] if key else data["payload"]
        obj[field] = value
        changed = type(event).model_validate(data)
        with pytest.raises(ObservationSourceError):
            trace_from_events([changed if e == event else e for e in events], store)


def test_an_unrelated_pause_cannot_borrow_a_previous_table_number(tmp_path: Path) -> None:
    store, investigate = _scripted_investigation(tmp_path, [_STUCK])
    assert investigate().review_request.kind == "agent_work"
    _decide_investigation(store, "continue")
    route_stage_fault(
        store,
        INVESTIGATION_FAULT_OPTIONS,
        stage="investigation",
        step="index",
        fault_class="exhausted",
        reason="No input here",
        detail="down",
        parent_ids=(),
    )
    _amend_gate2(store, {"drop_targets": ["T-0001"]})
    result = investigate()
    assert result.review_request.kind == "amendment_validation"
    assert "unknown selector" in result.review_request.reason


def test_amend_after_a_continue_starts_fresh_on_the_amended_table(tmp_path: Path) -> None:
    """Dropping a row can move the same positional row ID to a different locus."""
    group_all = [
        ("group_rows_by_filter", {"statuses": ["variant_present"]}),
        ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
    ]
    script: list[tuple[str, dict[str, Any]]] = [
        *group_all,
        ("flag_for_researcher_review", {"target_ids": ["T-0002"], "reason": "chr1:200 looks odd."}),
        _STUCK,
        _GROUPED,  # refused unless the old run's accounting was carried over
        *group_all,
        _GROUPED,
    ]
    store, investigate = _scripted_investigation(tmp_path, script)
    investigate()
    _decide_investigation(store, "continue")
    route_stage_fault(
        store,
        INVESTIGATION_FAULT_OPTIONS,
        stage="investigation",
        step="index",
        fault_class="exhausted",
        reason="the index could not be read",
        detail="down",
        parent_ids=(),
    )
    _amend_gate2(store, {"drop_targets": ["chr1:100 G>A"]})
    investigate()

    findings = _latest_findings(store)
    assert findings.flagged_for_review == ()
    assert {s.key: s.target_ids for s in findings.sections} == {
        "variant_present": ("T-0001",),
        "no_coverage": ("T-0002",),
    }


@pytest.mark.parametrize("persistent", [False, True], ids=["null_like", "placeholder"])
def test_agent_placeholder_review_reason_never_becomes_a_gate_reason(
    tmp_path: Path, persistent: bool
) -> None:
    gvcf_uri = "s3://bucket/sample.g.vcf.gz"
    target = TargetSite(
        label="chr1:100 G>A",
        source="user_request",
        stated_assembly="GCF_000001405.40",
        contig="chr1",
        position=100,
        ref="G",
        alt="A",
    )
    store, outputs, tlist = _seed_stage1_and_2(tmp_path, targets=(target,), gvcf_location=gvcf_uri)
    bio = InMemoryBioTools(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",),
                samples=("NA12878",),
                raw_header="#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\n",
            )
        },
        region_outputs={gvcf_uri: b".\tchr1\t100\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:30:99\n"},
    )
    finals: list[dict[str, Any]] = []

    def _m19_agent(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart("group_rows_by_filter", {"statuses": ["variant_present"]})]
            )
        out: dict[str, Any] = {
            "summary": [{"group": "all", "check": "outcome"}],
            "review_reason": "TBD" if persistent else "None",
        }
        finals.append(out)
        return ModelResponse(parts=[ToolCallPart("final_result", out)])

    deps = InvestigationDeps(
        biotools=bio,
        variants=_agreeing_source((target,)),
        artifacts=store,
        model=FunctionModel(_m19_agent),
        policy=InvestigationPolicy(require_gate2=True),
    )
    res = asyncio.run(run_investigation(outputs, tlist, store, deps))

    assert isinstance(res, StagePausedForReview)
    review = res.review_request
    assert "None" not in review.reason
    if persistent:
        assert len(finals) > 1
        assert review.kind == "agent_work" and review.subject["cause"] == "stuck"
        assert "kept breaking its output rules" in review.reason
    else:
        assert len(finals) == 1
        assert review.kind == "gate2" and review.reason.startswith("Stage 3 Gate 2 review:")
        assert review.agent_notes == ()


def test_amend_then_revert_reuses_the_same_run_draft(tmp_path: Path) -> None:
    gvcf_uri = "s3://bucket/revert.g.vcf.gz"
    bio = _CountingBio(
        headers={
            gvcf_uri: VcfHeaderInfo(
                contigs=("chr1",), samples=("NA12878",), raw_header="##fileformat=VCFv4.2\n"
            )
        },
        region_outputs={gvcf_uri: b".\tchr1\t100\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:11:99\n"},
    )
    target = TargetSite(
        label="chr1:100 G>A",
        source="user_request",
        stated_assembly="GRCh38",
        contig="chr1",
        position=100,
        ref="G",
        alt="A",
    )
    store, outputs, tlist = _seed_stage1_and_2(tmp_path, targets=(target,), gvcf_location=gvcf_uri)
    deps = InvestigationDeps(
        biotools=bio,
        variants=_agreeing_source(tlist.targets),
        artifacts=store,
        model=_group_every_status_model([]),
        policy=InvestigationPolicy(require_gate2=True),
    )
    engine = ReviewEngine(store)
    keys: list[str] = []
    for depth in (None, 12, 10):
        if depth is not None:
            p = engine.project().pending_for_stage("investigation")[0]
            engine.record_decision(
                p.request_event_id,
                ReviewDecision(
                    request_id=p.request.request_id,
                    basis_digest=p.request.basis_digest,
                    action="amend",
                    decided_by="researcher@lab.org",
                    amendments={"minimum_depth": depth},
                ),
            )
        paused = asyncio.run(run_investigation(outputs, tlist, store, deps))
        assert isinstance(paused, StagePausedForReview)
        draft = [e for e in store.events() if e.event_type == "InvestigationDraftBuilt"][-1]
        findings = draft.payload["findings"]
        assert isinstance(findings, dict)
        keys.append(str(findings["sections"][0]["key"]))  # type: ignore[index]

    assert keys == ["variant_present", "low_confidence", "variant_present"]
    assert _agent_runs(store) == 2
    drafts = [e for e in store.events() if e.event_type == "InvestigationDraftBuilt"]
    assert drafts[2].payload["agent_rerun"] is False
    assert drafts[2].payload["carried_from_draft_event_id"] == drafts[0].event_id
    assert drafts[2].payload["inputs_digest"] == drafts[0].payload["inputs_digest"]
    summaries = [
        InvestigationFindings.model_validate(d.payload["findings"]).summary for d in drafts
    ]
    assert summaries[2] == summaries[0]
    assert summaries[0] is not None
    assert summaries[0].run_event_id == drafts[0].payload["agent_run_event_id"]


class _SwappedIndexStore(InMemoryObjectStore):
    """Its HEAD still matches the proof, but the bytes it returns were changed (same size)."""

    def read_small(self, bucket: str, key: str, *, max_bytes: int | None = None) -> bytes:
        data = super().read_small(bucket, key, max_bytes=max_bytes)
        return bytes([data[0] ^ 0xFF]) + data[1:]


@pytest.mark.parametrize(
    ("case", "detail"),
    [
        ("no_index_proof", "gvcf_index_has_no_stage2_proof"),
        ("composite_crc_proof", "gvcf_index_proof_has_no_full_crc32c"),
        ("bytes_differ_from_proof", "gvcf_index_crc32c_mismatch"),
    ],
)
def test_stage3_refuses_an_unverifiable_index(tmp_path: Path, case: str, detail: str) -> None:
    """htslib can fall back to an unchecked remote index if given only the gVCF."""
    gvcf_uri = "s3://bucket/sample.g.vcf.gz"
    index_uri = f"{gvcf_uri}.tbi"
    index_bytes = b"TBI" * 700
    storage = _SwappedIndexStore() if case == "bytes_differ_from_proof" else InMemoryObjectStore()
    storage.put_bytes("bucket", "sample.g.vcf.gz.tbi", index_bytes)
    crc = crc32c_base64(index_bytes)
    ident = ArtifactIdentity(
        byte_count=len(index_bytes), crc32c=f"{crc}-2" if case == "composite_crc_proof" else crc
    )
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path,
        targets=(TargetSite(label="site-a", source="user_request", stated_assembly="GRCh38"),),
        gvcf_location=gvcf_uri,
        index_location=None if case == "no_index_proof" else index_uri,
        index_identity=ident,
    )
    bio = Faulty(InMemoryBioTools(), {})
    deps = InvestigationDeps(
        biotools=bio.port,
        variants=InMemoryVariantSource(),
        artifacts=store,
        model=_group_every_status_model(),
        storage=storage,
    )
    result = asyncio.run(run_investigation(outputs, tlist, store, deps))
    assert isinstance(result, StagePausedForReview) and result.review_request.kind == "fault"
    assert result.review_request.subject["detail"] == detail
    assert bio.calls == []
    assert not [e for e in store.events() if e.event_type == "GvcfIndexDownloaded"]


@pytest.mark.parametrize("change", ["vcf", "index", "index_in_flight", "unchanged"])
def test_new_rows_need_the_same_file_and_index_at_gate2(tmp_path: Path, change: str) -> None:
    def write_vcf(path: Path, first: str, second: str) -> None:
        text = (
            "##fileformat=VCFv4.2\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">\n'
            '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Quality">\n'
            "##contig=<ID=chr1,length=1000>\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\n"
            f"chr1\t100\t.\tA\tG\t99\tPASS\t.\tGT:DP:GQ\t{first}:35:90\n"
            f"chr1\t700\t.\tA\tG\t99\tPASS\t.\tGT:DP:GQ\t{second}:35:90\n"
        )
        plain = path.with_suffix("")
        plain.write_text(text)
        pysam.tabix_compress(str(plain), str(path))
        pysam.tabix_index(str(path), preset="vcf", force=True)

    def identity(path: Path) -> ArtifactIdentity:
        return ArtifactIdentity(
            byte_count=path.stat().st_size, crc32c=crc32c_base64(path.read_bytes())
        )

    path = tmp_path / "sample.g.vcf.gz"
    index = Path(str(path) + ".tbi")
    write_vcf(path, "0/1", "0/0")
    site = TargetSite(
        label="site-a",
        source="user_request",
        stated_assembly="GRCh38",
        contig="chr1",
        position=100,
        ref="A",
        alt="G",
    )
    _, outputs, targets = _seed_stage1_and_2(
        tmp_path,
        targets=(site,),
        gvcf_location=str(path),
        gvcf_identity=identity(path),
        index_identity=identity(index),
    )
    variants = _agreeing_source((site,), reference_spans=_spans(("NC_000001.11", 700, "A")))

    def investigate(tools: PysamBioToolsAdapter) -> Any:
        journey = LocalFileStore(tmp_path / "run")
        deps = InvestigationDeps(
            biotools=tools,
            variants=variants,
            artifacts=journey,
            model=_group_every_status_model(),
            policy=InvestigationPolicy(require_gate2=True),
        )
        return asyncio.run(run_investigation(outputs, targets, journey, deps))

    def tables() -> list[InvestigationTable]:
        fresh = LocalFileStore(tmp_path / "run")
        return [
            InvestigationTable.model_validate_json(fresh.get_bytes(e.artifact_references[0]))
            for e in fresh.events()
            if e.event_type == GVCF_OBSERVATION_TABLE_EVENT
        ]

    assert investigate(PysamBioToolsAdapter()).review_request.kind == "gate2"
    assert tables()[0].rows[0].genotype == "0/1"
    _amend_gate2(LocalFileStore(tmp_path / "run"), {"target_hints": ["chr1:700 A>G"]})

    def change_index() -> None:
        index.write_bytes(bytes(reversed(index.read_bytes())))

    class ChangedIndex(PysamBioToolsAdapter):
        def query_vcf_regions(self, *args: Any, **kwargs: Any) -> Any:
            result = super().query_vcf_regions(*args, **kwargs)
            change_index()
            return result

    if change == "vcf":
        alternate = tmp_path / "alternate.g.vcf.gz"
        write_vcf(alternate, "0/0", "0/1")
        assert path.stat().st_size == alternate.stat().st_size
        assert index.read_bytes() == Path(str(alternate) + ".tbi").read_bytes()
        alternate.replace(path)
    if change == "index":
        change_index()
    result = investigate(ChangedIndex() if change == "index_in_flight" else PysamBioToolsAdapter())
    assert isinstance(result, StagePausedForReview)
    if change == "unchanged":
        assert result.review_request.kind == "gate2"
        assert [r.genotype for r in tables()[-1].rows] == ["0/1", "0/0"]
    else:
        assert result.review_request.kind == "fault"
        assert result.review_request.subject["detail"] == "input_differs_from_execution_proof"
        assert len(tables()) == 1


def test_cold_review_reclassifies_without_reopening_an_unavailable_index(tmp_path: Path) -> None:
    uri = "s3://bucket/sample.g.vcf.gz"
    index = b"paired TBI"
    remote = InMemoryObjectStore()
    remote.put_bytes("bucket", "sample.g.vcf.gz.tbi", index)
    site = TargetSite(
        label="site-a",
        source="user_request",
        stated_assembly="GRCh38",
        contig="chr1",
        position=100,
        ref="A",
        alt="G",
    )
    store, outputs, targets = _seed_stage1_and_2(
        tmp_path,
        targets=(site,),
        gvcf_location=uri,
        index_location=uri + ".tbi",
        index_identity=ArtifactIdentity(byte_count=len(index), crc32c=crc32c_base64(index)),
    )
    deps = InvestigationDeps(
        biotools=InMemoryBioTools(
            headers={
                uri: VcfHeaderInfo(
                    contigs=("chr1",), samples=("NA12878",), raw_header="##fileformat=VCFv4.2\n"
                )
            },
            region_outputs={uri: b".\tchr1\t100\t.\tA\tG\t.\tPASS\t.\tGT:DP:GQ\t0/1:22:90\n"},
        ),
        storage=remote,
        variants=_agreeing_source((site,)),
        artifacts=store,
        model=_group_every_status_model(),
        policy=InvestigationPolicy(require_gate2=True),
    )
    result = asyncio.run(run_investigation(outputs, targets, store, deps))
    assert isinstance(result, StagePausedForReview) and result.review_request.kind == "gate2"
    _amend_gate2(store, {"minimum_depth": 30})
    cold = LocalFileStore(tmp_path / "run")
    offline = Faulty(InMemoryObjectStore(), {})
    bio = Faulty(InMemoryBioTools(), {})
    deps = InvestigationDeps(
        biotools=bio.port,
        storage=offline.port,
        variants=InMemoryVariantSource(),
        artifacts=cold,
        model=_group_every_status_model(),
        policy=InvestigationPolicy(require_gate2=True),
    )
    result = asyncio.run(run_investigation(outputs, targets, cold, deps))
    assert isinstance(result, StagePausedForReview) and result.review_request.kind == "gate2"
    original, revised = [
        InvestigationTable.model_validate_json(cold.get_bytes(e.artifact_references[0]))
        for e in cold.events()
        if e.event_type == GVCF_OBSERVATION_TABLE_EVENT
    ]
    assert (
        original.rows[0].status == "variant_present" and revised.rows[0].status == "low_confidence"
    )
    assert original.rows[0].depth == revised.rows[0].depth == 22
    assert not offline.calls and not bio.calls
    _amend_gate2(cold, {"target_hints": ["chr1:700 A>G"]})
    result = asyncio.run(run_investigation(outputs, targets, cold, deps))
    assert isinstance(result, StagePausedForReview) and result.review_request.kind == "fault"
    assert result.review_request.subject["detail"] == "gvcf_index_missing"
    assert offline.calls == [("head", 0)] and bio.calls == [("cached_index", 0)]


def test_gvcf_reference_block_interior_sets_record_kind_and_omits_block_start_ref() -> None:
    from pydantic import ValidationError

    from traceome.domain.observations import ObservedTargetRow
    from traceome.workflows.evidence import reclassify_row

    block = FlankingRecord(
        contig="V",
        position=2129300,
        end_position=2129350,
        ref="G",
        alt="<NON_REF>",
        genotype="0/0",
        depth=8,
        genotype_quality=24,
    )
    interior = NormalizedTarget(
        target_id="T-INT",
        label="V:2129317",
        contig="V",
        position=2129317,
        ref="C",
        alt="T",
        claim_id="b" * 64,
        verdict="verified",
    )
    block_start = NormalizedTarget(
        target_id="T-START",
        label="V:2129300",
        contig="V",
        position=2129300,
        ref="G",
        alt="A",
        claim_id="c" * 64,
        verdict="verified",
    )
    exact_call = FlankingRecord(
        contig="V",
        position=2129400,
        end_position=None,
        ref="A",
        alt="T",
        genotype="0/1",
        depth=25,
        genotype_quality=99,
    )
    exact_target = NormalizedTarget(
        target_id="T-EXACT",
        label="V:2129400 A>T",
        contig="V",
        position=2129400,
        ref="A",
        alt="T",
        claim_id="d" * 64,
        verdict="verified",
    )

    row_int = classify_target_observation(
        interior,
        (block,),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=50,
        region_record_limit=10,
    )
    assert row_int.record_kind == "reference_block"
    assert row_int.observed_ref is None
    assert row_int.observed_alt == "<NON_REF>"
    assert row_int.block_end == 2129350
    assert row_int.status == "low_confidence"

    reclassified = reclassify_row(row_int, INVESTIGATION_POLICY.thresholds(5, 20))
    assert reclassified.status == "reference_confirmed"

    row_start = classify_target_observation(
        block_start,
        (block,),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=50,
        region_record_limit=10,
    )
    assert row_start.record_kind == "reference_block"
    assert row_start.observed_ref == "G"

    row_exact = classify_target_observation(
        exact_target,
        (exact_call,),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=50,
        region_record_limit=10,
    )
    assert row_exact.record_kind == "exact_record"
    assert row_exact.observed_ref == "A"

    row_none = classify_target_observation(
        interior,
        (),
        thresholds=INVESTIGATION_POLICY.thresholds(10, 20),
        window_flank_bases=50,
        region_record_limit=10,
    )
    assert row_none.record_kind == "none"
    assert reclassify_row(row_none, INVESTIGATION_POLICY.thresholds(1, 1)) is row_none

    base = {
        "target_id": "T-1",
        "label": "V:2129317",
        "claim_id": "e" * 64,
        "verdict": "verified",
        "status": "reference_confirmed",
    }
    with pytest.raises(ValidationError, match="record_kind='none'"):
        ObservedTargetRow.model_validate({**base, "record_kind": "none", "observed_ref": "G"})
    with pytest.raises(ValidationError, match="record_kind='none'"):
        ObservedTargetRow.model_validate({**base, "record_kind": "none"})
    with pytest.raises(ValidationError, match="record_kind='none'"):
        ObservedTargetRow.model_validate(
            {**base, "status": "no_coverage", "record_kind": "none", "depth": 18}
        )
    with pytest.raises(ValidationError, match="record_kind='none'"):
        ObservedTargetRow.model_validate(
            {**base, "status": "no_coverage", "record_kind": "none", "genotype_quality": 30}
        )
    with pytest.raises(ValidationError, match="record_kind='exact_record'"):
        ObservedTargetRow(**base, record_kind="exact_record", observed_ref=None, observed_alt="T")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="record_kind='reference_block'"):
        ObservedTargetRow(**base, record_kind="reference_block", observed_alt="T", block_end=100)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="unverified row must have record_kind='none'"):
        ObservedTargetRow(
            target_id="T-2",
            label="rs1",
            claim_id="f" * 64,
            verdict="unresolvable",
            status=None,
            record_kind="exact_record",
            observed_ref="A",
            observed_alt="G",
        )


def test_reference_lookups_fan_out_within_the_cap_and_answer_in_input_order() -> None:
    targets = tuple(
        TargetSite(
            label=f"chr17:{1000 + i} G>A",
            source="user_request",
            stated_assembly=_GRCH38,
            contig="chr17",
            position=1000 + i,
            ref="G",
            alt="A",
        )
        for i in range(6)
    )
    spans = _spans(*(("NC_000017.11", 1000 + i, "G") for i in range(6) if i != 4))
    barrier = threading.Barrier(3, timeout=5)
    lock = threading.Lock()
    in_flight = {"now": 0, "peak": 0}

    class GatedSource(InMemoryVariantSource):
        def fetch_reference_span(self, accession: str, start: int, length: int) -> str:
            with lock:
                in_flight["now"] += 1
                in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
            barrier.wait()  # all three workers are inside at once
            time.sleep(0.01 * (3 - (start - 1000) % 3))  # earlier inputs finish later
            with lock:
                in_flight["now"] -= 1
            return super().fetch_reference_span(accession, start, length)

    norm = normalize_targets(
        targets,
        run_assembly=_RUN38,
        header_contigs=("chr17",),
        variants=GatedSource(reference_spans=spans, eva_aliases={_GRCH38: _CHR}),
        policy=InvestigationPolicy(lookups_in_flight=3),
    )
    assert in_flight["peak"] == 3
    assert [n.position for n in norm] == [1000 + i for i in range(6)]
    assert [n.verdict for n in norm] == ["verified"] * 4 + ["unresolvable", "verified"]
    assert "reference_span_not_seeded" in (norm[4].note or "")


@pytest.mark.parametrize("change", ["old_request", "current_request", "claim_too_late", "decision"])
def test_item_trace_verifies_each_revision_at_its_own_cutoff(tmp_path: Path, change: str) -> None:

    store, investigate = _scripted_investigation(
        tmp_path, [("group_rows_by_filter", {"statuses": ["no_coverage"]}), _GROUPED]
    )
    assert investigate().review_request.kind == "gate2"
    answer = _amend_gate2(store, {"drop_targets": ["T-0001"]})
    assert investigate().review_request.kind == "gate2"
    events = list(store.events())
    trace = trace_from_events(events, store)
    old, _ = trace.revisions
    if change == "claim_too_late":
        index = next(i for i, e in enumerate(events) if e.event_type == "ClaimRecorded")
        claim = events.pop(index)
        at = next(i for i, e in enumerate(events) if e.event_id == old.table.source_event_id)
        events.insert(at + 1, claim)
    else:
        key = {
            "decision": answer.decision_event_id,
            "old_request": answer.request_event_id,
            "current_request": trace.anchor_id,
        }[change]
        pos = next(i for i, e in enumerate(events) if e.event_id == key)
        event = events[pos]
        payload = event.model_dump(mode="json")["payload"]
        if change == "decision":
            payload["decision"]["amendments"]["drop_targets"] = ["T-0002"]
        else:
            payload["subject"]["items"].reverse()
        events[pos] = event.validated_copy(update={"payload": payload})
    with pytest.raises(ValueError):
        trace_from_events(events, store)


@pytest.mark.parametrize("damage", ["moved_flag", "wrong_group", "new_feedback"])
def test_gate2_refuses_a_rebound_draft_that_changed_the_original_grouping(
    tmp_path: Path, damage: str
) -> None:
    from traceome.workflows.evidence import ObservationSourceError, investigation_basis_digest
    from traceome.workflows.evidence.receipts import InvestigationHistory

    store, investigate = _scripted_investigation(
        tmp_path,
        [
            ("flag_for_researcher_review", {"target_ids": ["T-0002"], "reason": "Check."}),
            ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
            _GROUPED,
        ],
    )
    assert investigate().review_request.kind == "gate2"
    _amend_gate2(store, {"drop_targets": ["T-0001"]})
    assert investigate().review_request.kind == "gate2"
    *prefix, draft, request = store.events()
    payload = draft.model_dump(mode="json")["payload"]
    review = payload["review"]
    findings = payload["findings"]
    assert findings["flagged_for_review"] == [{"target_id": "T-0001", "note": None}]
    if damage == "moved_flag":
        findings["flagged_for_review"][0]["target_id"] = "T-0002"
        findings["sections"] = [{"key": "variant_present", "target_ids": ["T-0001"]}]
        review["subject"]["flagged_targets"] = ["T-0002"]
    elif damage == "wrong_group":
        findings["sections"][0]["key"] = "variant_present"
    else:
        payload["inputs_digest"]["feedback"] = "0" * 64

    digest = investigation_basis_digest(
        draft.journey_id,
        payload["target_list_id"],
        payload["reference_genome"],
        InvestigationFindings.model_validate(findings),
    )
    payload["basis_digest"] = review["basis_digest"] = review["subject"]["basis_digest"] = digest
    events = [
        *prefix,
        draft.validated_copy(update={"payload": payload}),
        request.validated_copy(update={"payload": review}),
    ]
    with pytest.raises(ObservationSourceError):
        InvestigationHistory.read(events, store).for_review(request.event_id)


def test_item_trace_attaches_a_quote_to_its_original_table_and_not_its_new_neighbor(
    tmp_path: Path,
) -> None:

    words = "Check the call for T-0002 before accepting this item."
    store, investigate = _scripted_investigation(
        tmp_path,
        [
            ("flag_for_researcher_review", {"target_ids": ["T-0002"], "reason": words}),
            ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
            _GROUPED,
        ],
    )
    investigate()
    initial = trace_from_events(store.events(), store)
    a, b, c = initial.items
    assert initial.scope == "gate2"
    assert initial.reviews[0].receipt is not None
    assert initial.execution.plan_decision_id == initial.reviews[0].receipt.decision_event_id
    assert store.get_event(initial.execution.outputs.source_event_id) is not None
    assert b.versions[0].observation.label == b.card.stated.label
    assert b.versions[0].observation.depth == 30
    assert initial.research_question == "Inspect target panel on GRCh38"
    assert b.current_target_id == "T-0002"
    change = _amend_gate2(store, {"drop_targets": ["T-0001"]})
    investigate()
    events = store.events()
    trace = trace_from_events(events, store)
    assert trace.through.source_event_id == events[-1].event_id
    assert trace.event_count == len(events)
    assert trace.anchor_id != initial.anchor_id
    assert trace.reviews[-2].receipt == change
    assert trace.reviews[-2].changes[0].claim_id == a.card.claim_id
    assert trace.reviews[-2].changes[0].reason == "dropped_at_gate2"
    first, second = trace.revisions
    assert first == initial.revisions[0]
    assert second.carried_from_draft_event_id == first.draft_event_id
    removed, kept, neighbor = trace.items
    assert removed.current_target_id is None
    assert removed.checks[-1].answer.removed == "dropped_at_gate2"
    assert removed.checks[-1].at == trace.reviews[-2].changes[0].at
    assert kept.card == b.card
    assert kept.current_target_id == "T-0001"
    assert neighbor.card == c.card
    assert neighbor.current_target_id == "T-0002"
    assert neighbor.versions[-1].observation.status == "no_coverage"
    assert {tid for f in first.findings for tid in f.target_ids} == {"T-0001", "T-0002", "T-0003"}
    assert {tid for f in second.findings for tid in f.target_ids} == {"T-0001", "T-0002"}
    assert {f.key for f in first.findings if "T-0003" in f.target_ids} == {
        f.key for f in second.findings if "T-0002" in f.target_ids
    }
    origin, now = kept.versions
    assert origin.flag is not None and origin.flag.text == words
    assert origin.flag_event_id in {
        e.event_id for e in events if e.event_type == "ToolCallRecorded"
    }
    assert now.flag is None and now.flagged
    assert now.flag_event_id == origin.flag_event_id
    assert words not in json.dumps(dict(events[-1].payload))
    assert words not in _latest_findings(store).model_dump_json()
    assert _latest_findings(store).summary is None
    assert all(v.flag is None and not v.flagged for v in neighbor.versions)
    assert store.events() == events
    assert type(trace).model_validate_json(trace.model_dump_json()) == trace
    focus = trace_from_events(events, store, claim_id=b.card.claim_id)
    assert focus.items == (kept,)
    assert focus.reviews == trace.reviews and focus.through == trace.through
    with pytest.raises(ValueError, match="claim"):
        trace_from_events(events, store, claim_id="0" * 64)
    with pytest.raises(ValueError, match="active"):
        trace_from_events(events, store, anchor_id=initial.anchor_id)
    with pytest.raises(ValueError, match="table"):
        trace_from_events([e for e in events if e.event_id != second.table.source_event_id], store)
    with pytest.raises(ValueError, match="removal"):
        trace_from_events(
            [e for e in events if e.event_id != trace.reviews[-2].changes[0].at.event_id],
            store,
        )
    with pytest.raises(ValueError, match="crossed"):
        trace_from_events([e for e in events if e.event_id != origin.flag_event_id], store)
    from traceome.workflows.evidence.receipts import InvestigationHistory
    from traceome.workflows.milestones import project_milestones
    from traceome.workflows.reporting.basis import freeze_report_basis

    _decide_investigation(store, "approve")
    result = investigate()
    assert isinstance(result, StageCompleted)
    frozen = freeze_report_basis(
        result.handoff,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )
    reported, other = frozen.all_entries
    assert reported.claim_id == b.card.claim_id and reported.section == "flagged_for_review"
    assert result.handoff.approval_receipt is not None
    assert reported.review_event_id == result.handoff.approval_receipt.decision_event_id
    assert reported.approved_by == (trace.execution.plan_decision_id,)
    assert "agent_note" not in reported.model_dump() and "agent_note" not in other.model_dump()
    assert "investigation_summary" not in frozen.basis.sections.model_dump()
    assert frozen.basis.sections.findings == second.findings


@pytest.mark.parametrize(
    "batches",
    [[["T-0001", "T-0003"]], [["T-0001"], ["T-0002"]], [["T-0003"], ["T-0001"]]],
)
def test_item_trace_keeps_batch_boundaries_and_every_removal(
    tmp_path: Path, batches: list[list[str]]
) -> None:

    store, investigate = _scripted_investigation(
        tmp_path,
        [
            ("flag_for_researcher_review", {"target_ids": ["T-0002"], "reason": "Check."}),
            ("group_rows_by_filter", {"statuses": ["no_coverage"]}),
            _GROUPED,
        ],
    )
    investigate()
    a, b, c = trace_from_events(store.events(), store).items
    for targets in batches:
        _amend_gate2(store, {"drop_targets": [*targets]})
        investigate()
    trace = trace_from_events(store.events(), store, claim_id=b.card.claim_id)
    assert len(trace.items) == 1 and trace.items[0].current_target_id == "T-0001"
    changed = [review for review in trace.reviews if review.changes]
    assert [len(r.changes) for r in changed] == [len(batch) for batch in batches]
    assert {x.claim_id for review in changed for x in review.changes} == {
        a.card.claim_id,
        c.card.claim_id,
    }
    for review in changed:
        assert review.receipt is not None and review.kind == "gate2"
        assert len({x.at.event_id for x in review.changes}) == 1
        for change in review.changes:
            event = store.get_event(change.at.event_id)
            assert event is not None
            assert event.payload["answers"][change.at.index]["claim_id"] == change.claim_id  # type: ignore[index]


@pytest.mark.parametrize("payload", [{}, {"claims": "lost"}, {"claims": []}, {"claims": [None]}])
def test_malformed_claim_event_never_becomes_an_empty_index(
    tmp_path: Path, payload: dict[str, JsonValue]
) -> None:
    from traceome.domain.evidence import EvidenceIndex

    store = LocalFileStore(tmp_path / "run")
    store.append("ClaimRecorded", payload)
    with pytest.raises(ValueError, match="claims"):
        EvidenceIndex.from_events(store.events())


@pytest.mark.parametrize(
    "missing", ["agent_run_event_id", pytest.param("inputs_digest", marks=pytest.mark.tail)]
)
def test_damaged_draft_stops_before_carry_or_rerun(tmp_path: Path, missing: str) -> None:
    store, investigate = _scripted_investigation(
        tmp_path,
        [("group_rows_by_filter", {"statuses": ["no_coverage"]}), _GROUPED],
    )
    assert isinstance(investigate(), StagePausedForReview)
    _amend_gate2(store, {"drop_targets": ["T-0001"]})
    original = next(e for e in store.events() if e.event_type == "InvestigationDraftBuilt")
    fields = original.model_dump(mode="json")["payload"]
    del fields[missing]
    store.append(original.event_type, fields, parent_ids=original.parent_ids)
    before = store.events()
    result = investigate()
    assert isinstance(result, StageStopped)
    assert result.fault.step == "review_source"
    assert store.events() == before


def test_a_different_observation_receipt_cannot_reach_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traceome.domain.events import ArtifactReference

    store, investigate = _scripted_investigation(
        tmp_path,
        [("group_rows_by_filter", {"statuses": ["no_coverage"]}), _GROUPED],
    )
    put = store.put_bytes

    def altered(data: bytes, **kwargs: Any) -> ArtifactReference:
        if b'"support_rule":"record-v2"' in data:
            data = data.replace(b'"support_rule":"record-v2",', b"")
        return put(data, **kwargs)

    monkeypatch.setattr(store, "put_bytes", altered)
    result = investigate()
    assert isinstance(result, StageStopped)
    assert result.fault.step == "review_source"
    assert "observation" in result.fault.detail.lower()
    assert not any(e.event_type == GVCF_OBSERVATION_TABLE_EVENT for e in store.events())


@pytest.mark.parametrize("damage", ["missing", pytest.param("different", marks=pytest.mark.tail)])
def test_invalid_download_receipt_stops_before_consulting_the_cache(
    tmp_path: Path, damage: str
) -> None:
    uri = "s3://bucket/sample.g.vcf.gz"
    store, outputs, targets = _seed_stage1_and_2(
        tmp_path,
        targets=(TargetSite(label="site-a", source="user_request", stated_assembly="GRCh38"),),
        gvcf_location=uri,
        index_location=f"{uri}.tbi",
    )
    receipt: dict[str, JsonValue] = {
        "index_uri": f"{uri}.tbi",
        "local_path": "sample.g.vcf.gz.tbi",
        "byte_count": 10,
        "crc32c": "4waSgw==",
        "sha256": "a" * 64,
        "artifact_lines": [
            {
                "location": f"{uri}.tbi",
                "action": "downloaded",
                "actor": "host",
                "check": "crc32c_full",
                "byte_count": 10,
                "crc32c": "4waSgw==",
                "sha256": ("a" if damage == "missing" else "b") * 64,
            }
        ],
    }
    if damage == "missing":
        del receipt["sha256"]
    store.append("GvcfIndexDownloaded", receipt)
    bio = Faulty(InMemoryBioTools(), {})
    deps = InvestigationDeps(
        biotools=bio.port,
        variants=InMemoryVariantSource(),
        artifacts=store,
        model=_group_every_status_model(),
    )
    result = asyncio.run(run_investigation(outputs, targets, store, deps))
    assert isinstance(result, StageStopped)
    assert result.fault.step == "review_source"
    assert bio.calls == []


def test_stage3_refuses_different_handoff_before_reading_any_file(tmp_path: Path) -> None:
    store, outputs, tlist = _seed_stage1_and_2(
        tmp_path, targets=(), gvcf_location="s3://bucket/sample.g.vcf.gz"
    )
    proof = outputs.outputs[0].validated_copy(update={"location": "s3://bucket/other.g.vcf.gz"})
    changed = outputs.validated_copy(update={"outputs": (proof, *outputs.outputs[1:])})
    bio = Faulty(InMemoryBioTools(), {})
    result = asyncio.run(
        run_investigation(
            changed,
            tlist,
            store,
            InvestigationDeps(biotools=bio.port, variants=InMemoryVariantSource(), artifacts=store),
        )
    )
    assert isinstance(result, StageStopped)
    assert "different execution outputs" in result.fault.detail
    assert bio.calls == []


@pytest.mark.parametrize("ignore_check", [False, True])
def test_position_only_request_checks_the_run_reference_without_inventing_a_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignore_check: bool
) -> None:
    from traceome.workflows.evidence import ObservationSourceError
    from traceome.workflows.evidence.receipts import InvestigationHistory
    from traceome.workflows.investigation import observer

    if ignore_check:
        classify = observer.classify_target_observation

        def lost_reference(target: Any, records: Any, **limits: Any) -> Any:
            assert target.reference_bases == "A"
            return classify(
                target.validated_copy(update={"reference_bases": None}), records, **limits
            )

        monkeypatch.setattr(observer, "classify_target_observation", lost_reference)

    target = TargetSite(
        label="chr1:100",
        source="user_request",
        stated_assembly="GRCh38",
        contig="chr1",
        position=100,
    )
    uri = "s3://bucket/sample.g.vcf.gz"
    store, outputs, tlist = _seed_stage1_and_2(tmp_path, targets=(target,), gvcf_location=uri)
    result = asyncio.run(
        run_investigation(
            outputs,
            tlist,
            store,
            InvestigationDeps(
                biotools=InMemoryBioTools(
                    headers={
                        uri: VcfHeaderInfo(
                            contigs=("chr1",), samples=("NA12878",), raw_header="#CHROM"
                        )
                    },
                    region_outputs={
                        uri: b".\tchr1\t100\t.\tG\tA\t.\tPASS\t.\tGT:DP:GQ\t0/1:30:66\n"
                    },
                ),
                variants=_agreeing_source(
                    (target,), reference_spans=_spans(("NC_000001.11", 100, "A"))
                ),
                artifacts=store,
                model=_group_every_status_model(),
            ),
        )
    )
    fresh = LocalFileStore(tmp_path / "run")
    history = InvestigationHistory.read(fresh.events(), fresh)
    event = next(e for e in history.events if e.event_type == "GvcfObservationTableBuilt")
    if ignore_check:
        with pytest.raises(ObservationSourceError, match="allele"):
            history.table(event.event_id)
        return
    assert isinstance(result, StagePausedForReview) and result.review_request.kind == "gate2"
    (row,) = history.table(event.event_id).rows
    assert row.expected_ref is None and row.observed_ref == "G"
    assert row.status == "different_allele_or_anomaly" and row.allele_concordance == "ref_mismatch"

    from traceome.domain.evidence import CHECK_BATCH_RAN_EVENT, CheckBatch

    reference = next(
        e
        for e in history.events
        if e.event_type == CHECK_BATCH_RAN_EVENT and e.payload["method"] == "ref_on_run_fasta"
    )
    batch = CheckBatch.model_validate(reference.payload)
    (answer,) = batch.answers
    assert answer.reference_span
    later = answer.validated_copy(
        update={"reference_span": answer.reference_span.validated_copy(update={"bases": "G"})}
    )
    store.append(
        CHECK_BATCH_RAN_EVENT,
        batch.validated_copy(update={"answers": (later,)}).model_dump(mode="json"),
    )
    assert InvestigationHistory.read(store.events(), store).table(event.event_id).rows == (row,)


@pytest.mark.parametrize(("ref", "alt"), [("A", ""), ("", "G")])
def test_unanchored_indels_cannot_turn_into_unspecified_alleles(ref: str, alt: str) -> None:
    seq = "NC_000017.11"
    spdi = f"{seq}:99:{ref}:{alt}"
    placement = VariantPlacement(
        variant_id="rs123",
        assembly_accession=_GRCH38,
        contig=seq,
        position=100,
        ref=ref,
        alt=alt,
        source="ncbi_dbsnp",
        spdi=spdi,
    )
    expression = "NM_000001.1:c.2del" if ref else "NM_000001.1:c.1_2insG"
    targets = (
        TargetSite(label="rs123", source="user_request", stated_assembly="GRCh38"),
        TargetSite(
            label="BRCA1 " + expression,
            gene="BRCA1",
            change=expression,
            source="user_request",
            stated_assembly="GRCh38",
        ),
    )
    result = _place(
        targets,
        variants={
            "refsnp": {"rs123": (placement,)},
            "hgvs_contextuals": {expression: (spdi,)},
            "spdi_equivalents": {spdi: (spdi,)},
        },
        header_contigs=("chr17",),
    )
    assert len(result) == 2
    for target in result:
        assert target.verdict == "unresolvable" and target.locus is None
        assert "anchor" in (target.note or "")
