"""Live upstream contracts and their offline controls. No workers are launched."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.support.execution import (
    approve_proposal,
    execution_summary,
)

from traceome.adapters.biotools import PysamBioToolsAdapter
from traceome.adapters.fakes import InMemoryVariantSource
from traceome.adapters.http import HttpTransport
from traceome.adapters.llm import build_nebius_model
from traceome.adapters.ncbi import CompositeVariantSourceAdapter, NcbiReferenceAdapter
from traceome.adapters.papers import PaperSourceAdapter
from traceome.domain.contracts import ArtifactIdentity, ArtifactProof, crc32c_base64
from traceome.domain.handoffs import (
    RunAssembly,
    RunRequest,
    StageCompleted,
    StagePausedForReview,
    TargetList,
    TargetSite,
    VerifiedExecutionOutputs,
)
from traceome.domain.ports import VariantPlacement
from traceome.domain.review import ReviewDecision
from traceome.domain.review_subjects import Gate1Subject, Gate2Subject, Gate3Subject
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.settings import Settings
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.investigation import InvestigationDeps, run_investigation
from traceome.workflows.milestones import (
    EXECUTION_OUTPUTS_VERIFIED_EVENT,
    RUN_REQUESTED_EVENT,
    MilestoneEventValidator,
    project_milestones,
)
from traceome.workflows.planning import PlanningDeps, run_planning
from traceome.workflows.reporting import ReportingDeps, run_reporting
from traceome.workflows.reporting.reader import read_reviewed_report


@pytest.fixture
async def live_model() -> AsyncIterator[Model]:
    settings = Settings()
    if settings.nebius_api_key is None or not settings.nebius_api_key.get_secret_value().strip():
        pytest.skip("TRACEOME_NEBIUS_API_KEY not configured")

    model = build_nebius_model(settings)
    async with model.client:
        yield model


@pytest.mark.live
def test_live_ncbi_datasets_and_variation_shapes() -> None:
    with HttpTransport() as transport:
        refs = NcbiReferenceAdapter(transport)
        taxa = refs.resolve_taxon("9606")
        assert any(t.taxon_id == 9606 for t in taxa)
        asm = refs.describe_assembly("GCF_000001405.40")
        assert asm is not None and asm.accession == "GCF_000001405.40"

        variants = CompositeVariantSourceAdapter(transport)
        bases = variants.fetch_reference_span("NC_000001.11", 10001, 5)
        assert len(bases) == 5


@pytest.mark.live
def test_live_eva_contig_alias_shape() -> None:
    with HttpTransport() as transport:
        variants = CompositeVariantSourceAdapter(transport)
        aliases = variants.fetch_eva_contig_aliases("GCA_000001405.29")
        assert len(aliases) > 0


@pytest.mark.live
def test_live_europe_pmc_paper_search_shape() -> None:
    with HttpTransport() as transport:
        papers = PaperSourceAdapter(transport)
        hits = papers.search_papers("BRCA1 GRCh38", page_size=3)
        assert len(hits) > 0


@pytest.mark.live
async def test_live_spike1_stage1_planning_with_real_ncbi_and_nebius_llm(
    tmp_path: Path, live_model: Model
) -> None:
    store = LocalFileStore(tmp_path / "spike1", validators=[MilestoneEventValidator()])
    src_ev = str(uuid4())
    fq_ref_path = tmp_path / "fq_ref_R1.fastq"
    fq_ref_path.write_bytes(b"@r1\nACGTACGT\n+\nIIIIIIII\n")
    fq_ref = inspect_fastq_input(str(fq_ref_path))
    req = RunRequest(
        run_id=store.journey_id,
        sample_id="SPIKE1-HUMAN",
        fastq_inputs=(fq_ref,),
        target_hints=("chr17:43094464 G>A",),
        research_question="Resolve human GRCh38 reference genome for BRCA1 SNV inspection.",
        requested_by="spike1@traceome.local",
        requested_at="2026-12-01T12:00:00.000000Z",
    )
    store.append(
        RUN_REQUESTED_EVENT,
        req.model_dump(mode="json"),
        event_id=src_ev,
    )

    with HttpTransport() as transport:
        deps = PlanningDeps(
            artifacts=store,
            references=NcbiReferenceAdapter(transport),
            papers=PaperSourceAdapter(transport),
            model=live_model,
        )
        outcome = await run_planning(req, store, deps)
    assert isinstance(outcome, StagePausedForReview)
    gate = outcome.review_request
    assert (gate.stage, gate.kind) == ("planning", "gate1")
    plan = Gate1Subject.model_validate(gate.subject)
    assert plan.assembly_name == "GRCh38.p14"
    assert plan.reference_genome in {"GCF_000001405.40", "GCA_000001405.29"}
    assert plan.target_labels == req.target_hints
    (target,) = plan.targets
    assert (target.label, target.source, target.hint_origin) == (
        req.target_hints[0],
        "researcher_hint",
        "run_request",
    )


def _seed_live_spike2_gvcf_and_store(
    tmp_path: Path,
) -> tuple[LocalFileStore, VerifiedExecutionOutputs, TargetList]:
    import pysam

    raw_vcf = tmp_path / "spike2.g.vcf"
    raw_vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                '##INFO=<ID=END,Number=1,Type=Integer,Description="Stop position">',
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">',
                '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype quality">',
                '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
                "##contig=<ID=chr19,length=58617616>",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSPIKE2",
                "chr19\t44908822\trs7412\tC\tT\t99\tPASS\t.\tGT:DP:GQ:AD\t0/1:40:99:20,20",
                "chr19\t44909000\t.\tG\t<NON_REF>\t.\t.\tEND=44909200\tGT:DP:GQ\t0/0:35:90",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    gz_path = tmp_path / "spike2.g.vcf.gz"
    pysam.tabix_compress(str(raw_vcf), str(gz_path), force=True)
    pysam.tabix_index(str(gz_path), preset="vcf", force=True)

    store = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
    run_id = store.journey_id
    src_ev = str(uuid4())
    fq_path = tmp_path / "fq_R1.fastq"
    fq_path.write_bytes(b"@r1\nACGT\n+\nIIII\n")
    fq = inspect_fastq_input(str(fq_path))
    store.append(
        RUN_REQUESTED_EVENT,
        RunRequest(
            run_id=run_id,
            sample_id="SPIKE2",
            fastq_inputs=(fq,),
            research_question="Live Spike 2 APOE rs7412 + hom-ref block check",
            requested_by="spike2@traceome.local",
            requested_at="2026-12-01T12:00:00.000000Z",
        ).model_dump(mode="json"),
        event_id=src_ev,
    )
    plan, tlist = approve_proposal(
        store,
        (
            TargetSite(
                label="rs7412",
                source="user_request",
                stated_assembly="GCF_000001405.40",
            ),
            TargetSite(
                label="chr19:44909100",
                source="user_request",
                stated_assembly="GCF_000001405.40",
                contig="chr19",
                position=44909100,
            ),
        ),
    )
    plan_id, plan_digest = plan.plan_id, plan.plan_digest
    index_path = Path(f"{gz_path}.tbi")
    index_ident = ArtifactIdentity(
        byte_count=index_path.stat().st_size, crc32c=crc32c_base64(index_path.read_bytes())
    )
    gvcf_ident = ArtifactIdentity(
        byte_count=gz_path.stat().st_size, crc32c=crc32c_base64(gz_path.read_bytes())
    )
    outputs = VerifiedExecutionOutputs(
        execution_summary=execution_summary().validated_copy(
            update={"output_roles": ("gvcf", "gvcf_index")}
        ),
        run_id=run_id,
        plan_id=plan_id,
        plan_digest=plan_digest,
        reference_genome="GCF_000001405.40",
        run_assembly=RunAssembly(accession="GCF_000001405.40", assembly_name="GRCh38.p14"),
        outputs=(
            ArtifactProof(
                identity=gvcf_ident,
                location=str(gz_path),
                producer="parabricks-worker",
                expected_identity=gvcf_ident,
            ),
            ArtifactProof(
                identity=index_ident,
                location=str(index_path),
                producer="parabricks-worker",
                expected_identity=index_ident,
            ),
        ),
    )
    store.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, outputs.model_dump(mode="json"))
    return store, outputs, tlist


def _deterministic_inv_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if not any(isinstance(message, ModelResponse) for message in messages):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "group_rows_by_filter",
                    {"statuses": ["variant_present", "reference_confirmed", "unresolvable"]},
                )
            ]
        )
    return ModelResponse(
        parts=[
            ToolCallPart(
                info.output_tools[0].name,
                {"summary": [{"group": "all", "check": "outcome"}]},
            )
        ]
    )


class _LiveSources(CompositeVariantSourceAdapter):
    aliases: Mapping[str, str] | None = None
    placements: tuple[VariantPlacement, ...] = ()

    def fetch_refsnp(self, rsid: str) -> tuple[VariantPlacement, ...]:
        self.placements = super().fetch_refsnp(rsid)
        return self.placements

    def fetch_eva_contig_aliases(self, assembly: str) -> Mapping[str, str]:
        self.aliases = super().fetch_eva_contig_aliases(assembly)
        return self.aliases


def _assert_missing_alias(
    subject: Gate2Subject,
    placements: tuple[VariantPlacement, ...],
    aliases: Mapping[str, str] | None,
) -> str:
    assert any(
        (p.variant_id, p.assembly_accession, p.contig, p.position, p.ref, p.alt)
        == ("rs7412", "GCF_000001405.40", "NC_000019.10", 44908822, "C", "T")
        for p in placements
    ), "Expected the exact GRCh38 RefSNP placement before testing alias availability"
    assert aliases is not None and "NC_000019.10" not in aliases
    (group,) = subject.unverified_groups
    assert group.verdict == "unresolvable"
    (item,) = group.targets
    assert item.target_id == "T-0001" and item.label == "rs7412"
    assert item.note and "rs7412 has a placement on GRCh38.p14" in item.note
    assert "gVCF header" in item.note and "aliases" in item.note
    (finding,) = (f for f in subject.findings if f.key == "unresolvable")
    assert finding.target_ids == (item.target_id,)
    assert "location in the run file" in finding.statement
    return item.note


class _SyntheticSources(InMemoryVariantSource):
    def __init__(self, *, known: bool, mapped: bool) -> None:
        self.placements = (
            (
                VariantPlacement(
                    variant_id="rs7412",
                    source="ncbi_dbsnp",
                    assembly_accession="GCF_000001405.40",
                    contig="NC_000019.10",
                    position=44908822,
                    ref="C",
                    alt="T",
                ),
            )
            if known
            else ()
        )
        self.aliases = {"NC_000019.10" if mapped else "CM000681.2": "19"}
        super().__init__(
            refsnp={"rs7412": self.placements},
            eva_aliases={"GCF_000001405.40": self.aliases},
            reference_spans={
                (contig, pos, 1): base
                for contig in self.aliases
                for pos, base in ((44909100, "G"), (44908822, "C"))
            },
        )


def _approve(store: LocalFileStore, outcome: StagePausedForReview) -> None:
    gate = outcome.review_request
    (pending,) = project_milestones(store.events()).reviews.pending_for_stage(gate.stage)
    assert pending.request == gate
    ReviewEngine(store).record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=gate.request_id,
            basis_digest=gate.basis_digest,
            action="approve",
            decided_by="spike2@traceome.local",
        ),
    )


async def _publish_spike(
    tmp_path: Path,
    sources: _LiveSources | _SyntheticSources,
    model: Model | None = None,
) -> None:
    store, outputs, targets = _seed_live_spike2_gvcf_and_store(tmp_path)
    deps = InvestigationDeps(
        biotools=PysamBioToolsAdapter(),
        variants=sources,
        artifacts=store,
        model=model or FunctionModel(_deterministic_inv_model),
    )
    expected = {"T-0001": "variant_present", "T-0002": "reference_confirmed"}
    unmapped = None
    investigation = await run_investigation(outputs, targets, store, deps)
    if isinstance(investigation, StagePausedForReview):
        assert investigation.review_request.kind == "gate2"
        subject = Gate2Subject.model_validate(investigation.review_request.subject)
        if subject.unverified_groups:
            unmapped = _assert_missing_alias(subject, sources.placements, sources.aliases)
            expected["T-0001"] = "unresolvable"
        assert {item.target_id: item.status for item in subject.items} == expected
        _approve(store, investigation)
        investigation = await run_investigation(outputs, targets, store, deps)
    assert isinstance(investigation, StageCompleted)

    writer = ReportingDeps(artifacts=store, model=model, include_synthesis=model is not None)
    paused = await run_reporting(investigation.handoff, store, writer)
    assert isinstance(paused, StagePausedForReview)
    assert paused.review_request.kind == "gate3"
    draft = Gate3Subject.model_validate(paused.review_request.subject)
    assert {item.target_id: item.status for item in draft.items} == expected
    assert (draft.explanatory_synthesis is not None) == (model is not None)
    if unmapped:
        entries = json.loads(store.get_bytes(draft.entries_artifact))
        (row,) = (entry for entry in entries if entry["target_id"] == "T-0001")
        assert row["note"] == unmapped and "location in the run file" in row["claim"]
    _approve(store, paused)
    done = await run_reporting(investigation.handoff, store, writer)
    assert isinstance(done, StageCompleted)
    assert done.handoff.explanatory_synthesis == draft.explanatory_synthesis
    sections = done.handoff.grounded_report.sections
    assert {item.target_id: item.status for item in sections.entries} == expected

    fresh = LocalFileStore(store.run_dir, snapshot=True)
    events = fresh.events()
    report = read_reviewed_report(
        project_milestones(events), InvestigationHistory.read(events, fresh)
    )
    assert report.prepared.all_entries == sections.entries
    items = {item.target_id: item for item in report.prepared.all_entries}
    exact, block = items["T-0001"], items["T-0002"]
    if isinstance(sources, _SyntheticSources):
        assert (exact.status == "variant_present") == ("NC_000019.10" in sources.aliases)
    if exact.status == "variant_present":
        assert (exact.position, exact.observed_ref, exact.observed_alt) == (44908822, "C", "T")
        assert (exact.expected_ref, exact.expected_alt) == ("C", "T")
        assert (
            exact.record_kind,
            exact.genotype,
            exact.depth,
            exact.genotype_quality,
            exact.allele_depths,
        ) == ("exact_record", "0/1", 40, 99, (20, 20))
    else:
        assert unmapped and exact.note == unmapped and unmapped in exact.check_notes
        assert "location in the run file" in exact.claim
        assert (
            exact.record_kind,
            exact.genotype,
            exact.depth,
            exact.genotype_quality,
            exact.allele_depths,
        ) == ("none", None, None, None, None)
    assert (block.record_kind, block.position, block.observed_ref, block.observed_alt) == (
        "reference_block",
        44909100,
        None,
        "<NON_REF>",
    )
    assert block.source_span and (block.source_span.start, block.source_span.end) == (
        44909000,
        44909200,
    )
    assert (block.genotype, block.depth, block.genotype_quality, block.min_dp) == (
        "0/0",
        35,
        90,
        None,
    )


@pytest.mark.parametrize("mapped", [True, False])
async def test_spike_publication_preserves_file_fields(tmp_path: Path, mapped: bool) -> None:
    await _publish_spike(tmp_path, _SyntheticSources(known=True, mapped=mapped))


async def test_unavailable_placement_is_not_a_missing_alias(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="exact GRCh38 RefSNP"):
        await _publish_spike(tmp_path, _SyntheticSources(known=False, mapped=False))


@pytest.mark.live
async def test_live_spike2_stage3_and_stage4_real_gvcf_and_ncbi_variation(tmp_path: Path) -> None:
    with HttpTransport() as transport:
        await _publish_spike(tmp_path, _LiveSources(transport))


@pytest.mark.live
async def test_live_spike2_stage3_and_stage4_with_live_nebius_llm(
    tmp_path: Path, live_model: Model
) -> None:
    with HttpTransport() as transport:
        await _publish_spike(tmp_path, _LiveSources(transport), live_model)
