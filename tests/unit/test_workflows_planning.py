"""Unit and offline E2E tests for Stage 1 (``workflows.planning``) — Slice 4B + Round 2 fixes."""

import asyncio
import io
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pypdf import PdfWriter
from tests.support.fakes import Faulty, InMemoryPaperSource
from tests.support.interruptions import cut_after

from traceome.adapters.fakes import (
    InMemoryPriceSource,
    InMemoryReferenceSource,
)
from traceome.agents.outcomes import MODEL_TURN_RECORDED_EVENT
from traceome.domain.contracts import sha256_bytes
from traceome.domain.events import ArtifactReference
from traceome.domain.execution import Stage2ReusePointer
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import (
    RunAssembly,
    RunRequest,
    StageCompleted,
    StagePausedForReview,
    StageStopped,
)
from traceome.domain.ports import (
    AssemblyReportRecord,
    CompanionFile,
    ComputeRate,
    PaperDocument,
    TaxonCandidate,
)
from traceome.domain.proposal import PaperTargetsFact
from traceome.domain.reference import AssemblySummary, ReferenceChoice
from traceome.domain.review import ReviewDecision
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.workflows.amendments import ExecutionChoices
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.milestones import (
    PAPER_TARGETS_EXTRACTED_EVENT,
    REFERENCE_SELECTED_EVENT,
    RUN_REQUESTED_EVENT,
    MilestoneEventValidator,
    project_milestones,
)
from traceome.workflows.papers import PAPER_TEXT_EXTRACTED_EVENT
from traceome.workflows.planning import PlanningDeps, estimate_parameters, run_planning
from traceome.workflows.planning.models import PaperReadingOutput, PaperTargetCandidate
from traceome.workflows.planning.paper_intake import PaperIntakeError, extract_paper_text
from traceome.workflows.planning.reuse import ExecutionOffer

UTC = "2026-12-01T12:00:00.000000Z"


def _make_blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_reference_source() -> InMemoryReferenceSource:
    return InMemoryReferenceSource(
        taxa={
            "homo sapiens": (
                TaxonCandidate(
                    taxon_id=9606,
                    scientific_name="Homo sapiens",
                    common_name="human",
                    rank="species",
                ),
            )
        },
        assemblies=(
            AssemblySummary(
                accession="GCF_000001405.40",
                assembly_name="GRCh38.p14",
                organism_name="Homo sapiens",
                taxon_id=9606,
                assembly_level="Chromosome",
                refseq_category="reference genome",
                paired_accession="GCA_000001405.29",
                source="ncbi_eutils_fallback",
                fallback_from="ncbi_datasets",
                attempts=2,
            ),
            AssemblySummary(
                accession="GCF_009914755.1",
                assembly_name="T2T-CHM13v2.0",
                organism_name="Homo sapiens",
                taxon_id=9606,
                assembly_level="Complete Genome",
            ),
        ),
        sequences={
            "GCF_000001405.40": (
                AssemblyReportRecord(
                    sequence_name="chr17",
                    sequence_role="assembled-molecule",
                    assigned_molecule="17",
                    refseq_accession="NC_000017.11",
                    ucsc_name="chr17",
                    sequence_length=83_257_441,
                ),
            ),
            "GCF_009914755.1": (
                AssemblyReportRecord(
                    sequence_name="chr17",
                    sequence_role="assembled-molecule",
                    assigned_molecule="17",
                    refseq_accession="NC_060941.1",
                    ucsc_name="chr17",
                    sequence_length=84_276_897,
                ),
            ),
        },
        companions={
            "GCF_009914755.1": (
                CompanionFile(
                    filename="T2T_genomic.fna.gz",
                    url="https://ftp.ncbi.nlm.nih.gov/T2T_genomic.fna.gz",
                ),
            ),
            "GCF_000001405.40": (
                CompanionFile(
                    filename="GCF_000001405.40_GRCh38.p14_genomic.fna.gz",
                    url="https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GRCh38.fna.gz",
                    byte_count=950_000_000,
                    md5="d41d8cd98f00b204e9800998ecf8427e",
                ),
            ),
        },
    )


def _create_run(
    tmp_path: Path,
    *,
    paper_bytes: bytes | None = None,
    paper_media_type: str = "text/plain",
    target_hints: tuple[str, ...] = ("chr17:43094464 G>A",),
    research_question: str = "Inspect BRCA1 variant on GRCh38",
) -> tuple[LocalFileStore, RunRequest]:
    store = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
    run_id = store.journey_id
    src_ev = str(uuid4())
    fastq_path = tmp_path / "sample_R1.fastq"
    fastq_path.write_bytes(b"@r1\nACGTACGT\n+\nIIIIIIII\n")
    fastq = inspect_fastq_input(str(fastq_path))
    papers = ()
    refs: list[ArtifactReference] = []
    if paper_bytes is not None:
        paper_ref = store.put_bytes(
            paper_bytes,
            media_type=paper_media_type,
            journey_id=run_id,
            source_event_id=src_ev,
        )
        papers = (paper_ref,)
        refs.append(paper_ref)

    req = RunRequest(
        run_id=run_id,
        sample_id="NA12878",
        fastq_inputs=(fastq,),
        paper_artifacts=papers,
        target_hints=target_hints,
        research_question=research_question,
        requested_by="researcher@lab.org",
        requested_at=UTC,
    )
    store.append(
        RUN_REQUESTED_EVENT,
        req.model_dump(mode="json"),
        event_id=src_ev,
        artifact_references=tuple(refs),
    )
    return store, req


def _verified_ref_planner_step(
    messages: list[ModelMessage],
    info: AgentInfo,
    *,
    target_acc: str,
    asm_name: str,
    bases: int,
) -> ModelResponse:
    output_tool = info.output_tools[0].name
    called = [
        (part.tool_name, str(part.args))
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if not any(n == "describe_assembly" and target_acc in a for n, a in called):
        return ModelResponse(parts=[ToolCallPart("describe_assembly", {"accession": target_acc})])
    payload: dict[str, object] = {
        "accession": target_acc,
        "rationale": f"Verified {asm_name} ({bases} bases) via NCBI tools.",
    }
    return ModelResponse(parts=[ToolCallPart(output_tool, payload)])


def test_estimate_parameters_donor_formulas_and_timeout_overrides() -> None:
    small = estimate_parameters(fastq_bytes=10_000_000, reference_bases=100_000_000)
    assert small.emit_gvcf is True
    assert small.bam_download is False
    assert small.h100_disk_gib == 250
    assert small.cpu_disk_gib == 100
    assert small.h100_estimated_minutes == 16
    assert small.gpu_timeout_seconds == 14_400
    assert small.cpu_timeout_seconds == 14_400

    wgs = estimate_parameters(fastq_bytes=94 * 10**9, reference_bases=3_100_000_000)
    assert wgs.h100_disk_gib == 650
    assert wgs.cpu_disk_gib == 100
    assert wgs.h100_estimated_minutes == 156

    custom = estimate_parameters(
        fastq_bytes=94 * 10**9,
        reference_bases=3_100_000_000,
        chosen=ExecutionChoices(
            bam_download=True,
            h100_disk_gib=800,
            disable_gpu_timeout=True,
            cpu_timeout_seconds=7_200,
        ),
    )
    assert custom.bam_download is True
    assert custom.h100_disk_gib == 800
    assert custom.gpu_timeout_seconds is None
    assert custom.cpu_timeout_seconds == 7_200


@pytest.mark.parametrize("job", ["cpu", "gpu"])
def test_timeout_edit_cannot_request_both_a_limit_and_no_limit(job: str) -> None:
    with pytest.raises(ValidationError, match=f"{job}_timeout_seconds"):
        ExecutionChoices.model_validate(
            {f"{job}_timeout_seconds": 600, f"disable_{job}_timeout": True}
        )


def test_reference_fact_rejects_retired_index_fields_even_when_null() -> None:
    from traceome.domain.proposal import ReferenceSelectedFact

    payload = {
        "accession": "GCF_000001405.40",
        "assembly_name": "GRCh38.p14",
        "organism_name": "Homo sapiens",
        "taxon_id": 9606,
        "reference_bases": 83_257_441,
        "rationale": "Recorded before index selection.",
        "inputs_digest": {},
        "prebuilt_index_id": None,
        "prebuilt_index_url": None,
    }
    with pytest.raises(ValidationError, match="prebuilt_index_id"):
        ReferenceSelectedFact.model_validate(payload)
    with pytest.raises(ValidationError, match="prebuilt_index_url"):
        ReferenceSelectedFact.model_validate(
            {**payload, "prebuilt_index_url": "https://example.org"}
        )


def test_plan_digest_ignores_free_text_rationale_and_source_fallback(tmp_path: Path) -> None:
    from traceome.domain.execution import ReferenceSelection
    from traceome.workflows.planning.estimator import compile_execution_proposal

    _, req = _create_run(tmp_path)
    params = estimate_parameters(fastq_bytes=10_000_000, reference_bases=83_257_441)
    ref_a = ReferenceSelection(
        accession="GCF_000001405.40",
        assembly_name="GRCh38.p14",
        organism_name="Homo sapiens",
        taxon_id=9606,
        reference_bases=83_257_441,
        source="ncbi_datasets",
        attempts=1,
        rationale="First wording from LLM.",
    )
    ref_b = ref_a.model_copy(
        update={
            "source": "ncbi_eutils_fallback",
            "fallback_from": "ncbi_datasets",
            "attempts": 2,
            "rationale": "Completely different LLM prose after amendment!",
            "index_source": ref_a.index_source.validated_copy(
                update={"rationale": "Different build wording."}
            ),
        }
    )
    p1 = compile_execution_proposal(
        request=req, offer=ExecutionOffer(ref_a), targets=(), parameters=params, proposal_revision=1
    )
    p2 = compile_execution_proposal(
        request=req, offer=ExecutionOffer(ref_b), targets=(), parameters=params, proposal_revision=2
    )
    assert p1.plan_digest == p2.plan_digest
    assert p1.plan_id == p2.plan_id
    assert p1.inputs_digest["reference"] != p2.inputs_digest["reference"]
    assert p1.inputs_digest["parameters"] == p2.inputs_digest["parameters"]
    assert p1.inputs_digest["targets"] == p2.inputs_digest["targets"]


def test_extract_paper_text_handles_xml_text_and_rejects_blank_pdf_and_xxe() -> None:
    xml_bytes = b"<article><title>BRCA1 Study</title><body><p>Variant chr17:43094464 G>A</p></body></article>"
    xml_res = extract_paper_text(xml_bytes, "application/xml")
    assert "BRCA1 Study" in xml_res.text
    assert "chr17:43094464" in xml_res.text
    marked = extract_paper_text(
        b"<article><p><i>BRCA</i>1 <b>was <i>not</i></b> observed.</p><p>End.</p></article>",
        "application/xml",
    )
    assert marked.text == "BRCA1 was not observed.\nEnd."

    txt_res = extract_paper_text(b"Target site rs80357906 in BRCA1\n", "text/plain")
    assert "rs80357906" in txt_res.text

    with pytest.raises(PaperIntakeError, match="pdf_no_selectable_text"):
        extract_paper_text(_make_blank_pdf_bytes(), "application/pdf")

    xxe = b'<!DOCTYPE foo [<!ENTITY xxe "boom">]><article>&xxe;</article>'
    with pytest.raises(PaperIntakeError, match="xml_unreadable"):
        extract_paper_text(xxe, "application/xml")

    with pytest.raises(PaperIntakeError, match="unsupported_paper_media_type"):
        extract_paper_text(b"hello", "image/png")


def test_run_planning_without_paper_skips_paper_reader_and_verifies_assembly_and_galaxy(
    tmp_path: Path,
) -> None:
    store, req = _create_run(tmp_path, paper_bytes=None)
    tried_bad_bases = {"done": False}

    def fake_planner_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        called = [
            part.tool_name
            for msg in messages
            if isinstance(msg, ModelResponse)
            for part in msg.parts
            if isinstance(part, ToolCallPart)
        ]
        if not called:
            return ModelResponse(
                parts=[ToolCallPart("describe_assembly", {"accession": "GCF_000001405.40"})]
            )
        if not tried_bad_bases["done"]:
            tried_bad_bases["done"] = True
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {
                            "accession": "GCF_000001405.39",  # never observed from NCBI tools
                            "rationale": "Guessed an accession from memory.",
                        },
                    )
                ]
            )
        return _verified_ref_planner_step(
            messages,
            info,
            target_acc="GCF_000001405.40",
            asm_name="GRCh38.p14",
            bases=83_257_441,
        )

    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        model=FunctionModel(fake_planner_model),
    )

    out1 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out1, StagePausedForReview)
    assert out1.review_request.stage == "planning"
    assert "projected_work" in out1.review_request.subject
    event_types = [ev.event_type for ev in store.events()]
    assert PAPER_TEXT_EXTRACTED_EVENT not in event_types
    assert PAPER_TARGETS_EXTRACTED_EVENT not in event_types
    assert REFERENCE_SELECTED_EVENT in event_types

    ref_ev = [ev for ev in store.events() if ev.event_type == REFERENCE_SELECTED_EVENT][-1]
    assert ref_ev.payload["source"] == "ncbi_eutils_fallback"
    assert ref_ev.payload["fallback_from"] == "ncbi_datasets"
    assert ref_ev.payload["attempts"] == 2
    assert ref_ev.artifact_references

    engine = ReviewEngine(store)
    pending = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    out2 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out2, StageCompleted)
    assert out2.handoff.approved_plan.reference_genome == "GCF_000001405.40"
    assert out2.handoff.approved_plan.run_assembly == RunAssembly(
        accession="GCF_000001405.40",
        paired_accession="GCA_000001405.29",
        assembly_name="GRCh38.p14",
    )
    assert len(out2.handoff.target_list.targets) == 1
    assert out2.handoff.target_list.targets[0].contig == "chr17"
    assert out2.handoff.target_list.targets[0].position == 43094464

    milestones = project_milestones(store.events())
    assert milestones.approved_plan == out2.handoff.approved_plan
    assert milestones.target_list == out2.handoff.target_list


@pytest.mark.parametrize("interrupt", [False, True])
def test_run_planning_with_paper_enforces_adr0049_and_amendment_and_target_only_plan_digest_stability(
    tmp_path: Path,
    interrupt: bool,
) -> None:
    paper_body = (
        b"Methods: All samples were aligned to GRCh38.\n"
        b"Results: We detected BRCA1 variant chr17:43094464 G>A in patient NA12878.\n"
    )
    store, req = _create_run(
        tmp_path,
        paper_bytes=paper_body,
        paper_media_type="text/plain",
        target_hints=(),
    )
    state = {"paper_attempt": 0}

    def fake_multi_role_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_names = {t.name for t in info.function_tools}
        output_tool = info.output_tools[0].name

        if "read_paper_window" in tool_names:
            has_retry = any(
                (
                    isinstance(part, RetryPromptPart)
                    or (isinstance(part, ToolReturnPart) and "ADR 0049" in str(part.content))
                )
                for msg in messages
                if isinstance(msg, ModelRequest)
                for part in msg.parts
            )
            has_read = any(
                isinstance(part, ToolCallPart) and part.tool_name == "read_paper_window"
                for msg in messages
                if isinstance(msg, ModelResponse)
                for part in msg.parts
            )
            if not has_read:
                return ModelResponse(
                    parts=[ToolCallPart("read_paper_window", {"paper_index": 0, "start_char": 0})]
                )
            if not has_retry and state["paper_attempt"] == 0:
                state["paper_attempt"] += 1
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            output_tool,
                            {
                                "targets": [
                                    {
                                        "label": "BRCA1",
                                        "gene": "BRCA1",
                                        "quote": "HALLUCINATED QUOTE chr17:43094464 G>A",
                                        "paper_index": 0,
                                        "stated_assembly": "GRCh38",
                                        "contig": "chr17",
                                        "position": 43094464,
                                        "ref": "G",
                                        "alt": "A",
                                    }
                                ],
                                "stated_assembly": "GRCh38",
                                "rationale": "First attempt with bad quote.",
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        output_tool,
                        {
                            "targets": [
                                {
                                    "label": "BRCA1",
                                    "gene": "BRCA1",
                                    "quote": "BRCA1 variant chr17:43094464 G>A",
                                    "paper_index": 0,
                                    "stated_assembly": "GRCh38",
                                    "contig": "chr17",
                                    "position": 43094464,
                                    "ref": "G",
                                    "alt": "A",
                                }
                            ],
                            "stated_assembly": "GRCh38",
                            "rationale": "Grounded directly to verbatim Results line.",
                            "question_parts": [
                                {
                                    "excerpt": "Inspect BRCA1",
                                    "intent": "investigate",
                                    "expected_answer": "Describe the named finding.",
                                    "labels": ["BRCA1"],
                                },
                                {
                                    "excerpt": "Only if confirmed",
                                    "intent": "conditional",
                                    "expected_answer": "Check a condition before work.",
                                    "labels": ["not-proposed"],
                                },
                            ],
                        },
                    )
                ]
            )

        prompt_blob = json.dumps([str(m) for m in messages])
        if "GCF_009914755.1" in prompt_blob:
            return _verified_ref_planner_step(
                messages,
                info,
                target_acc="GCF_009914755.1",
                asm_name="T2T-CHM13v2.0",
                bases=84_276_897,
            )
        return _verified_ref_planner_step(
            messages,
            info,
            target_acc="GCF_000001405.40",
            asm_name="GRCh38.p14",
            bases=83_257_441,
        )

    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        papers=InMemoryPaperSource(),
        model=FunctionModel(fake_multi_role_model),
    )

    if interrupt:
        from tests.support.interruptions import cut_after

        with cut_after(
            "file", "AgentRunFinished", match=lambda e: e.payload["role"] == "paper_reader"
        ):
            asyncio.run(run_planning(req, store, deps))
    out1 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out1, StagePausedForReview)
    assert sum(e.event_type == "PaperTextExtracted" for e in store.events()) == 1
    assert (
        sum(
            e.event_type == "AgentRunStarted" and e.payload["role"] == "paper_reader"
            for e in store.events()
        )
        == 1
    )
    digest_v1 = out1.review_request.basis_digest
    from traceome.domain.review_subjects import Gate1Subject

    gate1 = Gate1Subject.model_validate(out1.review_request.subject)
    assert gate1.scope is not None
    assert gate1.scope.additional == ("BRCA1",)
    assert gate1.targets[0].quote_source_event_id is not None
    assert gate1.targets[0].assembly_quote == "Methods: All samples were aligned to GRCh38."
    from traceome.interfaces.web.pages.selection import proposed_items
    from traceome.interfaces.web.pages.stages import Selection

    page = proposed_items(gate1, Selection(find="All samples were aligned"))
    assert gate1.targets[0].source_excerpt == page.rows[0].quote
    assert page.rows[0].quote and "chr17:43094464 G>A" in page.rows[0].quote
    (located, missing) = gate1.scope.readings
    assert located.excerpt_start == 0 and not located.unmatched
    assert located.role == "paper_reader"
    assert store.get_event(located.run_event_id) is not None
    assert missing.excerpt_start is None and missing.unmatched == ("not-proposed",)
    assert gate1.target_labels == ("BRCA1",)
    assert gate1.scope.cautions
    assert out1.review_request.subject["reference_genome"] == "GCF_000001405.40"
    proposal = [e for e in store.events() if e.event_type == "ExecutionProposalCompiled"][-1]
    targets = proposal.payload["targets"]
    assert isinstance(targets, list)
    assert {(t["source"], t["stated_assembly"]) for t in targets if isinstance(t, dict)} == {
        ("paper_discovered", "GRCh38")
    }

    engine = ReviewEngine(store)
    pending_v1 = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending_v1.request_event_id,
        ReviewDecision(
            request_id=pending_v1.request.request_id,
            basis_digest=pending_v1.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"targets": ["BRCA1", "rs999"]},
        ),
    )
    out2 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out2, StagePausedForReview)
    assert out2.review_request.basis_digest == digest_v1
    assert "rs999" in out2.review_request.subject["target_labels"]  # type: ignore[operator]
    proposal2 = [e for e in store.events() if e.event_type == "ExecutionProposalCompiled"][-1]
    stated2 = {t["label"]: t["stated_assembly"] for t in proposal2.payload["targets"]}  # type: ignore[union-attr,index]
    assert stated2 == {"BRCA1": "GRCh38", "rs999": "GRCh38.p14"}

    pending_v2 = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending_v2.request_event_id,
        ReviewDecision(
            request_id=pending_v2.request.request_id,
            basis_digest=pending_v2.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={
                "reference_genome": "GCF_009914755.1",
                "execution_choices": {"bam_download": True},
            },
        ),
    )
    out3 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out3, StagePausedForReview)
    assert out3.review_request.basis_digest != digest_v1
    assert out3.review_request.subject["reference_genome"] == "GCF_009914755.1"
    assert out3.review_request.subject["parameters"]["bam_download"] is True  # type: ignore[index]

    pending_v3 = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending_v3.request_event_id,
        ReviewDecision(
            request_id=pending_v3.request.request_id,
            basis_digest=pending_v3.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    out4 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out4, StageCompleted)
    assert out4.handoff.approved_plan.reference_genome == "GCF_009914755.1"
    assert {t.label for t in out4.handoff.target_list.targets} == {"BRCA1", "rs999"}


def test_run_planning_blank_pdf_recovery_via_generic_amend_and_invalid_amendment_safety(
    tmp_path: Path,
) -> None:
    store, req = _create_run(
        tmp_path,
        paper_bytes=_make_blank_pdf_bytes(),
        paper_media_type="application/pdf",
    )

    def fake_ref_only(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _verified_ref_planner_step(
            messages,
            info,
            target_acc="GCF_000001405.40",
            asm_name="GRCh38.p14",
            bases=83_257_441,
        )

    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        model=FunctionModel(fake_ref_only),
    )

    out1 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out1, StagePausedForReview)
    assert "no selectable text" in out1.review_request.reason
    assert "paper_artifacts" in out1.review_request.amendable_fields

    engine = ReviewEngine(store)
    p1 = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        p1.request_event_id,
        ReviewDecision(
            request_id=p1.request.request_id,
            basis_digest=p1.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"execution_choices": "not-an-object"},
        ),
    )
    out2a = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out2a, StagePausedForReview)
    assert "execution_choices: Input should be a valid dictionary" in out2a.review_request.reason
    assert out2a.review_request.subject["step"] == "amendment_validation"
    assert out2a.review_request.legal_actions == ("amend", "abort")

    p1b = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        p1b.request_event_id,
        ReviewDecision(
            request_id=p1b.request.request_id,
            basis_digest=p1b.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"execution_choices": {"bogus_extra_field": 99}},
        ),
    )
    out2 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out2, StagePausedForReview)
    assert out2.review_request.subject["field_errors"] == [
        {
            "field": "execution_choices.bogus_extra_field",
            "message": "Extra inputs are not permitted",
            "error_type": "extra_forbidden",
        }
    ]

    p2 = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        p2.request_event_id,
        ReviewDecision(
            request_id=p2.request.request_id,
            basis_digest=p2.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"paper_artifacts": [], "execution_choices": {"h100_disk_gib": 300}},
        ),
    )
    out3 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out3, StagePausedForReview)
    assert out3.review_request.subject["reference_genome"] == "GCF_000001405.40"
    assert out3.review_request.subject["parameters"]["h100_disk_gib"] == 300  # type: ignore[index]


_SITES = "GRCh37 identifies chr17:100 G>A and chr17:221 C>T."
_TWO_SUBJECTS = "GRCh37 DEMO A12G at chr17:100 G>A. OTHER Q5T at chr17:221 C>T."
_NAMED_SITE = "GRCh37 DEMO A12G at chr17:221 C>T"
_DEMO = {"gene": "DEMO", "change": "A12G", "label": "DEMO A12G"}
_BRCA = {"gene": "BRCA1", "change": "K20T", "label": "BRCA1 K20T"}


def _refused_proposal(
    mode: str, paper: str, reason: str, **fields: str | None
) -> pytest.ParameterSet:
    return pytest.param(mode, paper, reason, fields, id=mode)


@pytest.mark.parametrize(
    ("mode", "paper", "reason", "fields"),
    [
        _refused_proposal("unread", _SITES, "Read the paper"),
        _refused_proposal("same_turn", _SITES, "Read the paper"),
        _refused_proposal("duplicate", _SITES, "unique"),
        _refused_proposal("build", _SITES, "Assembly", stated_assembly="GRCh38"),
        _refused_proposal("mislabel", _SITES, "coordinate label", label="chr17:100 G>A"),
        _refused_proposal(
            "mixed_build",
            "GRCh38 identifies chr17:100 G>A. GRCh37 identifies chr17:221 C>T.",
            "Several builds",
            stated_assembly="GRCh38",
        ),
        _refused_proposal(
            "wrong_header",
            "GRCh38 identifies chr17:100 G>A.\nGRCh37 identifies chr17:221 C>T.",
            "Several builds",
            stated_assembly="GRCh38",
            quote="GRCh37 identifies chr17:221 C>T.",
        ),
        _refused_proposal("invented_gene", _SITES, "one statement", gene="BRCA1"),
        _refused_proposal(
            "invented_change",
            "GRCh37 identifies BRCA1 chr17:221 C>T.",
            "one statement",
            gene="BRCA1",
            change="c.221C>T",
        ),
        _refused_proposal(
            "crossed_site",
            "GRCh37 BRCA1 K20T at chr17:100 G>A and OTHER E4A at chr17:221 C>T.",
            "one statement",
            **_BRCA,
        ),
        _refused_proposal(
            "crossed_change",
            "GRCh37 BRCA1 E4A at chr17:100 G>A. OTHER K20T at chr17:221 C>T.",
            "one statement",
            **_BRCA,
        ),
        _refused_proposal(
            "crossed_line",
            "GRCh37 BRCA1 K20T at chr17:100 G>A\nGRCh37 OTHER E4A at chr17:221 C>T.",
            "one statement",
            **_BRCA,
        ),
        _refused_proposal(
            "crossed_rsid",
            "GRCh37 rs123 at chr17:100 G>A. rs124 at chr17:221 C>T.",
            "one statement",
            label="rs123",
        ),
        _refused_proposal("label_only", _TWO_SUBJECTS, "paper label", label="DEMO A12G"),
        _refused_proposal(
            "label_coordinate", _TWO_SUBJECTS, "paper label", label="DEMO A12G (chr17:100 G>A)"
        ),
        _refused_proposal(
            "label_prefix", _TWO_SUBJECTS, "paper label", label="chr17:100 G>A (DEMO A12G)"
        ),
        _refused_proposal(
            "cropped_gene",
            "GRCh37 X-DEMO A12G at chr17:221 C>T.",
            "quote_ungrounded",
            quote="DEMO A12G at chr17:221 C>T",
            **_DEMO,
        ),
        _refused_proposal(
            "cropped_contig",
            "GRCh37 contig-chr17:221 C>T.",
            "quote_ungrounded",
            quote="chr17:221 C>T",
        ),
        _refused_proposal("omit_alt", _NAMED_SITE, "one statement", alt=None, **_DEMO),
        _refused_proposal("omit_pair", _NAMED_SITE, "one statement", ref=None, alt=None, **_DEMO),
        _refused_proposal(
            "omit_alt_quote",
            _NAMED_SITE,
            "one statement",
            alt=None,
            quote=_NAMED_SITE.removesuffix(">T"),
            **_DEMO,
        ),
        _refused_proposal(
            "omit_pair_quote",
            _NAMED_SITE,
            "one statement",
            ref=None,
            alt=None,
            quote=_NAMED_SITE.removesuffix(" C>T"),
            **_DEMO,
        ),
        _refused_proposal(
            "omit_other_alt",
            _NAMED_SITE + ",A",
            "one statement",
            quote=_NAMED_SITE,
            **_DEMO,
        ),
        _refused_proposal(
            "sentence_as_change",
            _TWO_SUBJECTS,
            "single token",
            label="DEMO",
            gene="DEMO",
            change="A12G at chr17:100 G>A. OTHER Q5T",
        ),
        _refused_proposal(
            "sentence_as_gene",
            _TWO_SUBJECTS,
            "single token",
            gene="DEMO A12G at chr17:100 G>A. OTHER",
            change="Q5T",
        ),
    ],
)
def test_no_paper_conclusion_without_delivered_support(
    tmp_path: Path, mode: str, paper: str, reason: str, fields: dict[str, str | None]
) -> None:
    replies: list[str] = []
    hints = () if mode.startswith("label_") else ("chr17:100 G>A",)
    store, req = _create_run(tmp_path, paper_bytes=paper.encode(), target_hints=hints)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "read_paper_window" not in {t.name for t in info.function_tools}:
            return _verified_ref_planner_step(
                messages, info, target_acc="GCF_000001405.40", asm_name="GRCh38.p14", bases=1
            )
        read = ToolCallPart("read_paper_window", {"paper_index": 0})
        opened = any(
            isinstance(p, ToolReturnPart) and p.tool_name == read.tool_name
            for m in messages
            for p in m.parts
        )
        replies.extend(
            str(p.content)
            for m in messages
            for p in m.parts
            if isinstance(p, (RetryPromptPart, ToolReturnPart))
        )
        if not opened and mode not in {"unread", "same_turn"}:
            return ModelResponse(parts=[read])
        target = {
            "label": "chr17:221 C>T",
            "contig": "chr17",
            "position": 221,
            "ref": "C",
            "alt": "T",
            "stated_assembly": "GRCh37",
            "quote": paper,
            "paper_index": 0,
            **fields,
        }
        targets = [] if mode == "unread" else [target] * (2 if mode == "duplicate" else 1)
        submit = ToolCallPart(
            info.output_tools[0].name, {"targets": targets, "rationale": "Examined the paper."}
        )
        if mode == "same_turn" and opened:
            return ModelResponse(parts=[ToolCallPart("ask_researcher", {"question": "Check?"})])
        return ModelResponse(parts=[read, submit] if mode == "same_turn" else [submit])

    result = asyncio.run(
        run_planning(
            req,
            store,
            PlanningDeps(
                artifacts=store, references=_make_reference_source(), model=FunctionModel(model)
            ),
        )
    )
    assert isinstance(result, StagePausedForReview)
    assert not _facts(store, PAPER_TARGETS_EXTRACTED_EVENT)
    assert result.review_request.subject.get("role") == "paper_reader"
    assert any(reason in reply for reply in replies), replies[-2:]


def test_paper_quote_requires_an_observed_whole_identifier_at_its_source_offset(
    tmp_path: Path,
) -> None:
    text = "rs12345 " + "a " * 171 + " rs12345. " + "b " * 140 + "rs123."
    store, req = _create_run(tmp_path, paper_bytes=text.encode(), target_hints=())
    expected = text.rindex("rs12345")
    assert text[100:356].endswith("rs123")

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "read_paper_window" not in {t.name for t in info.function_tools}:
            return _verified_ref_planner_step(
                messages, info, target_acc="GCF_000001405.40", asm_name="GRCh38.p14", bases=1
            )
        parts = [part for msg in messages for part in msg.parts]
        reads = [
            p for p in parts if isinstance(p, ToolReturnPart) and p.tool_name == "read_paper_window"
        ]
        if reads:
            first = json.loads(reads[0].model_response_str())
            assert isinstance(first, dict) and "rs123" not in first["text"]
        retry = any(
            isinstance(p, (RetryPromptPart, ToolReturnPart))
            and "quote_unobserved" in str(p.content)
            for p in parts
        )
        if not reads or (retry and len(reads) == 1):
            start = 300 if reads else 100
            return ModelResponse(
                parts=[ToolCallPart("read_paper_window", {"start_char": start, "max_chars": 256})]
            )
        label = "rs12345" if retry else "rs123"
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "targets": [{"label": label.upper(), "quote": label, "paper_index": 0}],
                        "rationale": "Read the passage.",
                    },
                )
            ]
        )

    deps = PlanningDeps(
        artifacts=store, references=_make_reference_source(), model=FunctionModel(model)
    )
    result = asyncio.run(run_planning(req, store, deps))
    assert isinstance(result, StagePausedForReview) and result.review_request.kind == "gate1"
    fact = next(e for e in store.events() if e.event_type == PAPER_TARGETS_EXTRACTED_EVENT)
    saved = PaperTargetsFact.model_validate(fact.payload)
    (coverage,) = saved.coverage
    assert 0 < coverage.read_chars < coverage.total_chars == len(text)
    assert coverage.warning and coverage.warning in str(result.review_request.subject["scope"])
    citation = saved.targets[0].citations[0]
    assert (citation.value, citation.start_offset) == ("rs12345", expected)


def test_paper_window_continuation_crosses_text_without_spaces(tmp_path: Path) -> None:
    text = "start " + "字" * 13000 + " end"
    store, req = _create_run(tmp_path, paper_bytes=text.encode(), target_hints=())
    seen = ""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal seen
        if "read_paper_window" not in {t.name for t in info.function_tools}:
            return _verified_ref_planner_step(
                messages, info, target_acc="GCF_000001405.40", asm_name="GRCh38.p14", bases=1
            )
        for part in messages[-1].parts:
            if isinstance(part, ToolReturnPart) and part.tool_name == "read_paper_window":
                page = json.loads(part.model_response_str())
                assert isinstance(page, dict) and page["start_char"] == len(seen)
                assert 0 < len(page["text"]) <= 12000
                seen += page["text"]
                if len(seen) < len(text):
                    assert f"start_char={len(seen)}" in page["cut"]["read_with"]
                    if len(seen) > 6:
                        assert "split" in page["cut"]["why"]
        if len(seen) < len(text):
            return ModelResponse(
                parts=[
                    ToolCallPart("read_paper_window", {"start_char": len(seen), "max_chars": 12000})
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name, {"targets": [], "rationale": "Read the whole paper."}
                )
            ]
        )

    asyncio.run(
        run_planning(
            req,
            store,
            PlanningDeps(
                artifacts=store, references=_make_reference_source(), model=FunctionModel(model)
            ),
        )
    )
    assert seen == text


def test_matching_coordinates_cannot_substitute_for_a_whole_paper_identifier() -> None:
    assert PaperTargetCandidate(label="rs12345", quote="RS12345.", paper_index=0).label == "RS12345"
    with pytest.raises(ValidationError, match="one identifier"):
        PaperTargetCandidate(label="rs123 and rs124", quote="rs123 and rs124", paper_index=0)
    with pytest.raises(ValidationError, match="rs123"):
        PaperTargetCandidate(
            label="rs123", quote="rs12345 at chr1:42", paper_index=0, contig="chr1", position=42
        )


def test_run_planning_pmcid_citation_without_attachment_records_claim_check_event_and_routes_503(
    tmp_path: Path,
) -> None:
    xml_bytes = (
        b"<article><body><p>GRCh38. Observed BRCA1 variant chr17:43094464 G>A.</p></body></article>"
    )
    paper_source = InMemoryPaperSource(
        full_texts={
            "PMC123456": PaperDocument(
                locator="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC123456/fullTextXML",
                media_type="application/xml",
                byte_count=len(xml_bytes),
                sha256=sha256_bytes(xml_bytes),
                content=xml_bytes,
            )
        }
    )
    store, req = _create_run(
        tmp_path / "pmcid",
        paper_bytes=None,
        target_hints=(),
        research_question="Check variant reported in PMC123456 on GRCh38",
    )

    def fake_pmcid_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_names = {t.name for t in info.function_tools}
        if "read_paper_window" in tool_names:
            called = [
                (p.tool_name, str(p.args))
                for m in messages
                if isinstance(m, ModelResponse)
                for p in m.parts
                if isinstance(p, ToolCallPart)
            ]
            if not any(n == "load_capability" for n, _ in called):
                return ModelResponse(
                    parts=[ToolCallPart("load_capability", {"id": "europe_pmc_lookup"})]
                )
            if not any(n == "fetch_europe_pmc_full_text" for n, _ in called):
                return ModelResponse(
                    parts=[
                        ToolCallPart("fetch_europe_pmc_full_text", {"pmcid": "PMC123456"}),
                        ToolCallPart("fetch_europe_pmc_full_text", {"pmcid": " pmc123456 "}),
                    ]
                )
            if not any(n == "read_paper_window" for n, _ in called):
                return ModelResponse(parts=[ToolCallPart("read_paper_window", {"paper_index": 0})])
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {
                            "targets": [
                                {
                                    "label": "BRCA1",
                                    "gene": "BRCA1",
                                    "quote": "BRCA1 variant chr17:43094464 G>A",
                                    "paper_index": 0,
                                    "stated_assembly": "GRCh38",
                                    "contig": "chr17",
                                    "position": 43094464,
                                    "ref": "G",
                                    "alt": "A",
                                }
                            ],
                            "stated_assembly": "GRCh38",
                            "rationale": "Extracted from fetched PMC123456 full text.",
                        },
                    )
                ]
            )
        return _verified_ref_planner_step(
            messages,
            info,
            target_acc="GCF_000001405.40",
            asm_name="GRCh38.p14",
            bases=83_257_441,
        )

    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        papers=paper_source,
        model=FunctionModel(fake_pmcid_model),
    )
    out = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out, StagePausedForReview)

    extracted_evs = [ev for ev in store.events() if ev.event_type == PAPER_TEXT_EXTRACTED_EVENT]
    assert len(extracted_evs) == 1
    assert extracted_evs[0].payload["pmcid"] == "PMC123456"
    assert len(extracted_evs[0].artifact_references) == 2

    target_evs = [ev for ev in store.events() if ev.event_type == PAPER_TARGETS_EXTRACTED_EVENT]
    assert len(target_evs) == 1
    cited_ev_id = target_evs[0].payload["targets"][0]["citations"][0]["source_event_id"]  # type: ignore[index]
    assert cited_ev_id == extracted_evs[0].event_id

    failing_refs = Faulty(
        InMemoryReferenceSource(),
        {("describe_assembly", n): ProviderError("exhausted", "ncbi_503_outage") for n in range(3)},
    )

    store2, req2 = _create_run(tmp_path / "outage", paper_bytes=None)
    out_err = asyncio.run(
        run_planning(
            req2,
            store2,
            PlanningDeps(
                artifacts=store2,
                references=failing_refs.port,
                model=FunctionModel(
                    lambda msgs, info: ModelResponse(
                        parts=[ToolCallPart("describe_assembly", {"accession": "GCF_000001405.40"})]
                    )
                ),
            ),
        )
    )
    assert isinstance(out_err, StagePausedForReview)
    assert "ncbi_503_outage" in out_err.review_request.reason


def test_reference_planner_prioritizes_and_enforces_whole_genome_fasta(tmp_path: Path) -> None:
    """Choose the whole genome even when buried among chromosome and CDS files."""
    store, req = _create_run(
        tmp_path / "whole_genome_fasta",
        paper_bytes=None,
        target_hints=("V:2129317 C>T",),
        research_question="Check C. elegans WBcel235 SNPs",
    )
    chr_v_url = (
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/985/GCF_000002985.6_WBcel235/"
        "GCF_000002985.6_WBcel235_assembly_structure/Primary_Assembly/assembled_chromosomes/"
        "FASTA/chrV.fna.gz"
    )
    cds_url = (
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/985/GCF_000002985.6_WBcel235/"
        "GCF_000002985.6_WBcel235_cds_from_genomic.fna.gz"
    )
    genomic_url = (
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/985/GCF_000002985.6_WBcel235/"
        "GCF_000002985.6_WBcel235_genomic.fna.gz"
    )
    # NCBI lists 24 other files before the WBcel235 whole-genome FASTA.
    companions = [
        CompanionFile(
            filename=f"aux_{i:02d}.txt",
            url=f"https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/985/aux_{i:02d}.txt",
            md5=f"{i:032x}",
        )
        for i in range(22)
    ] + [
        CompanionFile(filename="chrV.fna.gz", url=chr_v_url, md5="1" * 32),
        CompanionFile(
            filename="GCF_000002985.6_WBcel235_cds_from_genomic.fna.gz",
            url=cds_url,
            md5="2" * 32,
        ),
        CompanionFile(
            filename="GCF_000002985.6_WBcel235_genomic.fna.gz",
            url=genomic_url,
            md5="3" * 32,
        ),
    ]
    refs = InMemoryReferenceSource(
        assemblies=[
            AssemblySummary(
                accession="GCF_000002985.6",
                assembly_name="WBcel235",
                organism_name="Caenorhabditis elegans",
                taxon_id=6239,
                assembly_level="Complete Genome",
                refseq_category="reference genome",
            )
        ],
        sequences={
            "GCF_000002985.6": [
                AssemblyReportRecord(
                    sequence_name="V",
                    sequence_role="assembled-molecule",
                    refseq_accession="NC_003283.11",
                    sequence_length=100_286_401,
                )
            ]
        },
        companions={"GCF_000002985.6": companions},
    )

    def fake_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _verified_ref_planner_step(
            messages, info, target_acc="GCF_000002985.6", asm_name="WBcel235", bases=100286401
        )

    deps = PlanningDeps(artifacts=store, references=refs, model=FunctionModel(fake_model))
    out = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out, StagePausedForReview)
    assert out.review_request.subject["companion_fasta_url"] == genomic_url
    assert "Galaxy" in out.review_request.reason
    ref_ev = [ev for ev in store.events() if ev.event_type == REFERENCE_SELECTED_EVENT][-1]
    assert ref_ev.payload["companion_md5"] == "3" * 32
    assert ref_ev.payload["reference_bases"] == 100_286_401


def test_run_planning_stuck_agent_opens_shared_review_and_continue_resumes_it(
    tmp_path: Path,
) -> None:
    """WS1: a stuck reference_planner pauses through the shared ``open_agent_review``; the
    researcher's ``continue`` re-enters Stage 1 with a fresh fuse, the kept repeat history and the
    instruction, and the continued attempt resumes its transcript and finishes."""
    store, req = _create_run(tmp_path)
    target = "GCF_000001405.40"

    def stuck_then_guided(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts = " ".join(
            str(p.content)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if p.part_kind == "user-prompt"
        )
        if "[continue #1]" not in prompts:
            return ModelResponse(parts=[ToolCallPart("describe_assembly", {"accession": target})])
        return _verified_ref_planner_step(
            messages, info, target_acc=target, asm_name="GRCh38.p14", bases=83_257_441
        )

    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        model=FunctionModel(stuck_then_guided),
    )

    out1 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out1, StagePausedForReview)
    review = out1.review_request
    assert review.legal_actions == ("continue", "amend", "abort")
    assert review.action_destinations["continue"] == "agent"
    assert review.kind == "agent_work"
    assert review.subject["role"] == "reference_planner"
    assert review.subject["cause"] == "stuck"
    assert review.subject["continue_count"] == 0
    digest = review.subject["journey_digest"]
    assert isinstance(digest, list) and [d["status"] for d in digest] == [  # type: ignore[index]
        "succeeded",
        "blocked_repeat [warn]",
        "blocked_repeat [pause]",
    ]

    engine = ReviewEngine(store)
    pending = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="continue",
            decided_by="researcher@lab.org",
            reason="Fetch the sequence lengths, then select GRCh38.",
        ),
    )

    out2 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out2, StagePausedForReview)
    assert out2.review_request.subject["reference_genome"] == target

    starts = [
        e
        for e in store.events()
        if e.event_type == "AgentRunStarted" and e.payload["role"] == "reference_planner"
    ]
    assert [s.payload["continue_count"] for s in starts] == [0, 1]
    assert starts[1].payload["chain"] == [starts[0].event_id]
    assert starts[1].payload["instruction"] == "Fetch the sequence lengths, then select GRCh38."
    continued = [
        (e.payload["tool_name"], e.payload["status"])
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["run_event_id"] == starts[1].event_id
    ]
    assert continued == []


@pytest.mark.parametrize("source", ["attached", "europe_pmc"])
def test_paper_reader_continue_keeps_its_papers_without_refetching_or_reextracting(
    tmp_path: Path, source: str
) -> None:
    text = (
        b"<article><body><p>GRCh38. Observed BRCA1 variant chr17:43094464 G>A.</p></body></article>"
    )
    paper_source = InMemoryPaperSource(
        full_texts={
            "PMC123456": PaperDocument(
                locator="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC123456/fullTextXML",
                media_type="application/xml",
                byte_count=len(text),
                sha256=sha256_bytes(text),
                content=text,
            )
        }
    )
    attached = source == "attached"
    store, req = _create_run(
        tmp_path,
        paper_bytes=b"GRCh38. Observed BRCA1 variant chr17:43094464 G>A." if attached else None,
        target_hints=(),
        research_question="Check the BRCA1 variant reported in PMC123456 on GRCh38",
    )
    window = ToolCallPart("read_paper_window", {"paper_index": 0, "start_char": 0})

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "read_paper_window" not in {t.name for t in info.function_tools}:
            return _verified_ref_planner_step(
                messages, info, target_acc="GCF_000001405.40", asm_name="GRCh38.p14", bases=1
            )
        called = [
            p.tool_name
            for m in messages
            if isinstance(m, ModelResponse)
            for p in m.parts
            if isinstance(p, ToolCallPart)
        ]
        continued = any(
            "[continue #1]" in str(p.content)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if p.part_kind == "user-prompt"
        )
        if not attached and not called:
            return ModelResponse(parts=[window])  # too early: no paper is loaded yet
        if not attached and not continued and "load_capability" not in called:
            return ModelResponse(
                parts=[ToolCallPart("load_capability", {"id": "europe_pmc_lookup"})]
            )
        if not attached and not continued and "fetch_europe_pmc_full_text" not in called:
            return ModelResponse(
                parts=[ToolCallPart("fetch_europe_pmc_full_text", {"pmcid": "PMC123456"})]
            )
        if not continued or "read_paper_window" not in called:
            return ModelResponse(parts=[window])  # stuck: re-reads the same window
        target = {
            "label": "BRCA1",
            "gene": "BRCA1",
            "quote": "BRCA1 variant chr17:43094464 G>A",
            "paper_index": 0,
            "stated_assembly": "GRCh38",
            "contig": "chr17",
            "position": 43094464,
            "ref": "G",
            "alt": "A",
        }
        out = {"targets": [target], "stated_assembly": "GRCh38", "rationale": "Read it."}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])

    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        papers=paper_source,
        model=FunctionModel(model),
    )
    paused = asyncio.run(run_planning(req, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert paused.review_request.subject["role"] == "paper_reader"
    engine = ReviewEngine(store)
    pending = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="continue",
            decided_by="researcher@lab.org",
        ),
    )

    gate1 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(gate1, StagePausedForReview)
    assert gate1.review_request.kind == "gate1"
    extracted = [e for e in store.events() if e.event_type == PAPER_TEXT_EXTRACTED_EVENT]
    assert len(extracted) == 1
    facts = [e for e in store.events() if e.event_type == PAPER_TARGETS_EXTRACTED_EVENT]
    cited = facts[-1].payload["targets"][0]["citations"][0]["source_event_id"]  # type: ignore[index]
    assert cited == extracted[0].event_id
    runs = [
        e.event_id
        for e in store.events()
        if e.event_type == "AgentRunStarted" and e.payload["role"] == "paper_reader"
    ]
    reads = [
        (runs.index(str(e.payload["run_event_id"])), e.payload["status"])
        for e in store.events()
        if e.event_type == "ToolCallRecorded" and e.payload["tool_name"] == "read_paper_window"
    ]
    early = [] if attached else [(0, "failed")]
    assert reads == [*early, (0, "succeeded"), (0, "blocked_repeat"), (0, "blocked_repeat")]


_BRCA1_PAPER = (
    b"Methods: All samples were aligned to GRCh38.\n"
    b"Results: We detected BRCA1 variant chr17:43094464 G>A in patient NA12878.\n"
)


def _scoped_planning_model(instructions_log: dict[str, list[str]]) -> FunctionModel:
    """paper_reader grounds BRCA1; reference_planner picks GRCh38 unless steered to T2T.

    Steering to T2T happens on an amended accession in the prompt or on a validator retry (a
    ``rejected:`` accession or a T2T assembly-name amendment), so a refusal proves enforcement,
    not just prompt text.
    """

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_names = {t.name for t in info.function_tools}
        output_tool = info.output_tools[0].name
        if "read_paper_window" in tool_names:
            instructions_log.setdefault("paper_reader", []).append(info.instructions or "")
            has_read = any(
                isinstance(p, ToolCallPart) and p.tool_name == "read_paper_window"
                for m in messages
                if isinstance(m, ModelResponse)
                for p in m.parts
            )
            if not has_read:
                return ModelResponse(
                    parts=[ToolCallPart("read_paper_window", {"paper_index": 0, "start_char": 0})]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        output_tool,
                        {
                            "targets": [
                                {
                                    "label": "BRCA1",
                                    "gene": "BRCA1",
                                    "quote": "BRCA1 variant chr17:43094464 G>A",
                                    "paper_index": 0,
                                    "stated_assembly": "GRCh38",
                                    "contig": "chr17",
                                    "position": 43094464,
                                    "ref": "G",
                                    "alt": "A",
                                }
                            ],
                            "stated_assembly": "GRCh38",
                            "rationale": "Grounded to the verbatim Results line.",
                        },
                    )
                ]
            )

        instructions_log.setdefault("reference_planner", []).append(info.instructions or "")
        rejected_retry = any(
            isinstance(p, RetryPromptPart | ToolReturnPart)
            and ("rejected:" in str(p.content) or "assembly 't2t-chm13v2.0'" in str(p.content))
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
        )
        if rejected_retry or "GCF_009914755.1" in json.dumps([str(m) for m in messages]):
            return _verified_ref_planner_step(
                messages,
                info,
                target_acc="GCF_009914755.1",
                asm_name="T2T-CHM13v2.0",
                bases=84_276_897,
            )
        return _verified_ref_planner_step(
            messages, info, target_acc="GCF_000001405.40", asm_name="GRCh38.p14", bases=83_257_441
        )

    return FunctionModel(fn)


def _agent_runs(store: LocalFileStore, role: str) -> int:
    return sum(
        1 for e in store.events() if e.event_type == "AgentRunStarted" and e.payload["role"] == role
    )


def _facts(store: LocalFileStore, event_type: str) -> list:
    return [e for e in store.events() if e.event_type == event_type]


def _decide(store: LocalFileStore, action: str, **kwargs: object) -> None:
    engine = ReviewEngine(store)
    pending = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action=action,  # type: ignore[arg-type]
            decided_by="researcher@lab.org",
            **kwargs,  # type: ignore[arg-type]
        ),
    )


def test_only_the_stated_gene_and_change_can_join_a_named_hint(tmp_path: Path) -> None:
    from traceome.domain.review_subjects import Gate1Subject

    subjects = (
        ("DEMO A12G", "OTHER", "Q5T"),
        ("DEMO A22Q", "DEMO", "A221Q"),
        ("FOO", "BAR", "Q5T"),
        ("NOGENE", None, None),
        ("MATCH R1A", "MATCH", "R1A"),
        ("EXACT", "EXACT", "R2Q"),
    )
    hints = tuple(label for label, _, _ in subjects)
    candidates = [
        {
            "label": label,
            "gene": gene,
            "change": change,
            "quote": f"GRCh38 {gene or 'locus'} {change or ''} at chr17:{pos} G>A",
            "contig": "chr17",
            "position": pos,
            "ref": "G",
            "alt": "A",
            "stated_assembly": "GRCh38",
            "paper_index": 0,
        }
        for pos, (label, gene, change) in enumerate(subjects, 100)
    ]
    store, req = _create_run(
        tmp_path,
        paper_bytes="\n".join(str(c["quote"]) for c in candidates).encode(),
        target_hints=hints,
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "read_paper_window" not in {t.name for t in info.function_tools}:
            return _verified_ref_planner_step(
                messages, info, target_acc="GCF_000001405.40", asm_name="GRCh38.p14", bases=1
            )
        if not any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            return ModelResponse(parts=[ToolCallPart("read_paper_window", {"paper_index": 0})])
        retried = any(
            isinstance(p, (RetryPromptPart, ToolReturnPart)) and "paper label" in str(p.content)
            for m in messages
            for p in m.parts
        )
        payload = {
            "targets": candidates[4:] if retried else candidates,
            "rationale": "One site per line of the attachment.",
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload)])

    def run():
        fresh = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
        deps = PlanningDeps(
            artifacts=fresh, references=_make_reference_source(), model=FunctionModel(respond)
        )
        return asyncio.run(run_planning(req, fresh, deps))

    for action in ("amend", "approve"):
        step = run()
        assert isinstance(step, StagePausedForReview)
        shown = Gate1Subject.model_validate(step.review_request.subject)
        assert shown.target_labels == (hints[4:] + hints[:4] if action == "amend" else hints)
        assert {item.label: item.source for item in shown.targets} == {
            **dict.fromkeys(hints[:4], "researcher_hint"),
            **dict.fromkeys(hints[4:], "paper_quote"),
        }
        (fact,) = _facts(store, PAPER_TARGETS_EXTRACTED_EVENT)
        assert [t["label"] for t in fact.payload["targets"]] == list(hints[4:])  # type: ignore[union-attr,index]
        _decide(store, action, amendments={"targets": list(hints)} if action == "amend" else {})
    result = run()
    assert isinstance(result, StageCompleted)
    targets = result.handoff.target_list.targets
    assert all(t.position is None and not t.citations for t in targets[:4])
    assert [(t.gene, t.position) for t in targets[4:]] == [("MATCH", 104), ("EXACT", 105)]


def test_gate1_retains_the_original_coordinate_across_a_reformatted_edit(tmp_path: Path) -> None:
    named = "chr17:43094464 G>A"
    store, req = _create_run(tmp_path, target_hints=("chr17:43094464  G>A", "rs101"))

    def run():
        fresh = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
        deps = PlanningDeps(
            artifacts=fresh, references=_make_reference_source(), model=_scoped_planning_model({})
        )
        return asyncio.run(run_planning(req, fresh, deps))

    assert isinstance(run(), StagePausedForReview)
    _decide(store, "amend", amendments={"targets": [named, "rs202"]})
    amended = run()
    assert isinstance(amended, StagePausedForReview)
    from traceome.domain.review_subjects import Gate1Subject

    shown = Gate1Subject.model_validate(amended.review_request.subject)
    assert [item.hint_origin for item in shown.targets] == ["run_request", "gate1_amendment"]
    _decide(store, "approve")
    result = run()
    assert isinstance(result, StageCompleted)
    retained, added = result.handoff.target_list.targets
    assert (retained.label, retained.position, retained.ref, retained.alt) == (
        named,
        43094464,
        "G",
        "A",
    )
    assert added.label == "rs202"


def test_gate1_scoped_replans_only_what_changed_and_chains_fact_lineage(tmp_path: Path) -> None:
    from traceome.workflows.amendments import Gate1Amendment
    from traceome.workflows.milestones import EXECUTION_PROPOSAL_COMPILED_EVENT
    from traceome.workflows.planning.stage import PLANNING_AMENDABLE_FIELDS

    store, req = _create_run(tmp_path, paper_bytes=_BRCA1_PAPER, target_hints=())
    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        papers=InMemoryPaperSource(),
        model=_scoped_planning_model({}),
        prices=InMemoryPriceSource(
            {("h100:1", "on_demand"): 4.5, ("amd:16", "on_demand"): 0.528},
            pulled_at="2026-12-07T09:00:00Z",
        ),
    )

    out1 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out1, StagePausedForReview)
    gate1 = out1.review_request
    digest_v1 = gate1.basis_digest
    assert (_agent_runs(store, "paper_reader"), _agent_runs(store, "reference_planner")) == (1, 1)
    assert gate1.amendable_fields == tuple(Gate1Amendment.model_fields) == PLANNING_AMENDABLE_FIELDS
    assert "targets" in gate1.amendable_fields and "target_hints" not in gate1.amendable_fields
    cost = gate1.subject["cost_estimate"]
    assert cost["label"] == "estimate" and cost["currency"] == "USD"  # type: ignore[index]
    assert cost["total_usd_cents"] > 0  # type: ignore[index,operator]
    assert {line["job"] for line in cost["lines"]} == {  # type: ignore[index,union-attr]
        "gpu_parabricks",
        "cpu_reference_prep",
    }
    assert "(estimate; GPU spot, uncapped;" in str(cost["display"])  # type: ignore[index]
    assert "pulled 2026-12-07T09:00:00Z" in gate1.reason
    assert "h100:1 preemptible: no_spot_price" in str(cost["price_problem"])  # type: ignore[index]
    from traceome.domain.evidence import Claim

    paper_targets = PaperTargetsFact.model_validate(
        _facts(store, PAPER_TARGETS_EXTRACTED_EVENT)[0].payload
    )
    assert gate1.subject["targets"] == [
        {
            "label": "BRCA1",
            "source": "paper_quote",
            "claim_id": Claim.of(paper_targets.targets[0]).claim_id,
            "proposed_site": "GRCh38 · chr17:43094464 G>A",
            "assembly_quote": "Methods: All samples were aligned to GRCh38.",
            "quote": "Results: We detected BRCA1 variant chr17:43094464 G>A in patient NA12878.",
            "quote_source_event_id": _facts(store, PAPER_TEXT_EXTRACTED_EVENT)[0].event_id,
            "hint_origin": None,
        }
    ]

    _decide(store, "amend", amendments={"targets": ["BRCA1", "rs999"]})
    out2 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out2, StagePausedForReview)
    assert (_agent_runs(store, "paper_reader"), _agent_runs(store, "reference_planner")) == (1, 1)
    assert out2.review_request.basis_digest == digest_v1
    assert out2.review_request.subject["replanned"] == []
    provenance = out2.review_request.subject["targets"]
    assert isinstance(provenance, list)
    sources = {t["label"]: (t["source"], t["hint_origin"]) for t in provenance}  # type: ignore[index,call-overload]
    assert sources == {
        "BRCA1": ("paper_quote", None),
        "rs999": ("researcher_hint", "gate1_amendment"),
    }
    compiled = _facts(store, EXECUTION_PROPOSAL_COMPILED_EVENT)
    assert compiled[1].payload["supersedes_event_id"] == compiled[0].event_id
    assert compiled[0].payload["stale_reason"] is None
    assert compiled[1].payload["stale_reason"] == "the target list changed"

    _decide(
        store,
        "amend",
        amendments={"execution_choices": {"bam_download": True, "gpu_capacity": "on_demand"}},
    )
    out3 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out3, StagePausedForReview)
    assert (_agent_runs(store, "paper_reader"), _agent_runs(store, "reference_planner")) == (1, 1)
    subject3 = out3.review_request.subject
    assert subject3["parameters"]["bam_download"] is True  # type: ignore[index]
    assert subject3["parameters"]["gpu_capacity"] == "on_demand"  # type: ignore[index]
    gpu_line = subject3["cost_estimate"]["lines"][1]  # type: ignore[index]
    assert (gpu_line["capacity"], gpu_line["usd_cents_per_hour"]) == ("on_demand", 450)  # type: ignore[index]
    assert out3.review_request.subject["target_labels"] == ["BRCA1", "rs999"]

    _decide(store, "amend", amendments={"reference_genome": "GCF_009914755.1"})
    out4 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out4, StagePausedForReview)
    assert (_agent_runs(store, "paper_reader"), _agent_runs(store, "reference_planner")) == (1, 2)
    assert out4.review_request.subject["reference_genome"] == "GCF_009914755.1"
    assert out4.review_request.subject["replanned"] == ["reference_planner"]
    refs = _facts(store, REFERENCE_SELECTED_EVENT)
    assert refs[1].payload["supersedes_event_id"] == refs[0].event_id
    assert refs[1].payload["stale_reason"] == (
        "the researcher amended the reference to GCF_009914755.1"
    )
    assert len(_facts(store, PAPER_TARGETS_EXTRACTED_EVENT)) == 1

    paper_ref = req.paper_artifacts[0].model_dump(mode="json")
    _decide(store, "amend", amendments={"paper_artifacts": [paper_ref]})
    out5 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out5, StagePausedForReview)
    assert (_agent_runs(store, "paper_reader"), _agent_runs(store, "reference_planner")) == (2, 3)
    assert out5.review_request.subject["replanned"] == ["paper_reader", "reference_planner"]
    assert out5.review_request.subject["target_labels"] == ["BRCA1"]
    papers = _facts(store, PAPER_TARGETS_EXTRACTED_EVENT)
    assert papers[1].payload["supersedes_event_id"] == papers[0].event_id
    assert papers[1].payload["stale_reason"] == "the researcher amended the papers"

    ms = project_milestones(store.events())
    assert {papers[0].event_id, refs[0].event_id, compiled[0].event_id} <= set(
        ms.superseded_event_ids
    )
    assert ms.paper_targets_event_id == papers[-1].event_id
    assert ms.reference_selected_event_id == _facts(store, REFERENCE_SELECTED_EVENT)[-1].event_id


def test_gate1_reject_passes_rejected_facts_to_both_agents_and_never_loops_back(
    tmp_path: Path,
) -> None:
    store, req = _create_run(tmp_path, paper_bytes=_BRCA1_PAPER, target_hints=())
    log: dict[str, list[str]] = {}
    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        papers=InMemoryPaperSource(),
        model=_scoped_planning_model(log),
    )
    out1 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out1, StagePausedForReview)
    assert out1.review_request.subject["reference_genome"] == "GCF_000001405.40"
    assert not any(
        "rejected: BRCA1" in t or "rejected: GCF_" in t for ts in log.values() for t in ts
    )

    _decide(store, "reject", reason="Wrong assembly for this cohort.")
    out2 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out2, StagePausedForReview)
    assert (_agent_runs(store, "paper_reader"), _agent_runs(store, "reference_planner")) == (2, 2)
    assert "rejected: BRCA1" in log["paper_reader"][-1]
    assert "Wrong assembly for this cohort." in log["paper_reader"][-1]
    assert "rejected: GCF_000001405.40" in log["reference_planner"][-1]
    assert out2.review_request.subject["reference_genome"] == "GCF_009914755.1"
    ref_fact = _facts(store, REFERENCE_SELECTED_EVENT)[-1].payload
    assert ref_fact["rejected_accessions"] == ["GCF_000001405.40"]
    paper_fact = _facts(store, PAPER_TARGETS_EXTRACTED_EVENT)[-1].payload
    assert paper_fact["rejected_targets"] == ["BRCA1"]
    assert paper_fact["stale_reason"] == "the researcher rejected the Gate 1 proposal"
    assert [t["label"] for t in paper_fact["targets"]] == ["BRCA1"]  # type: ignore[union-attr,index]
    assert "BRCA1" not in out2.review_request.subject["target_labels"]  # type: ignore[operator]

    _decide(store, "amend", amendments={"reference_genome": "GCF_000001405.40"})
    log["reference_planner"].clear()
    out3 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out3, StagePausedForReview)
    assert out3.review_request.subject["reference_genome"] == "GCF_000001405.40"
    assert all("rejected: GCF_000001405.40" not in text for text in log["reference_planner"])


def test_gate1_researcher_values_are_refused_when_malformed_and_a_name_is_enforced_on_ncbi(
    tmp_path: Path,
) -> None:
    store, req = _create_run(tmp_path, paper_bytes=_BRCA1_PAPER, target_hints=())
    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        papers=InMemoryPaperSource(),
        model=_scoped_planning_model({}),
    )
    assert isinstance(asyncio.run(run_planning(req, store, deps)), StagePausedForReview)

    _decide(
        store,
        "amend",
        amendments={"reference_genome": "GCF_12", "targets": ["BRCA1", "the BRCA one"]},
    )
    invalid = asyncio.run(run_planning(req, store, deps))
    assert isinstance(invalid, StagePausedForReview)
    assert invalid.review_request.subject["step"] == "amendment_validation"
    errors = {e["field"]: e["message"] for e in invalid.review_request.subject["field_errors"]}  # type: ignore[union-attr,index]
    assert set(errors) == {"reference_genome", "targets"}
    assert "'the BRCA one' is not a target hint" in errors["targets"]

    def name_refusals() -> list[str]:
        return [
            r
            for e in _facts(store, MODEL_TURN_RECORDED_EVENT)
            for r in e.payload["retry_reasons"]
            if "reference_genome to assembly" in r
        ]

    _decide(store, "amend", amendments={"reference_genome": "T2T-CHM13v2.0"})
    t2t = asyncio.run(run_planning(req, store, deps))
    assert isinstance(t2t, StagePausedForReview)
    assert t2t.review_request.subject["reference_genome"] == "GCF_009914755.1"
    assert len(name_refusals()) == 1 and "'GRCh38.p14'" in name_refusals()[0]

    _decide(store, "amend", amendments={"reference_genome": "hg38"})
    hg38 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(hg38, StagePausedForReview)
    assert hg38.review_request.subject["reference_genome"] == "GCF_000001405.40"
    assert len(name_refusals()) == 1


def test_gate1_cost_estimate_prices_the_chosen_capacity_from_live_rates_or_the_table() -> None:
    from traceome.domain.execution import ReferenceSelection
    from traceome.workflows.planning.estimator import estimate_cost
    from traceome.workflows.policies import ExecutionEstimatorPolicy

    params = estimate_parameters(fastq_bytes=30_000_000_000, reference_bases=3_100_000_000)
    ref = ReferenceSelection(
        accession="GCF_000001405.40",
        assembly_name="GRCh38.p14",
        organism_name="Homo sapiens",
        taxon_id=9606,
        reference_bases=3_100_000_000,
        rationale="Verified.",
    )
    est = estimate_cost(params, reference=ref)
    gpu = next(line for line in est.lines if line.job == "gpu_parabricks")
    assert params.gpu_capacity == "preemptible" and gpu.estimated_minutes == 60
    assert (gpu.capacity, gpu.usd_cents_per_hour, gpu.rate_source) == (
        "preemptible",
        79,
        "policy price table",
    )
    cpu = next(line for line in est.lines if line.job == "cpu_reference_prep")
    assert (cpu.capacity, cpu.estimated_minutes, cpu.usd_cents) == ("on_demand", 60, 53)
    assert [(r.capacity, r.usd_cents_per_hour) for r in est.gpu_rates] == [
        ("preemptible", 79),
        ("on_demand", 450),
    ]
    assert est.total_usd_cents == 132
    assert est.display == (
        "~$1.32 (estimate; GPU spot, uncapped; spot $0.79/h vs on-demand $4.50/h, policy price table)"
    )

    live = (
        ComputeRate(
            hardware="h100:1",
            capacity="on_demand",
            usd_per_hour=4.5,
            source="nebius calc",
            pulled_at="2026-12-07T09:00:00Z",
        ),
        ComputeRate(
            hardware="amd:16",
            capacity="on_demand",
            usd_per_hour=0.528,
            source="nebius calc",
            pulled_at="2026-12-07T09:00:00Z",
        ),
    )
    on_demand = params.model_copy(update={"gpu_capacity": "on_demand"})
    est = estimate_cost(
        on_demand, reference=ref, rates=live, price_problem="Live price pull failed (spot)."
    )
    gpu = next(line for line in est.lines if line.job == "gpu_parabricks")
    assert (gpu.usd_cents, gpu.rate_source, gpu.pulled_at) == (
        450,
        "nebius calc",
        "2026-12-07T09:00:00Z",
    )
    assert [r.source for r in est.gpu_rates] == ["policy price table", "nebius calc"]
    assert est.display.endswith("pulled 2026-12-07T09:00:00Z)")
    assert "Live price pull failed (spot)." in est.note and est.price_problem is not None

    reused = estimate_cost(params, reference=ref, reuses_stage2_outputs=True)
    assert reused.total_usd_cents == 0 and reused.lines == () and reused.label == "estimate"

    unpriced = estimate_cost(
        params, reference=ref, policy=ExecutionEstimatorPolicy(spot_price_usd_per_hour={})
    )
    assert "h100:1 preemptible" in unpriced.note


def test_gate1_free_text_only_amend_reaches_both_planning_agents(tmp_path: Path) -> None:
    """S2: a note-only amend (no structured field set) re-runs the agents with the note."""
    store, req = _create_run(tmp_path, paper_bytes=_BRCA1_PAPER, target_hints=())
    log: dict[str, list[str]] = {}
    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        papers=InMemoryPaperSource(),
        model=_scoped_planning_model(log),
    )
    assert isinstance(asyncio.run(run_planning(req, store, deps)), StagePausedForReview)
    log.clear()
    _decide(
        store,
        "amend",
        amendments={"targets": None},
        reason="Prefer the primary assembly report.",
    )
    out = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out, StagePausedForReview)
    assert out.review_request.subject["replanned"] == ["paper_reader", "reference_planner"]
    assert (_agent_runs(store, "paper_reader"), _agent_runs(store, "reference_planner")) == (2, 2)
    note = "Amendment note: Prefer the primary assembly report."
    assert any(note in t for t in log["paper_reader"])
    assert any(note in t for t in log["reference_planner"])


def test_s4_reference_planner_outputs_only_choices_and_code_copies_every_value(
    tmp_path: Path,
) -> None:
    from traceome.domain.reference import ReferenceChoice
    from traceome.workflows.planning.models import ReferencePlannerOutput

    assert set(ReferencePlannerOutput.model_fields) - set(ReferenceChoice.model_fields) == {
        "question_parts"
    }
    assert set(ReferenceChoice.model_fields) == {
        "accession",
        "rationale",
    }
    store, req = _create_run(tmp_path, paper_bytes=None)
    retries: list[str] = []

    def fake_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        retries.extend(
            str(part.content)
            for msg in messages
            for part in getattr(msg, "parts", ())
            if isinstance(part, RetryPromptPart)
        )
        called = [
            p.tool_name
            for m in messages
            if isinstance(m, ModelResponse)
            for p in m.parts
            if isinstance(p, ToolCallPart)
        ]
        assert set(called) <= {"describe_assembly"}
        return _verified_ref_planner_step(
            messages, info, target_acc="GCF_000001405.40", asm_name="GRCh38", bases=83257441
        )

    deps = PlanningDeps(
        artifacts=store, references=_make_reference_source(), model=FunctionModel(fake_model)
    )
    out = asyncio.run(run_planning(req, store, deps))
    assert isinstance(out, StagePausedForReview)
    assert retries == []
    ref = [ev for ev in store.events() if ev.event_type == REFERENCE_SELECTED_EVENT][-1].payload
    assert ref["reference_bases"] == 83_257_441  # copied from NCBI, never typed by the model
    assert (ref["assembly_name"], ref["organism_name"], ref["taxon_id"]) == (
        "GRCh38.p14",
        "Homo sapiens",
        9606,
    )
    assert ref["companion_fasta_url"] == (
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GRCh38.fna.gz"
    )
    assert ref["companion_md5"] == "d41d8cd98f00b204e9800998ecf8427e"
    assert (ref["source"], ref["fallback_from"], ref["attempts"]) == (
        "ncbi_eutils_fallback",
        "ncbi_datasets",
        2,
    )


def test_s4_membership_refusals_name_the_unobserved_choice(tmp_path: Path) -> None:
    from traceome.agents.guards import ToolLedger
    from traceome.domain.reference import ReferenceChoice
    from traceome.workflows.planning import fetch_reference_selection
    from traceome.workflows.planning.agents import observed_assembly

    references = _make_reference_source()
    ledger = ToolLedger(load=lambda ref: None)
    choice = ReferenceChoice(accession="GCF_000001405.40", rationale="r")
    assert "was not observed" in str(observed_assembly(choice, ledger))
    summary = references.describe_assembly("GCF_000001405.40")
    assert summary is not None
    ledger.add(
        "describe_assembly", {"accession": summary.accession}, summary.model_dump(mode="json")
    )
    assert "was not observed" in str(observed_assembly(choice, ledger))
    ledger.begin_request()
    prefix = ReferenceChoice(accession=summary.accession[:-1], rationale="Partial version.")
    assert "was not observed" in str(observed_assembly(prefix, ledger))
    assert observed_assembly(choice, ledger) == summary
    assert "was not observed" in str(fetch_reference_selection(prefix, references, summary))
    ok = fetch_reference_selection(choice, references, summary)
    assert not isinstance(ok, str)
    selection, metadata = ok
    assert selection.reference_bases == 83_257_441
    assert selection == metadata.selection(choice.rationale)


@pytest.mark.parametrize(
    "build",
    [
        lambda text: ReferenceChoice(accession="GCF_000001405.40", rationale=text),
        lambda text: PaperReadingOutput(rationale=text),
    ],
    ids=["reference_planner", "paper_reader"],
)
@pytest.mark.parametrize("text", ["None", "n/a."])
def test_planning_rationale_placeholder_fails_output_validation(
    build: Callable[[str], object], text: str
) -> None:
    with pytest.raises(ValidationError, match="placeholder"):
        build(text)


def test_retry_index_lookups_without_repeating_the_planner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, req = _create_run(tmp_path)
    refs = _make_reference_source()

    def unavailable(*_: object) -> None:
        raise ProviderError("exhausted", "http_503")

    deps = PlanningDeps(
        artifacts=store,
        references=refs,
        model=_scoped_planning_model({}),
        prepared_lookup=unavailable,
    )
    with monkeypatch.context() as patch:
        patch.setattr(refs, "fetch_assembly_sequences", unavailable)
        failed = asyncio.run(run_planning(req, store, deps))
        assert (
            isinstance(failed, StagePausedForReview) and "http_503" in failed.review_request.reason
        )
    _decide(store, "retry")
    with monkeypatch.context() as patch:
        patch.setattr(refs, "describe_companions", lambda _: ())
        missing = asyncio.run(run_planning(req, store, deps))
        assert (
            isinstance(missing, StagePausedForReview)
            and "no whole-genome FASTA" in missing.review_request.reason
        )
        assert "amend reference_genome" in missing.review_request.reason
    _decide(store, "retry")
    result = asyncio.run(run_planning(req, store, deps))
    assert (
        isinstance(result, StagePausedForReview)
        and "stage2_reuse_lookup" in result.review_request.reason
    )
    _decide(store, "retry")
    deps = PlanningDeps(artifacts=store, references=refs, model=deps.model)
    with monkeypatch.context() as patch:
        patch.setattr(refs, "galaxy_manifest", unavailable)
        result = asyncio.run(run_planning(req, store, deps))
        assert (
            isinstance(result, StagePausedForReview)
            and "Galaxy lookup failed (http_503)" in result.review_request.reason
        )
        assert "retry" in result.review_request.legal_actions
    _decide(store, "retry")
    result = asyncio.run(run_planning(req, store, deps))
    assert (
        isinstance(result, StagePausedForReview)
        and "no unique FASTA" in result.review_request.reason
    )
    assert _agent_runs(store, "reference_planner") == 1


@pytest.mark.parametrize("reason", ["withdrawn", "disabled", "disabled_at_amendment"])
def test_an_approved_reuse_whose_pointer_is_gone_becomes_a_new_proposal(
    tmp_path: Path,
    reason: str,
) -> None:
    from traceome.domain.execution import Stage2ReusePointer

    store, req = _create_run(tmp_path)
    offered: list[Stage2ReusePointer] = []

    def lookup(key: str, *_: object) -> Stage2ReusePointer | None:
        return offered[0].model_copy(update={"reuse_key": key}) if offered else None

    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        model=_scoped_planning_model({}),
        reuse_lookup=lookup,
    )
    other = str(uuid4())
    offered.append(
        Stage2ReusePointer(
            receipt_digest="d" * 64,
            reuse_key="0" * 64,
            run_id=other,
            plan_id=str(uuid4()),
            reference_genome="GCF_000001405.40",
            bucket="traceome-runs",
            receipt_key=f"runs/{other}/abc/receipt.json",
            output_prefix=f"runs/{other}/abc",
            image="registry/worker:old",
        )
    )
    gate1 = asyncio.run(run_planning(req, store, deps))
    assert isinstance(gate1, StagePausedForReview)
    assert gate1.review_request.subject["reuse_source"]["run_id"] == other  # type: ignore[index]

    if reason == "withdrawn":
        offered.clear()
    else:
        deps = replace(deps, reuse_lookup=None)
    if reason == "disabled_at_amendment":
        _decide(store, "amend", amendments={"targets": ["chr1:10"]})
    else:
        _decide(store, "approve")
    fresh = asyncio.run(run_planning(req, store, deps))
    assert isinstance(fresh, StagePausedForReview)
    assert fresh.review_request.subject["reuse_source"] is None
    assert fresh.review_request.basis_digest != gate1.review_request.basis_digest
    if reason != "disabled_at_amendment":
        assert any("stage2_reuse_source" in r for r in fresh.review_request.subject["replanned"])  # type: ignore[union-attr]
    assert not any(ev.event_type == "ExecutionPlanApproved" for ev in store.events())

    _decide(store, "approve")
    done = asyncio.run(run_planning(req, store, deps))
    assert isinstance(done, StageCompleted) and done.handoff.approved_plan.reuse_source is None


@pytest.mark.parametrize("action", ["approve", "amend"])
def test_planning_refuses_changed_reference_evidence_at_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    store, request = _create_run(tmp_path)
    deps = PlanningDeps(
        artifacts=store, references=_make_reference_source(), model=_scoped_planning_model({})
    )
    gate = asyncio.run(run_planning(request, store, deps))
    assert isinstance(gate, StagePausedForReview)
    recorded = _facts(store, REFERENCE_SELECTED_EVENT)[-1].artifact_references[0]
    read = store.get_bytes
    changed = json.loads(read(recorded))
    changed["assembly"]["accession"] = "GCF_999999999.1"

    def swapped(ref: ArtifactReference) -> bytes:
        return json.dumps(changed).encode() if ref == recorded else read(ref)

    monkeypatch.setattr(store, "get_bytes", swapped)
    _decide(store, action, amendments={"targets": ["chr1:10"]} if action == "amend" else {})
    stopped = asyncio.run(run_planning(request, store, deps))
    assert isinstance(stopped, StageStopped) and stopped.fault.step == "reference_evidence"
    assert not any(event.event_type == "ExecutionPlanApproved" for event in store.events())


def test_a_proposal_recorded_without_gpu_capacity_never_authorizes_one(tmp_path: Path) -> None:
    from traceome.workflows.milestones import EXECUTION_PROPOSAL_COMPILED_EVENT

    store, req = _create_run(tmp_path)
    deps = PlanningDeps(
        artifacts=store, references=_make_reference_source(), model=_scoped_planning_model({})
    )
    assert isinstance(asyncio.run(run_planning(req, store, deps)), StagePausedForReview)
    compiled = next(
        ev for ev in store.events() if ev.event_type == EXECUTION_PROPOSAL_COMPILED_EVENT
    )
    old = json.loads(json.dumps(compiled.payload))
    del old["parameters"]["gpu_capacity"]
    old["supersedes_event_id"] = compiled.event_id
    store.append(EXECUTION_PROPOSAL_COMPILED_EVENT, old)  # as a pre-#36 Journey recorded it
    _decide(store, "approve")

    with pytest.raises(ValidationError, match="gpu_capacity"):
        asyncio.run(run_planning(req, store, deps))
    assert not any(ev.event_type == "ExecutionPlanApproved" for ev in store.events())


def test_stage2_reuse_key_covers_inputs_reference_and_output_flags_only() -> None:
    from traceome.domain.execution import ReferenceSelection
    from traceome.domain.handoffs import FastqInput
    from traceome.workflows.selection import stage2_reuse_key

    fq = FastqInput(location="s3://lab/r1.fq.gz", byte_count=10, crc32c="4waSgw==")
    ref = ReferenceSelection(
        accession="GCF_000001405.40",
        assembly_name="GRCh38.p14",
        organism_name="Homo sapiens",
        taxon_id=9606,
        reference_bases=3_100_000_000,
        rationale="Verified.",
    )
    params = estimate_parameters(fastq_bytes=10, reference_bases=3_100_000_000)
    base = stage2_reuse_key((fq,), ref, params)
    keyed = [
        stage2_reuse_key((fq.model_copy(update={"byte_count": 11}),), ref, params),
        stage2_reuse_key((fq.model_copy(update={"location": "s3://lab/r2.fq.gz"}),), ref, params),
        stage2_reuse_key((fq.validated_copy(update={"crc32c": "AAAAAA=="}),), ref, params),
        stage2_reuse_key((fq.validated_copy(update={"etag": "other"}),), ref, params),
        *(
            stage2_reuse_key(
                (FastqInput(location="/reads/r1", byte_count=10, mtime_ns=stamp),), ref, params
            )
            for stamp in (1, 2)
        ),
        *(
            stage2_reuse_key((fq,), ref.validated_copy(update={field: value}), params)
            for field, value in (
                ("accession", "GCF_009914755.1"),
                ("reference_bases", 100),
                ("companion_md5", "0" * 32),
                ("companion_fasta_url", "https://ftp.ncbi.nlm.nih.gov/other.fna.gz"),
            )
        ),
        *(
            stage2_reuse_key(
                (fq,), ref, params.validated_copy(update={field: not getattr(params, field)})
            )
            for field in (
                "duplicate_metrics",
                "logfile",
                "bammetrics",
                "collectmultiplemetrics",
                "bam_download",
            )
        ),
    ]
    unkeyed = [
        stage2_reuse_key((fq,), ref.model_copy(update={"rationale": "Other."}), params),
        stage2_reuse_key((fq,), ref, params.model_copy(update={"h100_disk_gib": 999})),
        stage2_reuse_key((fq,), ref, params.model_copy(update={"gpu_hardware": "h200:1"})),
    ]
    assert base not in keyed and len(set(keyed)) == len(keyed)
    assert set(unkeyed) == {base}


def test_declining_a_reuse_never_depends_on_the_offered_pointer(tmp_path: Path) -> None:
    from traceome.domain.execution import Stage2ReusePointer

    store, req = _create_run(tmp_path)
    other = str(uuid4())
    broken: list[bool] = []

    def lookup(key: str, *_: object) -> Stage2ReusePointer | None:
        if broken:
            raise ProviderError("semantic", "stage2_reuse_pointer_malformed")
        return Stage2ReusePointer(
            receipt_digest="d" * 64,
            reuse_key=key,
            run_id=other,
            plan_id=str(uuid4()),
            reference_genome="GCF_000001405.40",
            bucket="traceome-runs",
            receipt_key=f"runs/{other}/abc/receipt.json",
            output_prefix=f"runs/{other}/abc",
            image="registry/worker:old",
        )

    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        model=_scoped_planning_model({}),
        reuse_lookup=lookup,
    )
    offered = asyncio.run(run_planning(req, store, deps))
    assert isinstance(offered, StagePausedForReview)
    assert offered.review_request.subject["reuse_source"] is not None

    broken.append(True)
    _decide(store, "amend", amendments={"reuse_stage2_outputs": False})
    full = asyncio.run(run_planning(req, store, deps))
    assert isinstance(full, StagePausedForReview) and full.review_request.kind == "gate1"
    assert full.review_request.subject["reuse_source"] is None
    assert full.review_request.subject["declined_reuse_source"] is None
    assert full.review_request.subject["cost_estimate"]["total_usd_cents"] > 0  # type: ignore[index,operator]


def test_declined_reuse_stays_offered_and_switches_back_to_the_same_plan(tmp_path: Path) -> None:
    from traceome.domain.execution import Stage2ReusePointer
    from traceome.domain.review_subjects import Gate1Subject

    store, req = _create_run(tmp_path)
    other = str(uuid4())
    pointer = Stage2ReusePointer(
        receipt_digest="d" * 64,
        reuse_key="0" * 64,
        run_id=other,
        plan_id=str(uuid4()),
        reference_genome="GCF_000001405.40",
        bucket="traceome-runs",
        receipt_key=f"runs/{other}/abc/receipt.json",
        output_prefix=f"runs/{other}/abc",
        image="registry/worker:old",
    )
    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        model=_scoped_planning_model({}),
        reuse_lookup=lambda key, *_: pointer.model_copy(update={"reuse_key": key}),
    )

    def gate1() -> tuple[Gate1Subject, str]:
        paused = asyncio.run(run_planning(req, store, deps))
        assert isinstance(paused, StagePausedForReview)
        review = paused.review_request
        return Gate1Subject.model_validate(review.subject), review.basis_digest

    reused, reuse_digest = gate1()
    assert reused.reuse_source is not None and reused.declined_reuse_source is None

    _decide(store, "amend", amendments={"reuse_stage2_outputs": False})
    full, full_digest = gate1()
    assert full.reuse_source is None and not full.reuses_stage2_outputs
    assert full.declined_reuse_source == reused.reuse_source
    assert full_digest != reuse_digest

    _decide(store, "amend", amendments={"reuse_stage2_outputs": True})
    back, back_digest = gate1()
    assert back.reuse_source == reused.reuse_source and back.declined_reuse_source is None
    assert back_digest == reuse_digest


def test_compile_execution_proposal_binds_reuse_to_the_derived_key() -> None:
    from traceome.domain.execution import ExecutionParameters, ReferenceSelection
    from traceome.domain.handoffs import FastqInput
    from traceome.workflows.planning.estimator import compile_execution_proposal

    req = RunRequest(
        run_id=str(uuid4()),
        sample_id="S-1",
        research_question="Check variant.",
        fastq_inputs=(FastqInput(location="s3://bucket/r1.fastq.gz", byte_count=128, etag="e1"),),
        requested_by="researcher",
        requested_at="2026-12-08T12:00:00.000000Z",
    )
    reference = ReferenceSelection(
        accession="GCF_000001405.40",
        organism_name="Homo sapiens",
        taxon_id=9606,
        assembly_name="GRCh38.p14",
        reference_bases=3_000_000_000,
        rationale="Selected GRCh38.",
    )
    parameters = ExecutionParameters(
        h100_disk_gib=200,
        cpu_disk_gib=100,
        h100_estimated_minutes=15,
        gpu_capacity="preemptible",
    )
    source = Stage2ReusePointer(
        receipt_digest="d" * 64,
        reuse_key="a" * 64,
        run_id=req.run_id,
        plan_id=str(uuid4()),
        reference_genome="GCF_000001405.40",
        bucket="traceome-demo",
        receipt_key="runs/abc/receipt.json",
        output_prefix="runs/abc/outputs/",
        image="cr.eu-north1.nebius.cloud/ns/worker:p6a",
    )
    plain = compile_execution_proposal(
        request=req, offer=ExecutionOffer(reference), parameters=parameters, targets=()
    )
    assert plain.stage2_reuse_key
    with pytest.raises(ValidationError, match="Reuse source disagrees"):
        compile_execution_proposal(
            request=req, offer=ExecutionOffer(reference, source), parameters=parameters, targets=()
        )
    with pytest.raises(ValidationError, match="reuse_source requires stage2_reuse_key"):
        plain.validated_copy(update={"reuse_source": source, "stage2_reuse_key": None})


@pytest.mark.parametrize("damage", ["count", pytest.param("work_id", marks=pytest.mark.tail)])
def test_damaged_inspection_cannot_resume_planning(tmp_path: Path, damage: str) -> None:
    store, request = _create_run(tmp_path, paper_bytes=_BRCA1_PAPER, target_hints=())
    log: dict[str, list[str]] = {}
    deps = PlanningDeps(
        artifacts=store,
        references=_make_reference_source(),
        papers=InMemoryPaperSource(),
        model=_scoped_planning_model(log),
    )
    with cut_after("file", "InputsInspected"):
        asyncio.run(run_planning(request, store, deps))
    inspection = _facts(store, "InputsInspected")[0].model_dump(mode="json")["payload"]
    if damage == "count":
        inspection["paper_count"] += 1
    else:
        del inspection["work_id"]
    store.append("InputsInspected", inspection)
    before = store.events()
    stopped = asyncio.run(run_planning(request, store, deps))
    assert isinstance(stopped, StageStopped)
    assert stopped.fault.fault_class == "invariant"
    assert not log and store.events() == before
