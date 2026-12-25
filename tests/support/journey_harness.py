"""Offline Coordinator with real stages, deterministic models and fake providers."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Final
from uuid import uuid4

from pydantic_ai.models.function import FunctionModel

from traceome.adapters.fakes import InMemoryObjectStore, InMemorySecretStash
from traceome.domain.events import ArtifactReference
from traceome.domain.handoffs import (
    RunRequest,
    StageCompleted,
    StagePausedForReview,
    StageStopped,
)
from traceome.domain.ports import (
    AssemblyReportRecord,
    CompanionFile,
    TaxonCandidate,
    VariantPlacement,
)
from traceome.domain.reference import AssemblySummary
from traceome.domain.review import ReviewDecision
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.interfaces import demo
from traceome.interfaces.demo import (
    DEMO_EXEC_POLICY,
    DEMO_IMAGE,
    DEMO_SECRET_ENV,
    DemoBioTools,
    DemoCompute,
    DemoScenario,
    build_demo_fastqs,
    build_demo_gvcf,
    demo_reference_source,
    demo_variant_source,
)
from traceome.interfaces.runtime import STAGE_FAULT_OPTIONS
from traceome.workflows.coordinator import Coordinator, StageRunners
from traceome.workflows.execution import ExecutionDeps, make_execution_runner
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.investigation import InvestigationDeps, make_investigation_runner
from traceome.workflows.milestones import (
    RUN_REQUESTED_EVENT,
    MilestoneEventValidator,
    MilestoneProjectionCursor,
    project_milestones,
)
from traceome.workflows.planning import PlanningDeps, make_planning_runner
from traceome.workflows.policies import INVESTIGATION_POLICY, InvestigationPolicy
from traceome.workflows.reporting import ReportingDeps, make_reporting_runner

UTC_STR = "2026-12-01T12:00:00.000000Z"

BRCA1_MINI: Final = DemoScenario(
    name="brca1-mini",
    source="hand-written two-target fixture of the unit-test harness (never a demo option)",
    sample_id="NA12878",
    research_question="Check BRCA1 SNV rs80357906 and confirm hom-ref block at chr17:43095100.",
    target_hints=("rs80357906", "chr17:43095100"),
    fastq_names=("demo_R1.fastq",),
    taxon=TaxonCandidate(
        taxon_id=9606, scientific_name="Homo sapiens", common_name="human", rank="species"
    ),
    assembly=AssemblySummary(
        accession="GCF_000001405.40",
        assembly_name="GRCh38.p14",
        organism_name="Homo sapiens",
        taxon_id=9606,
        assembly_level="Chromosome",
        refseq_category="reference genome",
    ),
    sequences=(
        AssemblyReportRecord(
            sequence_name="17",
            sequence_role="assembled-molecule",
            assigned_molecule="17",
            refseq_accession="NC_000017.11",
            ucsc_name="chr17",
            sequence_length=3_099_734_149,
        ),
    ),
    companion=CompanionFile(
        filename="GCF_000001405.40_GRCh38.p14_genomic.fna.gz",
        url="https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/"
        "GCF_000001405.40_GRCh38.p14_genomic.fna.gz",
        byte_count=900_000_000,
    ),
    planner_rationale="Selected verified human GRCh38.p14 RefSeq assembly.",
    gvcf_sample="NA12878",
    gvcf_contigs=(("chr17", 83257441),),
    gvcf_records=(
        "chr17\t43094464\trs80357906\tG\tA\t99\tPASS\t.\tGT:DP:GQ:AD\t0/1:38:99:18,20",
        "chr17\t43095000\t.\tC\t<NON_REF>\t.\t.\tEND=43095200\tGT:DP:GQ\t0/0:32:90",
    ),
    eva_aliases={"NC_000017.11": "chr17"},
    reference_spans={
        ("NC_000017.11", 43094464, 1): "G",
        **{("NC_000017.11", pos, 1): "C" for pos in range(43095000, 43095201)},
    },
    group_statuses=(),
    refsnp={
        "rs80357906": (
            VariantPlacement(
                variant_id="rs80357906",
                assembly_accession="GCF_000001405.40",
                contig="chr17",
                position=43094464,
                ref="G",
                alt="A",
                source="ncbi_variation",
            ),
        )
    },
)

SCENARIO = BRCA1_MINI
"""The harness's fixed two-target GRCh38 scenario (``--mode demo`` replays a live run instead)."""


def planning_model() -> FunctionModel:
    return demo.planning_model(SCENARIO)


def investigation_model() -> FunctionModel:
    return demo.investigation_model(SCENARIO)


def reporting_model() -> FunctionModel:
    return demo.reporting_model(SCENARIO)


__all__ = [
    "drive_to_settled",
    "investigation_model",
    "planning_model",
    "reporting_model",
    "wire_coordinator",
]


def wire_coordinator(
    tmp_path: Path,
    *,
    planning: FunctionModel | None = None,
    investigation: FunctionModel | None = None,
    reporting: FunctionModel | None = None,
    paper_text: str | None = None,
    biotools_work_dir: Path | None = None,
    investigation_policy: InvestigationPolicy = INVESTIGATION_POLICY,
    wrap_runners: Callable[[StageRunners], StageRunners] = lambda runners: runners,
) -> tuple[LocalFileStore, Coordinator, DemoCompute, InMemoryObjectStore]:
    """Wire the real 4-stage Coordinator over the demo scenario; any stage model may be swapped.

    ``paper_text`` attaches one plain-text paper to the ``RunRequest`` so Stage 1 also runs
    ``paper_reader``. ``wrap_runners`` may replace a wired stage runner (e.g. with one that crashes).
    """
    gvcf_path, tbi_path = build_demo_gvcf(tmp_path, SCENARIO)
    store = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
    src_ev = str(uuid4())
    fq = inspect_fastq_input(str(build_demo_fastqs(tmp_path, SCENARIO)[0]))
    papers: tuple[ArtifactReference, ...] = ()
    if paper_text is not None:
        papers = (
            store.put_bytes(
                paper_text.encode("utf-8"),
                media_type="text/plain",
                journey_id=store.journey_id,
                source_event_id=src_ev,
            ),
        )
    req = RunRequest(
        run_id=store.journey_id,
        sample_id=SCENARIO.sample_id,
        fastq_inputs=(fq,),
        paper_artifacts=papers,
        target_hints=SCENARIO.target_hints,
        research_question=SCENARIO.research_question,
        requested_by="researcher@lab.org",
        requested_at=UTC_STR,
    )
    store.append(
        RUN_REQUESTED_EVENT,
        req.model_dump(mode="json"),
        event_id=src_ev,
        artifact_references=papers,
    )

    storage = InMemoryObjectStore()
    compute = DemoCompute(storage=storage, gvcf_path=gvcf_path, tbi_path=tbi_path)
    runners = StageRunners(
        planning=make_planning_runner(
            PlanningDeps(
                artifacts=store,
                references=demo_reference_source(SCENARIO),
                model=planning or planning_model(),
            )
        ),
        execution=make_execution_runner(
            ExecutionDeps(
                compute=compute,
                storage=storage,
                secrets=InMemorySecretStash({sel: "ACTIVE" for _, sel in DEMO_SECRET_ENV}),
                secret_env=DEMO_SECRET_ENV,
                bucket="traceome-test",
                worker_image=DEMO_IMAGE,
                policy=DEMO_EXEC_POLICY,
                sleep=lambda _: None,
            )
        ),
        investigation=make_investigation_runner(
            InvestigationDeps(
                biotools=DemoBioTools(gvcf_path, work_dir=biotools_work_dir),
                variants=demo_variant_source(SCENARIO),
                artifacts=store,
                storage=storage,
                model=investigation or investigation_model(),
                policy=investigation_policy,
            )
        ),
        reporting=make_reporting_runner(
            ReportingDeps(
                artifacts=store, model=reporting or reporting_model(), include_synthesis=True
            )
        ),
        fault_options=STAGE_FAULT_OPTIONS,
    )
    return store, Coordinator(wrap_runners(runners)), compute, storage


def drive_to_settled(
    store: LocalFileStore, coordinator: Coordinator, *, max_steps: int = 8
) -> StageCompleted | StagePausedForReview | StageStopped:
    """Approve available gates until completion, stop or a decision that needs a researcher."""
    cursor = MilestoneProjectionCursor(store)
    engine = ReviewEngine(store)
    for _ in range(max_steps):
        step = asyncio.run(coordinator.advance(store, cursor=cursor))
        if not isinstance(step, StagePausedForReview):
            return step
        if "approve" not in step.review_request.legal_actions:
            return step
        gate = project_milestones(store.events()).reviews.pending_for_stage(
            step.review_request.stage
        )[0]
        engine.record_decision(
            gate.request_event_id,
            ReviewDecision(
                request_id=gate.request.request_id,
                basis_digest=gate.request.basis_digest,
                action="approve",
                decided_by="researcher@lab.org",
            ),
        )
    raise AssertionError(f"run did not settle within {max_steps} advances")
