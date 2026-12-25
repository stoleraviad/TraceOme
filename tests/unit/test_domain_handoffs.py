"""Unit tests for the 4 stage milestone handoffs, StageOutcome union, and Port protocols."""

from collections.abc import Mapping, Sequence

import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError
from tests.support.execution import execution_parameters, execution_summary, selected_reference
from tests.support.reports import minimal_findings, minimal_sections
from tests.support.reviews import gate1_subject

from traceome.domain.contracts import ArtifactIdentity, ArtifactProof, ContentId
from traceome.domain.events import (
    ArtifactReference,
    EventPointer,
    JourneyBundleIdentity,
    JourneyEvent,
    JourneyFileIdentity,
    compute_bundle_sha256,
)
from traceome.domain.execution import Stage2ReusePointer
from traceome.domain.faults import Fault
from traceome.domain.grounding import Cited, ground_cited
from traceome.domain.handoffs import (
    ApprovedExecutionPlan,
    FastqInput,
    GroundedReport,
    InvestigationOutcome,
    RunAssembly,
    RunRequest,
    StageCompleted,
    StageOutcome,
    StagePausedForReview,
    StageStopped,
    TargetList,
    TargetSite,
    VerifiedExecutionOutputs,
    parse_target_hint,
)
from traceome.domain.ports import ArtifactStore, EventValidator, JourneyStore
from traceome.domain.report import ExplanatorySynthesis, report_basis_digest
from traceome.domain.review import ReviewDecision, ReviewReceipt, ReviewRequest

RUN_ID = "11111111-1111-4111-8111-111111111111"
PLAN_ID = "22222222-2222-4222-8222-222222222222"
TARGET_LIST_ID = "33333333-3333-4333-8333-333333333333"
REPORT_ID = "44444444-4444-4444-8444-444444444444"
REQ_ID = "55555555-5555-4555-8555-555555555555"
EVT_1 = "66666666-6666-4666-8666-666666666666"
EVT_2 = "77777777-7777-4777-8777-777777777777"
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
TS = "2026-11-30T21:00:00.000000Z"


def _artifact_ref() -> ArtifactReference:
    return ArtifactReference(
        artifact_id=f"sha256:{DIGEST_A}",
        byte_count=1024,
        journey_id=RUN_ID,
        media_type="application/gzip",
        source_event_id=EVT_1,
    )


def _receipt(action: str = "approve", basis_digest: str = DIGEST_A) -> ReviewReceipt:
    return ReviewReceipt(
        request_event_id=EVT_1,
        decision_event_id=EVT_2,
        decision=ReviewDecision(
            request_id=REQ_ID,
            basis_digest=basis_digest,
            action=action,  # type: ignore[arg-type]
            decided_by="dr-ada",
        ),
        destination="stage",
    )


def _fastq() -> FastqInput:
    return FastqInput(location="/data/HG001_R1.fastq.gz", byte_count=1024, mtime_ns=1)


def _pointer() -> EventPointer:
    return EventPointer(
        source_event_id=EVT_1, event_type="VariantObserved", content_digest=DIGEST_A
    )


def test_run_request_and_target_site_invariants() -> None:
    req = RunRequest(
        run_id=RUN_ID,
        sample_id="HG001",
        fastq_inputs=(_fastq(),),
        paper_artifacts=(_artifact_ref(),),
        target_hints=("BRAF V600E",),
        research_question="Check BRAF V600E in HG001",
        requested_by="dr-ada",
        requested_at=TS,
    )
    assert len(req.fastq_inputs) == 1

    with pytest.raises(ValidationError):
        RunRequest(
            run_id=RUN_ID,
            sample_id="HG001",
            fastq_inputs=(),
            research_question="Missing fastq",
            requested_by="dr-ada",
            requested_at=TS,
        )

    with pytest.raises(ValidationError, match="Cited"):
        TargetSite(
            label="BRAF V600E",
            source="paper_discovered",
            stated_assembly="hg19",
            gene="BRAF",
            change="p.Val600Glu",
        )

    with pytest.raises(ValidationError, match="contig"):
        TargetSite(
            label="site-1",
            source="user_request",
            stated_assembly=None,
            position=1234,
        )
    with pytest.raises(ValidationError):
        TargetSite(
            label="site-0",
            source="user_request",
            stated_assembly=None,
            contig="chr1",
            position=0,
        )
    with pytest.raises(ValidationError, match="ref/alt"):
        TargetSite(
            label="orphan-ref",
            source="user_request",
            stated_assembly=None,
            ref="C",
        )
    with pytest.raises(ValidationError, match="gene"):
        TargetSite(
            label="orphan-change",
            source="user_request",
            stated_assembly=None,
            change="p.Val600Glu",
        )

    with pytest.raises(ValidationError):
        TargetSite.model_validate({"label": "site-1", "source": "user_request"})

    paper = "Paper reports BRAF p.Val600Glu on hg19."
    cited = ground_cited(
        paper, EVT_1, "BRAF p.Val600Glu", "BRAF", observed_ranges=[(0, len(paper))]
    )
    assert isinstance(cited, Cited)
    site = TargetSite(
        label="BRAF p.Val600Glu",
        source="paper_discovered",
        stated_assembly="hg19",
        contig="chr7",
        position=140453136,
        ref="A",
        alt="T",
        gene="BRAF",
        change="p.Val600Glu",
        citations=(cited,),
    )
    target_list = TargetList(
        target_list_id=TARGET_LIST_ID,
        run_id=RUN_ID,
        targets=(site,),
        basis_digest=DIGEST_A,
    )
    assert target_list.targets[0].stated_assembly == "hg19"
    for alias in ("BRAF V600E", "OTHER", "BRAF p.Val600Glu (chr7:141 A>T)"):
        data = target_list.model_dump(mode="json")
        data["targets"][0]["label"] = alias
        with pytest.raises(ValidationError, match="paper label"):
            TargetList.model_validate(data)


def test_approved_execution_plan_enforces_exact_adr_0038_binding() -> None:
    plan = ApprovedExecutionPlan(
        parameters=execution_parameters(),
        reference_selection=selected_reference("GRCh38.p14"),
        plan_id=PLAN_ID,
        run_id=RUN_ID,
        reference_genome="GRCh38.p14",
        run_assembly=RunAssembly(accession="GRCh38.p14"),
        pipeline_name="parabricks-fq2bam-haplotypecaller",
        fastq_inputs=(_fastq(),),
        plan_digest=DIGEST_A,
        approval_receipt=_receipt("approve", DIGEST_A),
        supersedes_event_id=EVT_1,
    )
    with pytest.raises(ValidationError, match="frozen"):
        plan.parameters.h100_disk_gib = 8
    with pytest.raises(ValidationError, match="gpu_capacity"):
        plan.validated_copy(update={"parameters": {"h100_disk_gib": 250, "cpu_disk_gib": 100}})
    with pytest.raises(ValidationError, match="Reference selection"):
        plan.validated_copy(update={"reference_selection": selected_reference("GCF_123456789.1")})

    with pytest.raises(ValidationError, match="'approve'"):
        ApprovedExecutionPlan(
            parameters=execution_parameters(),
            reference_selection=selected_reference("GRCh38.p14"),
            plan_id=PLAN_ID,
            run_id=RUN_ID,
            reference_genome="GRCh38.p14",
            run_assembly=RunAssembly(accession="GRCh38.p14"),
            pipeline_name="parabricks",
            fastq_inputs=(_fastq(),),
            plan_digest=DIGEST_A,
            approval_receipt=_receipt("continue", DIGEST_A),
        )

    with pytest.raises(ValidationError, match="basis_digest"):
        ApprovedExecutionPlan(
            parameters=execution_parameters(),
            reference_selection=selected_reference("GRCh38.p14"),
            plan_id=PLAN_ID,
            run_id=RUN_ID,
            reference_genome="GRCh38.p14",
            run_assembly=RunAssembly(accession="GRCh38.p14"),
            pipeline_name="parabricks",
            fastq_inputs=(_fastq(),),
            plan_digest=DIGEST_A,
            approval_receipt=_receipt("approve", DIGEST_B),
        )

    with pytest.raises(ValidationError, match="reuse_source requires stage2_reuse_key"):
        ApprovedExecutionPlan(
            parameters=execution_parameters(),
            reference_selection=selected_reference("GRCh38.p14"),
            plan_id=PLAN_ID,
            run_id=RUN_ID,
            reference_genome="GRCh38.p14",
            run_assembly=RunAssembly(accession="GRCh38.p14"),
            pipeline_name="parabricks",
            fastq_inputs=(_fastq(),),
            plan_digest=DIGEST_A,
            approval_receipt=_receipt("approve", DIGEST_A),
            stage2_reuse_key=None,
            reuse_source=Stage2ReusePointer(
                receipt_digest="d" * 64,
                reuse_key=DIGEST_A,
                run_id=RUN_ID,
                plan_id=PLAN_ID,
                reference_genome="GRCh38.p14",
                bucket="traceome-demo",
                receipt_key="runs/abc/receipt.json",
                output_prefix="runs/abc/outputs/",
                image="cr.eu-north1.nebius.cloud/ns/worker:p6a",
            ),
        )


def test_outputs_investigation_and_grounded_report_bindings() -> None:
    proof = ArtifactProof(
        identity=ArtifactIdentity(byte_count=512, sha256=DIGEST_A),
        location="s3://bucket/out.g.vcf.gz",
        producer="parabricks-worker",
        expected_identity=None,
    )
    outputs = VerifiedExecutionOutputs(
        execution_summary=execution_summary(),
        run_id=RUN_ID,
        plan_id=PLAN_ID,
        plan_digest=DIGEST_A,
        reference_genome="GRCh38.p14",
        run_assembly=RunAssembly(accession="GRCh38.p14"),
        outputs=(proof,),
    )
    assert outputs.reference_genome == "GRCh38.p14"

    inv_no_gate = InvestigationOutcome(
        run_id=RUN_ID,
        target_list_id=TARGET_LIST_ID,
        reference_genome="GRCh38.p14",
        findings=minimal_findings(),
        evidence_pointers=(_pointer(),),
        basis_digest=DIGEST_A,
        approval_receipt=None,
    )
    assert inv_no_gate.approval_receipt is None

    inv_approved = InvestigationOutcome(
        run_id=RUN_ID,
        target_list_id=TARGET_LIST_ID,
        reference_genome="GRCh38.p14",
        findings=minimal_findings(),
        evidence_pointers=(_pointer(),),
        basis_digest=DIGEST_A,
        approval_receipt=_receipt("approve", DIGEST_A),
    )
    assert inv_approved.approval_receipt is not None

    with pytest.raises(ValidationError):
        InvestigationOutcome.model_validate(
            {
                "run_id": RUN_ID,
                "target_list_id": TARGET_LIST_ID,
                "reference_genome": "GRCh38.p14",
                "evidence_pointers": [_pointer().model_dump(mode="json")],
                "basis_digest": DIGEST_A,
            }
        )

    for bad_action in ("reject", "abort", "retry", "continue"):
        with pytest.raises(ValidationError, match="'approve'"):
            InvestigationOutcome(
                run_id=RUN_ID,
                target_list_id=TARGET_LIST_ID,
                reference_genome="GRCh38.p14",
                findings=minimal_findings(),
                evidence_pointers=(_pointer(),),
                basis_digest=DIGEST_A,
                approval_receipt=_receipt(bad_action, DIGEST_A),
            )

    with pytest.raises(ValidationError, match="basis_digest"):
        InvestigationOutcome(
            run_id=RUN_ID,
            target_list_id=TARGET_LIST_ID,
            reference_genome="GRCh38.p14",
            findings=minimal_findings(),
            evidence_pointers=(_pointer(),),
            basis_digest=DIGEST_A,
            approval_receipt=_receipt("approve", DIGEST_B),
        )

    sections = minimal_sections()
    digest = report_basis_digest(sections, (_pointer(),), ())
    report = GroundedReport(
        report_id=REPORT_ID,
        run_id=RUN_ID,
        basis_digest=digest,
        evidence_pointers=(_pointer(),),
        sections=sections,
        approval_receipt=_receipt("approve", digest),
    )
    synthesis = ExplanatorySynthesis(
        report_id=report.report_id,
        basis_digest=report.basis_digest,
        narrative="Observed 0 ALT reads at chr7:140753336.",
        disclaimer="Explanatory prose only; see GroundedReport for verified facts.",
    )
    assert synthesis.basis_digest == report.basis_digest

    for action, approved, published, match in (
        ("continue", digest, digest, "'approve'"),
        ("approve", DIGEST_B, digest, "basis_digest"),
        ("approve", DIGEST_A, DIGEST_A, "cover the published sections"),
    ):
        with pytest.raises(ValidationError, match=match):
            GroundedReport(
                report_id=REPORT_ID,
                run_id=RUN_ID,
                basis_digest=published,
                evidence_pointers=(_pointer(),),
                sections=sections,
                approval_receipt=_receipt(action, approved),
            )


def test_stage_outcome_discriminated_union_json_roundtrip_and_invalid_kind() -> None:
    adapter: TypeAdapter[StageOutcome[TargetList]] = TypeAdapter(StageOutcome[TargetList])
    target_list = TargetList(
        target_list_id=TARGET_LIST_ID,
        run_id=RUN_ID,
        targets=(),
        basis_digest=DIGEST_A,
    )
    completed = StageCompleted[TargetList](handoff=target_list)
    paused = StagePausedForReview(
        review_request=ReviewRequest(
            kind="gate1",
            request_id=REQ_ID,
            stage="planning",
            reason="Confirm targets",
            basis_digest=DIGEST_A,
            legal_actions=("approve", "abort"),
            action_destinations={"approve": "stage", "abort": "stop"},
            consequences={"approve": "Continue.", "abort": "Stop."},
            subject=gate1_subject(),
        )
    )
    stopped = StageStopped(
        fault=Fault(
            stage="planning",
            step="ncbi",
            fault_class="exhausted",
            original_class="transient",
            route="stop",
            detail="NCBI unreachable",
            invariant_id=None,
        )
    )

    for outcome in (completed, paused, stopped):
        raw_json = adapter.dump_json(outcome)
        restored = adapter.validate_json(raw_json)
        assert restored == outcome

    with pytest.raises(ValidationError):
        adapter.validate_json('{"kind": "unknown_kind"}')
    with pytest.raises(ValidationError):
        adapter.validate_json('{"handoff": {}}')


def test_domain_ports_are_runtime_checkable_protocols() -> None:
    class _Validator:
        def validate_append(self, prefix: Sequence[JourneyEvent], candidate: JourneyEvent) -> None:
            return None

    class _Artifacts:
        def put_bytes(
            self, content: bytes, *, media_type: str, journey_id: str, source_event_id: str
        ) -> ArtifactReference:
            return _artifact_ref()

        def get_bytes(self, reference: ArtifactReference) -> bytes:
            return b""

        def exists(self, content_id: ContentId) -> bool:
            return False

    class _Journey:
        @property
        def journey_id(self) -> str:
            return RUN_ID

        def append(
            self,
            event_type: str,
            payload: Mapping[str, JsonValue],
            *,
            parent_ids: Sequence[str] = (),
            artifact_references: Sequence[ArtifactReference] = (),
            occurred_at: str | None = None,
            event_id: str | None = None,
            expected_count: int | None = None,
        ) -> JourneyEvent:
            raise NotImplementedError

        def events(self) -> tuple[JourneyEvent, ...]:
            return ()

        def get_event(self, event_id: str) -> JourneyEvent | None:
            return None

        def head(self) -> JourneyEvent | None:
            return None

        def bundle_identity(self) -> JourneyBundleIdentity:
            fid = JourneyFileIdentity(
                journey_id=RUN_ID,
                event_count=1,
                byte_count=10,
                journey_sha256=DIGEST_A,
                head_event_id=EVT_1,
                head_event_type="RunRequested",
                head_sha256=DIGEST_A,
            )
            return JourneyBundleIdentity(
                journey=fid,
                artifact_manifest_sha256=DIGEST_B,
                bundle_sha256=compute_bundle_sha256(fid, DIGEST_B),
            )

    assert isinstance(_Validator(), EventValidator)
    assert isinstance(_Artifacts(), ArtifactStore)
    assert isinstance(_Journey(), JourneyStore)


@pytest.mark.parametrize(
    ("hint", "parsed"),
    [
        ("chr17:43,094,464  g>a", ("chr17", 43094464, "G", "A")),
        ("rs80357906", None),
        ("BRAF V600E", None),
        ("BRCA1", None),
        ("chr17:0", ValueError),
        ("chr17:43,09,4464 G>A", ValueError),
        ("chr17:100 C>c", ValueError),
        ("chr17:100 X>Q", ValueError),
        ("rs12a", ValueError),
        ("the BRCA one", ValueError),
    ],
)
def test_target_hint_is_one_closed_shape_or_refused(
    hint: str, parsed: tuple[str, int, str, str] | type[ValueError] | None
) -> None:
    if parsed is ValueError:
        with pytest.raises(ValueError):
            parse_target_hint(hint)
        return
    site = parse_target_hint(hint)
    assert (site.contig, site.position, site.ref, site.alt) == (parsed or (None, None, None, None))


def test_explicit_coordinate_cannot_label_a_different_site() -> None:
    target = parse_target_hint("chr17:43,094,464 G>A")
    with pytest.raises(ValidationError, match="coordinate label"):
        target.validated_copy(update={"position": 221, "ref": "C", "alt": "T"})
