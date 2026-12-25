"""Unit tests for Slice 4A workflow backbone: policies, milestones, cursor, and Coordinator."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError
from tests.support.execution import execution_parameters, execution_summary, selected_reference
from tests.support.reports import minimal_findings, minimal_sections
from tests.support.reviews import gate1_subject, gate3_subject

from traceome.domain.contracts import ArtifactIdentity, ArtifactProof, canonical_json_digest
from traceome.domain.events import EventPointer, JourneyEvent
from traceome.domain.faults import Fault
from traceome.domain.handoffs import (
    ApprovedExecutionPlan,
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
)
from traceome.domain.ports import JourneyStore
from traceome.domain.report import ExplanatorySynthesis, report_basis_digest
from traceome.domain.review import ReviewDecision, ReviewReceipt, ReviewRequest
from traceome.domain.vocab import StageName
from traceome.engine.review import ReviewEngine
from traceome.engine.store import EventValidationError, LocalFileStore
from traceome.interfaces.runtime import STAGE_FAULT_OPTIONS
from traceome.workflows.agent_loop import WORKFLOW_LOOP_POLICY, loop_for
from traceome.workflows.coordinator import (
    Coordinator,
    PlanningHandoff,
    ReportingHandoff,
    RunCompletion,
    StageRunners,
)
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.milestones import (
    EXECUTION_OUTPUTS_VERIFIED_EVENT,
    EXECUTION_PLAN_APPROVED_EVENT,
    EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
    GROUNDED_REPORT_PUBLISHED_EVENT,
    INVESTIGATION_OUTCOME_RECORDED_EVENT,
    RUN_REQUESTED_EVENT,
    RUN_STOPPED_EVENT,
    TARGET_LIST_PUBLISHED_EVENT,
    MilestoneEventValidator,
    MilestoneProjectionCursor,
    project_milestones,
)
from traceome.workflows.policies import (
    DEFAULT_WORKFLOW_FAILURE_POLICY,
    EXECUTION_ESTIMATOR_POLICY,
    INVESTIGATION_POLICY,
    PAPER_INTAKE_POLICY,
    REPORTING_POLICY,
    ExecutionEstimatorPolicy,
    InvestigationPolicy,
)

UTC = "2026-12-01T12:00:00.000000Z"


def _make_store(tmp_path: Path) -> tuple[LocalFileStore, RunRequest, JourneyEvent]:
    store = LocalFileStore(
        tmp_path / "run",
        validators=[MilestoneEventValidator()],
    )
    run_id = store.journey_id
    src_event = str(uuid4())
    fastq_ref_path = tmp_path / "fastq_ref_R1.fastq"
    fastq_ref_path.write_bytes(b"@read1\nACGT\n+\nIIII\n")
    fastq_ref = inspect_fastq_input(str(fastq_ref_path))
    req = RunRequest(
        run_id=run_id,
        sample_id="NA12878",
        fastq_inputs=(fastq_ref,),
        research_question="Check BRCA1 variant on GRCh38",
        requested_by="researcher@lab.org",
        requested_at=UTC,
    )
    req_event = store.append(
        RUN_REQUESTED_EVENT,
        req.model_dump(mode="json"),
        event_id=src_event,
    )
    return store, req, req_event


def _approve_gate(
    store: LocalFileStore,
    *,
    stage: StageName,
    basis_digest: str,
    reason: str = "Review required",
    parent_ids: tuple[str, ...] = (),
    synthesis: ExplanatorySynthesis | None = None,
) -> ReviewReceipt:
    engine = ReviewEngine(store)
    req = ReviewRequest(
        kind="gate3" if stage == "reporting" else "gate1",
        subject=gate3_subject(
            basis_digest, report_id=synthesis.report_id, synthesis=synthesis.model_dump(mode="json")
        )
        if synthesis
        else (gate3_subject(basis_digest) if stage == "reporting" else gate1_subject()),
        request_id=str(uuid4()),
        stage=stage,
        reason=reason,
        basis_digest=basis_digest,
        legal_actions=("approve", "reject", "abort"),
        action_destinations={"approve": "stage", "reject": "stage", "abort": "stop"},
        consequences={
            "approve": "Proceed to next stage.",
            "reject": "Revise stage proposal.",
            "abort": "Stop run permanently.",
        },
    )
    req_event = engine.request_review(req, parent_ids=parent_ids)
    decision = ReviewDecision(
        request_id=req.request_id,
        basis_digest=basis_digest,
        action="approve",
        decided_by="researcher@lab.org",
    )
    receipt, fresh = engine.record_decision(req_event.event_id, decision)
    assert fresh is True
    return receipt


def _build_plan(
    store: LocalFileStore,
    req: RunRequest,
    *,
    reference_genome: str = "GCF_000001405.40",
    supersedes_event_id: str | None = None,
) -> ApprovedExecutionPlan:
    plan_id = str(uuid4())
    plan_digest = canonical_json_digest(
        {"plan_id": plan_id, "reference_genome": reference_genome, "sample_id": req.sample_id}
    )
    receipt = _approve_gate(
        store,
        stage="planning",
        basis_digest=plan_digest,
        reason="Approve Parabricks plan",
    )
    return ApprovedExecutionPlan(
        parameters=execution_parameters(),
        reference_selection=selected_reference(reference_genome),
        plan_id=plan_id,
        run_id=req.run_id,
        reference_genome=reference_genome,
        run_assembly=RunAssembly(accession=reference_genome),
        pipeline_name="parabricks-germline-gvcf",
        fastq_inputs=req.fastq_inputs,
        plan_digest=plan_digest,
        approval_receipt=receipt,
        supersedes_event_id=supersedes_event_id,
    )


def _build_targets(
    req: RunRequest,
    *,
    labels: tuple[str, ...] = ("rs1234",),
    supersedes_event_id: str | None = None,
) -> TargetList:
    sites = tuple(
        TargetSite(
            label=label,
            source="user_request",
            stated_assembly="GRCh38",
            contig="chr17",
            position=43094464 + idx,
        )
        for idx, label in enumerate(labels)
    )
    return TargetList(
        target_list_id=str(uuid4()),
        run_id=req.run_id,
        targets=sites,
        basis_digest=canonical_json_digest({"labels": list(labels)}),
        supersedes_event_id=supersedes_event_id,
    )


def _build_outputs(plan: ApprovedExecutionPlan) -> VerifiedExecutionOutputs:
    gvcf_ident = ArtifactIdentity(byte_count=4096, crc32c="4waSgw==")
    proof = ArtifactProof(
        identity=gvcf_ident,
        location="s3://traceome-runs/sample.g.vcf.gz",
        producer="parabricks-worker",
        expected_identity=gvcf_ident,
    )
    return VerifiedExecutionOutputs(
        execution_summary=execution_summary(),
        run_id=plan.run_id,
        plan_id=plan.plan_id,
        plan_digest=plan.plan_digest,
        reference_genome=plan.reference_genome,
        run_assembly=plan.run_assembly,
        outputs=(proof,),
    )


def _build_investigation(
    outputs: VerifiedExecutionOutputs,
    targets: TargetList,
    evidence_event: JourneyEvent,
) -> InvestigationOutcome:
    basis = canonical_json_digest(
        {"target_list_id": targets.target_list_id, "ref": outputs.reference_genome}
    )
    return InvestigationOutcome(
        run_id=outputs.run_id,
        target_list_id=targets.target_list_id,
        reference_genome=outputs.reference_genome,
        findings=minimal_findings(),
        evidence_pointers=(EventPointer.at(evidence_event),),
        basis_digest=basis,
        approval_receipt=None,
    )


def _build_report_and_synthesis(
    store: LocalFileStore,
    outcome: InvestigationOutcome,
    evidence_event: JourneyEvent,
) -> tuple[GroundedReport, ExplanatorySynthesis]:
    report_id = str(uuid4())
    sections = minimal_sections(run_id=outcome.run_id, target_list_id=outcome.target_list_id)
    basis = report_basis_digest(sections, (EventPointer.at(evidence_event),), ())
    synthesis = ExplanatorySynthesis(
        report_id=report_id,
        basis_digest=basis,
        narrative="Observed 1 target site against GRCh38 with confirmed reference coverage.",
        disclaimer=REPORTING_POLICY.mandatory_disclaimer,
    )
    receipt = _approve_gate(
        store,
        stage="reporting",
        basis_digest=basis,
        reason="Approve GroundedReport",
        synthesis=synthesis,
    )
    report = GroundedReport(
        report_id=report_id,
        run_id=outcome.run_id,
        basis_digest=basis,
        evidence_pointers=(EventPointer.at(evidence_event),),
        sections=sections,
        approval_receipt=receipt,
    )
    return report, synthesis


def test_workflow_policies_sparse_overrides_and_monitored_baselines() -> None:
    default = WORKFLOW_LOOP_POLICY.default
    assert loop_for("reference_planner").settings == default
    assert loop_for("report_explainer").settings == default
    assert loop_for("paper_reader").settings.ask_researcher is True
    assert loop_for("paper_reader").settings.request_limit == default.request_limit
    investigation = loop_for("investigation_agent")
    assert investigation.settings.tool_calls_limit > default.tool_calls_limit
    assert investigation.settings.progress == "state_epoch"
    assert investigation.mutating_tools == {"group_rows_by_filter", "flag_for_researcher_review"}
    assert default.failure_policy == DEFAULT_WORKFLOW_FAILURE_POLICY
    layers = (default, *WORKFLOW_LOOP_POLICY.roles.values())
    assert {layer.total_tokens_limit for layer in layers} == {None}

    assert EXECUTION_ESTIMATOR_POLICY.gpu_timeout_seconds == 14_400
    assert EXECUTION_ESTIMATOR_POLICY.cpu_timeout_seconds == 14_400
    assert EXECUTION_ESTIMATOR_POLICY.outputs.bam_download is False
    assert INVESTIGATION_POLICY.minimum_genotype_quality == 20
    assert INVESTIGATION_POLICY.minimum_depth == 10
    assert INVESTIGATION_POLICY.default_page_limit == 25
    assert INVESTIGATION_POLICY.max_page_limit == 50
    assert PAPER_INTAKE_POLICY.id_chunk_size == 10
    assert REPORTING_POLICY.explanation_exception_cap == 25

    with pytest.raises(ValueError, match="unknown workflow agent role"):
        loop_for("unknown_role")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="compute timeouts"):
        ExecutionEstimatorPolicy(gpu_timeout_seconds=60)
    with pytest.raises(ValueError, match="default_page_limit"):
        InvestigationPolicy(default_page_limit=60, max_page_limit=50)


def test_milestones_incremental_cursor_matches_full_fold_and_preserves_gvcf_on_target_amendment(
    tmp_path: Path,
) -> None:
    store, req, _ = _make_store(tmp_path)
    cursor = MilestoneProjectionCursor(store)

    plan = _build_plan(store, req)
    plan_ev = store.append(EXECUTION_PLAN_APPROVED_EVENT, plan.model_dump(mode="json"))
    targets_v1 = _build_targets(req, labels=("rs1234",))
    targets_v1_ev = store.append(TARGET_LIST_PUBLISHED_EVENT, targets_v1.model_dump(mode="json"))

    store.append("ModelTurnRecorded", {"role": "reference_planner", "request_number": 1})

    outputs = _build_outputs(plan)
    outputs_ev = store.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, outputs.model_dump(mode="json"))

    outcome_v1 = _build_investigation(outputs, targets_v1, outputs_ev)
    store.append(INVESTIGATION_OUTCOME_RECORDED_EVENT, outcome_v1.model_dump(mode="json"))

    state = cursor.current()
    assert state == project_milestones(store.events())
    assert state.approved_plan_event_id == plan_ev.event_id
    assert state.verified_outputs == outputs
    assert state.investigation_outcome == outcome_v1

    targets_v2 = _build_targets(
        req,
        labels=("rs1234", "rs5678"),
        supersedes_event_id=targets_v1_ev.event_id,
    )
    store.append(TARGET_LIST_PUBLISHED_EVENT, targets_v2.model_dump(mode="json"))
    after_target_amend = cursor.current()
    assert after_target_amend == project_milestones(store.events())
    assert after_target_amend.target_list == targets_v2
    assert after_target_amend.verified_outputs == outputs
    assert after_target_amend.investigation_outcome is None
    assert targets_v1_ev.event_id in after_target_amend.superseded_event_ids

    receipt_same = _approve_gate(
        store, stage="planning", basis_digest=plan.plan_digest, reason="Target-only re-approval"
    )
    plan_same_digest = plan.model_copy(
        update={
            "plan_id": str(uuid4()),
            "approval_receipt": receipt_same,
            "supersedes_event_id": plan_ev.event_id,
        }
    )
    plan_same_ev = store.append(
        EXECUTION_PLAN_APPROVED_EVENT, plan_same_digest.model_dump(mode="json")
    )
    after_same_digest = cursor.current()
    assert after_same_digest.verified_outputs == outputs

    plan_diff_digest = _build_plan(
        store,
        req,
        reference_genome="GCF_000001405.40",
        supersedes_event_id=plan_same_ev.event_id,
    )
    assert plan_diff_digest.plan_digest != plan.plan_digest
    plan_diff_ev = store.append(
        EXECUTION_PLAN_APPROVED_EVENT, plan_diff_digest.model_dump(mode="json")
    )
    after_diff_digest = cursor.current()
    assert after_diff_digest.verified_outputs is None

    plan_v2 = _build_plan(
        store,
        req,
        reference_genome="GCF_009914755.1",
        supersedes_event_id=plan_diff_ev.event_id,
    )
    store.append(EXECUTION_PLAN_APPROVED_EVENT, plan_v2.model_dump(mode="json"))
    after_plan_amend = cursor.current()
    assert after_plan_amend == project_milestones(store.events())
    assert after_plan_amend.approved_plan == plan_v2
    assert after_plan_amend.verified_outputs is None
    assert plan_ev.event_id in after_plan_amend.superseded_event_ids


def test_milestone_validator_rejects_mismatched_lineage(tmp_path: Path) -> None:
    store, req, _ = _make_store(tmp_path)
    plan = _build_plan(store, req)
    store.append(EXECUTION_PLAN_APPROVED_EVENT, plan.model_dump(mode="json"))

    bogus_plan = plan.model_copy(update={"plan_id": str(uuid4())})
    bad_outputs = _build_outputs(bogus_plan)
    with pytest.raises(EventValidationError, match="must match active ApprovedExecutionPlan"):
        store.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, bad_outputs.model_dump(mode="json"))

    store.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, _build_outputs(plan).model_dump(mode="json"))
    with pytest.raises(EventValidationError, match="supersedes_event_id"):
        store.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, _build_outputs(plan).model_dump(mode="json"))

    with pytest.raises(EventValidationError, match="only be recorded once"):
        store.append(RUN_REQUESTED_EVENT, req.model_dump(mode="json"))

    forged_digest = canonical_json_digest({"forged": True})
    forged_receipt = ReviewReceipt(
        request_event_id=str(uuid4()),
        decision_event_id=str(uuid4()),
        decision=ReviewDecision(
            request_id=str(uuid4()),
            basis_digest=forged_digest,
            action="approve",
            decided_by="attacker@evil.org",
        ),
        destination="stage",
    )
    forged_plan = ApprovedExecutionPlan(
        parameters=execution_parameters(),
        reference_selection=selected_reference("GCF_999999999.1"),
        plan_id=str(uuid4()),
        run_id=req.run_id,
        reference_genome="GCF_999999999.1",
        run_assembly=RunAssembly(accession="GCF_999999999.1"),
        pipeline_name="parabricks-germline-gvcf",
        fastq_inputs=req.fastq_inputs,
        plan_digest=forged_digest,
        approval_receipt=forged_receipt,
        supersedes_event_id=None,
    )
    with pytest.raises(EventValidationError, match="not recorded in this Journey"):
        store.append(EXECUTION_PLAN_APPROVED_EVENT, forged_plan.model_dump(mode="json"))

    replacement = _build_plan(store, req, reference_genome="GCF_009914755.1")
    with pytest.raises(EventValidationError, match="without setting supersedes_event_id"):
        store.append(EXECUTION_PLAN_APPROVED_EVENT, replacement.model_dump(mode="json"))


def test_milestone_cursor_resets_cleanly_if_store_prefix_changes(tmp_path: Path) -> None:
    store_a, _, _ = _make_store(tmp_path / "a")
    store_b, req_b, _ = _make_store(tmp_path / "b")

    class _SwappableStore:
        def __init__(self, inner: JourneyStore) -> None:
            self.inner = inner

        def events(self) -> tuple[JourneyEvent, ...]:
            return self.inner.events()

        def __getattr__(self, name: str) -> Any:
            return getattr(self.inner, name)

    swappable = _SwappableStore(store_a)
    cursor = MilestoneProjectionCursor(swappable)  # type: ignore[arg-type]
    assert cursor.current().run_request is not None

    swappable.inner = store_b
    refreshed = cursor.current()
    assert refreshed.run_request == req_b


def test_coordinator_happy_path_pause_resume_and_stage4_replan(tmp_path: Path) -> None:
    store, _req, _ = _make_store(tmp_path)
    calls: list[str] = []
    gate1_paused_once = False
    replan_done = False

    async def planning(request: RunRequest, journey: JourneyStore) -> StageOutcome[PlanningHandoff]:
        nonlocal gate1_paused_once
        calls.append("planning")
        if not gate1_paused_once:
            gate1_paused_once = True
            engine = ReviewEngine(journey)
            review_req = ReviewRequest(
                kind="gate1",
                request_id=str(uuid4()),
                stage="planning",
                reason="Approve Stage 1 execution plan",
                basis_digest="a" * 64,
                legal_actions=("approve", "abort"),
                action_destinations={"approve": "stage", "abort": "stop"},
                consequences={"approve": "Continue planning.", "abort": "Stop run."},
                subject=gate1_subject(),
            )
            engine.request_review(review_req)
            return StagePausedForReview(review_request=review_req)

        plan = _build_plan(store, request)
        targets = _build_targets(request)
        journey.append(EXECUTION_PLAN_APPROVED_EVENT, plan.model_dump(mode="json"))
        journey.append(TARGET_LIST_PUBLISHED_EVENT, targets.model_dump(mode="json"))
        return StageCompleted(handoff=PlanningHandoff(approved_plan=plan, target_list=targets))

    def execution(
        plan: ApprovedExecutionPlan, journey: JourneyStore
    ) -> StageOutcome[VerifiedExecutionOutputs]:
        calls.append("execution")
        outputs = _build_outputs(plan)
        journey.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, outputs.model_dump(mode="json"))
        return StageCompleted(handoff=outputs)

    async def investigation(
        outputs: VerifiedExecutionOutputs,
        target_list: TargetList,
        journey: JourneyStore,
    ) -> StageOutcome[InvestigationOutcome]:
        calls.append("investigation")
        head = journey.head()
        assert head is not None
        prev_id = project_milestones(journey.events()).investigation_outcome_event_id
        outcome = _build_investigation(outputs, target_list, head).model_copy(
            update={"supersedes_event_id": prev_id}
        )
        journey.append(INVESTIGATION_OUTCOME_RECORDED_EVENT, outcome.model_dump(mode="json"))
        return StageCompleted(handoff=outcome)

    async def reporting(
        outcome: InvestigationOutcome,
        journey: JourneyStore,
    ) -> StageOutcome[ReportingHandoff]:
        nonlocal replan_done
        calls.append("reporting")
        if not replan_done:
            replan_done = True
            engine = ReviewEngine(journey)
            gate3 = ReviewRequest(
                kind="gate3",
                request_id=str(uuid4()),
                stage="reporting",
                reason="Review Gate 3 report",
                basis_digest="b" * 64,
                legal_actions=("approve", "replan", "abort"),
                action_destinations={"approve": "stage", "replan": "stage", "abort": "stop"},
                consequences={
                    "approve": "Publish GroundedReport.",
                    "replan": "Return to Stage 3 Investigation.",
                    "abort": "Stop run.",
                },
                subject=gate3_subject("b" * 64),
            )
            engine.request_review(gate3)
            return StagePausedForReview(review_request=gate3)

        head = journey.head()
        assert head is not None
        report, synthesis = _build_report_and_synthesis(store, outcome, head)
        journey.append(GROUNDED_REPORT_PUBLISHED_EVENT, report.model_dump(mode="json"))
        journey.append(EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT, synthesis.model_dump(mode="json"))
        return StageCompleted(
            handoff=ReportingHandoff(grounded_report=report, explanatory_synthesis=synthesis)
        )

    coordinator = Coordinator(
        StageRunners(
            planning=planning,
            execution=execution,
            investigation=investigation,
            reporting=reporting,
            fault_options=STAGE_FAULT_OPTIONS,
        )
    )

    out1 = asyncio.run(coordinator.advance(store))
    assert isinstance(out1, StagePausedForReview)
    assert out1.review_request.stage == "planning"
    assert calls == ["planning"]

    out1_again = asyncio.run(coordinator.advance(store))
    assert isinstance(out1_again, StagePausedForReview)
    assert calls == ["planning"]

    engine = ReviewEngine(store)
    pending_g1 = engine.project().pending_for_stage("planning")[0]
    engine.record_decision(
        pending_g1.request_event_id,
        ReviewDecision(
            request_id=pending_g1.request.request_id,
            basis_digest=pending_g1.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    out2 = asyncio.run(coordinator.advance(store))
    assert isinstance(out2, StagePausedForReview)
    assert out2.review_request.stage == "reporting"
    assert calls == ["planning", "planning", "execution", "investigation", "reporting"]

    pending_g3 = engine.project().pending_for_stage("reporting")[0]
    engine.record_decision(
        pending_g3.request_event_id,
        ReviewDecision(
            request_id=pending_g3.request.request_id,
            basis_digest=pending_g3.request.basis_digest,
            action="replan",
            decided_by="researcher@lab.org",
        ),
    )
    out3 = asyncio.run(coordinator.advance(store))
    assert isinstance(out3, StageCompleted)
    assert isinstance(out3.handoff, RunCompletion)
    assert out3.handoff.explanatory_synthesis is not None
    assert calls == [
        "planning",
        "planning",
        "execution",
        "investigation",
        "reporting",
        "investigation",
        "reporting",
    ]


def test_coordinator_stops_on_abort_or_missing_milestone_publication(tmp_path: Path) -> None:
    store, _req, _ = _make_store(tmp_path)

    async def buggy_planning(
        request: RunRequest, journey: JourneyStore
    ) -> StageOutcome[PlanningHandoff]:
        # Bug: returns StageCompleted without appending ExecutionPlanApproved / TargetListPublished!
        plan = _build_plan(store, request)
        targets = _build_targets(request)
        return StageCompleted(handoff=PlanningHandoff(approved_plan=plan, target_list=targets))

    def unused_exec(
        plan: ApprovedExecutionPlan, journey: JourneyStore
    ) -> StageOutcome[VerifiedExecutionOutputs]:
        raise AssertionError("should not be reached")

    async def unused_inv(
        outputs: VerifiedExecutionOutputs, target_list: TargetList, journey: JourneyStore
    ) -> StageOutcome[InvestigationOutcome]:
        raise AssertionError("should not be reached")

    async def unused_rep(
        outcome: InvestigationOutcome, journey: JourneyStore
    ) -> StageOutcome[ReportingHandoff]:
        raise AssertionError("should not be reached")

    coordinator = Coordinator(
        StageRunners(
            planning=buggy_planning,
            execution=unused_exec,
            investigation=unused_inv,
            reporting=unused_rep,
            fault_options=STAGE_FAULT_OPTIONS,
        )
    )
    out = asyncio.run(coordinator.advance(store))
    assert isinstance(out, StageStopped)
    assert out.fault.fault_class == "invariant"
    store.append(RUN_STOPPED_EVENT, out.fault.model_dump(mode="json"))

    async def unused_planning(
        request: RunRequest, journey: JourneyStore
    ) -> StageOutcome[PlanningHandoff]:
        raise AssertionError("an ended run never re-enters a stage")

    ended = Coordinator(
        StageRunners(
            planning=unused_planning,
            execution=unused_exec,
            investigation=unused_inv,
            reporting=unused_rep,
            fault_options=STAGE_FAULT_OPTIONS,
        )
    )
    assert asyncio.run(ended.advance(store)) == out

    store2, _, _ = _make_store(tmp_path / "abort")
    engine = ReviewEngine(store2)
    rev = ReviewRequest(
        kind="gate1",
        request_id=str(uuid4()),
        stage="planning",
        reason="Confirm abort",
        basis_digest="c" * 64,
        legal_actions=("approve", "abort"),
        action_destinations={"approve": "stage", "abort": "stop"},
        consequences={"approve": "Go.", "abort": "Halt."},
        subject=gate1_subject(),
    )
    rev_ev = engine.request_review(rev)
    engine.record_decision(
        rev_ev.event_id,
        ReviewDecision(
            request_id=rev.request_id,
            basis_digest=rev.basis_digest,
            action="abort",
            decided_by="researcher@lab.org",
        ),
    )
    aborted = asyncio.run(coordinator.advance(store2))
    assert isinstance(aborted, StageStopped)
    assert aborted.fault.fault_class == "rejected"
    assert "aborted" in aborted.fault.detail


def test_run_stopped_is_validated_as_a_fault_at_write_time(tmp_path: Path) -> None:
    store, _req, _ = _make_store(tmp_path)
    fault = Fault(
        stage="execution",
        step="submit",
        fault_class="worker_failed",
        original_class="worker_failed",
        route="stop",
        detail="worker refused",
        invariant_id=None,
    )

    def stopped(payload: dict[str, object]) -> JourneyEvent:
        return JourneyEvent.model_validate(
            {
                "event_id": str(uuid4()),
                "journey_id": store.journey_id,
                "event_type": RUN_STOPPED_EVENT,
                "occurred_at": UTC,
                "payload": payload,
            }
        )

    validator = MilestoneEventValidator()
    malformed = {k: v for k, v in fault.model_dump(mode="json").items() if k != "route"}
    with pytest.raises(ValidationError, match="route"):
        validator.validate_append(store.events(), stopped(malformed))
    with pytest.raises(ValueError, match="requires RunRequested"):
        validator.validate_append((), stopped(fault.model_dump(mode="json")))
    validator.validate_append(store.events(), stopped(fault.model_dump(mode="json")))


def test_a_report_requires_the_reviewed_gate_and_only_the_approved_words(tmp_path: Path) -> None:
    store, request, _ = _make_store(tmp_path)
    plan = _build_plan(store, request)
    store.append(EXECUTION_PLAN_APPROVED_EVENT, plan.model_dump(mode="json"))
    targets = _build_targets(request, labels=("A",))
    store.append(TARGET_LIST_PUBLISHED_EVENT, targets.model_dump(mode="json"))
    outputs = _build_outputs(plan)
    verified = store.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, outputs.model_dump(mode="json"))
    outcome = _build_investigation(outputs, targets, verified)
    observed = store.append(INVESTIGATION_OUTCOME_RECORDED_EVENT, outcome.model_dump(mode="json"))
    report, text = _build_report_and_synthesis(store, outcome, observed)
    wrong = _approve_gate(store, stage="planning", basis_digest=report.basis_digest)
    other = report.validated_copy(update={"approval_receipt": wrong})
    with pytest.raises(EventValidationError, match="requires a gate3 approval"):
        store.append(GROUNDED_REPORT_PUBLISHED_EVENT, other.model_dump(mode="json"))
    invalid = _approve_gate(store, stage="reporting", basis_digest=report.basis_digest)
    unbound = report.validated_copy(update={"approval_receipt": invalid})
    with pytest.raises(EventValidationError, match="did not approve this report"):
        store.append(GROUNDED_REPORT_PUBLISHED_EVENT, unbound.model_dump(mode="json"))
    with pytest.raises(EventValidationError, match="no longer stands"):
        store.append(GROUNDED_REPORT_PUBLISHED_EVENT, report.model_dump(mode="json"))
    fresh = _approve_gate(
        store, stage="reporting", basis_digest=report.basis_digest, synthesis=text
    )
    report = report.validated_copy(update={"approval_receipt": fresh})
    store.append(GROUNDED_REPORT_PUBLISHED_EVENT, report.model_dump(mode="json"))
    assert project_milestones(store.events()).published_report is None
    changed = text.validated_copy(update={"narrative": "An unreviewed addition."})
    with pytest.raises(EventValidationError, match="did not approve this explanation"):
        store.append(EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT, changed.model_dump(mode="json"))
    store.append(EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT, text.model_dump(mode="json"))
    assert project_milestones(store.events()).published_report == report
    with pytest.raises(EventValidationError, match="already has a published explanation"):
        store.append(EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT, text.model_dump(mode="json"))
