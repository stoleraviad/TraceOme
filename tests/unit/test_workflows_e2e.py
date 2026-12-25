"""Run the four-stage Coordinator against offline fixtures."""

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.support.journey_harness import drive_to_settled, reporting_model, wire_coordinator
from tests.support.reviews import fault_subject

from traceome.domain.handoffs import (
    StageCompleted,
    StagePausedForReview,
    StageStopped,
)
from traceome.domain.review import PendingReview, ReviewDecision
from traceome.domain.review_subjects import FaultSubject, Gate3Subject
from traceome.domain.vocab import StageName
from traceome.engine.review import ReviewEngine, open_review
from traceome.observability import configure_observability, reset_observability
from traceome.settings import Settings
from traceome.workflows.coordinator import PlanningStageRunner, StageRunners
from traceome.workflows.milestones import (
    EXECUTION_PROPOSAL_COMPILED_EVENT,
    TARGET_LIST_PUBLISHED_EVENT,
    MilestoneProjectionCursor,
    project_milestones,
)
from traceome.workflows.policies import InvestigationPolicy
from traceome.workflows.selection import selection_identity


def test_full_4stage_e2e_happy_path_and_gate3_replan_reuses_gvcf(tmp_path: Path) -> None:
    """Full left-to-right 4-stage E2E + Gate 3 replan back to Stage 3 with ZERO duplicate Stage 2 jobs."""
    store, coordinator, compute, _storage = wire_coordinator(tmp_path)
    cursor = MilestoneProjectionCursor(store)
    engine = ReviewEngine(store)

    step1 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step1, StagePausedForReview)
    assert step1.review_request.stage == "planning"
    assert len(compute.submit_log) == 0

    gate1 = project_milestones(store.events()).reviews.pending_for_stage("planning")[0]
    engine.record_decision(
        gate1.request_event_id,
        ReviewDecision(
            request_id=gate1.request.request_id,
            basis_digest=gate1.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )

    step2 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step2, StagePausedForReview)
    assert step2.review_request.stage == "reporting"
    jobs_after_first_pass = len(compute.submit_log)
    assert jobs_after_first_pass == 2  # 1 CPU prepare_reference + 1 GPU consume_prepared_reference

    ms_before_replan = project_milestones(store.events())
    assert ms_before_replan.investigation_outcome is not None
    first_outcome_event_id = ms_before_replan.investigation_outcome_event_id
    assert first_outcome_event_id is not None

    gate3_a = ms_before_replan.reviews.pending_for_stage("reporting")[0]
    engine.record_decision(
        gate3_a.request_event_id,
        ReviewDecision(
            request_id=gate3_a.request.request_id,
            basis_digest=gate3_a.request.basis_digest,
            action="replan",
            decided_by="researcher@lab.org",
            reason="Double-check hom-ref depth on chr17:43095100 before final publish.",
        ),
    )

    step3 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step3, StagePausedForReview)
    assert step3.review_request.stage == "reporting"
    assert len(compute.submit_log) == jobs_after_first_pass

    ms_after_replan = project_milestones(store.events())
    assert ms_after_replan.investigation_outcome is not None
    assert ms_after_replan.investigation_outcome.supersedes_event_id == first_outcome_event_id
    assert first_outcome_event_id in ms_after_replan.superseded_event_ids

    gate3_b = ms_after_replan.reviews.pending_for_stage("reporting")[0]
    engine.record_decision(
        gate3_b.request_event_id,
        ReviewDecision(
            request_id=gate3_b.request.request_id,
            basis_digest=gate3_b.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )

    final = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(final, StageCompleted)
    report = final.handoff.grounded_report
    synthesis = final.handoff.explanatory_synthesis
    assert report.run_id == store.journey_id
    assert synthesis is not None
    assert synthesis.report_id == report.report_id
    assert synthesis.basis_digest == report.basis_digest
    sections = report.sections
    entries = sections.entries
    assert len(entries) == 2
    assert {e.genotype for e in entries} == {"0/1", "0/0"}
    flow = sections.key_decision_flow
    titles = [line.title for line in flow]
    assert titles[0].startswith("You asked:")
    assert any(t.startswith("Reference planner selected GCF_000001405.40") for t in titles)
    assert any(t == "You chose approve at Gate 1" for t in titles)
    assert all(e.claim and e.asserted_by == ("researcher",) and e.approved_by for e in entries)
    assert {e.verdict for e in entries} == {"verified"}
    assert sections.groups and {g.block for g in sections.groups} == {"verified"}
    assert sections.journey_log_count > len(flow)


@pytest.mark.parametrize(
    ("stage", "actions"),
    [
        ("planning", ("amend", "retry", "abort")),
        ("execution", ("replan", "retry", "abort")),
        ("investigation", ("amend", "retry", "abort")),
        ("reporting", ("amend", "retry", "abort")),
    ],
)
def test_a_stage_crash_pauses_for_review_and_retry_finishes_the_run(
    tmp_path: Path, stage: StageName, actions: tuple[str, ...]
) -> None:
    crashes = [KeyError("note")]

    def crash_once(runners: StageRunners) -> StageRunners:
        real = getattr(runners, stage)

        def crashing(*args: Any) -> Any:
            if crashes:
                raise crashes.pop()
            return real(*args)

        async def crashing_async(*args: Any) -> Any:
            return await crashing(*args)

        runner = crashing if stage == "execution" else crashing_async
        return dataclasses.replace(runners, **{stage: runner})

    store, coordinator, _compute, _storage = wire_coordinator(tmp_path, wrap_runners=crash_once)
    spans_file = tmp_path / "spans.jsonl"
    configure_observability(
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            observability_backend="jsonl",
            observability_jsonl_path=spans_file,
        )
    )
    try:
        paused = drive_to_settled(store, coordinator)
    finally:
        reset_observability()

    assert isinstance(paused, StagePausedForReview)
    request = paused.review_request
    assert (request.kind, request.stage, request.legal_actions) == ("fault", stage, actions)
    assert "KeyError: 'note'" in request.reason
    assert request.subject["fault_class"] == "worker_failed"
    assert store.events()[-1].event_type == "ReviewRequested"
    spans = [json.loads(line) for line in spans_file.read_text().splitlines()]
    assert f"traceome.stage.{stage}" in {s["name"] for s in spans if s.get("status") == "ERROR"}

    ReviewEngine(store).record_decision(
        store.events()[-1].event_id,
        ReviewDecision(
            request_id=request.request_id,
            basis_digest=request.basis_digest,
            action="retry",
            decided_by="researcher@lab.org",
        ),
    )
    assert isinstance(drive_to_settled(store, coordinator), StageCompleted)


@pytest.mark.parametrize(
    ("stage", "published", "amendments"),
    [
        ("planning", "ExecutionPlanApproved", {"targets": ["chr17:43095100"]}),
        ("investigation", "InvestigationOutcomeRecorded", {"drop_targets": ["T-0001"]}),
        ("reporting", "GroundedReportPublished", {"excluded_target_ids": ["T-0001"]}),
    ],
)
@pytest.mark.parametrize("action", ["retry", "amend"])
def test_after_a_crash_retry_keeps_the_gate_approval_and_amend_voids_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: StageName,
    published: str,
    amendments: dict[str, JsonValue],
    action: Literal["retry", "amend"],
) -> None:
    store, coordinator, _compute, _storage = wire_coordinator(
        tmp_path, investigation_policy=InvestigationPolicy(require_gate2=True)
    )
    real_append = store.append
    crashes = [RuntimeError("boom")]

    def append(event_type: str, *args: Any, **kwargs: Any) -> Any:
        if event_type == published and crashes:
            raise crashes.pop()
        return real_append(event_type, *args, **kwargs)

    monkeypatch.setattr(store, "append", append)
    crash = drive_to_settled(store, coordinator)
    assert isinstance(crash, StagePausedForReview)
    assert (crash.review_request.kind, crash.review_request.stage) == ("fault", stage)
    ReviewEngine(store).record_decision(
        store.events()[-1].event_id,
        ReviewDecision(
            request_id=crash.review_request.request_id,
            basis_digest=crash.review_request.basis_digest,
            action=action,
            decided_by="researcher@lab.org",
            amendments=amendments if action == "amend" else {},
        ),
    )
    decided = len(store.events())
    after = asyncio.run(coordinator.advance(store))

    if action == "retry":
        assert store.events()[decided].event_type == published
        return
    assert isinstance(after, StagePausedForReview)
    gate = {"planning": "gate1", "investigation": "gate2", "reporting": "gate3"}[stage]
    assert (after.review_request.kind, after.review_request.stage) == (gate, stage)
    assert published not in {e.event_type for e in store.events()[decided:]}
    done = drive_to_settled(store, coordinator)
    assert isinstance(done, StageCompleted)
    assert done.handoff.grounded_report.sections.entry_count == 1


def test_crash_after_gate2_and_failed_retry_keeps_the_same_review_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, coordinator, _, _ = wire_coordinator(
        tmp_path, investigation_policy=InvestigationPolicy(require_gate2=True)
    )
    persist = store.append
    failures = [RuntimeError("first"), RuntimeError("second")]

    def fail_twice(event_type: str, *args: Any, **kwargs: Any) -> Any:
        if event_type == "InvestigationOutcomeRecorded" and failures:
            raise failures.pop()
        return persist(event_type, *args, **kwargs)

    monkeypatch.setattr(store, "append", fail_twice)
    pending = drive_to_settled(store, coordinator)
    for edit in (False, True):
        assert isinstance(pending, StagePausedForReview)
        question = pending.review_request
        assert (question.kind, question.stage) == ("fault", "investigation")
        receipt, _ = ReviewEngine(store).record_decision(
            store.events()[-1].event_id,
            ReviewDecision(
                request_id=question.request_id,
                basis_digest=question.basis_digest,
                action="amend" if edit else "retry",
                decided_by="Demo reviewer",
                amendments={"drop_targets": ["T-0001"]} if edit else {},
            ),
        )
        pending = asyncio.run(coordinator.advance(store))
    assert isinstance(pending, StagePausedForReview)
    assert pending.review_request.kind == "gate2"
    assert all(e.event_type != "InvestigationOutcomeRecorded" for e in store.events())
    done = drive_to_settled(store, coordinator)
    assert isinstance(done, StageCompleted)
    sections = done.handoff.grounded_report.sections
    (removed,) = sections.unreported
    assert removed.decision_event_id == receipt.decision_event_id
    assert sections.entry_count == 1


def test_full_4stage_e2e_stage1_target_amendment_preserves_plan_digest(tmp_path: Path) -> None:
    """Q3 / Q-B: Amending targets at Gate 1 keeps plan_digest identical while adding a target."""
    store, coordinator, compute, _storage = wire_coordinator(tmp_path)
    cursor = MilestoneProjectionCursor(store)
    engine = ReviewEngine(store)

    step1 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step1, StagePausedForReview)
    gate1_a = project_milestones(store.events()).reviews.pending_for_stage("planning")[0]
    proposals_a = [
        ev for ev in store.events() if ev.event_type == EXECUTION_PROPOSAL_COMPILED_EVENT
    ]
    first_plan_digest = proposals_a[-1].payload["plan_digest"]

    engine.record_decision(
        gate1_a.request_event_id,
        ReviewDecision(
            request_id=gate1_a.request.request_id,
            basis_digest=gate1_a.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"targets": ["rs80357906", "chr17:43095100", "chr17:43095150"]},
            reason="Add one more hom-ref check position on chr17.",
        ),
    )

    step2 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step2, StagePausedForReview)
    assert step2.review_request.stage == "planning"
    gate1_b = project_milestones(store.events()).reviews.pending_for_stage("planning")[0]
    proposals_b = [
        ev for ev in store.events() if ev.event_type == EXECUTION_PROPOSAL_COMPILED_EVENT
    ]
    assert proposals_b[-1].payload["plan_digest"] == first_plan_digest

    engine.record_decision(
        gate1_b.request_event_id,
        ReviewDecision(
            request_id=gate1_b.request.request_id,
            basis_digest=gate1_b.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    step3 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step3, StagePausedForReview)
    assert step3.review_request.stage == "reporting"
    assert len(compute.submit_log) == 2

    gate3 = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    engine.record_decision(
        gate3.request_event_id,
        ReviewDecision(
            request_id=gate3.request.request_id,
            basis_digest=gate3.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    final = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(final, StageCompleted)
    assert final.handoff.grounded_report.sections.entry_count == 3


class _CapturePlanner:
    planning: PlanningStageRunner

    def __call__(self, runners: StageRunners) -> StageRunners:
        self.planning = runners.planning
        return runners


def _approve(engine: ReviewEngine, ask: PendingReview) -> None:
    engine.record_decision(
        ask.request_event_id,
        ReviewDecision(
            request_id=ask.request.request_id,
            basis_digest=ask.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )


@pytest.mark.parametrize("boundary", ["execution", "investigation"])
def test_unreviewed_selection_replacement_stops_before_work(tmp_path: Path, boundary: str) -> None:
    stages = _CapturePlanner()
    store, coordinator, compute, _storage = wire_coordinator(tmp_path, wrap_runners=stages)
    if boundary == "execution":
        assert isinstance(asyncio.run(coordinator.advance(store)), StagePausedForReview)
        state = project_milestones(store.events())
        assert state.run_request
        (gate1,) = state.reviews.pending_for_stage("planning")
        _approve(ReviewEngine(store), gate1)
        assert isinstance(asyncio.run(stages.planning(state.run_request, store)), StageCompleted)
    else:
        assert isinstance(drive_to_settled(store, coordinator), StageCompleted)
    ms = project_milestones(store.events())
    assert ms.approved_plan and ms.target_list and ms.target_list_event_id
    narrowed = ms.target_list.targets[1:]
    identity = selection_identity(store.journey_id, ms.approved_plan.plan_digest, narrowed, 2)
    replacement = ms.target_list.validated_copy(
        update={
            "targets": narrowed,
            "basis_digest": identity.targets_basis_digest,
            "target_list_id": identity.target_list_id,
            "supersedes_event_id": ms.target_list_event_id,
        }
    )
    store.append(TARGET_LIST_PUBLISHED_EVENT, replacement.model_dump(mode="json"))
    before = store.events()
    stopped = asyncio.run(coordinator.advance(store))
    assert isinstance(stopped, StageStopped)
    assert stopped.fault.stage == boundary and stopped.fault.fault_class == "invariant"
    assert "selection" in stopped.fault.detail
    assert store.events() == before
    assert len(compute.submit_log) == (0 if boundary == "execution" else 2)


def test_full_4stage_e2e_gate3_amend_exclusion_abort_and_post_stage2_target_reuse(
    tmp_path: Path,
) -> None:
    """D6: Gate 3 amend (drop ambiguous fact), post-Stage-2 target amendment reusing gVCF, and abort."""
    stages = _CapturePlanner()
    store, coordinator, compute, _storage = wire_coordinator(tmp_path, wrap_runners=stages)
    cursor = MilestoneProjectionCursor(store)
    engine = ReviewEngine(store)

    step1 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step1, StagePausedForReview)
    gate1 = project_milestones(store.events()).reviews.pending_for_stage("planning")[0]
    _approve(engine, gate1)
    step2 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step2, StagePausedForReview)
    assert step2.review_request.stage == "reporting"
    assert len(compute.submit_log) == 2

    gate3_a = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    engine.record_decision(
        gate3_a.request_event_id,
        ReviewDecision(
            request_id=gate3_a.request.request_id,
            basis_digest=gate3_a.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"excluded_target_ids": ["T-0002"]},
            reason="Drop hom-ref site from this summary report",
        ),
    )
    step3 = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step3, StagePausedForReview)
    assert step3.review_request.stage == "reporting"
    assert step3.review_request.subject["entry_count"] == 1
    assert step3.review_request.subject["excluded_count"] == 1

    gate3_b = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    _approve(engine, gate3_b)
    done = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(done, StageCompleted)
    assert done.handoff.grounded_report.sections.entry_count == 1
    assert len(compute.submit_log) == 2

    # Exercise a Stage 1 correction on this historical handoff at the stage boundary.
    ms = project_milestones(store.events())
    assert ms.run_request and ms.approved_plan and ms.target_list and ms.target_list_event_id
    open_review(
        store,
        stage="planning",
        kind="fault",
        reason="Correct the selection for the next review.",
        basis_digest=ms.approved_plan.plan_digest,
        actions={"amend": ("stage", "Propose a corrected selection for review.")},
        amendable_fields=("targets",),
        parent_ids=(ms.target_list_event_id,),
        subject=FaultSubject.model_validate(fault_subject()),
    )
    labels: list[JsonValue] = [t.label for t in ms.target_list.targets]
    labels.append("chr17:43095150")
    (correction,) = cursor.current().reviews.pending_for_stage("planning")
    engine.record_decision(
        correction.request_event_id,
        ReviewDecision(
            request_id=correction.request.request_id,
            basis_digest=correction.request.basis_digest,
            action="amend",
            amendments={"targets": labels},
            decided_by="researcher@lab.org",
        ),
    )
    proposal = asyncio.run(stages.planning(ms.run_request, store))
    assert isinstance(proposal, StagePausedForReview) and proposal.review_request.kind == "gate1"
    (gate1_b,) = cursor.current().reviews.pending_for_stage("planning")
    assert gate1_b.request.basis_digest == gate1.request.basis_digest
    assert gate1_b.request.request_id != gate1.request.request_id
    _approve(engine, gate1_b)
    assert isinstance(asyncio.run(stages.planning(ms.run_request, store)), StageCompleted)
    updated = cursor.current()
    assert (
        updated.target_list and updated.target_list.supersedes_event_id == ms.target_list_event_id
    )
    assert updated.verified_outputs_event_id == ms.verified_outputs_event_id

    step_reuse = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(step_reuse, StagePausedForReview)
    assert step_reuse.review_request.stage == "reporting"
    assert step_reuse.review_request.subject["entry_count"] == 3
    revision = Gate3Subject.model_validate(step_reuse.review_request.subject)
    assert (
        revision.preferences
        and revision.preferences.previous_report_id == done.handoff.grounded_report.report_id
    )
    assert [(p.target_id, p.state) for p in revision.preferences.items] == [("T-0002", "expired")]
    assert len(compute.submit_log) == 2

    gate3_abort = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    engine.record_decision(
        gate3_abort.request_event_id,
        ReviewDecision(
            request_id=gate3_abort.request.request_id,
            basis_digest=gate3_abort.request.basis_digest,
            action="abort",
            decided_by="researcher@lab.org",
            reason="Researcher decided not to publish v2.",
        ),
    )
    stopped = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(stopped, StageStopped)
    assert stopped.fault.fault_class == "rejected"


def test_report_captions_and_explainer_group_lines_are_written_by_code(tmp_path: Path) -> None:
    """The approved packet and caption both qualify a reference block measurement."""
    store, coordinator, _compute, _storage = wire_coordinator(tmp_path)
    final = drive_to_settled(store, coordinator)

    assert isinstance(final, StageCompleted)
    synthesis = final.handoff.explanatory_synthesis
    assert synthesis is not None
    assert [ref.path for ref in synthesis.references[:2]] == ["group.1", "group.2"]
    assert synthesis.narrative.splitlines()[:2] == [
        "• Variant present · 1 row · file GT 0/1 ×1 · DP 38 · GQ 99",
        "• Reference confirmed · 1 row · file GT 0/0 ×1 · DP 32 · GQ 90 · "
        "DP and GQ describe a reference block. Exact site depth is unknown.",
    ]
    assert "Conclusion" not in synthesis.narrative
    groups = {g.section: g for g in final.handoff.grounded_report.sections.groups}
    claims = {e.status: e.claim for e in final.handoff.grounded_report.sections.entries}
    assert [g.caption for g in groups.values()] == [
        f"{claims['variant_present']} 1 row · file GT 0/1 ×1 · DP 38 · GQ 99.",
        f"{claims['reference_confirmed']} 1 row · file GT 0/0 ×1 · DP 32 · GQ 90 · "
        "DP and GQ describe a reference block. Exact site depth is unknown.",
    ]
    reviews = project_milestones(store.events()).reviews.requests
    notes = {r.request.kind: [(n.role, n.text) for n in r.request.agent_notes] for r in reviews}
    assert notes["gate1"] == [
        ("reference_planner", "Selected verified human GRCh38.p14 RefSeq assembly.")
    ]
    assert notes["gate3"] == [("report_explainer", ref.value) for ref in synthesis.references]
    flow = final.handoff.grounded_report.sections.key_decision_flow
    assert all("Agent note (" not in " ".join(line.details) for line in flow)
    assert {r.request_event_id for r in reviews if r.request.kind == "gate1"} <= {
        line.event_id for line in flow
    }


def test_stage3_reads_a_verified_local_index_and_streams_the_gvcf(tmp_path: Path) -> None:
    """Without ##idx##, htslib can fetch an unchecked index per call."""
    work_dir = tmp_path / "biotools"
    prompts: list[str] = []
    explainer = reporting_model()

    def _recording(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1 and isinstance(messages[0], ModelRequest):
            prompts.append(" ".join(str(getattr(p, "content", "")) for p in messages[0].parts))
        return explainer.function(messages, info)  # type: ignore[misc]

    store, coordinator, _compute, storage = wire_coordinator(
        tmp_path, biotools_work_dir=work_dir, reporting=FunctionModel(_recording)
    )
    cursor = MilestoneProjectionCursor(store)
    engine = ReviewEngine(store)

    def decide(stage: str, action: str) -> None:
        gate = project_milestones(store.events()).reviews.pending_for_stage(stage)[0]
        engine.record_decision(
            gate.request_event_id,
            ReviewDecision(
                request_id=gate.request.request_id,
                basis_digest=gate.request.basis_digest,
                action=action,  # type: ignore[arg-type]
                decided_by="researcher@lab.org",
            ),
        )

    assert isinstance(asyncio.run(coordinator.advance(store, cursor=cursor)), StagePausedForReview)
    decide("planning", "approve")
    assert isinstance(asyncio.run(coordinator.advance(store, cursor=cursor)), StagePausedForReview)
    decide("reporting", "replan")
    assert isinstance(asyncio.run(coordinator.advance(store, cursor=cursor)), StagePausedForReview)
    decide("reporting", "approve")
    final = asyncio.run(coordinator.advance(store, cursor=cursor))
    assert isinstance(final, StageCompleted)
    note = "Your notes on earlier reviews in this run"
    assert [note in p for p in prompts] == [False, True]
    earlier_notes = prompts[1].split(note)[1]
    assert "Reference confirmed · 1 row" in earlier_notes
    assert "{group.1}" not in earlier_notes
    assert "{run.assembly_label}" not in earlier_notes
    assert "{all.count}" not in earlier_notes

    # The harness's biotools refuse any call whose index is not an existing local file.
    downloads = [e for e in store.events() if e.event_type == "GvcfIndexDownloaded"]
    assert len(downloads) == 1
    local = Path(str(downloads[0].payload["local_path"]))
    tbi_uri = str(downloads[0].payload["index_uri"])
    bucket, key = tbi_uri.removeprefix("s3://").split("/", 1)
    assert local.parent == work_dir / "indexes"
    assert local.read_bytes() == storage.read_small(bucket, key)
    assert not [p for p in work_dir.rglob("*.tbi") if p.parent != local.parent]
    card_lines = [
        line
        for card in final.handoff.grounded_report.sections.artifacts
        if card.location == tbi_uri
        for line in card.lines
    ]
    assert [(ln.action, ln.check, ln.actor) for ln in card_lines] == [
        ("created", "crc32c_full", "worker"),
        ("downloaded", "crc32c_full", "host"),
    ]
