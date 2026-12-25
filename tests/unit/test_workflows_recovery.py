"""Interrupt actual durable writes, close the application and resume via a fresh service."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.support.interruptions import Backend, cut_after

from traceome.interfaces.commands import PublishedReportView, RunStatusView, SubmitReviewCommand
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings


@contextmanager
def session(settings: Settings) -> Iterator[RunService]:
    service = RunService(settings)
    try:
        yield service
    finally:
        service.close()


def approve(status: RunStatusView) -> SubmitReviewCommand:
    review = status.pending_review
    assert review is not None
    return SubmitReviewCommand(
        run_id=status.run_id, request_event_id=review.request_event_id, action="approve"
    )


def at_gate2(service: RunService) -> RunStatusView:
    demo = service.demo_command()
    status = service.start_run(demo)
    gate2 = service.submit_review(approve(status))
    assert gate2.pending_review and gate2.pending_review.kind == "gate2"
    return gate2


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_resumed_removal_reuses_the_grouping_for_the_surviving_claims(
    tmp_path: Path, backend: Backend
) -> None:
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as service:
        labels = service.demo_command().target_hints[:3]
        gate1 = service.start_run(
            service.demo_command(target_hints=labels, review_checkpoint="Pause here.")
        )
        gate2 = service.submit_review(approve(gate1))
        rid = gate2.run_id
        old = next(e for e in service.read_events(rid) if e.event_type == "InvestigationDraftBuilt")
        with cut_after(backend, "GvcfObservationTableBuilt"):
            service.submit_review(
                approve(gate2).validated_copy(
                    update={"action": "amend", "payload": {"drop_targets": ["T-0001"]}}
                )
            )

    with session(settings) as fresh:
        before = fresh.read_events(rid)
        revised = fresh.resume_run(rid)
        assert revised.pending_review and revised.pending_review.kind == "gate2"
        tail = fresh.read_events(rid)[len(before) :]
        assert not any(
            e.event_type in {"AgentRunStarted", "GvcfObservationTableBuilt"} for e in tail
        )
        (draft,) = (e for e in tail if e.event_type == "InvestigationDraftBuilt")
        assert draft.payload["carried_from_draft_event_id"] == old.event_id
        assert draft.payload["agent_run_event_id"] == old.payload["agent_run_event_id"]
        gate3 = fresh.submit_review(approve(revised))
        assert gate3.pending_review and gate3.pending_review.kind == "gate3"
        assert fresh.submit_review(approve(gate3)).state == "completed"
        assert fresh.get_follow_up_options(rid).choices[-1].labels == labels[1:]


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_publication_resumes_only_the_missing_approved_text(
    tmp_path: Path, backend: Backend
) -> None:
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as service:
        gate3 = service.submit_review(approve(at_gate2(service)))
        review = gate3.pending_review
        assert review and review.kind == "gate3" and review.subject["synthesis_digest"]
        rid = gate3.run_id
        with cut_after(backend, "GroundedReportPublished"):
            service.submit_review(approve(gate3))

    with session(settings) as service:
        assert service.get_status(rid).state == "ready"
        assert service.list_runs()[0].state == "ready"
        with pytest.raises(RunServiceError) as early:
            service.get_report(rid)
        assert early.value.code == "report_not_published"
        with pytest.raises(RunServiceError) as trace:
            service.get_item_trace(rid)
        assert trace.value.code == "trace_unavailable"
        before = service.read_events(rid)
        assert service.resume_run(rid).state == "completed"
        result = service.get_report(rid)
        assert isinstance(result, PublishedReportView)
        assert result.explanatory_synthesis is not None
        assert (
            result.explanatory_synthesis.model_dump(mode="json")
            == review.subject["explanatory_synthesis"]
        )
        tail = service.read_events(rid)[len(before) :]
        assert [e.event_type for e in tail] == ["ExplanatorySynthesisPublished"]
        assert service.submit_review(approve(gate3)).state == "completed"
        assert service.read_events(rid) == (*before, *tail)


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_replacement_plan_cannot_run_with_the_old_list(
    tmp_path: Path, backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    seen: list[tuple[str, ...]] = []

    def stop_at_execution(_plan: Any, store: Any, _deps: Any) -> None:
        from traceome.workflows.milestones import project_milestones

        targets = project_milestones(store.events()).target_list
        assert targets is not None
        seen.append(tuple(t.label for t in targets.targets))
        raise RuntimeError("simulated execution stop")

    monkeypatch.setattr("traceome.workflows.execution.stage.run_execution", stop_at_execution)
    with session(settings) as service:
        cmd = service.demo_command()
        initial = service.start_run(
            cmd.validated_copy(update={"target_hints": cmd.target_hints[:2]})
        )
        fault = service.submit_review(approve(initial))
        assert fault.pending_review and fault.pending_review.kind == "fault"
        assert len(seen) == 1 and len(seen[0]) == 2
        replanned = service.submit_review(
            approve(fault).validated_copy(update={"action": "replan"})
        )
        keep = seen[0][-1]
        narrowed = service.submit_review(
            approve(replanned).validated_copy(
                update={
                    "action": "amend",
                    "payload": {"targets": [keep]},
                }
            )
        )
        assert narrowed.pending_review and narrowed.pending_review.kind == "gate1"
        with cut_after(backend, "ExecutionPlanApproved"):
            service.submit_review(approve(narrowed))
        rid = initial.run_id

    with session(settings) as service:
        state = service.get_status(rid)
        assert state.milestones.approved_plan is not None
        assert state.milestones.target_list is None
        before = service.read_events(rid)
        resumed = service.resume_run(rid)
        assert resumed.pending_review and resumed.pending_review.stage == "execution"
        tail = service.read_events(rid)[len(before) :]
        assert [e.event_type for e in tail[:2]] == ["TargetListPublished", "ReviewRequested"]
        assert not any(e.event_type == "ExecutionPlanApproved" for e in tail)
        assert seen == [seen[0], (keep,)]


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_missing_gate1_request_uses_the_saved_proposal(tmp_path: Path, backend: Backend) -> None:
    from traceome.domain.proposal import CompiledProposal

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as service:
        start = service.start_run(service.demo_command(), advance=False)
        with cut_after(backend, "ExecutionProposalCompiled"):
            service.resume_run(start.run_id)
    with session(settings) as fresh:
        before = fresh.read_events(start.run_id)
        proposal = CompiledProposal.model_validate(before[-2].payload)
        resumed = fresh.resume_run(start.run_id)
        assert resumed.milestones.first_pending_review is not None
        assert resumed.milestones.first_pending_review.request == proposal.review_request
        (question,) = fresh.read_events(start.run_id)[len(before) :]
        assert question.event_type == "ReviewRequested"
        assert question.parent_ids == (before[-2].event_id,)


def short_demo(service: RunService) -> RunStatusView:
    cmd = service.demo_command()
    return service.start_run(cmd.validated_copy(update={"target_hints": cmd.target_hints[:3]}))


@pytest.mark.parametrize("backend", ["file", "sqlite"])
@pytest.mark.parametrize(
    "after", ["AgentRunFinished", "InvestigationDraftBuilt", "ReviewRequested"]
)
def test_agent_only_question_survives_the_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: Backend, after: str
) -> None:
    """The rows alone would bypass the gate. Neither a policy nor a new model can recreate it."""
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    calls: list[str] = []
    question = {"group": ["T-0002"], "check": "quality"}

    def first(_messages: Any, _info: Any) -> ModelResponse:
        calls.append("first")
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {"summary": [{"group": "all", "check": "outcome"}], "review_reason": question},
                )
            ]
        )

    def second(_messages: Any, _info: Any) -> ModelResponse:
        calls.append("second")
        return ModelResponse(parts=[ToolCallPart("final_result", {"summary": []})])

    hook = "traceome.interfaces.demo.investigation_model"
    monkeypatch.setattr(hook, lambda _scenario: FunctionModel(first))
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as service:
        initial = short_demo(service)
        with cut_after(backend, after):
            service.submit_review(approve(initial))
        assert calls == ["first"]

    monkeypatch.setattr(hook, lambda _scenario: FunctionModel(second))
    with session(settings) as fresh:
        gate2 = fresh.resume_run(initial.run_id)
        assert calls == ["first"]
        pending = gate2.milestones.first_pending_review
        assert pending and pending.request.kind == "gate2"
        assert pending.request.subject["flagged_count"] == 0
        (saved,) = pending.request.agent_notes
        assert "T-0002" in saved.text and "GQ" in saved.text
        assert saved.references[0].path == "comparison.selected.T-0002.quality"
        events = fresh.read_events(initial.run_id)
        (draft,) = [e for e in events if e.event_type == "InvestigationDraftBuilt"]
        assert draft.payload["review"] == pending.request.model_dump(mode="json")
        assert sum(e.event_type == "ReviewRequested" for e in events) == 2
        assert fresh.resume_run(initial.run_id).pending_review == gate2.pending_review
        assert fresh.read_events(initial.run_id) == events


@pytest.mark.parametrize("backend", ["file", "sqlite"])
@pytest.mark.parametrize("after", ["InvestigationDraftBuilt", "Gate2NotRequired"])
def test_explicit_skip_resumes_once(tmp_path: Path, backend: Backend, after: str) -> None:
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as service:
        initial = short_demo(service)
        with cut_after(backend, after):
            service.submit_review(approve(initial))

    with session(settings) as fresh:
        gate3 = fresh.resume_run(initial.run_id)
        assert gate3.pending_review and gate3.pending_review.kind == "gate3"
        events = fresh.read_events(initial.run_id)
        for kind in ("InvestigationDraftBuilt", "Gate2NotRequired", "InvestigationOutcomeRecorded"):
            assert sum(e.event_type == kind for e in events) == 1, kind


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_open_saved_pause_without_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: Backend
) -> None:
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    calls: list[int] = []

    def pause_once(_messages: Any, _info: Any) -> ModelResponse:
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "report_stuck",
                        {"found_so_far": "Grouped the rows.", "blocker": "Need your preference."},
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {
                        "summary": [{"group": "all", "check": "outcome"}],
                        "review_reason": {"group": "all", "check": "quality"},
                    },
                )
            ]
        )

    monkeypatch.setattr(
        "traceome.interfaces.demo.investigation_model", lambda _: FunctionModel(pause_once)
    )
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as service:
        initial = short_demo(service)
        with cut_after(backend, "AgentRunFinished"):
            service.submit_review(approve(initial))

    with session(settings) as fresh:
        paused = fresh.resume_run(initial.run_id)
        pending = paused.milestones.first_pending_review
        assert pending and pending.request.kind == "agent_work"
        assert "Need your preference" in pending.request.agent_notes[0].text
        assert len(calls) == 1
        with cut_after(backend, "AgentRunFinished"):
            fresh.submit_review(
                approve(paused).validated_copy(update={"action": "continue", "reason": "Show all."})
            )

    with session(settings) as another:
        after = another.resume_run(initial.run_id)
        assert len(calls) == 2
        assert after.pending_review and after.pending_review.kind == "gate2"
        runs = [
            e
            for e in another.read_events(initial.run_id)
            if e.event_type == "AgentRunStarted" and e.payload.get("role") == "investigation_agent"
        ]
        assert len(runs) == 2
        assert runs[1].payload["continued_from"] == runs[0].event_id
        log = another.get_agent_briefs(after.run_id)
        first, second = log.attempts[-2:]
        assert first.outcome == "paused_for_review"
        assert second.continued_from == second.original_run_event_id == first.agent_run_event_id
        assert second.brief == first.brief
        assert second.user_prompt_sha256 is None
        assert second.instruction == "Show all."
        assert second.answer_event_id == after.milestones.reviews.receipts[-1].decision_event_id


@pytest.mark.parametrize("backend", ["file", "sqlite"])
@pytest.mark.parametrize("after", ["AgentRunStarted", "AgentRunFinished"])
def test_planner_attempts_are_accounted_for(tmp_path: Path, backend: Backend, after: str) -> None:
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as service:
        initial = service.start_run(service.demo_command(), advance=False)
        with cut_after(backend, after, match=lambda e: e.payload["role"] == "reference_planner"):
            service.resume_run(initial.run_id)

    with session(settings) as fresh:
        planned = fresh.resume_run(initial.run_id)
        assert planned.pending_review and planned.pending_review.kind == "gate1"
        events = fresh.read_events(initial.run_id)
        starts = [
            e
            for e in events
            if e.event_type == "AgentRunStarted" and e.payload["role"] == "reference_planner"
        ]
        assert len(starts) == (2 if after == "AgentRunStarted" else 1)
        if len(starts) == 2:
            assert starts[1].payload["retry_of"] == starts[0].event_id
            assert starts[1].payload["work_id"] == starts[0].payload["work_id"]
            from traceome.workflows.journey_feed import build_journey_feed

            retry = next(
                i for i in build_journey_feed(events).items if i.event_id == starts[1].event_id
            )
            assert retry.level == "key" and "retry" in retry.title
            assert starts[0].event_id in retry.details[-1]
        (selection,) = [e for e in events if e.event_type == "ReferenceSelected"]
        assert starts[-1].event_id in selection.parent_ids
        assert sum(e.event_type == "InputsInspected" for e in events) == 1


@pytest.mark.parametrize("backend", ["file", "sqlite"])
@pytest.mark.parametrize(
    "after",
    [
        "ReportBasisFrozen",
        "AgentRunFinished",
        "ExplanatorySynthesisDrafted",
        "ExplanatorySynthesisSkipped",
        "ReviewRequested",
    ],
)
def test_report_review_resumes_at_its_original_freeze(
    tmp_path: Path, backend: Backend, after: str
) -> None:
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    facts_only = after == "ExplanatorySynthesisSkipped"
    with session(settings) as service:
        gate2 = at_gate2(service)
        rid = gate2.run_id
        if facts_only:
            gate3 = service.submit_review(approve(gate2))
            command = approve(gate3).validated_copy(
                update={"action": "amend", "payload": {"include_synthesis": False}}
            )
        else:
            command = approve(gate2)
        with cut_after(backend, after):
            service.submit_review(command)

    with session(settings) as fresh:
        before = fresh.read_events(rid)
        freeze = next(e for e in reversed(before) if e.event_type == "ReportBasisFrozen")
        resumed = fresh.resume_run(rid)
        pending = resumed.milestones.first_pending_review
        assert pending and pending.request.kind == "gate3"
        assert pending.request.basis_digest == freeze.payload["basis_digest"]
        assert pending.request.subject["report_id"] == freeze.payload["report_id"]
        assert [
            pending.request.subject[k]
            for k in (
                "entries_artifact",
                "journey_log_artifact",
                "grounded_report_markdown_artifact",
            )
        ] == [ref.model_dump(mode="json") for ref in freeze.artifact_references]
        assert (pending.request.subject["explanatory_synthesis"] is None) == facts_only
        assert bool(pending.request.agent_notes) != facts_only
        events = fresh.read_events(rid)
        revision = events[events.index(freeze) :]
        (choice,) = [e for e in revision if e.event_type.startswith("ExplanatorySynthesis")]
        assert choice.payload["review"] == pending.request.model_dump(mode="json")
        assert sum(e.event_type == "AgentRunStarted" for e in revision) == int(not facts_only)
        assert sum(e.event_type == "ReviewRequested" for e in revision) == 1
        assert fresh.submit_review(approve(resumed)).state == "completed"
        report = fresh.get_report(rid)
        assert isinstance(report, PublishedReportView)
        assert report.basis_digest == freeze.payload["basis_digest"]


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_another_driver_can_read_but_cannot_advance_the_same_run(
    tmp_path: Path, backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue a second command after the decision was recorded and before the first model call."""
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as first, session(settings) as other:
        gate1 = short_demo(first)
        command = approve(gate1)
        rid = gate1.run_id
        advance = first._advance
        interleaved: list[str] = []

        def race(*args: Any, **kwargs: Any) -> RunStatusView:
            interleaved.append(other.get_status(rid).state)
            before = other.read_events(rid)
            with pytest.raises(RunServiceError) as racing:
                other.resume_run(rid)
            assert racing.value.code == "run_busy"
            with pytest.raises(RunServiceError) as replay:
                other.submit_review(command)
            assert replay.value.code == "run_busy"
            assert other.read_events(rid) == before
            return advance(*args, **kwargs)

        monkeypatch.setattr(first, "_advance", race)
        result = first.submit_review(command)
        assert interleaved == ["ready"]
        assert result.pending_review and result.pending_review.kind == "gate3"
        assert other.submit_review(command).pending_review == result.pending_review
        assert other.submit_review(approve(result)).state == "completed"


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_item_question_reply_survives_restart_and_rejects_a_different_row(
    tmp_path: Path, backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
    from pydantic_ai.models.function import FunctionModel

    from traceome.domain.review_subjects import Gate2Subject
    from traceome.interfaces import demo

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    issued: list[str] = []
    original = demo.investigation_model
    prompt = "Reconsider the last item before publication."
    comment = "Use T-0003 only in the original view."
    from traceome.workflows.evidence import ReplyChoices

    opened = 0

    def responsive(scenario: Any) -> FunctionModel:
        default = original(scenario)

        def respond(messages: list[Any], info: Any) -> ModelResponse:
            user = next(
                p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)
            )
            assert isinstance(user, str)
            brief = json.loads(user.split("Working context from the Journey\n")[1])
            if not brief["questions"]:
                assert default.function is not None
                result = default.function(messages, info)
                assert isinstance(result, ModelResponse)
                return result
            assert comment not in user
            (item,) = brief["questions"]
            assert item["text"] == prompt and item["target_id"] == "T-0002"
            nonlocal opened
            opened += 1
            if opened == 1:
                return ModelResponse(
                    parts=[ToolCallPart("load_capability", {"id": "reply_evidence"})]
                )
            if opened == 2:
                return ModelResponse(
                    parts=[ToolCallPart("read_reply_evidence", {"target_id": "T-0002"})]
                )
            target = "T-0001" if not issued else "T-0002"
            issued.append(target)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "final_result",
                        {
                            "summary": [{"group": "all", "check": "outcome"}],
                            "replies": [
                                {
                                    "target_id": target,
                                    "parts": {k: k == "record" for k in ReplyChoices.model_fields},
                                    "resolution": "complete",
                                }
                            ],
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    monkeypatch.setattr(demo, "investigation_model", responsive)
    with session(settings) as service:
        demo_cmd = service.demo_command()
        labels = demo_cmd.target_hints[:3]
        gate1 = service.start_run(
            service.demo_command(target_hints=labels, review_checkpoint="Pause.")
        )
        gate2 = service.submit_review(approve(gate1))
        trace = service.get_item_trace(gate2.run_id)
        chosen = trace.items[2].card.claim_id
        old = trace.items[1].card.claim_id
        with cut_after(backend, "AgentRunFinished"):
            service.submit_review(
                approve(gate2).validated_copy(
                    update={
                        "action": "amend",
                        "reason": comment,
                        "payload": {"drop_targets": ["T-0001"], "reconsider": {"T-0003": prompt}},
                    }
                )
            )
        assert issued == ["T-0001", "T-0002"]

    with session(settings) as fresh:
        next_gate = fresh.resume_run(gate1.run_id)
        assert next_gate.pending_review and next_gate.pending_review.kind == "gate2"
        subject = Gate2Subject.model_validate(next_gate.pending_review.subject)
        assert subject.initiators == ("researcher",)
        assert subject.flagged_targets == ()
        (consultation,) = subject.consultations
        assert consultation.question.claim_id == chosen
        assert consultation.reply
        (reference,) = consultation.reply.references
        assert reference.path == "T-0002.reply.record"
        assert (
            consultation.reply.text == reference.value and "covers this position" in reference.value
        )
        assert (
            fresh.get_item_trace(gate2.run_id, claim_id=chosen).items[0].versions[-1].consultation
            == consultation
        )
        assert (
            fresh.get_item_trace(gate2.run_id, claim_id=old).items[0].versions[-1].consultation
            is None
        )
        assert issued == ["T-0001", "T-0002"]


@pytest.mark.parametrize("backend", ["sqlite", "file"])
def test_interrupted_abort_has_one_closing_record_across_http_recovery(
    tmp_path: Path, backend: Backend
) -> None:
    import asyncio

    import httpx

    from traceome.interfaces.api import create_app

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with session(settings) as service:
        state = service.start_run(service.demo_command())
        rid = state.run_id
        with cut_after(backend, "ReviewDecisionRecorded"):
            service.submit_review(
                approve(state).validated_copy(update={"action": "abort", "reason": "Stop now."})
            )
    with session(settings) as fresh:
        assert fresh.get_status(rid).state == "stopped"
        report = fresh.get_report(rid)
        assert report.kind == "stopped" and report.sections.stop.abort
        anchor = report.sections.stop.abort.decision_event_id
        overview = fresh.get_exploration(rid)
        assert overview.initial.sources[0].event_id == anchor
        before = fresh.read_events(rid)
        assert before[-1].event_type == "Bookmark"

    async def complete_marker() -> None:
        app = create_app(settings)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            resumed = await client.post(f"/runs/{rid}/resume")
            assert resumed.status_code == 200 and resumed.json()["state"] == "stopped"
            assert (await client.post(f"/runs/{rid}/resume")).status_code == 409

    asyncio.run(complete_marker())
    with session(settings) as fresh:
        assert fresh.get_report(rid) == report and fresh.get_exploration(rid) == overview
        after = fresh.read_events(rid)
        assert [e.event_type for e in after[len(before) :]] == ["RunStopped"]
        assert after[-1].parent_ids == (anchor,)
        store = fresh._runs.open(rid, snapshot=False).store
        with pytest.raises(ValueError, match="cannot follow RunStopped"):
            store.append("ClaimRecorded", {"claim_id": "a" * 64})
        store.append("Bookmark", {"about": anchor})
        assert fresh.get_exploration(rid) == overview and fresh.get_report(rid) == report
