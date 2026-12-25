"""The researcher's request, recorded context and active approval have different jobs."""

from pathlib import Path

import pytest
from tests.support.investigation import trace_from_events

from traceome.domain.review_subjects import Gate1Subject, Gate2Subject
from traceome.interfaces.commands import RunStatusView, SubmitReviewCommand
from traceome.interfaces.service import RunService
from traceome.settings import Settings

QUESTION = "Check the three named items."
CHECKPOINT = "Let me review the second item before you write up the group."


def decide(
    service: RunService, status: RunStatusView, *, reason: str | None = None
) -> RunStatusView:
    assert status.pending_review
    return service.submit_review(
        SubmitReviewCommand(
            run_id=status.run_id,
            request_event_id=status.pending_review.request_event_id,
            action="approve",
            reason=reason,
        )
    )


@pytest.mark.parametrize("request_review", [False, True])
def test_explicit_checkpoint_is_independent_of_row_status_and_prose(
    tmp_path: Path, request_review: bool
) -> None:
    service = RunService(Settings(data_dir=tmp_path))
    try:
        labels = service.demo_command().target_hints[:3]
        cmd = service.demo_command(
            research_question=QUESTION,
            target_hints=labels,
            review_checkpoint=CHECKPOINT if request_review else None,
        )
        gate1 = service.start_run(cmd)
        assert gate1.pending_review and gate1.pending_review.kind == "gate1"
        first = Gate1Subject.model_validate(gate1.pending_review.subject)
        assert first.review_checkpoint == cmd.review_checkpoint
        status = decide(
            service, gate1, reason=None if request_review else "For a later discussion."
        )
        if request_review:
            assert status.pending_review and status.pending_review.kind == "gate2"
            review = Gate2Subject.model_validate(status.pending_review.subject)
            assert review.review_checkpoint == CHECKPOINT
            assert review.initiators == ("researcher",)
            assert not review.flagged_targets
            assert not status.pending_review.agent_notes
            trace = service.get_item_trace(status.run_id)
            assert trace.review_checkpoint == CHECKPOINT
            assert trace.request_event_id == review.checkpoint_event_id
            status = decide(service, status)
        assert status.pending_review and status.pending_review.kind == "gate3"
        complete = decide(service, status)
        assert complete.state == "completed"
        assert service.get_item_trace(complete.run_id).review_checkpoint == cmd.review_checkpoint
    finally:
        service.close()


def test_scope_review_discloses_named_work_removed_by_researcher(tmp_path: Path) -> None:
    service = RunService(Settings(data_dir=tmp_path))
    try:
        labels = service.demo_command().target_hints[:3]
        cmd = service.demo_command(research_question=QUESTION, target_hints=labels)
        original = service.start_run(cmd)
        assert original.pending_review
        request = Gate1Subject.model_validate(original.pending_review.subject)
        assert request.scope and request.scope.question == QUESTION
        assert request.scope.named == labels
        assert not request.scope.unmatched and not request.scope.additional
        assert request.scope.request_event_id == original.milestones.run_request_event_id
        revised = service.submit_review(
            SubmitReviewCommand(
                run_id=original.run_id,
                request_event_id=original.pending_review.request_event_id,
                action="amend",
                payload={"targets": list(labels[1:])},
                reason="Focus on the last two.",
            )
        )
        assert revised.pending_review
        narrowed = Gate1Subject.model_validate(revised.pending_review.subject)
        assert narrowed.scope and narrowed.scope.unmatched == labels[:1]
        assert (
            narrowed.scope.last_selection_event_id
            == revised.milestones.reviews.receipts[-1].decision_event_id
        )
        assert narrowed.target_labels == labels[1:]
        assert [t.label for t in narrowed.targets] == list(labels[1:])
        assert all(t.source == "researcher_hint" for t in narrowed.targets)
    finally:
        service.close()


def test_saved_brief_matches_each_outgoing_fresh_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from typing import Any

    from pydantic_ai.messages import ModelRequest, UserPromptPart
    from pydantic_ai.models.function import FunctionModel

    from traceome.domain.contracts import canonical_json_digest, sha256_bytes
    from traceome.interfaces import demo

    prompts: list[str] = []

    def wrap(factory: Any) -> Any:
        def model(scenario: Any) -> FunctionModel:
            original = factory(scenario)

            def capture(messages: list[Any], info: Any) -> Any:
                if len(messages) == 1 and isinstance(messages[0], ModelRequest):
                    prompts.extend(
                        str(p.content) for p in messages[0].parts if isinstance(p, UserPromptPart)
                    )
                return original.function(messages, info)

            return FunctionModel(capture)

        return model

    for name in ("planning_model", "investigation_model", "reporting_model"):
        monkeypatch.setattr(demo, name, wrap(getattr(demo, name)))
    service = RunService(Settings(data_dir=tmp_path))
    try:
        cmd = service.demo_command(research_question=QUESTION, review_checkpoint=CHECKPOINT)
        gate1 = service.start_run(cmd)
        gate2 = decide(service, gate1, reason="Discuss with the group.")
        gate3 = decide(service, gate2)
        status = decide(service, gate3)
        history = service.get_agent_briefs(status.run_id)
        assert [a.role for a in history.attempts] == [
            "reference_planner",
            "investigation_agent",
            "report_explainer",
        ]
        assert history.unrecorded_attempts == 0
        assert len(prompts) == 3
        for prompt, attempt in zip(prompts, history.attempts, strict=True):
            if attempt.role == "report_explainer":
                sent = json.loads(prompt.split(":\n", 1)[1])["working_context"]
            else:
                sent = json.loads(prompt.split("\n\nWorking context from the Journey\n", 1)[1])
            brief = attempt.brief
            assert sent == brief.model_dump(mode="json")
            assert brief.question == QUESTION and brief.checkpoint == CHECKPOINT
            assert attempt.brief_digest == canonical_json_digest(sent)
            assert attempt.user_prompt_sha256 == sha256_bytes(prompt.encode())
            assert attempt.outcome == "completed"
            assert brief.through_count < history.event_count
            assert brief.request_event_id == status.milestones.run_request_event_id
            assert len(brief.items) <= 12
            assert len(json.dumps(sent)) < 20000
        investigation = history.attempts[1]
        assert any(
            c.field == "items" and c.omitted_count == 37 for c in investigation.brief.omissions
        )
        assert investigation.brief.decisions[0].action == "approve"
        assert investigation.brief.items[1].claim_id
        assert "group_rows_by_filter" in investigation.tools_called
        assert len(history.attempts[2].brief.decisions) == 2
        assert service.get_agent_briefs(status.run_id) == history
    finally:
        service.close()


@pytest.mark.parametrize(
    ("question", "excerpt", "omitted"),
    [
        ("x" * 4000, "[…]", 4000),
        ("Keep " + "x" * 3000, "Keep […]", 3001),
        ("A " + "x" * 3000 + " Z", "A […] Z", 3002),
    ],
)
def test_question_cut_discloses_actual_characters_omitted(
    question: str, excerpt: str, omitted: int
) -> None:
    from traceome.workflows.briefing import question_excerpt

    assert question_excerpt(question) == (excerpt, omitted)


def test_context_does_not_reconstruct_gaps_or_accept_forged_answers(tmp_path: Path) -> None:
    from traceome.domain.contracts import canonical_json_digest
    from traceome.domain.events import EventPointer
    from traceome.workflows.read_models.brief_log import read_briefs

    service = RunService(Settings(data_dir=tmp_path))
    try:
        labels = service.demo_command().target_hints[:3]
        cmd = service.demo_command(
            research_question=QUESTION, target_hints=labels, review_checkpoint=CHECKPOINT
        )
        gate2 = decide(service, service.start_run(cmd))
        events = list(service.read_events(gate2.run_id))
    finally:
        service.close()
    starts = [i for i, e in enumerate(events) if e.event_type == "AgentRunStarted"]
    i = starts[-1]
    original = events[i]
    record = original.model_dump(mode="json")["payload"]
    brief = record["brief"]
    for key in ("brief", "brief_digest", "user_prompt_sha256"):
        record.pop(key)
    events[i] = original.validated_copy(update={"payload": record})
    incomplete = read_briefs(events)
    assert len(incomplete.attempts) == 1 and incomplete.unrecorded_attempts == 1
    events[i] = original.validated_copy(update={"payload": {**record, "brief": brief}})
    with pytest.raises(ValueError, match="digest"):
        read_briefs(events)
    fields = [
        {"question": "A different question."},
        {"checkpoint": None},
        {"decisions": [{**brief["decisions"][0], "decided_by": "Another researcher"}]},
        {"decisions": [{**brief["decisions"][0], "changed_fields": ["scope"]}]},
        {"through": brief["evidence"][0]},
        {"through_count": len(events)},
        {"evidence": [EventPointer.at(events[-1]).model_dump(mode="json")]},
    ]
    for patch in fields:
        altered = {**brief, **patch}
        payload = {
            **original.payload,
            "brief": altered,
            "brief_digest": canonical_json_digest(altered),
        }
        events[i] = original.validated_copy(update={"payload": payload})
        with pytest.raises(ValueError, match=r"request|receipt|cutoff|future event|event_missing"):
            read_briefs(events)


def test_changed_selection_cannot_borrow_an_unchanged_execution_plan(tmp_path: Path) -> None:
    from traceome.engine.store import LocalFileStore
    from traceome.workflows.evidence.receipts import InvestigationHistory
    from traceome.workflows.milestones import project_milestones
    from traceome.workflows.reporting.basis import freeze_report_basis

    service = RunService(Settings(data_dir=tmp_path, store_backend="file"))
    try:
        labels = service.demo_command().target_hints[:4]
        first = service.start_run(
            service.demo_command(target_hints=labels, review_checkpoint=CHECKPOINT)
        )
        assert first.pending_review
        revised = service.submit_review(
            SubmitReviewCommand(
                run_id=first.run_id,
                request_event_id=first.pending_review.request_event_id,
                action="amend",
                payload={"targets": list(labels[1:])},
            )
        )
        assert revised.pending_review
        assert first.pending_review.subject["plan_id"] == revised.pending_review.subject["plan_id"]
        assert (
            first.milestones.reviews.requests[-1].request.basis_digest
            == revised.milestones.reviews.requests[-1].request.basis_digest
        )
        assert first.pending_review.request_id != revised.pending_review.request_id
        review = decide(service, revised)
        assert review.pending_review and review.pending_review.kind == "gate2"
        before = len(service.read_events(first.run_id))
        report = decide(service, review)
        assert report.pending_review and report.pending_review.kind == "gate3"
        events = list(service.read_events(first.run_id))
        store = LocalFileStore(
            service.runs_dir / first.run_id, journey_id=first.run_id, snapshot=True
        )
    finally:
        service.close()
    trace = trace_from_events(events[:before], store)
    assert trace.scope == "gate2"
    assert trace.selection is not None and trace.selection.revision == 2
    assert trace.selection.target_count == 3 and trace.selection.scope.unmatched == labels[:1]
    assert trace.selection.request_event_id == revised.pending_review.request_event_id
    assert all(item.included_at_gate1 for item in trace.items)
    positions = {e.event_id: i for i, e in enumerate(events)}
    original = positions[first.pending_review.request_event_id]
    current = positions[revised.pending_review.request_event_id]
    proposal = positions[events[current].parent_ids[0]]
    selected = positions[str(review.milestones.target_list_event_id)]
    for change in (
        "published_order",
        "compiled_order",
        "crossed",
        "shown",
        "both",
        "question",
        "amendment",
    ):
        sample = events.copy()
        if change in {"published_order", "compiled_order"}:
            pos = selected if change == "published_order" else proposal
            payload = events[pos].model_dump(mode="json")["payload"]
            payload["targets"].reverse()
            sample[pos] = events[pos].validated_copy(update={"payload": payload})
        elif change == "crossed":
            sample[current] = events[current].validated_copy(
                update={"parent_ids": events[original].parent_ids}
            )
        else:
            payload = events[current].model_dump(mode="json")["payload"]
            if change == "amendment":
                payload["subject"]["scope"]["last_selection_event_id"] = None
            elif change == "question":
                payload["subject"]["scope"]["question"] = "A different question."
            else:
                payload["subject"]["target_labels"].reverse()
            sample[current] = events[current].validated_copy(update={"payload": payload})
            if change != "shown":
                fields = events[proposal].model_dump(mode="json")["payload"]
                fields["review_request"] = payload
                sample[proposal] = events[proposal].validated_copy(update={"payload": fields})
        with pytest.raises(ValueError, match="selection"):
            trace_from_events(sample[:before], store)
        state = project_milestones(sample)
        assert state.investigation_outcome
        with pytest.raises(ValueError, match="selection"):
            freeze_report_basis(
                state.investigation_outcome, state, InvestigationHistory.read(sample, store)
            )


def test_recorded_plan_input_and_review_are_bound_to_each_other(tmp_path: Path) -> None:
    from traceome.engine.store import LocalFileStore
    from traceome.workflows.milestones import project_milestones
    from traceome.workflows.selection import reviewed_selection

    service = RunService(Settings(data_dir=tmp_path, store_backend="file"))
    try:
        review = service.start_run(
            service.demo_command(
                target_hints=service.demo_command().target_hints[:3], review_checkpoint=CHECKPOINT
            )
        )
        assert review.pending_review and review.pending_review.kind == "gate1"
        request_id = review.pending_review.request_event_id
        current = decide(service, review)
        assert current.pending_review and current.pending_review.kind == "gate2"
        events = list(service.read_events(review.run_id))
        store = LocalFileStore(
            service.runs_dir / review.run_id, journey_id=review.run_id, snapshot=True
        )
    finally:
        service.close()
    locations = {e.event_id: i for i, e in enumerate(events)}
    question = locations[request_id]
    proposal = locations[events[question].parent_ids[0]]
    plan = locations[str(current.milestones.approved_plan_event_id)]

    for change in (
        "offered_routes",
        "original_reference",
        "planner_choice",
        "rationale",
        "charge",
        "reuse",
        "display_parameter",
        "repeated_parameter",
        "intake",
        "work",
        "malformed",
        "published_parameter",
        "published_key",
    ):
        sample = events.copy()
        receipt = events[question].model_dump(mode="json")["payload"]
        shown = receipt["subject"]
        compiled = events[proposal].model_dump(mode="json")["payload"]
        approved = events[plan].model_dump(mode="json")["payload"]
        if change == "offered_routes":
            shown["index_routes"] = ["galaxy"] if shown["index_routes"] != ["galaxy"] else ["build"]
        elif change == "charge":
            shown["cost_estimate"]["display"] = "No charge"
        elif change == "reuse":
            shown["reuses_stage2_outputs"] = True
        elif change == "display_parameter":
            shown["parameters"]["cpu_disk_gib"] += 50
        elif change == "repeated_parameter":
            for copy in (shown, compiled, approved):
                copy["parameters"]["cpu_disk_gib"] += 50
        elif change == "intake":
            for copy in (compiled, approved):
                copy["fastq_inputs"][0]["byte_count"] += 1
        elif change == "work":
            shown["projected_work"] = "Nothing will run"
        elif change == "rationale":
            receipt["agent_notes"][-1]["text"] = "A different reason for the same plan."
        elif change in ("original_reference", "planner_choice"):
            kind = "ReferenceSelected" if change == "original_reference" else "AgentRunFinished"
            pos = next(i for i, event in enumerate(events) if event.event_type == kind)
            payload = events[pos].model_dump(mode="json")["payload"]
            if change == "original_reference":
                payload["assembly_name"] = "A different assembly"
            else:
                payload["accepted"]["output"]["accession"] = "GCF_999999999.1"
            sample[pos] = events[pos].validated_copy(update={"payload": payload})
        elif change == "malformed":
            compiled["parameters"]["cpu_disk_gib"] = "bad value"
        elif change == "published_parameter":
            approved["parameters"]["cpu_disk_gib"] += 50
        else:
            approved["stage2_reuse_key"] = "c" * 64
        compiled["review_request"] = receipt
        for pos, payload in ((proposal, compiled), (question, receipt), (plan, approved)):
            sample[pos] = events[pos].validated_copy(update={"payload": payload})
        if change != "malformed" and not change.startswith("published_"):
            prefix = sample[: question + 1]
            with pytest.raises(ValueError, match="plan"):
                reviewed_selection(prefix, project_milestones(prefix), request_id)
        with pytest.raises(ValueError, match="plan"):
            trace_from_events(sample, store)


@pytest.mark.parametrize(
    "change", ["labels", "planner", "metadata", "notes", "assembly", "input_versions"]
)
def test_changed_gate1_display_cannot_issue_a_decision(tmp_path: Path, change: str) -> None:
    from traceome.domain.contracts import canonical_json
    from traceome.interfaces.service import RunServiceError

    settings = Settings(data_dir=tmp_path, store_backend="file")
    first = RunService(settings)
    try:
        cmd = first.demo_command(target_hints=first.demo_command().target_hints[:3])
        review = first.start_run(cmd)
        assert review.pending_review and review.pending_review.kind == "gate1"
        log = first.runs_dir / review.run_id / "journey.jsonl"
        events = list(first.read_events(review.run_id))
    finally:
        first.close()
    lines = [e.model_dump(mode="json") for e in events]
    assert lines[-1]["event_id"] == review.pending_review.request_event_id
    if change == "labels":
        lines[-1]["payload"]["subject"]["target_labels"].reverse()
    elif change == "planner":
        finished = next(row for row in lines if row["event_type"] == "AgentRunFinished")
        finished["payload"]["accepted"]["output"]["rationale"] = "A different explanation."
    elif change == "assembly":
        finished = next(row for row in lines if row["event_type"] == "AgentRunFinished")
        finished["payload"]["accepted"]["state"]["assembly_name"] = "Other assembly"
    elif change in ("metadata", "input_versions"):
        reference = next(row for row in lines if row["event_type"] == "ReferenceSelected")
        if change == "metadata":
            reference["payload"]["reference_bases"] += 1
        else:
            reference["payload"]["inputs_digest"] = {}
    else:
        note = lines[-1]["payload"]["agent_notes"][-1]
        note["text"] = "I used another reference."
        lines[-2]["payload"]["review_request"]["agent_notes"][-1] = note
    log.write_text("".join(canonical_json(line) + "\n" for line in lines))
    before = log.read_bytes()
    fresh = RunService(settings)
    try:
        with pytest.raises(RunServiceError, match="proposal_incomplete"):
            decide(fresh, review)
        assert log.read_bytes() == before
        stopped = fresh.submit_review(
            SubmitReviewCommand(
                run_id=review.run_id,
                request_event_id=review.pending_review.request_event_id,
                action="abort",
            )
        )
        assert stopped.pending_review is None
    finally:
        fresh.close()
