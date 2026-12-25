"""A published investigation can seed a linked request without reopening the parent."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import JsonValue
from tests.support.interruptions import Backend

from traceome.interfaces.commands import FollowUpCommand, RunStatusView, SubmitReviewCommand
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings


def answer(
    service: RunService, state: RunStatusView, change: dict[str, JsonValue] | None = None
) -> RunStatusView:
    assert state.pending_review
    return service.submit_review(
        SubmitReviewCommand(
            run_id=state.run_id,
            request_event_id=state.pending_review.request_event_id,
            action="amend" if change else "approve",
            payload=change or {},
            reason="Selection for this report.",
        )
    )


@pytest.fixture(params=["file", "sqlite"])
def published(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[RunService, str, tuple[str, ...]]]:
    backend: Backend = request.param
    service = RunService(Settings(data_dir=tmp_path, store_backend=backend))
    try:
        labels = service.demo_command().target_hints[:4]
        gate1 = service.start_run(
            service.demo_command(target_hints=labels, review_checkpoint="Pause here.")
        )
        with pytest.raises(RunServiceError, match="report_not_published"):
            service.get_follow_up_options(gate1.run_id)
        gate2 = answer(service, gate1)
        smaller = answer(service, gate2, {"drop_targets": ["T-0001"]})
        gate3 = answer(service, smaller)
        shorter = answer(service, gate3, {"excluded_target_ids": ["T-0001"]})
        parent = answer(service, shorter)
        assert parent.state == "completed"
        yield service, parent.run_id, labels
    finally:
        service.close()


def test_linked_run_preserves_the_exact_point_and_requires_new_approvals(
    published: tuple[RunService, str, tuple[str, ...]],
) -> None:
    service, parent, labels = published
    original = service.read_events(parent)
    old_report = service.get_report(parent)
    options = service.get_follow_up_options(parent)
    assert options.parent_run_id == parent
    assert [(p.kind, p.labels) for p in options.choices] == [
        ("intake", labels),
        ("investigation", labels),
        ("investigation", labels[1:]),
        ("publication", labels[2:]),
    ]
    cmd = FollowUpCommand(
        source=options.choices[1].source,
        through=options.through,
        research_question="Compare the original selection.",
        requested_by="Researcher B",
    )
    child = service.start_follow_up(parent, cmd)
    assert child.run_id != parent and child.pending_review and child.pending_review.kind == "gate1"
    req = child.milestones.run_request
    assert req and req.origin
    assert req.origin.parent_run_id == parent and req.origin.source == cmd.source
    assert req.origin.through == cmd.through and req.origin.through_count == len(original)
    assert req.origin.kind == "investigation" and not req.origin.selection_changed
    assert req.requested_by == "Researcher B" and req.research_question == cmd.research_question
    assert req.target_hints == labels and not req.review_checkpoint
    assert not child.milestones.reviews.receipts and child.milestones.verified_outputs is None
    assert service.get_agent_briefs(child.run_id).attempts[0].brief.origin == req.origin
    assert {s.run_id: s.parent_run_id for s in service.list_runs()} == {
        parent: None,
        child.run_id: parent,
    }
    second = service.start_follow_up(
        parent, cmd.validated_copy(update={"source": options.choices[-1].source}), advance=False
    )
    assert (
        second.milestones.run_request and second.milestones.run_request.target_hints == labels[2:]
    )
    third = service.start_follow_up(
        parent,
        cmd.validated_copy(
            update={
                "source": options.choices[-1].source,
                "target_hints": labels[:1],
                "review_checkpoint": "Pause again.",
            }
        ),
        advance=False,
    )
    new = third.milestones.run_request
    assert new and new.origin and new.origin.selection_changed
    assert new.target_hints == labels[:1] and new.review_checkpoint == "Pause again."
    comparison = service.get_parent_comparison(child.run_id)
    assert comparison.source_labels == comparison.proposed_labels == labels
    assert not comparison.left_out and not comparison.added
    assert comparison.origin == req.origin
    assert not comparison.parent_advanced
    edited = service.get_parent_comparison(third.run_id)
    assert edited.left_out == labels[2:] and edited.added == labels[:1]
    assert service.read_events(parent) == original
    assert service.get_report(parent) == old_report
    with pytest.raises(RunServiceError, match="parent_not_linked"):
        service.get_parent_comparison(parent)


def test_refuse_wrong_selection_stale_snapshot_or_changed_input_before_creating_a_child(
    published: tuple[RunService, str, tuple[str, ...]],
) -> None:
    service, parent, _ = published
    options = service.get_follow_up_options(parent)
    original = service.read_events(parent)
    cmd = FollowUpCommand(
        source=options.choices[-1].source,
        through=options.through,
        research_question="A new direction",
    )
    with pytest.raises(RunServiceError, match="follow_up_stale"):
        service.start_follow_up(
            parent, cmd.validated_copy(update={"through": options.choices[0].source})
        )
    false = cmd.source.validated_copy(update={"content_digest": "0" * 64})
    with pytest.raises(RunServiceError, match="follow_up_stale"):
        service.start_follow_up(parent, cmd.validated_copy(update={"source": false}))
    req = service.get_status(parent).milestones.run_request
    assert req
    path = Path(req.fastq_inputs[0].location)
    before = path.stat()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    with pytest.raises(RunServiceError, match="follow_up_input_changed"):
        service.start_follow_up(parent, cmd)
    assert len(service.list_runs()) == 1
    assert service.read_events(parent) == original


def test_paper_selection_is_explicit_and_uses_the_parent_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import Any

    from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
    from pydantic_ai.models.function import FunctionModel

    from traceome.interfaces import demo

    factory = demo.planning_model

    def planner(scenario: Any) -> FunctionModel:
        default = factory(scenario)

        def read(messages: list[Any], info: Any) -> ModelResponse:
            if "read_paper_window" in {tool.name for tool in info.function_tools}:
                if not any(
                    isinstance(part, ToolReturnPart) and part.tool_name == "read_paper_window"
                    for message in messages
                    for part in message.parts
                ):
                    return ModelResponse(
                        parts=[ToolCallPart("read_paper_window", {"paper_index": 0})]
                    )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            info.output_tools[0].name,
                            {"targets": [], "rationale": "The attached memo names no items."},
                        )
                    ]
                )
            assert default.function is not None
            response = default.function(messages, info)
            assert isinstance(response, ModelResponse)
            return response

        return FunctionModel(read)

    monkeypatch.setattr(demo, "planning_model", planner)
    memo = tmp_path / "note.txt"
    memo.write_text("Original memo, no named items.")
    other = tmp_path / "addition.txt"
    other.write_text("New memo, no named items.")
    service = RunService(Settings(data_dir=tmp_path))
    try:
        cmd = service.demo_command(
            target_hints=service.demo_command().target_hints[:3], paper_paths=(str(memo),)
        )
        pending = service.start_run(cmd)
        assert pending.pending_review and pending.pending_review.kind == "gate1"
        final = answer(service, answer(service, pending))
        options = service.get_follow_up_options(final.run_id)
        assert options.paper_count == 1
        memo.write_text("Changed file should not be used.")
        child_cmd = FollowUpCommand(
            through=options.through,
            source=options.choices[0].source,
            research_question="A different question.",
            paper_paths=(str(other),),
        )
        plain = service.start_follow_up(final.run_id, child_cmd, advance=False)
        request = plain.milestones.run_request
        assert request and request.origin and request.origin.copied_paper_count == 0
        assert [service.read_artifact(plain.run_id, ref) for ref in request.paper_artifacts] == [
            other.read_bytes()
        ]
        linked = service.start_follow_up(
            final.run_id,
            child_cmd.validated_copy(update={"include_original_papers": True, "reuse": True}),
            advance=False,
        )
        req = linked.milestones.run_request
        assert (
            req
            and req.origin
            and req.origin.copied_paper_count == 1
            and req.origin.lookup_requested
        )
        assert all(ref.journey_id == linked.run_id for ref in req.paper_artifacts)
        assert service.get_parent_comparison(linked.run_id).origin == req.origin
        assert [service.read_artifact(linked.run_id, ref) for ref in req.paper_artifacts] == [
            b"Original memo, no named items.",
            other.read_bytes(),
        ]
    finally:
        service.close()


def test_parent_comparison_uses_original_prefix_and_reports_missing_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traceome.domain.events import ArtifactReference
    from traceome.engine.store import LocalFileStore

    service = RunService(Settings(data_dir=tmp_path, store_backend="file"))
    try:
        gate1 = service.start_run(
            service.demo_command(target_hints=service.demo_command().target_hints[:3])
        )
        parent = answer(service, answer(service, gate1)).run_id
        options = service.get_follow_up_options(parent)
        child = service.start_follow_up(
            parent,
            FollowUpCommand(
                through=options.through,
                source=options.choices[1].source,
                research_question="Ask again.",
            ),
        )
        before = service.get_parent_comparison(child.run_id)
        store = LocalFileStore(service.runs_dir / parent, journey_id=parent)
        store.append("Bookmark", {"about": options.through.source_event_id})
        assert service.get_parent_comparison(child.run_id) == before.validated_copy(
            update={"parent_advanced": True}
        )
        initial = LocalFileStore.get_bytes

        def changed(self: LocalFileStore, ref: ArtifactReference) -> bytes:
            data = initial(self, ref)
            return (
                data + b"!"
                if self.journey_id == parent and ref.media_type == "text/markdown"
                else data
            )

        monkeypatch.setattr(LocalFileStore, "get_bytes", changed)
        with pytest.raises(RunServiceError, match="parent_unavailable"):
            service.get_parent_comparison(child.run_id)
        assert service.get_status(child.run_id) == child
    finally:
        service.close()


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_read_artifact_checks_the_exact_source_even_when_both_runs_have_the_bytes(
    tmp_path: Path,
    backend: Backend,
) -> None:
    paper = tmp_path / "memo.txt"
    paper.write_bytes(b"public memo")
    service = RunService(Settings(data_dir=tmp_path, store_backend=backend))
    try:
        cmd = service.demo_command(paper_paths=(str(paper),))
        first = service.start_run(cmd, advance=False)
        second = service.start_run(cmd, advance=False)
        assert first.milestones.run_request and second.milestones.run_request
        (ref,) = first.milestones.run_request.paper_artifacts
        (same,) = second.milestones.run_request.paper_artifacts
        assert service.read_artifact(second.run_id, same) == b"public memo"
        for invalid in (
            ref,
            ref.model_copy(update={"journey_id": second.run_id}),
            same.model_copy(update={"media_type": "application/pdf"}),
        ):
            with pytest.raises(RunServiceError, match="artifact_not_found"):
                service.read_artifact(second.run_id, invalid)
    finally:
        service.close()


def test_linked_lookup_is_a_new_choice_and_records_the_exact_source(tmp_path: Path) -> None:
    from typing import Any

    from traceome.interfaces import demo
    from traceome.interfaces.runtime import RuntimeContext, build_runtime
    from traceome.interfaces.snapshot import run_configuration

    selected: list[str | None] = []

    def offline(settings: Settings, **kwargs: Any) -> RuntimeContext:
        selected.append(kwargs.get("reuse_bucket"))
        return build_runtime(
            settings, **{**kwargs, "mode": "demo", "scenario": demo.DEFAULT_SCENARIO}
        )

    settings = Settings(data_dir=tmp_path, default_reuse_bucket="lab-source")
    service = RunService(settings, runtime_factory=offline)
    try:
        demo_request = service.demo_command()
        cmd = demo_request.validated_copy(
            update={
                "mode": "live",
                "scenario": None,
                "target_hints": demo_request.target_hints[:2],
                "bucket": "destination",
                "reuse": False,
            }
        )
        pending = service.start_run(cmd)
        parent = answer(service, answer(service, pending))
        options = service.get_follow_up_options(parent.run_id)
        child_cmd = FollowUpCommand(
            through=options.through,
            source=options.choices[0].source,
            research_question="A second question.",
            reuse=True,
        )
        for source in ("lab-source", "another-source", None):
            child = service.start_follow_up(
                parent.run_id,
                child_cmd
                if source == "lab-source"
                else child_cmd.validated_copy(
                    update={"reuse_bucket": source, "reuse": source is not None}
                ),
                advance=False,
            )
            assert selected[-1] == source
            config = run_configuration(service.read_events(child.run_id))
            assert config.bucket == "destination" and config.reuse_bucket == source
            reopened = RunService(
                settings.model_copy(update={"default_reuse_bucket": "new-source"}),
                runtime_factory=offline,
            )
            try:
                assert reopened.get_parent_comparison(child.run_id).origin.lookup_bucket == source
            finally:
                reopened.close()
    finally:
        service.close()


def test_preview_counts_the_same_occurrences_as_the_saved_comparison() -> None:
    from traceome.domain.lineage import label_difference

    original = ("rs1", "rs2", "rs2")
    updated = ("rs2", "rs1", "rs1")
    assert label_difference(updated, original) == ("rs1",)
    assert label_difference(original, updated) == ("rs2",)
    assert not label_difference(original[::-1], original)


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_first_visible_intake_is_complete_after_power_loss(
    tmp_path: Path, backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.interruptions import PowerLoss

    from traceome.domain.events import JourneyEvent
    from traceome.engine import sqlite_store, store
    from traceome.interfaces.snapshot import run_configuration

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    paper = tmp_path / "memo.txt"
    paper.write_text("What was investigated?")
    service = RunService(settings)

    def interrupt(event: JourneyEvent) -> None:
        if event.event_type == "RunRequested":
            raise PowerLoss

    try:
        cmd = service.demo_command(paper_paths=(str(paper),), reuse=True)
        with monkeypatch.context() as patch, pytest.raises(PowerLoss):
            patch.setattr(sqlite_store if backend == "sqlite" else store, "log_event", interrupt)
            service.start_run(cmd, advance=False)
    finally:
        service.close()
    reopened = RunService(settings)
    try:
        (saved,) = reopened.list_runs()
        assert saved.state == "ready"
        events = reopened.read_events(saved.run_id)
        assert [e.event_type for e in events] == ["RunRequested", "RunConfigured"]
        assert run_configuration(events).reuse_bucket == "traceome-demo"
        assert (
            reopened.read_artifact(saved.run_id, events[0].artifact_references[0])
            == paper.read_bytes()
        )
        request = reopened.get_status(saved.run_id).milestones.run_request
        assert request and request.research_question == cmd.research_question
    finally:
        reopened.close()
