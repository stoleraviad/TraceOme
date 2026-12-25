"""A saved approval is meaningful only alongside the exact artifacts it covers."""

from contextlib import closing
from pathlib import Path

import pytest
from tests.support.interruptions import Backend
from tests.support.investigation import trace_from_events

from traceome.domain.events import ArtifactReference, EventPointer
from traceome.domain.exploration import ExplorationQuestion
from traceome.domain.review_subjects import Gate3Subject
from traceome.domain.vocab import ReviewAction
from traceome.engine.cas import LocalCasArtifactStore
from traceome.engine.store import LocalFileStore
from traceome.interfaces.commands import RunStatusView, SubmitReviewCommand
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.reporting.models import FrozenReportBasis
from traceome.workflows.reporting.reader import read_reviewed_report


def approve(service: RunService, state: RunStatusView) -> RunStatusView:
    assert state.pending_review
    return service.submit_review(
        SubmitReviewCommand(
            run_id=state.run_id,
            action="approve",
            request_event_id=state.pending_review.request_event_id,
        )
    )


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_investigation_checks_current_and_earlier_tables_before_accepting_a_decision(
    tmp_path: Path, backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = RunService(Settings(data_dir=tmp_path, store_backend=backend))
    try:
        first = approve(service, service.start_run(service.demo_command()))
        assert first.pending_review and first.pending_review.kind == "gate2"
        revised = service.submit_review(
            SubmitReviewCommand(
                run_id=first.run_id,
                action="amend",
                request_event_id=first.pending_review.request_event_id,
                payload={"drop_targets": ["T-0001"]},
            )
        )
        assert revised.pending_review and revised.pending_review.kind == "gate2"
        run_id = first.run_id
        review_id = revised.pending_review.request_event_id
        initial, current = service.get_item_trace(run_id).revisions
        before = service.read_events(run_id)
        get = LocalCasArtifactStore.get_bytes
        selected = ""

        def substitute(store: LocalCasArtifactStore, reference: ArtifactReference) -> bytes:
            return get(store, reference) + (b" " if reference.artifact_id == selected else b"")

        monkeypatch.setattr(LocalCasArtifactStore, "get_bytes", substitute)
        actions: tuple[ReviewAction, ...] = ("approve", "amend")
        for revision in (initial, current):
            selected = revision.table.artifact_id
            for action in actions:
                with pytest.raises(RunServiceError, match="trace_incomplete"):
                    service.submit_review(
                        SubmitReviewCommand(
                            run_id=run_id,
                            request_event_id=review_id,
                            action=action,
                            payload={"drop_targets": ["T-0001"]} if action == "amend" else {},
                        ),
                        resume=False,
                    )
                assert service.read_events(run_id) == before
        aborted = service.submit_review(
            SubmitReviewCommand(run_id=run_id, request_event_id=review_id, action="abort")
        )
        assert aborted.pending_review is None
    finally:
        service.close()


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_report_and_trace_refuse_any_changed_artifact(
    tmp_path: Path,
    backend: Backend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = RunService(Settings(data_dir=tmp_path, store_backend=backend))
    try:
        cmd = service.demo_command(target_hints=service.demo_command().target_hints[:3])
        gate3 = approve(service, service.start_run(cmd))
        assert gate3.pending_review and gate3.pending_review.kind == "gate3"
        frozen = next(
            e for e in service.read_events(gate3.run_id) if e.event_type == "ReportBasisFrozen"
        )
        source = FrozenReportBasis.model_validate(frozen.payload).sections.table_artifact_ref
        inputs = (*frozen.artifact_references, source)
        selected = ""
        read = LocalCasArtifactStore.get_bytes

        def changed(store: LocalCasArtifactStore, reference: ArtifactReference) -> bytes:
            data = read(store, reference)
            return data[:-1] + bytes([data[-1] ^ 1]) if reference.artifact_id == selected else data

        monkeypatch.setattr(LocalCasArtifactStore, "get_bytes", changed)
        before = service.read_events(gate3.run_id)
        for ref in inputs:
            selected = ref.artifact_id
            with pytest.raises(RunServiceError, match="trace_incomplete"):
                service.get_item_trace(gate3.run_id)
            with pytest.raises(RunServiceError, match="report_incomplete"):
                service.get_report_entries(
                    gate3.run_id, anchor_id=gate3.pending_review.request_event_id
                )
            with pytest.raises(RunServiceError, match="report_incomplete"):
                approve(service, gate3)
            assert service.read_events(gate3.run_id) == before
        selected = ""
        published = approve(service, gate3)
        assert published.state == "completed"
        original = service.get_report(gate3.run_id)
        question = ExplorationQuestion(
            revision=service.get_exploration(gate3.run_id).revision,
            question="What are the findings?",
        )
        for ref in inputs:
            selected = ref.artifact_id
            with pytest.raises(RunServiceError, match="trace_incomplete"):
                service.get_item_trace(gate3.run_id)
            with pytest.raises(RunServiceError, match="report_incomplete"):
                service.get_report(gate3.run_id)
            with pytest.raises(RunServiceError, match="report_incomplete"):
                service.get_exploration(gate3.run_id)
            with pytest.raises(RunServiceError, match="report_incomplete"):
                service.ask_run(gate3.run_id, question)
        selected = ""
        assert service.get_report(gate3.run_id) == original
    finally:
        service.close()


@pytest.mark.parametrize("backend", ["file", "sqlite"])
@pytest.mark.parametrize("with_writer", [True, False])
def test_publication_has_a_pinned_appendix_and_separate_decisions(
    tmp_path: Path, backend: Backend, with_writer: bool
) -> None:
    service = RunService(Settings(data_dir=tmp_path, store_backend=backend))
    try:
        cmd = service.demo_command(target_hints=service.demo_command().target_hints[:3])
        first = service.start_run(cmd)
        review = approve(service, first)
        if not with_writer:
            assert review.pending_review
            review = service.submit_review(
                SubmitReviewCommand(
                    run_id=review.run_id,
                    action="amend",
                    payload={"include_synthesis": False},
                    request_event_id=review.pending_review.request_event_id,
                )
            )
        assert review.pending_review and review.pending_review.kind == "gate3"
        subject = Gate3Subject.model_validate(review.pending_review.subject)
        assert subject.boundary
        approved = review.milestones.investigation_outcome
        assert approved and subject.findings == approved.findings.results
        assert "investigation_summary" not in review.pending_review.subject
        done = service.submit_review(
            SubmitReviewCommand(
                run_id=review.run_id,
                action="approve",
                decided_by="Publisher",
                reason="Ready to share.",
                request_event_id=review.pending_review.request_event_id,
            )
        )
        events = service.read_events(done.run_id)
        report = service.get_report(done.run_id)
        assert report.kind == "published"
        assert report.sections.run_metadata.research_question == cmd.research_question
        assert report.sections.findings == subject.findings
        assert "investigation_summary" not in report.sections.model_dump()
        assert all("agent_note" not in row.model_dump() for row in report.sections.entries)
        assert all(
            "Agent note (" not in " ".join(line.details)
            for line in report.sections.key_decision_flow
        )
        path = report.publication
        assert path.boundary == subject.boundary
        assert path.boundary.appendix.seq == report.sections.journey_log_count
        assert path.boundary.frozen.seq == path.boundary.appendix.seq + 1
        assert path.review.event.source_event_id == review.pending_review.request_event_id
        assert (
            path.approval.event.source_event_id
            == done.milestones.reviews.receipts[-1].decision_event_id
        )
        assert path.approved_by == "Publisher" and path.note == "Ready to share."
        assert path.facts.event.source_event_id == done.milestones.grounded_report_event_id
        assert path.explanation is not None if with_writer else path.explanation is None
        assert path.explanation_skipped == (None if with_writer else "facts_only_requested")
        seq = 0
        for record in [
            path.boundary.appendix,
            path.boundary.frozen,
            path.choice,
            path.review,
            path.approval,
            path.facts,
            path.explanation,
        ]:
            if record is None:
                continue
            assert record.seq > seq
            seq = record.seq
            assert record.event == EventPointer.at(events[seq - 1])
            assert record.occurred_at == events[seq - 1].occurred_at
        if backend == "file":
            store = LocalFileStore(service.runs_dir / done.run_id, journey_id=done.run_id)
            store.append("Bookmark", {"about": path.facts.event.source_event_id})
            later = service.get_report(done.run_id)
            assert later.kind == "published" and later.publication == path
            assert later.markdown_artifact == report.markdown_artifact
            swapped = list(events)
            swapped[path.facts.seq - 1] = events[path.facts.seq - 1].validated_copy(
                update={"parent_ids": (path.review.event.source_event_id,)}
            )
            with pytest.raises(ValueError, match="publication"):
                read_reviewed_report(done.milestones, InvestigationHistory.read(swapped, store))
    finally:
        service.close()


def test_investigation_notes_must_match_the_completed_attempt(tmp_path: Path) -> None:
    """A later report cannot legitimize a changed statement on either draft."""
    from traceome.workflows.milestones import project_milestones
    from traceome.workflows.reporting.basis import freeze_report_basis

    service = RunService(Settings(data_dir=tmp_path, store_backend="file"))
    try:
        cmd = service.demo_command(
            target_hints=("Kite", "Moss", "Quartz"), review_checkpoint="Review."
        )
        gate = approve(service, service.start_run(cmd))
        assert gate.pending_review and gate.pending_review.kind == "gate2"
        changed = service.submit_review(
            SubmitReviewCommand(
                run_id=gate.run_id,
                request_event_id=gate.pending_review.request_event_id,
                action="amend",
                payload={"drop_targets": ["T-0001"], "reconsider": {"T-0002": "Why?"}},
            )
        )
        assert changed.pending_review and changed.pending_review.kind == "gate2"
        at_gate = service.read_events(gate.run_id)
        report = approve(service, changed)
        assert report.pending_review and report.pending_review.kind == "gate3"
        finished = approve(service, report)
        assert finished.state == "completed"
        events = service.read_events(gate.run_id)
        store = LocalFileStore(
            service.runs_dir / gate.run_id, journey_id=gate.run_id, snapshot=True
        )
    finally:
        service.close()
    trace = trace_from_events(events, store)
    assert len(trace.revisions) == 2 and trace.scope == "published"
    history = InvestigationHistory.read(events, store)
    reviewed = read_reviewed_report(project_milestones(events), history)
    evidence = history.evidence_before(reviewed.frozen)
    assert reviewed.frozen.event_id not in evidence.by_id
    assert any(run.inputs.role == "report_explainer" for run in history.runs.values())
    assert all(run.inputs.role != "report_explainer" for run in evidence.runs.values())
    for revision in trace.revisions:
        pos = next(
            i for i, e in enumerate(events) if e.event_id == revision.agent_finished_event_id
        )
        original = events[pos]
        attempt = str(original.payload["run_event_id"])
        assert attempt in evidence.runs
        before_finish = history.evidence_before(original)
        assert attempt in before_finish.by_id and attempt not in before_finish.runs
        for field, value in (
            ("summary", "A different public statement."),
            ("review_reason", "Another reason to pause."),
            ("state", "b" * 64),
            ("work_id", "f" * 64),
            ("replies", [{"target_id": "T-0001", "text": "An invented reply."}]),
        ):
            payload = original.model_dump(mode="json")["payload"]
            record = payload["accepted"]
            target = record if field in {"state", "work_id"} else record["output"]
            assert target.get(field) != value
            target[field] = value
            altered = (
                *events[:pos],
                original.validated_copy(update={"payload": payload}),
                *events[pos + 1 :],
            )
            state = project_milestones(altered)
            assert state.investigation_outcome
            with pytest.raises(ValueError, match=r"[Ii]nvestigation"):
                trace_from_events(altered[: len(at_gate)], store)
            with pytest.raises(ValueError, match=r"[Ii]nvestigation"):
                read_reviewed_report(state, InvestigationHistory.read(altered, store))
            with pytest.raises(ValueError, match=r"[Ii]nvestigation"):
                freeze_report_basis(
                    state.investigation_outcome, state, InvestigationHistory.read(altered, store)
                )


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_changed_report_between_approval_and_resume_stops_publication(
    tmp_path: Path, backend: Backend
) -> None:
    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with closing(RunService(settings)) as service:
        cmd = service.demo_command(target_hints=service.demo_command().target_hints[:3])
        gate3 = approve(service, service.start_run(cmd))
        assert gate3.pending_review and gate3.pending_review.kind == "gate3"
        service.submit_review(
            SubmitReviewCommand(
                run_id=gate3.run_id,
                action="approve",
                request_event_id=gate3.pending_review.request_event_id,
            ),
            resume=False,
        )
        frozen = next(
            e for e in service.read_events(gate3.run_id) if e.event_type == "ReportBasisFrozen"
        )

    digest = frozen.artifact_references[0].artifact_id.removeprefix("sha256:")
    (artifact,) = tmp_path.rglob(digest)
    original = artifact.read_bytes()
    artifact.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with closing(RunService(settings)) as restarted:
        result = restarted.resume_run(gate3.run_id)
        assert result.state == "stopped"
        assert result.stop is not None and result.stop.step == "verify_approval"
        assert result.stop.fault_class == "invariant"
        assert not any(
            e.event_type in {"GroundedReportPublished", "ExplanatorySynthesisPublished"}
            for e in restarted.read_events(gate3.run_id)
        )


@pytest.mark.parametrize("change", ["draft_pointer", "approval", "parent", "approval_request"])
def test_a_table_alone_cannot_authorize_an_investigation_for_reporting(
    tmp_path: Path, change: str
) -> None:
    from traceome.workflows.milestones import project_milestones
    from traceome.workflows.reporting import ReportConservationError
    from traceome.workflows.reporting.basis import freeze_report_basis

    with closing(RunService(Settings(data_dir=tmp_path, store_backend="file"))) as service:
        cmd = service.demo_command(target_hints=("Kite", "Moss"), review_checkpoint="Review.")
        gate = approve(service, service.start_run(cmd))
        assert gate.pending_review and gate.pending_review.kind == "gate2"
        report = approve(service, gate)
        assert report.pending_review and report.pending_review.kind == "gate3"
        events = list(service.read_events(gate.run_id))
        store = LocalFileStore(
            service.runs_dir / gate.run_id, journey_id=gate.run_id, snapshot=True
        )
    cut = next(i for i, e in enumerate(events) if e.event_type == "InvestigationOutcomeRecorded")
    events = events[: cut + 1]
    original = events[-1]
    payload = original.model_dump(mode="json")["payload"]
    if change == "draft_pointer":
        payload["evidence_pointers"] = payload["evidence_pointers"][:1]
        payload["findings"]["summary"]["text"] = "A statement no one reviewed."
    if change == "approval":
        payload["approval_receipt"] = None
    if change == "parent":
        original = original.validated_copy(update={"parent_ids": ()})
    if change == "approval_request":
        index = next(
            i for i, e in enumerate(events) if e.event_id == gate.pending_review.request_event_id
        )
        events[index] = events[index].validated_copy(update={"parent_ids": ()})
    events[-1] = original.validated_copy(update={"payload": payload})
    state = project_milestones(events)
    assert state.investigation_outcome
    with pytest.raises(ReportConservationError, match=r"[Ii]nvestigation|Gate 2"):
        freeze_report_basis(
            state.investigation_outcome, state, InvestigationHistory.read(events, store)
        )


def test_published_trace_reads_each_table_once_per_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections import Counter

    service = RunService(Settings(data_dir=tmp_path, store_backend="file"))
    try:
        cmd = service.demo_command(
            target_hints=service.demo_command().target_hints[:4],
            review_checkpoint="Inspect this table.",
        )
        first = approve(service, service.start_run(cmd))
        assert first.pending_review and first.pending_review.kind == "gate2"
        revised = service.submit_review(
            SubmitReviewCommand(
                run_id=first.run_id,
                request_event_id=first.pending_review.request_event_id,
                action="amend",
                payload={"drop_targets": "T-0001"},
            )
        )
        assert revised.pending_review and revised.pending_review.kind == "gate2"
        revisions = service.get_item_trace(first.run_id).revisions
        assert len(revisions) == 2
        published = approve(service, approve(service, revised))
        assert published.state == "completed"
        ids = {r.table.artifact_id for r in revisions}
        reads: Counter[str] = Counter()
        read = LocalCasArtifactStore.get_bytes
        changed = ""

        def count(store: LocalCasArtifactStore, ref: ArtifactReference) -> bytes:
            if ref.artifact_id in ids:
                reads[ref.artifact_id] += 1
            return read(store, ref) + (b" " if changed == ref.artifact_id else b"")

        monkeypatch.setattr(LocalCasArtifactStore, "get_bytes", count)
        service.get_item_trace(first.run_id)
        assert reads == Counter(ids)
        for artifact_id in ids:
            changed = artifact_id
            with pytest.raises(RunServiceError, match="trace_incomplete"):
                service.get_item_trace(first.run_id)
    finally:
        service.close()


@pytest.mark.parametrize("changed", ["reference", "narrative"])
def test_reopening_rebinds_values_even_when_the_synthesis_digest_was_updated(
    tmp_path: Path,
    changed: str,
) -> None:
    from traceome.domain.contracts import canonical_json_digest
    from traceome.workflows.milestones import project_milestones
    from traceome.workflows.reporting.basis import ReportConservationError

    with closing(RunService(Settings(data_dir=tmp_path, store_backend="file"))) as service:
        cmd = service.demo_command(target_hints=service.demo_command().target_hints[:3])
        review = approve(service, service.start_run(cmd))
        events = list(service.read_events(review.run_id))
        store = LocalFileStore(service.runs_dir / review.run_id, journey_id=review.run_id)
    read_reviewed_report(review.milestones, InvestigationHistory.read(events, store))
    pos = next(i for i, e in enumerate(events) if e.event_type == "ExplanatorySynthesisDrafted")
    event = events[pos]
    payload = event.model_dump(mode="json")["payload"]
    subject = payload["review"]["subject"]
    synthesis = subject["explanatory_synthesis"]
    ref = synthesis["references"][0]
    assert ref["path"] == "group.1" and ref["value"] in synthesis["narrative"]
    original = ref["value"]
    replacement = "33 rows recorded."
    synthesis["narrative"] = synthesis["narrative"].replace(original, replacement)
    if changed == "reference":
        ref["value"] = replacement
        note = payload["review"]["agent_notes"][0]
        assert note["text"] == original and note["references"][0]["value"] == original
        note["text"] = replacement
        note["references"][0]["value"] = replacement
    subject["synthesis_digest"] = canonical_json_digest(synthesis)
    events[pos] = event.validated_copy(update={"payload": payload})
    request = events[pos + 1]
    assert request.event_type == "ReviewRequested"
    events[pos + 1] = request.validated_copy(update={"payload": payload["review"]})
    if changed == "narrative":
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="Highlights must reproduce"):
            project_milestones(events)
    else:
        with pytest.raises(ReportConservationError, match="traced to the reviewed rows"):
            read_reviewed_report(
                project_milestones(events), InvestigationHistory.read(events, store)
            )


def test_facts_only_choice_cannot_claim_a_writer(tmp_path: Path) -> None:
    from traceome.workflows.reporting.basis import ReportConservationError

    with closing(RunService(Settings(data_dir=tmp_path, store_backend="file"))) as service:
        cmd = service.demo_command(target_hints=service.demo_command().target_hints[:3])
        first = approve(service, service.start_run(cmd))
        assert first.pending_review and first.pending_review.kind == "gate3"
        facts = service.submit_review(
            SubmitReviewCommand(
                run_id=first.run_id,
                action="amend",
                payload={"include_synthesis": False},
                request_event_id=first.pending_review.request_event_id,
            )
        )
        events = list(service.read_events(first.run_id))
        store = LocalFileStore(service.runs_dir / first.run_id, journey_id=first.run_id)
    read_reviewed_report(facts.milestones, InvestigationHistory.read(events, store))
    index = next(i for i, e in enumerate(events) if e.event_type == "ExplanatorySynthesisSkipped")
    writer = next(e for e in events if e.event_type == "AgentRunStarted")
    choice = events[index]
    events[index] = choice.validated_copy(
        update={"parent_ids": (*choice.parent_ids, writer.event_id)}
    )
    with pytest.raises(ReportConservationError, match="writer"):
        read_reviewed_report(facts.milestones, InvestigationHistory.read(events, store))


@pytest.mark.parametrize("changed", ["selection", "finding", "summary"])
def test_reopening_checks_the_writer_selection_and_investigator_evidence_separately(
    tmp_path: Path, changed: str
) -> None:
    from traceome.domain.contracts import canonical_json_digest
    from traceome.domain.review_subjects import Gate2Subject
    from traceome.workflows.milestones import project_milestones
    from traceome.workflows.reporting.basis import ReportConservationError

    with closing(RunService(Settings(data_dir=tmp_path, store_backend="file"))) as service:
        run = approve(service, service.start_run(service.demo_command()))
        assert run.pending_review and run.pending_review.kind == "gate2"
        gate2 = Gate2Subject.model_validate(run.pending_review.subject)
        review = approve(service, run)
        assert review.pending_review and review.pending_review.kind == "gate3"
        gate3 = Gate3Subject.model_validate(review.pending_review.subject)
        assert gate2.findings == gate3.findings
        assert gate2.investigation_summary is not None
        assert "investigation_summary" not in gate3.model_dump()
        markdown = service.read_artifact(
            review.run_id, gate3.grounded_report_markdown_artifact
        ).decode()
        assert all(f.display in markdown for f in gate2.findings)
        assert gate2.investigation_summary.text not in markdown
        assert "Agent note (" not in markdown
        assert "no_coverage" not in markdown
        assert "No usable call" in markdown
        assert gate3.explanatory_synthesis
        assert tuple(n.text for n in review.pending_review.agent_notes) == tuple(
            ref.value for ref in gate3.explanatory_synthesis.references
        )
        events = list(service.read_events(review.run_id))
        store = LocalFileStore(service.runs_dir / review.run_id, journey_id=review.run_id)

    read_reviewed_report(review.milestones, InvestigationHistory.read(events, store))
    pos = next(i for i, e in enumerate(events) if e.event_type == "ExplanatorySynthesisDrafted")
    event = events[pos]
    payload = event.model_dump(mode="json")["payload"]
    subject = payload["review"]["subject"]
    synthesis = subject["explanatory_synthesis"]
    reason = "does not match the frozen revision"
    if changed == "selection":
        details = synthesis["coverage"]["detail_target_ids"]
        assert len(details) > 1
        details.reverse()
        subject["synthesis_digest"] = canonical_json_digest(synthesis)
        reason = "differ from the evidence supplied"
    elif changed == "finding":
        subject["findings"][0]["statement"] = "An unreviewed finding."
    else:
        subject["investigation_summary"] = {"text": "An unreviewed summary."}
        with pytest.raises(ValueError, match="investigation_summary"):
            Gate3Subject.model_validate(subject)
        return
    events[pos] = event.validated_copy(update={"payload": payload})
    request = events[pos + 1]
    assert request.event_type == "ReviewRequested"
    events[pos + 1] = request.validated_copy(update={"payload": payload["review"]})
    with pytest.raises(ReportConservationError, match=reason):
        read_reviewed_report(project_milestones(events), InvestigationHistory.read(events, store))


@pytest.mark.parametrize("backend", ["file", "sqlite"])
def test_closed_publication_opens_after_an_upgrade_to_labels_and_preview_size(
    tmp_path: Path, backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traceome.workflows.evidence import comparisons
    from traceome.workflows.reporting import basis, packet

    settings = Settings(data_dir=tmp_path, store_backend=backend)
    with closing(RunService(settings)) as service:
        gate = approve(service, approve(service, service.start_run(service.demo_command())))
        run_id = approve(service, gate).run_id
        report = service.get_report(run_id)
        assert report.kind == "published" and report.markdown_artifact
        markdown = service.read_artifact(run_id, report.markdown_artifact)
        page = service.get_report_entries(run_id, anchor_id=report.report_id)
        trace = service.get_item_trace(run_id)
        exploration = service.get_exploration(run_id)
    label = comparisons.finding_label
    group = packet.group_facts
    monkeypatch.setattr(
        comparisons,
        "finding_label",
        lambda key: label(key).replace("Low confidence", "Lower confidence"),
    )
    monkeypatch.setattr(packet, "group_facts", lambda rows: group(rows).replace("rows", "items"))
    monkeypatch.setattr(basis, "INLINE_ENTRIES_PREVIEW_CAP", 25)
    with closing(RunService(settings)) as fresh:
        assert fresh.get_report(run_id) == report
        assert fresh.get_report_entries(run_id, anchor_id=report.report_id) == page
        assert fresh.get_item_trace(run_id) == trace
        assert fresh.get_exploration(run_id) == exploration
        assert fresh.read_artifact(run_id, report.markdown_artifact) == markdown


def test_reader_distinguishes_unknown_format_from_missing_bytes(tmp_path: Path) -> None:
    from traceome.workflows.reporting import UnsupportedReportFormat, read_reviewed_report

    with closing(RunService(Settings(data_dir=tmp_path, store_backend="file"))) as service:
        view = approve(
            service,
            service.start_run(
                service.demo_command(target_hints=service.demo_command().target_hints[:3])
            ),
        )
        assert view.pending_review and view.pending_review.kind == "gate3"
        events = list(service.read_events(view.run_id))
        store = LocalFileStore(service.runs_dir / view.run_id, journey_id=view.run_id)
    i = next(i for i, e in enumerate(events) if e.event_type == "ReportBasisFrozen")
    from traceome.domain.report import report_basis_digest

    original = FrozenReportBasis.model_validate(events[i].payload)
    assert original.sections.format_version == 1
    sections = original.sections.validated_copy(update={"format_version": 9999})
    newer = original.validated_copy(
        update={
            "sections": sections,
            "basis_digest": report_basis_digest(
                sections, original.evidence_pointers, original.citations
            ),
        }
    )
    events[i] = events[i].validated_copy(update={"payload": newer.model_dump(mode="json")})
    with pytest.raises(UnsupportedReportFormat):
        read_reviewed_report(view.milestones, InvestigationHistory.read(events, store))
