"""Reading the last item of a large report cannot depend on the inline preview."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from traceome.domain.exploration import ExplorationQuestion
from traceome.domain.publication import FindingFilters
from traceome.interfaces.commands import RunStatusView, SubmitReviewCommand
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings


def _approve(service: RunService, status: RunStatusView, expected: str) -> RunStatusView:
    request = status.pending_review
    assert request and request.kind == expected
    return service.submit_review(
        SubmitReviewCommand(
            run_id=status.run_id,
            action="approve",
            decided_by="Reviewer",
            request_event_id=request.request_event_id,
        )
    )


def test_changed_demo_scope_accounts_for_every_item_outside_the_preview(tmp_path: Path) -> None:
    service = RunService(Settings(data_dir=tmp_path))
    try:
        labels = tuple(f"EXAMPLE{i + 1}" for i in range(53))
        cmd = service.demo_command(target_hints=labels, review_checkpoint="Check this selection.")
        first = service.start_run(cmd)
        second = _approve(service, first, "gate1")
        third = _approve(service, second, "gate2")
        assert third.pending_review
        gate = third.pending_review.request_event_id
        run_id = third.run_id
        at_review = service.get_report_entries(run_id, anchor_id=gate, offset=50)
        assert at_review.scope == "review" and at_review.total == 53
        assert sum(group.count for group in at_review.groups) == 53
        preview_only = at_review.groups[0].validated_copy(update={"count": 50})
        with pytest.raises(ValidationError):
            at_review.validated_copy(
                update={
                    "groups": (preview_only,),
                    "matched": 50,
                    "entries": (),
                    "descriptions": (),
                }
            )
        assert at_review.context.research_question == cmd.research_question
        assert [item.claim_id for item in at_review.descriptions] == [
            item.claim_id for item in at_review.entries
        ]
        assert [entry.label for entry in at_review.entries] == list(labels[50:])
        assert at_review.next_offset is None
        done = _approve(service, third, "gate3")
        report = service.get_report(done.run_id)
        assert report.kind == "published"
        history = service.read_events(run_id)
        assert report.sections.entries_truncated
        assert len(report.sections.entries) == 50 and report.sections.entry_count == 53
        assert all(e.verdict != "verified" for e in report.sections.entries)
        assert report.explanatory_synthesis and report.explanatory_synthesis.coverage
        assert report.explanatory_synthesis.coverage.summary.omitted_count == 28
        assert "53 items" in report.explanatory_synthesis.narrative
        assert "nothing is claimed" in report.explanatory_synthesis.narrative
        assert "GT " not in report.explanatory_synthesis.narrative
        with pytest.raises(RunServiceError, match="report_changed"):
            service.get_report_entries(run_id, anchor_id=gate)
        published = report.report_id
        first_page = service.get_report_entries(run_id, anchor_id=published, limit=50)
        assert first_page.scope == "published" and first_page.next_offset == 50
        assert first_page.entries == report.sections.entries
        assert first_page.report_id == at_review.report_id == published
        assert first_page.groups == at_review.groups
        assert first_page.frozen == at_review.frozen == report.publication.boundary.frozen
        assert first_page.entries_digest == report.sections.entries_digest
        tail = service.get_report_entries(
            run_id, anchor_id=published, offset=first_page.next_offset
        )
        assert tail.entries == at_review.entries and tail.next_offset is None
        target = tail.entries[-1]
        assert tail.context.mode == "demo"
        overview = service.get_exploration(run_id)
        assert overview.row_count == 53
        answer = service.ask_run(
            run_id,
            ExplorationQuestion(revision=overview.revision, question=f"Show {target.target_id}"),
        )
        assert target.label in answer.cards[0].title
        assert answer.cards[0].sources[0].claim_id == target.claim_id
        assert service.read_events(run_id) == history
        focus = service.get_report_entries(
            run_id, anchor_id=published, filters=FindingFilters(claim_id=target.claim_id)
        )
        assert focus.entries == (target,) and focus.matched == 1
        for change in (
            {"groups": (focus.groups[0].validated_copy(update={"value": "allele"}),)},
            {"groups": (focus.groups[0].validated_copy(update={"label": "Incorrect"}),)},
            {
                "descriptions": (
                    focus.descriptions[0].validated_copy(update={"claim_id": "0" * 64}),
                )
            },
            {"filters": FindingFilters(target="allele")},
            {"filters": FindingFilters(claim_id="0" * 64)},
        ):
            with pytest.raises(ValidationError):
                focus.validated_copy(update=change)
        flagged = service.get_report_entries(run_id, anchor_id=published, search="flagged")
        assert flagged.matched == 0
        for text in ("example53", "T-0053", target.claim_id):
            result = service.get_report_entries(run_id, anchor_id=published, search=text)
            assert result.entries == (target,) and result.matched == 1 and result.total == 53
        trace = service.get_item_trace(run_id, anchor_id=published, claim_id=target.claim_id)
        assert len(trace.items) == 1 and trace.items[0].current_target_id == target.target_id
        assert not trace.items[0].excluded_from_report
        empty = service.get_report_entries(run_id, anchor_id=published, search="Missing.example")
        assert empty.matched == 0 and empty.entries == () and not empty.groups
        assert empty.next_offset is None and empty.total == 53
        by_target = service.get_report_entries(
            run_id,
            anchor_id=published,
            filters=FindingFilters(group_by="target"),
            search="EXAMPLE53",
        )
        assert [(g.value, g.count) for g in by_target.groups] == [("other", 1)]
        for offset, limit in [(-1, 1), (0, 0), (0, 101)]:
            with pytest.raises(RunServiceError, match="invalid_report_page"):
                service.get_report_entries(run_id, anchor_id=published, offset=offset, limit=limit)
        assert service.read_events(run_id) == history
        assert service.get_report(run_id) == report

    finally:
        service.close()


def test_comparison_pages_retain_unresolved_items_beyond_the_frozen_preview(tmp_path: Path) -> None:
    from contextlib import closing

    with closing(RunService(Settings(data_dir=tmp_path))) as service:
        labels = tuple(f"EXAMPLE{i + 1}" for i in range(53))
        start = service.start_run(
            service.demo_command(target_hints=labels, review_checkpoint="Check this selection.")
        )
        original = _approve(service, _approve(service, start, "gate1"), "gate2")
        assert original.pending_review
        changed = service.submit_review(
            SubmitReviewCommand(
                run_id=start.run_id,
                request_event_id=original.pending_review.request_event_id,
                action="amend",
                decided_by="Reviewer",
                payload={
                    "comparison": {
                        "question": "Which selected targets have the requested ALT in the file?",
                        "target_ids": ["T-0002", "T-0053"],
                        "left": {"test": "calls_alt"},
                        "operation": "only",
                    }
                },
            )
        )
        assert changed.pending_review
        request = changed.pending_review.request_event_id
        page = service.get_report_entries(
            start.run_id,
            anchor_id=request,
            filters=FindingFilters(group_by="comparison", comparison="unresolved"),
            limit=1,
            offset=1,
        )
        assert page.matched == 2 and page.total == 53
        assert page.entries[0].target_id == "T-0053" and page.next_offset is None
        assert {g.value: g.count for g in page.groups} == {"unresolved": 2, "not_compared": 51}
        saved = page.context.comparison
        assert saved and saved.result and saved.result.unresolved == ("T-0002", "T-0053")
        assert saved.result.possible_counts == (0, 1, 2) and saved.result.verdict is None
        empty = service.get_report_entries(
            start.run_id,
            anchor_id=request,
            filters=FindingFilters(group_by="comparison", comparison="matches"),
        )
        assert not empty.matched and empty.context == page.context
        assert page.descriptions[0].comparison == "unresolved"
        with pytest.raises(ValidationError):
            page.validated_copy(
                update={
                    "descriptions": (
                        page.descriptions[0].validated_copy(update={"comparison": "matches"}),
                    )
                }
            )
