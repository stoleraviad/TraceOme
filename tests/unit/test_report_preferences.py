"""Changes to a draft, returning to investigation and publication have separate lifetimes."""

from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import pytest
from pydantic import JsonValue

from traceome.domain.review_subjects import Gate3Subject
from traceome.domain.vocab import ReviewAction
from traceome.interfaces.cli import render_review
from traceome.interfaces.commands import RunStatusView, SubmitReviewCommand
from traceome.interfaces.service import RunService, RunServiceError
from traceome.settings import Settings


@pytest.fixture
def service(tmp_path: Path) -> Iterator[RunService]:
    service = RunService(Settings(data_dir=tmp_path))
    try:
        yield service
    finally:
        service.close()


def answer(
    service: RunService,
    state: RunStatusView,
    payload: dict[str, JsonValue] | None = None,
    *,
    action: ReviewAction = "approve",
    reason: str | None = None,
) -> RunStatusView:
    assert state.pending_review
    return service.submit_review(
        SubmitReviewCommand(
            run_id=state.run_id,
            request_event_id=state.pending_review.request_event_id,
            action="amend" if payload else action,
            payload=payload or {},
            reason=reason,
            decided_by="A. Reviewer",
        )
    )


def gate3(service: RunService, n: int = 4) -> RunStatusView:
    first = service.start_run(
        service.demo_command(
            target_hints=service.demo_command().target_hints[:n],
            review_checkpoint="Review this selection.",
        )
    )
    second = answer(service, first)
    assert second.pending_review and second.pending_review.kind == "gate2"
    return answer(service, second)


def draft(state: RunStatusView) -> Gate3Subject:
    assert state.pending_review and state.pending_review.kind == "gate3"
    return Gate3Subject.model_validate(state.pending_review.subject)


def test_replacement_history_follows_the_approved_edit_not_a_row_number(
    service: RunService,
) -> None:
    initial = service.demo_command().target_hints[:3]
    start = service.start_run(
        service.demo_command(target_hints=initial, review_checkpoint="Review selection.")
    )
    second = answer(service, start)
    first = answer(
        service, second, {"drop_targets": ["T-0001"], "replace_targets": {"T-0002": "chr1:555"}}
    )
    revised = answer(service, first, {"replace_targets": {"chr1:555": "chr1:666"}})
    report = answer(service, revised)
    draft(report)
    assert report.pending_review
    page = service.get_report_entries(
        report.run_id, anchor_id=report.pending_review.request_event_id
    )
    by_label = {e.label: e for e in page.entries}
    assert set(by_label) == {"chr1:666", initial[2]}
    history = by_label["chr1:666"].earlier_claims
    assert [e.label for e in history] == [initial[1], "chr1:555"]
    assert len({e.decision_event_id for e in history}) == 2
    assert not by_label[initial[2]].earlier_claims
    assert not by_label["chr1:666"].citations
    prior = service.get_report_entries(report.run_id, anchor_id=page.anchor_id, search="chr1:555")
    assert prior.entries == (by_label["chr1:666"],)


def test_restore_y_exclude_z_keep_facts_only_after_returning_to_investigation(
    service: RunService,
) -> None:
    initial = gate3(service, 49)
    y, z = "T-0002", "T-0003"
    no_y = answer(
        service,
        initial,
        {"excluded_target_ids": [y], "include_synthesis": False},
        reason="Y out for now.",
    )
    assert initial.pending_review and no_y.pending_review
    with pytest.raises(RunServiceError, match="report_changed"):
        service.get_report_entries(
            initial.run_id, anchor_id=initial.pending_review.request_event_id
        )
    removed = service.get_report_entries(
        no_y.run_id, anchor_id=no_y.pending_review.request_event_id, search=y
    )
    assert removed.total == 48 and not removed.entries
    assert removed.context.excluded == 1 and removed.context.removed == 0
    no_z = answer(
        service,
        no_y,
        {"restore_target_ids": [y], "excluded_target_ids": [z]},
        reason="Use Y and hold Z.",
    )
    assert no_z.pending_review
    restored = service.get_report_entries(
        no_z.run_id, anchor_id=no_z.pending_review.request_event_id, search=y
    )
    assert restored.total == 48 and restored.matched == 1 and restored.entries[0].target_id == y
    assert restored.entries_digest != removed.entries_digest
    again = answer(service, no_z, action="replan", reason="Check this interpretation again.")
    after = answer(service, again)
    subjects = [draft(s) for s in (initial, no_y, no_z, after)]
    assert [s.entry_count for s in subjects] == [49, 48, 48, 48]
    assert [s.has_synthesis for s in subjects] == [True, False, False, False]
    assert len({s.report_id for s in subjects}) == 4
    prefs = subjects[-1].preferences
    assert prefs and prefs.investigation_changed and not prefs.include_synthesis
    assert prefs.previous_report_id == subjects[2].report_id
    assert (
        prefs.synthesis_decided_by == "A. Reviewer" and prefs.synthesis_reason == "Y out for now."
    )
    text = StringIO()
    assert after.pending_review
    render_review(after.pending_review, text)
    assert "Excluded · T-0003" in text.getvalue() and "Included · T-0002" in text.getvalue()
    assert "Facts only · A. Reviewer" in text.getvalue()
    assert [(c.original_target_id, c.state) for c in prefs.items] == [
        (y, "restored"),
        (z, "excluded"),
    ]
    assert (
        prefs.synthesis_decision_event_id == no_y.milestones.reviews.receipts[-1].decision_event_id
    )
    assert (
        len(
            [
                a
                for a in service.get_agent_briefs(after.run_id).attempts
                if a.role == "report_explainer"
            ]
        )
        == 1
    )
    done = answer(service, after)
    report = service.get_report(done.run_id)
    assert report.kind == "published" and report.sections.preferences == prefs
    assert [e.target_id for e in report.sections.excluded_targets] == [z]
    trace = service.get_item_trace(done.run_id)
    assert not trace.items[1].excluded_from_report and trace.items[2].excluded_from_report


@pytest.mark.parametrize("change", ["earlier", "itself", "threshold"])
def test_exclusion_follows_the_unchanged_claim_or_expires_visibly(
    service: RunService, change: str
) -> None:
    original = gate3(service)
    missing = answer(
        service,
        original,
        {"excluded_target_ids": ["T-0002"], "include_synthesis": False},
        reason="Later group.",
    )
    item = service.get_item_trace(original.run_id).items[1].card.claim_id
    investigating = answer(service, missing, action="replan", reason="Revisit.")
    change_fields: dict[str, JsonValue] = (
        {"minimum_depth": 17}
        if change == "threshold"
        else {"drop_targets": ["T-0001" if change == "earlier" else "T-0002"]}
    )
    adjusted = answer(service, investigating, change_fields)
    review = answer(service, adjusted)
    subject = draft(review)
    assert (
        not subject.has_synthesis
        and subject.preferences
        and subject.preferences.investigation_changed
    )
    (choice,) = subject.preferences.items
    assert (
        choice.claim_id == item
        and choice.reason == "Later group."
        and choice.decided_by == "A. Reviewer"
    )
    assert choice.original_target_id == "T-0002"
    assert choice.decision_event_id == missing.milestones.reviews.receipts[-1].decision_event_id
    if change == "earlier":
        assert (choice.target_id, choice.state, subject.entry_count) == ("T-0001", "excluded", 2)
    elif change == "itself":
        assert (choice.target_id, choice.state, subject.entry_count) == (None, "absent", 3)
    else:
        assert (choice.target_id, choice.state, subject.entry_count) == ("T-0002", "changed", 4)
    done = answer(service, review)
    trace = service.get_item_trace(done.run_id)
    assert [i.card.claim_id for i in trace.items if i.excluded_from_report] == (
        [item] if change == "earlier" else []
    )


def test_impossible_restore_is_atomic_and_correction_retains_original_table(
    service: RunService,
) -> None:
    original = gate3(service)
    invalid = answer(
        service,
        original,
        {
            "restore_target_ids": ["T-0001"],
            "excluded_target_ids": ["T-0002"],
            "include_synthesis": False,
        },
    )
    assert invalid.pending_review and invalid.pending_review.kind == "amendment_validation"
    assert "restore_target_ids" in invalid.pending_review.reason
    fixed = answer(service, invalid, {"excluded_target_ids": ["T-0001"]}, reason="Only A.")
    assert draft(fixed).entry_count == 3 and draft(fixed).has_synthesis
    conflict = answer(
        service, fixed, {"restore_target_ids": ["T-0001"], "excluded_target_ids": ["t-0001"]}
    )
    assert conflict.pending_review and conflict.pending_review.kind == "amendment_validation"
    amended = answer(service, conflict, {"restore_target_ids": ["t-0001"]})
    assert draft(amended).entry_count == 4 and draft(amended).excluded_count == 0
    prefs = draft(amended).preferences
    assert prefs and prefs.items[0].reason is None


def test_comparison_follows_the_reviewed_scope_and_survives_restart(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    service = RunService(settings)
    try:
        start = gate3(service)
        original = draft(start)
        payload: dict[str, JsonValue] = {
            "comparison": {
                "question": "Which two reviewed sites have depth below 1000?",
                "target_ids": ["T-0001", "T-0002"],
                "left": {"test": "below", "minimum_depth": 1000, "minimum_genotype_quality": "off"},
                "operation": "only",
                "assertion": {"measure": "count", "relation": "at_least", "number": 1},
            },
            "include_synthesis": False,
        }
        revised = answer(service, start, payload)
        subject = draft(revised)
        assert subject.items == original.items
        comparison = subject.preferences.comparison
        assert comparison and comparison.result
        assert comparison.result.target_ids == ("T-0001", "T-0002")
        assert comparison.result.verdict == "supported"
        assert "T-0001" in comparison.result.matches
        assert subject.report_id != original.report_id
        assert not subject.has_synthesis
        assert revised.pending_review
        view = StringIO()
        render_review(revised.pending_review, view)
        assert "Every possible count satisfies the assertion" in view.getvalue()
        preview = service.get_report_entries(
            start.run_id, anchor_id=revised.pending_review.request_event_id, limit=1
        )
        assert preview.context.comparison == comparison
        assert preview.context.thresholds.minimum_depth != 1000
        published = answer(service, revised)
        assert published.pending_review is None
    finally:
        service.close()
    reopened = RunService(settings)
    try:
        page = reopened.get_report_entries(start.run_id, anchor_id=subject.report_id)
        assert page.scope == "published"
        assert page.context.comparison == comparison
        assert page.entries[0] == preview.entries[0]
    finally:
        reopened.close()


def _count_plan(targets: list[JsonValue] | str = "all") -> dict[str, JsonValue]:
    return {
        "question": "Are at least two named ALT calls in the file?",
        "left": {"test": "calls_alt"},
        "operation": "only",
        "target_ids": targets,
        "assertion": {"measure": "count", "relation": "at_least", "number": 2},
    }


def test_invalid_scope_is_atomic_and_correction_names_original_items(service: RunService) -> None:
    first = gate3(service)
    bad = answer(
        service,
        first,
        {
            "comparison": _count_plan(["T-0002"]),
            "excluded_target_ids": ["T-0002"],
            "include_synthesis": False,
        },
    )
    assert bad.pending_review and bad.pending_review.kind == "amendment_validation"
    assert "comparison" in bad.pending_review.reason and "T-0002" in bad.pending_review.reason
    fixed = answer(service, bad, {"comparison": _count_plan(["T-0001", "T-0002"])})
    subject = draft(fixed)
    assert subject.entry_count == 4 and subject.has_synthesis
    choice = subject.preferences.comparison
    assert choice and choice.result and choice.result.target_ids == ("T-0001", "T-0002")
    assert choice.request_event_id == bad.pending_review.request_event_id
    other = answer(service, fixed, {"excluded_target_ids": ["T-0003"]})
    assert draft(other).preferences.comparison == choice
    missing = answer(service, other, {"excluded_target_ids": ["T-0001"]})
    expired = draft(missing).preferences.comparison
    assert expired and expired.result is None
    restored = answer(service, missing, {"restore_target_ids": ["T-0001"]})
    assert draft(restored).preferences.comparison == expired
    cleared = answer(service, restored, {"comparison": "clear"})
    assert draft(cleared).preferences.comparison is None


def test_all_is_bound_to_the_included_set_and_a_new_proposal_has_a_new_binding(
    service: RunService,
) -> None:
    first = gate3(service)
    scoped = answer(
        service, first, {"excluded_target_ids": ["T-0001"], "comparison": _count_plan()}
    )
    original = draft(scoped).preferences.comparison
    assert (
        original
        and original.result
        and original.result.target_ids == ("T-0002", "T-0003", "T-0004")
    )
    expanded = answer(service, scoped, {"restore_target_ids": ["T-0001"]})
    stale = draft(expanded).preferences.comparison
    assert stale and stale.result is None
    amended = answer(
        service,
        expanded,
        {
            "comparison": {
                **_count_plan(),
                "question": "Are at least two named calls below the reviewed DP?",
                "operation": "intersection",
                "right": {
                    "test": "below",
                    "minimum_depth": "reviewed",
                    "minimum_genotype_quality": "off",
                },
            }
        },
    )
    new = draft(amended).preferences.comparison
    assert new and new.result and len(new.result.target_ids) == 4
    assert new.scope_digest != original.scope_digest
    assert new.decision_event_id != original.decision_event_id
    again = answer(service, amended, action="replan")
    different = answer(service, again, {"minimum_depth": 1000})
    review = answer(service, different)
    refreshed = draft(review).preferences.comparison
    assert refreshed and refreshed.result is None
    before = draft(amended).thresholds
    current = draft(review).thresholds
    assert before and current and current.minimum_depth == 1000
    assert review.pending_review
    output = StringIO()
    render_review(review.pending_review, output)
    assert f"DP {before.minimum_depth} (reviewed)" in output.getvalue()
    assert "DP 1000 (reviewed)" not in output.getvalue()
    assert "Expired" in output.getvalue()


def test_replay_recalculates_a_result_even_if_the_report_digest_was_updated(tmp_path: Path) -> None:
    from contextlib import closing

    from traceome.domain.report import report_basis_digest
    from traceome.engine.store import LocalFileStore
    from traceome.workflows.evidence.receipts import InvestigationHistory
    from traceome.workflows.reporting.basis import ReportConservationError
    from traceome.workflows.reporting.models import FrozenReportBasis
    from traceome.workflows.reporting.reader import read_draft

    with closing(RunService(Settings(data_dir=tmp_path, store_backend="file"))) as service:
        review = answer(service, gate3(service), {"comparison": _count_plan()})
        events = list(service.read_events(review.run_id))
        store = LocalFileStore(service.runs_dir / review.run_id, journey_id=review.run_id)
    i = max(i for i, e in enumerate(events) if e.event_type == "ReportBasisFrozen")
    frozen = events[i]
    read_draft(frozen, InvestigationHistory.read(events, store))
    basis = FrozenReportBasis.model_validate(frozen.payload)
    prefs = basis.sections.preferences
    assert prefs and prefs.comparison and prefs.comparison.result
    comparison = prefs.comparison
    before = events.copy()
    index = next(i for i, e in enumerate(before) if e.event_id == comparison.request_event_id)
    original = before[index]
    payload = original.model_dump(mode="json")["payload"]
    limits = payload["subject"]["thresholds"]
    limits["minimum_depth"] = limits["default_minimum_depth"] + 1
    limits["amended"] = payload["subject"]["thresholds_amended"] = True
    before[index] = original.validated_copy(update={"payload": payload})
    with pytest.raises(ReportConservationError, match="selection disagrees"):
        read_draft(frozen, InvestigationHistory.read(before, store))

    result = comparison.result
    assert result
    alternative = "contradicted" if result.verdict == "supported" else "supported"
    forged = comparison.validated_copy(
        update={"result": result.validated_copy(update={"verdict": alternative})}
    )
    sections = basis.sections.validated_copy(
        update={"preferences": prefs.validated_copy(update={"comparison": forged})}
    )
    altered = basis.validated_copy(
        update={
            "sections": sections,
            "basis_digest": report_basis_digest(sections, basis.evidence_pointers, basis.citations),
        }
    )
    events[i] = frozen.validated_copy(update={"payload": altered.model_dump(mode="json")})
    with pytest.raises(ReportConservationError, match="selection disagrees"):
        read_draft(events[i], InvestigationHistory.read(events, store))


def test_a_later_choice_cannot_erase_an_unrejected_invalid_amendment(tmp_path: Path) -> None:
    from contextlib import closing

    from traceome.domain.review import ReviewDecisionPayload
    from traceome.engine.store import LocalFileStore
    from traceome.workflows.evidence.receipts import InvestigationHistory
    from traceome.workflows.reporting.basis import ReportConservationError
    from traceome.workflows.reporting.reader import read_draft

    with closing(RunService(Settings(data_dir=tmp_path, store_backend="file"))) as service:
        first = gate3(service)
        assert first.pending_review
        edit = answer(service, first, {"comparison": "clear"})
        revised = answer(service, edit, {"include_synthesis": False})
        events = list(service.read_events(revised.run_id))
        store = LocalFileStore(service.runs_dir / revised.run_id, journey_id=revised.run_id)
    frozen = next(e for e in reversed(events) if e.event_type == "ReportBasisFrozen")
    read_draft(frozen, InvestigationHistory.read(events, store))
    index = next(
        i for i, e in enumerate(events) if e.parent_ids == (first.pending_review.request_event_id,)
    )
    event = events[index]
    old = ReviewDecisionPayload.model_validate(event.payload)
    invalid = old.decision.validated_copy(
        update={"amendments": {"comparison": _count_plan(["T-0009"])}}
    )
    forged = old.validated_copy(update={"decision": invalid})
    events[index] = event.validated_copy(update={"payload": forged.model_dump(mode="json")})
    with pytest.raises(ReportConservationError, match=r"earlier.*T-0009"):
        read_draft(frozen, InvestigationHistory.read(events, store))


def test_aborted_review_keeps_the_checked_comparison_as_partial_only(service: RunService) -> None:
    from traceome.interfaces.commands import StoppedReportView
    from traceome.workflows.read_models.closing import render_stopped_report_markdown

    edited = answer(
        service, gate3(service), {"comparison": _count_plan(), "excluded_target_ids": ["T-0002"]}
    )
    comparison = draft(edited).preferences.comparison
    assert comparison and comparison.result and len(comparison.result.target_ids) == 3
    stopped = answer(service, edited, action="abort", reason="Stop after draft")
    events = service.read_events(stopped.run_id)
    report = service.get_report(stopped.run_id)
    assert isinstance(report, StoppedReportView) and report.sections.stop.stage == "reporting"
    partial = report.sections.evidence
    assert partial and partial.approval == "partial_unapproved" and len(partial.rows) == 4
    assert partial.comparison == comparison
    page = render_stopped_report_markdown(report.sections, report.run_path)
    assert "Unapproved comparison" in page and comparison.plan.question in page
    assert "All included targets (3)" in page and "Target identities" in page
    assert "T-0002" in page and "Excluded from this draft" in page
    assert service.read_events(stopped.run_id) == events


def test_stopping_during_correction_withholds_the_older_selection(service: RunService) -> None:
    from traceome.interfaces.commands import StoppedReportView

    edited = answer(service, gate3(service), {"comparison": _count_plan()})
    assert draft(edited).preferences.comparison
    invalid = answer(
        service,
        edited,
        {"comparison": _count_plan(["T-0002"]), "excluded_target_ids": ["T-0002"]},
    )
    assert invalid.pending_review and invalid.pending_review.kind == "amendment_validation"
    stopped = answer(service, invalid, action="abort")
    events = service.read_events(stopped.run_id)
    report = service.get_report(stopped.run_id)
    assert isinstance(report, StoppedReportView) and report.sections.stop.stage == "reporting"
    partial = report.sections.evidence
    assert partial and len(partial.rows) == 4 and partial.comparison is None
    assert partial.notice and "later edit" in partial.notice
    assert not partial.draft_exclusions
    assert service.get_report(stopped.run_id) == report
    assert service.read_events(stopped.run_id) == events


@pytest.mark.parametrize("all_included", (True, False))
def test_reassigned_comparison_needs_reselection_before_publication(
    tmp_path: Path, all_included: bool
) -> None:
    from contextlib import closing

    from traceome.workflows.comparison_text import comparison_lines

    settings = Settings(data_dir=tmp_path)
    with closing(RunService(settings)) as service:
        start = gate3(service)
        old, survivor = draft(start).items[:2]
        payload: dict[str, JsonValue] = {
            "question": f"Does {old.label} have DP at least 18?",
            "target_ids": "all" if all_included else [old.target_id],
            "operation": "only",
            "left": {"test": "passes", "minimum_depth": 18, "minimum_genotype_quality": "off"},
            "assertion": {"measure": "membership", "expected": True, "target_id": old.target_id},
        }
        revised = answer(service, start, {"comparison": payload})
        original = draft(revised).preferences.comparison
        assert original and original.result and original.result.verdict == "contradicted"
        replan = answer(service, revised, action="replan")
        changed = answer(service, replan, {"drop_targets": [old.target_id]})
        next_draft = answer(service, changed)
        item = draft(next_draft).items[0]
        assert item.claim_id == survivor.claim_id and item.target_id == old.target_id
        expired = draft(next_draft).preferences.comparison
        assert expired and expired.result is None
        refused = answer(service, next_draft, {"comparison": payload})
        assert refused.pending_review and refused.pending_review.kind == "amendment_validation"
        assert "reselect" in refused.pending_review.reason.lower()
        copied = answer(service, refused, {"comparison": expired.plan.model_dump(mode="json")})
        assert copied.pending_review and copied.pending_review.kind == "amendment_validation"
        assert "reselect" in copied.pending_review.reason.lower()
        fresh = answer(
            service,
            copied,
            {
                "comparison": {
                    **payload,
                    "question": f"Does {item.label} have DP at least 18?",
                    "claims": [
                        {
                            "target_id": item.target_id,
                            "claim_id": item.claim_id,
                            "label": item.label,
                        }
                    ],
                }
            },
        )
        report_id = draft(fresh).report_id
        published = answer(service, fresh)
        assert not published.pending_review
    with closing(RunService(settings)) as reopened:
        page = reopened.get_report_entries(start.run_id, anchor_id=report_id)
        result = page.context.comparison
        assert result and result.result and result.result.verdict == "supported"
        assert result.plan.question == f"Does {item.label} have DP at least 18?"
        assert result.plan.claims[0].claim_id == survivor.claim_id
        assert page.entries[0].claim_id == survivor.claim_id
        assert survivor.label in dict(comparison_lines(result))["Assertion check"]
        assert old.label in dict(comparison_lines(expired))["Assertion"]
