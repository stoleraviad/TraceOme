"""Terminal and Markdown renderers for CLI views, reviews, traces, briefs, and reports."""

from __future__ import annotations

import json
from typing import Any, TextIO

from traceome.domain.activity import JourneyFeed, agent_note_line
from traceome.domain.brief import AgentBriefLog
from traceome.domain.comparison import ReviewedComparison
from traceome.domain.item_trace import ItemTrace, QuestionIndex, TracePause
from traceome.domain.provenance import FactReferences
from traceome.domain.publication import finding_label
from traceome.domain.report import ExplanationCoverage, ReportPreferences
from traceome.domain.request_scope import coverage_warnings
from traceome.domain.review_subjects import Gate1Subject, Gate2Subject, Gate3Subject
from traceome.interfaces.commands import (
    PendingReviewView,
    PublishedReportView,
    ReportView,
    RunStatusView,
)
from traceome.interfaces.formatting import (
    publication_steps,
    question_path,
    question_reply,
    token_summary,
)
from traceome.interfaces.gate_options import (
    GPU_CAPACITY_LABELS,
    gate1_options,
)
from traceome.workflows.comparison_text import comparison_lines


def short_text(value: Any, limit: int = 200) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def gate1_shortcuts(pending: PendingReviewView) -> tuple[str, ...]:
    """Return only shortcuts allowed by this Gate 1 request."""
    if pending.kind != "gate1" or "amend" not in pending.legal_actions:
        return ()
    options = gate1_options(Gate1Subject.model_validate(pending.subject))
    words: list[str] = ["gpu"] if options.gpu_enabled else []
    if options.reuse_offer is not None:
        words.append("full" if options.stage2 == "reuse" else "reuse")
    words.extend(options.index_alternatives)
    return tuple(words)


def _render_gate1(subject: Gate1Subject, out: TextIO) -> None:
    options = gate1_options(subject)
    assembly = f" ({subject.assembly_name})" if subject.assembly_name else ""
    out.write(f"  Reference: {subject.reference_genome}{assembly}\n")
    out.write(f"  Projected work: {subject.projected_work}\n")
    out.write(f"  Estimate: {subject.cost_display}\n")
    for rate in options.gpu_rates:
        label = GPU_CAPACITY_LABELS[rate.capacity]
        pulled = f"pulled {rate.pulled_at}" if rate.pulled_at else rate.source
        out.write(f"    GPU {label}: ${rate.usd_cents_per_hour / 100:.2f}/h ({pulled})\n")
    cost = subject.cost_estimate
    if cost.price_problem:
        out.write(f"    Price problem: {cost.price_problem}\n")
    if cost.note:
        out.write(f"    Note: {cost.note}\n")
    capacity = GPU_CAPACITY_LABELS[options.gpu_capacity] if options.gpu_capacity else "—"
    unused = "" if options.gpu_enabled else " (unused: no GPU job while reusing)"
    out.write(f"  GPU capacity: {capacity}{unused}\n")
    out.write(f"  Stage 2 path: {options.stage2_path}\n")
    if options.reuse_offer is not None:
        state = "reused" if options.stage2 == "reuse" else "declined (full run)"
        out.write(
            f"  Earlier run {options.reuse_offer.label}: {state}; receipt "
            f"{options.reuse_offer.receipt_key}, worker image {options.reuse_offer.image}\n"
        )
    out.write(
        f"  Targets ({len(subject.target_labels)}): {short_text(', '.join(subject.target_labels))}\n"
    )
    if scope := subject.scope:
        out.write(f"  Original request · {scope.question}\n")
        if scope.unmatched:
            out.write(f"  Named at intake, outside the plan · {', '.join(scope.unmatched)}\n")
        if scope.additional:
            out.write(f"  Additional items · {', '.join(scope.additional)}\n")
        for warning in scope.cautions:
            out.write(f"  Check · {warning}\n")
        for reading in scope.readings:
            quote = "exact excerpt" if reading.excerpt_start is not None else "unlocated wording"
            out.write(f"  {reading.role} · {quote} · {reading.part.excerpt}\n")
            out.write(
                f"    Proposed reading · {reading.part.intent} · {reading.part.expected_answer}\n"
            )
        for target in subject.targets:
            if target.claim_id:
                out.write(
                    f"  {target.label} · {target.proposed_site or target.source.replace('_', ' ')} · claim {target.claim_id}\n"
                )
            if excerpt := target.source_excerpt:
                out.write(f"  {target.label} · paper {target.quote_source_event_id} · {excerpt}\n")
    if subject.review_checkpoint:
        out.write(f"  Requested checkpoint · {subject.review_checkpoint}\n")
    if subject.replanned:
        out.write(f"  Replanned: {', '.join(subject.replanned)}\n")


def _render_comparison(comparison: ReviewedComparison | None, out: TextIO) -> None:
    if comparison:
        out.write("  Researcher comparison\n")
        for label, value in comparison_lines(comparison):
            out.write(f"    {label} · {value}\n")


def _render_preferences(prefs: ReportPreferences | None, out: TextIO) -> None:
    if not prefs:
        return
    setting = "Explanation requested" if prefs.include_synthesis else "Facts only"
    out.write(f"  {setting}")
    if prefs.synthesis_decision_event_id:
        out.write(f" · {prefs.synthesis_decided_by} · decision {prefs.synthesis_decision_event_id}")
        if prefs.synthesis_reason:
            out.write(f" · {prefs.synthesis_reason}")
    out.write("\n")
    if prefs.previous_report_id:
        out.write(f"  Previous draft · {prefs.previous_report_id}\n")
    if prefs.investigation_changed:
        out.write("  The investigation changed. Earlier approvals ended.\n")
    for item in prefs.items:
        number = item.original_target_id
        if item.target_id != number:
            number += " → " + (item.target_id or "absent")
        out.write(
            f"  {number} · {item.label} · {item.state} · {item.action} by {item.decided_by}"
            f" · {item.reason or 'No reason supplied'} · decision {item.decision_event_id}\n"
        )


def _render_sources(references: FactReferences, out: TextIO) -> None:
    for ref in references:
        out.write(f"    Source · {ref.path} = {ref.value}\n")


def _render_coverage(scope: ExplanationCoverage | None, out: TextIO) -> None:
    if scope is None:
        return
    summary = scope.summary
    out.write(
        f"  Writer {scope.run_event_id} · {summary.row_count} total rows · "
        f"{len(scope.detail_target_ids)} of {summary.exception_count} exceptions in detail · "
        f"{summary.omitted_count} without detail\n"
    )
    for row in summary.statuses:
        out.write(
            f"  {finding_label(row.status)} · {row.row_count} rows · {row.detailed} of {row.exceptions} exceptions in detail\n"
        )
    if scope.detail_target_ids:
        out.write(f"  Detail supplied · {', '.join(scope.detail_target_ids)}\n")


def _render_findings(subject: Gate2Subject | Gate3Subject, out: TextIO) -> None:
    if subject.comparisons:
        out.write("  Recorded comparisons\n")
        for ref in subject.comparisons:
            out.write(f"    {ref.value} · {ref.path}\n")
    if subject.findings:
        out.write("  Investigation findings · an item can support several findings\n")
        for finding in subject.findings:
            out.write(f"    {finding.display} {finding.path} · {', '.join(finding.target_ids)}\n")
    if isinstance(subject, Gate2Subject) and (summary := subject.investigation_summary):
        out.write(f"  {agent_note_line(summary.role, summary.text)}\n")
        _render_sources(summary.references, out)


def _render_gate3(subject: Gate3Subject, out: TextIO) -> None:
    out.write(
        f"  Draft {subject.report_id} · {subject.entry_count} included · {subject.excluded_count} excluded\n"
    )
    if subject.boundary:
        out.write(
            f"  Appendix ends at event {subject.boundary.appendix.seq}. "
            f"Document frozen at event {subject.boundary.frozen.seq}.\n"
        )
    if subject.run_metadata and subject.thresholds:
        meta, limits = subject.run_metadata, subject.thresholds
        for warning in coverage_warnings(meta.paper_coverage):
            out.write(f"  {warning}\n")
        out.write(f"  Research question · {meta.research_question}\n")
        out.write(f"  Sample · {meta.sample_id} · file column {meta.file_sample or 'unrecorded'}\n")
        out.write(
            f"  Reviewed minima · DP {limits.minimum_depth} · GQ {limits.minimum_genotype_quality}\n"
        )
        _render_comparison(subject.preferences.comparison, out)
    _render_preferences(subject.preferences, out)
    _render_findings(subject, out)
    excluded = (
        {c.target_id for c in subject.preferences.items if c.state == "excluded"}
        if subject.preferences
        else set()
    )
    for item in subject.items:
        selection = "Excluded" if item.target_id in excluded else "Included"
        out.write(
            f"  {selection} · {item.target_id} · {item.label} · {finding_label(item.status)} · {item.verdict}\n"
        )
    if subject.synthesis_skipped_reason:
        out.write(f"  Explanation skipped · {subject.synthesis_skipped_reason}\n")
    if subject.explanatory_synthesis:
        _render_coverage(subject.explanatory_synthesis.coverage, out)
        out.write(f"  Draft highlights · {subject.explanatory_synthesis.narrative}\n")
        _render_sources(subject.explanatory_synthesis.references, out)
        out.write(f"  {subject.explanatory_synthesis.disclaimer}\n")
    out.write(f"  Report artifact · {subject.markdown_artifact_id}\n")


def render_review(pending: PendingReviewView, out: TextIO) -> None:
    out.write(f"Review needed ({pending.kind}, {pending.stage}): {pending.request_event_id}\n")
    out.write(f"  Reason: {pending.reason}\n")
    if pending.kind != "gate3":
        for note in pending.agent_notes:
            out.write(f"  {agent_note_line(note.role, note.text)}\n")
            _render_sources(note.references, out)
    if pending.kind == "gate1":
        _render_gate1(Gate1Subject.model_validate(pending.subject), out)
    elif pending.kind == "gate3":
        _render_gate3(Gate3Subject.model_validate(pending.subject), out)
    else:
        if pending.kind == "gate2":
            _render_findings(Gate2Subject.model_validate(pending.subject), out)
        for key, value in pending.subject.items():
            if pending.kind == "gate2" and key in ("findings", "investigation_summary"):
                continue
            out.write(f"  {key}: {short_text(value)}\n")
    out.write("  Actions:\n")
    for action in pending.legal_actions:
        out.write(f"    {action}: {pending.consequences.get(action, '')}\n")
    if pending.amendable_fields:
        out.write(f"  Amendable fields: {', '.join(pending.amendable_fields)}\n")
    shortcuts = gate1_shortcuts(pending)
    if shortcuts:
        out.write(f"  Options (submit amend): {', '.join(shortcuts)}\n")


def render_status(view: RunStatusView, out: TextIO) -> None:
    out.write(f"Run {view.run_id} [{view.mode}] — {view.state}\n")
    if view.bucket:
        out.write(f"  Bucket: {view.bucket}\n")
    request = view.milestones.run_request
    if request and request.origin:
        origin = request.origin
        out.write(
            f"  Follow-up of {origin.parent_run_id} · {origin.kind} · {origin.source.source_event_id}\n"
        )
    if request is not None:
        out.write(f"  Sample {request.sample_id}: {request.research_question}\n")
        if request.review_checkpoint:
            out.write(f"  Requested checkpoint · {request.review_checkpoint}\n")
    if view.stop is not None:
        out.write(f"  Stopped ({view.stop.fault_class}) at {view.stop.stage}/{view.stop.step}: ")
        out.write(f"{view.stop.detail}\n")
    if view.pending_review is not None:
        pending = view.pending_review
        render_review(pending, out)
        command = f"traceome review {view.run_id} --request {pending.request_event_id}"
        if "approve" in pending.legal_actions:
            out.write(f"  Approve this review with {command} --action approve\n")
        else:
            out.write(f"  Respond to this review with {command} --interactive\n")
    for pointer in view.transcripts:
        out.write(
            f"  Question transcript ({pointer.role}): {pointer.artifact.artifact_id}"
            f" ({pointer.artifact.byte_count} bytes)\n"
        )
    if view.state == "completed":
        out.write(f"  Report published: traceome report {view.run_id}\n")
    elif view.state == "stopped":
        out.write(f"  Closing report: traceome report {view.run_id}\n")
    elif view.state == "ready":
        out.write(f"  Nothing pending: traceome run resume {view.run_id}\n")


def render_briefs(log: AgentBriefLog, out: TextIO) -> None:
    out.write(f"Agent context · {log.run_id} · through event {log.event_count}\n")
    if log.unrecorded_attempts:
        out.write(f"Missing records · {log.unrecorded_attempts}\n")
    for attempt in log.attempts:
        brief = attempt.brief
        out.write(
            f"\n{attempt.role} · {attempt.outcome or 'unfinished'} · {attempt.agent_run_event_id}\n"
        )
        out.write(f"  Source through event {brief.through_count} · {attempt.brief_digest}\n")
        if attempt.continued_from:
            out.write(
                f"  Continued {attempt.continued_from} · {attempt.instruction or 'no added words'}\n"
            )
        if attempt.retry_of:
            out.write(f"  Retry of {attempt.retry_of}\n")
        out.write(f"  Question · {brief.question or 'unavailable'}\n")
        if brief.checkpoint:
            out.write(f"  Checkpoint · {brief.checkpoint}\n")
        out.write(f"  {brief.responsibility}\n")
        for q in brief.questions:
            out.write(
                f"  {q.asked_by} asked about {q.original_target_id} → {q.target_id} · {q.text}\n"
            )
        for item in brief.items:
            out.write(
                f"  {item.target_id or 'named'} · {item.label} · {finding_label(item.status) if item.status else item.verdict or 'proposed'}\n"
            )
        for decision in brief.decisions:
            out.write(f"  {decision.kind} · {decision.action} · {decision.decision_event_id}\n")
        for omission in brief.omissions:
            out.write(f"  Omitted {omission.omitted_count} {omission.field} · {omission.why}\n")
        if attempt.tools_called:
            out.write(f"  Tools called · {', '.join(attempt.tools_called)}\n")


def render_questions(index: QuestionIndex, out: TextIO) -> None:
    out.write(f"{index.scope} · {index.anchor_id} · through event {index.event_count}\n")
    if not index.questions:
        out.write("No item questions recorded for this selection.\n")
        return
    for question in index.questions:
        q = question.asked
        out.write(f"{q.label} · {question_path(question)}\n")
        out.write(f"  {q.asked_by} asked · {q.text}\n  {question_reply(question)}\n")
        if question.reply:
            _render_sources(question.reply.references, out)
        out.write(f"  Claim {q.claim_id} · Decision {q.decision_event_id}\n")
        if question.agent_finished_event_id:
            out.write(f"  Agent completion {question.agent_finished_event_id}\n")
        if question.report_decision_id:
            out.write(f"  Report edit {question.report_decision_id}\n")
    for change in index.changes:
        out.write(
            f"{change.label} · {change.effect.replace('_', ' ')} · {change.decision_event_id}\n"
        )
    for edit in index.report_edits:
        out.write(f"{edit.target_id} · {edit.label} · {edit.state} · {edit.decision_event_id}\n")
    if index.approval_decision_id:
        out.write(f"Publication approval · {index.approval_decision_id}\n")


def render_trace(trace: ItemTrace, out: TextIO) -> None:
    out.write(f"{trace.scope} · {trace.anchor_id} · through event {trace.event_count}\n")
    out.write(f"{trace.requested_by} asked “{trace.research_question}”\n")
    if trace.review_checkpoint:
        out.write(f"Requested checkpoint · {trace.review_checkpoint}\n")
    if selected := trace.selection:
        out.write(
            f"Gate 1 selection · proposal {selected.revision} · {selected.target_count} approved"
            f" · request {selected.request_event_id}\n"
        )
        if selected.scope.unmatched:
            out.write(f"  Outside this proposal · {', '.join(selected.scope.unmatched)}\n")
        if selected.scope.additional:
            out.write(f"  Additional items · {', '.join(selected.scope.additional)}\n")
    for revision in trace.revisions:
        for finding in revision.findings:
            out.write(
                f"Finding · {revision.draft_event_id} · {finding.display} {finding.path} · {', '.join(finding.target_ids)}\n"
            )
        if summary := revision.agent_summary:
            out.write(f"Investigator · {revision.draft_event_id} · {summary.text}\n")
            _render_sources(summary.references, out)
    for review in trace.reviews:
        if review.kind == "agent_work":
            for note in review.agent_notes:
                out.write(f"Agent note · {note.role} · {note.text}\n")
                _render_sources(note.references, out)
        if review.receipt is not None:
            decision = review.receipt.decision
            out.write(f"{review.kind} · {decision.decided_by} · {decision.action}")
            out.write(f" · {decision.reason}\n" if decision.reason else "\n")
            for change in review.changes:
                out.write(f"  {change.label} · {change.reason.replace('_', ' ')}\n")
    for item in trace.items:
        out.write(
            f"{item.card.stated.label} · {item.current_target_id or 'removed'} · {item.card.claim_id}\n"
        )
        origin = "Selected at Gate 1" if item.included_at_gate1 else "Added during investigation"
        out.write(f"  {origin} · {item.card.stated.source.replace('_', ' ')}\n")
        if not item.appearances:
            out.write("  No recorded observation for this removed item.\n")
        for version in item.appearances:
            row = version.observation
            if isinstance(version, TracePause):
                out.write(
                    f"  Agent pause · {version.request_event_id} · {row.target_id} · "
                    f"{row.verdict} · {finding_label(row.status) if row.status else 'no observation'}\n"
                )
                if repeat := version.blocked_repeat:
                    out.write(
                        f"  Repeated {repeat.tool_name} on {row.target_id} · "
                        f"earlier call {repeat.previous_event_id} · blocked call {repeat.event_id}\n"
                    )
                continue
            out.write(f"  {version.draft_event_id} · {row.target_id} · {row.verdict}")
            out.write(f" · {finding_label(row.status) if row.status else 'no observation'}\n")
            if version.consultation:
                q = version.consultation.question
                reply = version.consultation.reply
                out.write(
                    f"  {q.asked_by} asked about {q.original_target_id} → {q.target_id} · {q.text}\n"
                )
                out.write(f"  Decision · {q.decision_event_id}\n")
                out.write(
                    f"  Astra’s comment · {reply.text}\n"
                    if reply
                    else "  No item-specific reply was recorded.\n"
                )
                if reply:
                    _render_sources(reply.references, out)
            if version.flag is not None:
                out.write(f"  Agent note in this draft · {version.flag.text}\n")
                _render_sources(version.flag.references, out)
        if item.excluded_from_report:
            out.write("  Excluded from this report\n")


def render_feed(feed: JourneyFeed, out: TextIO) -> None:
    for item in feed.items:
        marker = "!" if item.needs_you else ("you" if item.you else item.level)
        out.write(f"{item.seq:>4} [{item.phase}] {marker}: {item.title}\n")
        for detail in item.details:
            out.write(f"       {detail}\n")


def render_report_extras(view: ReportView, out: TextIO) -> None:
    """Show publication decisions, agent highlights, actual usage and transcript links."""
    if isinstance(view, PublishedReportView):
        path = view.publication
        out.write("\n## Publication path\n\n")
        for title, step in publication_steps(path):
            out.write(
                f"- {title} · event {step.seq} · {step.occurred_at} · `{step.event.source_event_id}`\n"
            )
        out.write(f"\nApproved by {path.approved_by}")
        if path.note:
            out.write(f" · {path.note}")
        out.write("\n")
        if path.explanation_skipped:
            out.write(f"Explanation omitted · {path.explanation_skipped}\n")
        _render_preferences(view.sections.preferences, out)
    synthesis = view.explanatory_synthesis if isinstance(view, PublishedReportView) else None
    if synthesis is not None:
        out.write("\n## Agent-selected highlights\n\n")
        _render_coverage(synthesis.coverage, out)
        out.write(f"{synthesis.narrative}\n\n_{synthesis.disclaimer}_\n")
        _render_sources(synthesis.references, out)
    a = view.actuals
    out.write("\n## Run actuals vs Gate 1 estimate\n\n")
    if a.estimate is not None:
        out.write(f"- Estimate: {a.estimate.display}\n")
    for job in a.jobs:
        cents = "-" if job.usd_cents is None else f"${job.usd_cents / 100:.2f}"
        out.write(
            f"- `{job.operation}` on `{job.hardware}` ({job.status}): run"
            f" {job.run_seconds if job.run_seconds is not None else '-'} s, queue"
            f" {job.queue_seconds if job.queue_seconds is not None else '-'} s, {cents}\n"
        )
    if a.partial_compute:
        out.write(f"- Partial compute estimate USD {a.compute_usd_cents / 100:.2f}\n")
        if a.unpriced_job_ids:
            out.write(f"- Unpriced jobs · {', '.join(a.unpriced_job_ids)}\n")
        if a.unconfirmed_job_names:
            out.write(
                f"- Submission unconfirmed, charges unknown · {', '.join(a.unconfirmed_job_names)}\n"
            )
    else:
        out.write(f"- Compute actual: ${a.compute_usd_cents / 100:.2f}\n")
    out.write(f"- {token_summary(a)}\n")
    out.write(f"\n{a.note}\n")
    if view.transcripts:
        out.write("\n## Question transcripts\n\n")
        for pointer in view.transcripts:
            out.write(
                f"- {pointer.role}: `{pointer.artifact.artifact_id}`"
                f" ({pointer.artifact.byte_count} bytes; run `{pointer.run_event_id}`)\n"
            )
