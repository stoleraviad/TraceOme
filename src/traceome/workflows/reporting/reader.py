"""Resolve the report actually selected by one pending or approved Gate 3 review."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from traceome.domain.comparison import ReviewedComparison
from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import (
    ArtifactReference,
    EventPointer,
    JourneyEvent,
    resolve_event_pointer,
)
from traceome.domain.handoffs import GroundedReport, InvestigationOutcome, TargetSite
from traceome.domain.observations import InvestigationTable
from traceome.domain.ports import ArtifactReader
from traceome.domain.publication import (
    FindingAxis,
    FindingContext,
    FindingDescription,
    FindingGroup,
    PublicationPath,
    ReportBoundary,
    ReportEntryPage,
    ReportEntryQuery,
    ReportEvent,
    TargetDescription,
    finding_label,
)
from traceome.domain.report import (
    ExplanatorySynthesis,
    ReportEntryFact,
    ReportPreferences,
    ReportRow,
    ReportThresholds,
)
from traceome.domain.review import (
    REVIEW_DECISION_RECORDED_EVENT,
    REVIEW_REQUESTED_EVENT,
    ReviewDecisionPayload,
    ReviewReceipt,
)
from traceome.domain.review_subjects import Gate3Subject, ReviewedPublication
from traceome.domain.vocab import RunMode
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.milestones import (
    EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
    GROUNDED_REPORT_PUBLISHED_EVENT,
    RunMilestones,
    project_milestones,
)
from traceome.workflows.reporting.basis import (
    ReportConservationError,
    ReportEvidence,
    read_frozen_report,
    report_evidence,
    report_id,
)
from traceome.workflows.reporting.models import (
    FrozenReportBasis,
    PreparedReportBasis,
    ReportExplanationOutput,
    ReportReviewDraft,
)
from traceome.workflows.reporting.packet import packet_for_report
from traceome.workflows.reporting.preferences import ReportReviews, exclusions

REPORT_BASIS_FROZEN_EVENT = "ReportBasisFrozen"
SYNTHESIS_DRAFTED_EVENT = "ExplanatorySynthesisDrafted"
SYNTHESIS_SKIPPED_EVENT = "ExplanatorySynthesisSkipped"


@dataclass(frozen=True, slots=True)
class FindingSelection:
    groups: tuple[FindingGroup, ...]
    matched: int
    entries: tuple[ReportEntryFact, ...]
    descriptions: tuple[FindingDescription, ...]


def _target_kind(site: TargetSite) -> TargetDescription:
    if site.ref and site.alt:
        return "allele"
    if site.ref or site.alt:
        return "partial"
    if site.gene:
        return "gene"
    return "position" if site.position is not None else "other"


def _matches_finding(entry: ReportEntryFact, values: Mapping[FindingAxis, str], term: str) -> bool:
    if not term:
        return True
    fields = (
        entry.label,
        entry.target_id,
        entry.claim_id,
        entry.section,
        entry.status.replace("_", " "),
        entry.genotype or "",
        *(c.line for c in entry.citations),
        *(prior.label for prior in entry.earlier_claims),
        *(c.line for prior in entry.earlier_claims for c in prior.citations),
        *entry.asserted_by,
        *entry.differences,
        *(value for axis, value in values.items() if axis != "flag"),
        *(finding_label(value) for value in values.values()),
    )
    if entry.contig and entry.position is not None:
        fields = (*fields, f"{entry.contig}:{entry.position}")
    return term == values["flag"] or any(
        term in " ".join(field.casefold().split()) for field in fields
    )


def select_findings(
    entries: Sequence[ReportEntryFact],
    sites: Mapping[str, TargetSite],
    query: ReportEntryQuery,
    thresholds: ReportThresholds,
    comparison: ReviewedComparison | None = None,
) -> FindingSelection:
    """Count alternatives to the selected group while preserving every other constraint."""
    axis = query.filters.group_by
    choices = query.filters.choices()
    active = choices.pop(axis)
    counts: Counter[str] = Counter()
    if active is not None:
        counts[active] = 0
    search = " ".join(query.search.casefold().split())
    page: list[ReportEntryFact] = []
    descriptions: list[FindingDescription] = []
    matched = 0
    members = comparison.result.memberships() if comparison and comparison.result else {}
    for entry in entries:
        if query.filters.claim_id and entry.claim_id != query.filters.claim_id:
            continue
        site = sites[entry.claim_id]
        description = FindingDescription(
            claim_id=entry.claim_id,
            target=_target_kind(site),
            origin=site.source,
            comparison=members.get(entry.target_id),
        )
        values = description.dimensions(entry, thresholds)
        if any(value is not None and values[key] != value for key, value in choices.items()):
            continue
        if not _matches_finding(entry, values, search):
            continue
        group = values[axis]
        counts[group] += 1
        if active is not None and group != active:
            continue
        if query.offset <= matched < query.offset + query.limit:
            page.append(entry)
            descriptions.append(description)
        matched += 1
    groups = tuple(
        FindingGroup(value=value, label=finding_label(value), count=count)
        for value, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    )
    return FindingSelection(groups, matched, tuple(page), tuple(descriptions))


def _stamp(position: int, event: JourneyEvent) -> ReportEvent:
    return ReportEvent(seq=position, event=EventPointer.at(event), occurred_at=event.occurred_at)


def report_boundary(frozen: JourneyEvent, events: Sequence[JourneyEvent]) -> ReportBoundary:
    count = events.index(frozen)
    if not count:
        raise ValueError("A report needs at least one preceding request")
    return ReportBoundary(
        appendix=_stamp(count, events[count - 1]), frozen=_stamp(count + 1, frozen)
    )


def publication_path(
    state: RunMilestones,
    events: Sequence[JourneyEvent],
    *,
    frozen: JourneyEvent,
    choice: JourneyEvent,
    request: JourneyEvent,
    skip_reason: str | None,
) -> PublicationPath | None:
    report = state.published_report
    if report is None:
        return None
    positions = {e.event_id: idx for idx, e in enumerate(events, 1)}

    def stamp(event: JourneyEvent) -> ReportEvent:
        return _stamp(positions[event.event_id], event)

    if state.grounded_report_event_id is None:
        raise ValueError("The publication has no facts event")
    receipt = report.approval_receipt
    decision = events[positions[receipt.decision_event_id] - 1]
    facts = events[positions[state.grounded_report_event_id] - 1]
    body = ReviewDecisionPayload.model_validate(decision.payload)
    if (
        request.event_type != REVIEW_REQUESTED_EVENT
        or request.event_id != receipt.request_event_id
        or decision.event_type != REVIEW_DECISION_RECORDED_EVENT
        or decision.parent_ids != (request.event_id,)
        or body.request_event_id != request.event_id
        or body.decision != receipt.decision
        or facts.event_type != GROUNDED_REPORT_PUBLISHED_EVENT
        or facts.parent_ids != (frozen.event_id, decision.event_id)
        or GroundedReport.model_validate(facts.payload) != report
    ):
        raise ValueError("The publication is disconnected from its original approval")
    explanation = None
    if state.explanatory_synthesis_event_id:
        text = events[positions[state.explanatory_synthesis_event_id] - 1]
        if (
            text.event_type != EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT
            or text.parent_ids != (facts.event_id,)
            or ExplanatorySynthesis.model_validate(text.payload) != state.explanatory_synthesis
        ):
            raise ValueError("The explanation is disconnected from the publication")
        explanation = stamp(text)
    return PublicationPath(
        boundary=report_boundary(frozen, events),
        choice=stamp(choice),
        review=stamp(request),
        approval=stamp(decision),
        approved_by=body.decision.decided_by,
        note=body.decision.reason,
        facts=stamp(facts),
        explanation=explanation,
        explanation_skipped=skip_reason,
    )


def latest_frozen_basis(
    events: Sequence[JourneyEvent],
) -> tuple[FrozenReportBasis, str] | None:
    for ev in reversed(events):
        if ev.event_type == REPORT_BASIS_FROZEN_EVENT:
            return FrozenReportBasis.model_validate(ev.payload), ev.event_id
    return None


def draft_invalidated_after(
    frozen_index: int,
    events: Sequence[JourneyEvent],
    receipts: Sequence[ReviewReceipt],
    *,
    actions: frozenset[str] = frozenset({"amend", "replan"}),
    ignore: ReviewReceipt | None = None,
) -> bool:
    """True when a later non-retry review decision invalidated the frozen draft."""
    later = {ev.event_id for ev in events[frozen_index + 1 :]}
    return any(
        r.decision_event_id in later and r.decision.action in actions
        for r in receipts
        if r != ignore
    )


def build_gate3_subject(
    basis: FrozenReportBasis,
    *,
    frozen: JourneyEvent,
    events: Sequence[JourneyEvent],
    rows: Sequence[ReportRow],
    preferences: ReportPreferences,
    synthesis: ExplanatorySynthesis | None,
    skip_reason: str | None,
) -> Gate3Subject:
    """Single constructor for Gate 3 subjects shared by draft creation and verification."""
    entries_ref, log_ref, report_md_ref = frozen.artifact_references
    synthesis_digest = (
        canonical_json_digest(synthesis.model_dump(mode="json")) if synthesis is not None else None
    )
    return Gate3Subject(
        format_version=basis.sections.format_version,
        run_metadata=basis.sections.run_metadata,
        thresholds=basis.sections.thresholds,
        findings=basis.sections.findings,
        comparisons=basis.sections.comparisons,
        items=tuple(rows),
        preferences=preferences,
        report_id=basis.report_id,
        boundary=report_boundary(frozen, events),
        basis_digest=basis.basis_digest,
        reference_genome=basis.reference_genome,
        entry_count=basis.entry_count,
        excluded_count=len(basis.excluded_targets),
        thresholds_amended=basis.sections.thresholds.amended,
        grounded_report_markdown_artifact=report_md_ref,
        entries_artifact=entries_ref,
        journey_log_artifact=log_ref,
        explanatory_synthesis=synthesis,
        synthesis_digest=synthesis_digest,
        synthesis_skipped_reason=skip_reason,
    )


def _same_evidence(prepared: PreparedReportBasis, expected: ReportEvidence) -> bool:
    """Compare recorded fields without imposing today's sentence and caption templates."""
    entries = prepared.all_entries
    groups = prepared.basis.sections.groups
    return (
        len(entries) == len(expected.entries)
        and len(groups) == len(expected.groups)
        and all(
            saved.model_dump(exclude={"claim"}) == fact.model_dump(exclude={"claim"})
            for saved, fact in zip(entries, expected.entries, strict=True)
        )
        and all(
            saved.model_dump(exclude={"caption"}) == group.model_dump(exclude={"caption"})
            for saved, group in zip(groups, expected.groups, strict=True)
        )
    )


def _basis_matches_evidence(
    prepared: PreparedReportBasis,
    outcome: InvestigationOutcome,
    table: InvestigationTable,
    state: RunMilestones,
    expected: ReportEvidence,
    prefs: ReportPreferences,
) -> bool:
    basis = prepared.basis
    sections = basis.sections
    return (
        state.verified_outputs is not None
        and basis.report_id == report_id(basis.basis_digest)
        and sections.preferences == prefs
        and prefs.include_synthesis == basis.synthesis_requested
        and sections.run_metadata == expected.metadata
        and basis.run_id == outcome.run_id
        and basis.investigation_digest == canonical_json_digest(outcome.model_dump(mode="json"))
        and sections.table_artifact_ref == outcome.findings.table_artifact_ref
        and sections.thresholds.minimum_depth == table.minimum_depth
        and sections.thresholds.minimum_genotype_quality == table.minimum_genotype_quality
        and sections.execution_provenance == state.verified_outputs.execution_summary
        and sections.findings == expected.findings
        and sections.comparisons == expected.comparisons
        and sections.unreported == outcome.findings.unreported
        and sections.excluded_targets == expected.exclusions
        and sections.papers == expected.papers
        and basis.evidence_pointers == expected.pointers
        and basis.citations == outcome.citations
        and _same_evidence(prepared, expected)
    )


@dataclass(frozen=True)
class CheckedDraft:
    prepared: PreparedReportBasis
    rows: tuple[ReportRow, ...]
    sites: Mapping[str, TargetSite]
    tables: Mapping[ArtifactReference, InvestigationTable]


def read_draft(frozen: JourneyEvent, history: InvestigationHistory) -> CheckedDraft:
    """Check the selection against the Journey as it stood when the document was frozen."""
    artifacts = history.artifacts
    prepared = read_frozen_report(frozen, artifacts)
    basis = prepared.basis
    evidence = history.evidence_before(frozen)
    prefix = evidence.events
    state = project_milestones(prefix)
    table = evidence.table(basis.sections.table_artifact_ref.source_event_id)
    previous = latest_frozen_basis(prefix)
    rows, prefs = ReportReviews.from_history(prefix, state).select(
        table,
        default_synthesis=basis.synthesis_requested,
        previous=previous[0] if previous else None,
        investigation_digest=basis.investigation_digest,
    )
    outcome = state.investigation_outcome
    if outcome is None or state.verified_outputs is None:
        raise ReportConservationError("Missing investigation or execution evidence")
    expected = report_evidence(
        outcome, table, state, evidence, exclusions(prefs), recorded=basis.sections.comparisons
    )
    if not _basis_matches_evidence(prepared, outcome, table, state, expected, prefs):
        raise ReportConservationError(
            "Report selection disagrees with the table or review decisions"
        )
    return CheckedDraft(prepared, rows, expected.sites, expected.tables)


def _check_writer(
    choice: JourneyEvent,
    draft: ReportReviewDraft,
    history: InvestigationHistory,
    prepared: PreparedReportBasis,
    subject: Gate3Subject,
) -> None:
    synthesis = subject.explanatory_synthesis
    coverage = synthesis.coverage if synthesis else None
    requested = prepared.basis.synthesis_requested
    if not requested or not prepared.all_entries:
        if (
            choice.parent_ids != (draft.basis_event_id,)
            or coverage
            or draft.review.agent_notes
            or (synthesis and synthesis.references)
            or (not requested and draft.reason != "facts_only_requested")
            or (requested and synthesis is None)
        ):
            raise ValueError("No writer was expected for this review")
        return
    if len(choice.parent_ids) != 2 or choice.parent_ids[0] != draft.basis_event_id:
        raise ValueError("The explanation is missing its writer")
    indexed = history.positions
    run = history.runs[choice.parent_ids[1]]
    if (
        run.inputs.role != "report_explainer"
        or run.inputs.stage != "reporting"
        or draft.basis_event_id not in run.start.parent_ids
        or not run.finish
        or not run.result
        or not indexed[draft.basis_event_id]
        < indexed[run.start.event_id]
        < indexed[run.finish.event_id]
        < indexed[choice.event_id]
    ):
        raise ValueError("Report writer does not belong to this draft")
    if run.inputs.sources and "evidence_mode" in run.inputs.sources:
        raise ValueError(
            "Unsupported report evidence mode. Open this experimental draft with its original build."
        )
    if synthesis is None:
        pause, stop = run.result.pause, run.result.stop
        reason = pause.reason if pause else stop.fault.detail if stop else None
        if reason is None or draft.reason != reason or draft.review.agent_notes:
            raise ValueError("The skipped explanation differs from the writer's result")
        return
    accepted = run.result.accepted
    if accepted is None or coverage is None or coverage.run_event_id != run.start.event_id:
        raise ValueError("Generated explanation lacks its coverage or writer")
    raw = ReportExplanationOutput.model_validate(accepted.output)
    packet = packet_for_report(prepared, recorded_detail_ids=coverage.detail_target_ids)
    if (
        not run.inputs.sources
        or run.inputs.sources.get("basis_event_id") != draft.basis_event_id
        or run.inputs.sources.get("basis") != prepared.basis.basis_digest
        or run.inputs.sources.get("detail_selection") != packet.selection_digest
    ):
        raise ValueError("Report details differ from the evidence supplied to the writer")
    expected, notes = packet.explain(
        raw, prepared.basis, run.start.event_id, synthesis.disclaimer, accepted.state
    )
    if (
        canonical_json_digest(accepted.output) != coverage.output_digest
        or synthesis != expected
        or notes != draft.review.agent_notes
    ):
        raise ValueError("Report explanation cannot be traced to the reviewed rows and notes")


def saved_choice(
    frozen: JourneyEvent,
    history: InvestigationHistory,
    checked: CheckedDraft,
) -> tuple[JourneyEvent, ReportReviewDraft] | None:
    events, prepared, rows = history.events, checked.prepared, checked.rows
    choices = [
        event
        for event in events
        if event.event_type in {SYNTHESIS_DRAFTED_EVENT, SYNTHESIS_SKIPPED_EVENT}
        and frozen.event_id in event.parent_ids
    ]
    if not choices:
        return None
    if len(choices) != 1:
        raise ValueError("Multiple explanations or skips for the same report revision")
    choice = choices[0]
    draft = ReportReviewDraft.model_validate(choice.payload)
    basis = prepared.basis
    subject = Gate3Subject.model_validate(draft.review.subject)
    if basis.sections.preferences is None:
        raise ValueError("Report review does not match the frozen revision")
    expected_subject = build_gate3_subject(
        basis,
        frozen=frozen,
        events=events,
        rows=rows,
        preferences=basis.sections.preferences,
        synthesis=subject.explanatory_synthesis,
        skip_reason=draft.reason,
    )
    updates: dict[str, object] = {}
    if subject.run_metadata is None and basis.sections.run_metadata.file_sample is None:
        updates["run_metadata"] = None
    if subject.thresholds is None:
        updates["thresholds"] = None
    if updates:
        expected_subject = expected_subject.validated_copy(update=updates)
    if (
        draft.basis_event_id != frozen.event_id
        or subject != expected_subject
        or (not basis.synthesis_requested and subject.has_synthesis)
        or (draft.reason is None) != (choice.event_type == SYNTHESIS_DRAFTED_EVENT)
        or draft.review.basis_digest != basis.basis_digest
    ):
        raise ValueError("Report review does not match the frozen revision")
    _check_writer(choice, draft, history, prepared, subject)
    return choice, draft


@dataclass(frozen=True)
class ReviewedReport:
    prepared: PreparedReportBasis
    frozen: JourneyEvent
    request_event_id: str
    through: JourneyEvent
    publication: PublicationPath | None
    sites: Mapping[str, TargetSite]
    tables: Mapping[ArtifactReference, InvestigationTable]

    def entry_page(self, query: ReportEntryQuery, *, mode: RunMode) -> ReportEntryPage:
        """Select a page and summary across the complete verified report."""
        basis = self.prepared.basis
        anchor = basis.report_id if self.publication else self.request_event_id
        if query.anchor_id != anchor:
            raise ValueError("The selected review or publication has changed")
        sections = basis.sections
        meta = sections.run_metadata
        comparison = sections.comparison
        selected = select_findings(
            self.prepared.all_entries, self.sites, query, sections.thresholds, comparison
        )
        end = query.offset + len(selected.entries)
        return ReportEntryPage(
            **query.model_dump(),
            run_id=basis.run_id,
            report_id=basis.report_id,
            scope="published" if self.publication else "review",
            frozen=ReportEvent(
                seq=sections.journey_log_count + 1,
                event=EventPointer.at(self.frozen),
                occurred_at=self.frozen.occurred_at,
            ),
            basis_digest=basis.basis_digest,
            entries_digest=sections.entries_digest,
            context=FindingContext(
                mode=mode,
                sample_id=meta.sample_id,
                file_sample=meta.file_sample,
                comparison=comparison,
                research_question=meta.research_question,
                reference_genome=meta.reference_genome,
                thresholds=sections.thresholds,
                cited_items=sum(bool(e.citations) for e in self.prepared.all_entries),
                replacements=sum(bool(e.earlier_claims) for e in self.prepared.all_entries),
                finding_summaries=tuple(f.display for f in sections.findings),
                comparisons=tuple(ref.value for ref in sections.comparisons),
                removed=len(sections.unreported),
                excluded=len(sections.excluded_targets),
            ),
            groups=selected.groups,
            descriptions=selected.descriptions,
            total=basis.entry_count,
            matched=selected.matched,
            next_offset=end if end < selected.matched else None,
            entries=selected.entries,
        )


@contextmanager
def checking_report() -> Iterator[None]:
    """Translate broken references and invalid saved values at the report boundary."""
    try:
        yield
    except ReportConservationError:
        raise
    except (KeyError, IndexError) as exc:
        raise ReportConservationError("The report refers to a missing Journey record") from exc
    except ValueError as exc:
        raise ReportConservationError(str(exc)) from exc


def verify_approval(
    state: RunMilestones,
    events: Sequence[JourneyEvent],
    artifacts: ArtifactReader,
    report: GroundedReport,
    frozen: JourneyEvent,
) -> ReviewedPublication:
    """Check the exact approved draft before the first publication write or its resumption."""
    with checking_report():
        if state.grounded_report is not None and state.grounded_report != report:
            raise ReportConservationError("Recorded facts disagree with the approval")
        selection = state.reviewed_publication(report)
        verified = _verify_selection(state, InvestigationHistory.read(events, artifacts), report)
        if verified.frozen != frozen:
            raise ReportConservationError("Approval does not belong to this report revision")
        return selection


def read_reviewed_report(
    state: RunMilestones,
    history: InvestigationHistory,
) -> ReviewedReport:
    """Validate the actual saved review, bytes and event membership, without regenerating text."""
    with checking_report():
        return _verify_selection(state, history, state.published_report)


def _verify_selection(
    state: RunMilestones,
    history: InvestigationHistory,
    report: GroundedReport | None,
) -> ReviewedReport:
    events = history.events
    request_id = report.approval_receipt.request_event_id if report else None
    matches = [
        pending
        for pending in state.reviews.requests
        if pending.request.kind == "gate3"
        and (pending.request_event_id == request_id if request_id else pending.pending)
    ]
    if len(matches) != 1:
        raise ValueError("A single matching publication review is required")
    review = matches[0]
    by_id = history.by_id
    request = by_id[review.request_event_id]
    if len(request.parent_ids) != 1:
        raise ValueError("The report review lacks a unique source")
    choice = by_id[request.parent_ids[0]]
    if (
        choice.event_type not in {SYNTHESIS_DRAFTED_EVENT, SYNTHESIS_SKIPPED_EVENT}
        or not choice.parent_ids
    ):
        raise ValueError("The review lacks a recorded explanation or skip")
    frozen = by_id[choice.parent_ids[0]]
    if frozen.event_type != REPORT_BASIS_FROZEN_EVENT:
        raise ValueError("The choice is missing its frozen report")
    draft = read_draft(frozen, history)
    prepared = draft.prepared
    saved = saved_choice(frozen, history, draft)
    if saved is None or saved[0] != choice or saved[1].review != review.request:
        raise ValueError("Review does not agree with the recorded draft")
    basis = prepared.basis
    if report and (
        report.sections != basis.sections
        or report.report_id != basis.report_id
        or report.basis_digest != basis.basis_digest
        or report.run_id != basis.run_id
        or report.evidence_pointers != basis.evidence_pointers
        or report.citations != basis.citations
    ):
        raise ValueError("Publication differs from the reviewed report")
    count = len(prepared.journey_log)
    if (
        not count
        or count >= len(events)
        or events[count].event_id != frozen.event_id
        or basis.run_id != frozen.journey_id
        or not count < history.positions[choice.event_id] < history.positions[request.event_id]
    ):
        raise ValueError("Report appendix cutoff disagrees with the Journey")
    prefix = events[:count]
    for index, (event, line) in enumerate(zip(prefix, prepared.journey_log, strict=True), 1):
        if (
            line.seq != index
            or line.event_id != event.event_id
            or line.event_type != event.event_type
            or line.artifact_ids != tuple(ref.artifact_id for ref in event.artifact_references)
        ):
            raise ValueError("Appendix references a different Journey")
    sources = {e.event_id: e for e in prefix}
    for pointer in basis.evidence_pointers:
        resolve_event_pointer(sources.get(pointer.source_event_id), pointer)
    publication = publication_path(
        state, events, frozen=frozen, choice=choice, request=request, skip_reason=saved[1].reason
    )
    return ReviewedReport(
        prepared=prepared,
        frozen=frozen,
        request_event_id=review.request_event_id,
        through=prefix[-1],
        publication=publication,
        sites=draft.sites,
        tables=draft.tables,
    )
