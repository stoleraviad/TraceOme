"""Freeze the report and check its claims, omissions and source events."""

import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from pydantic import TypeAdapter

from traceome.domain.activity import FeedItem
from traceome.domain.contracts import ContentId, canonical_json, canonical_json_digest
from traceome.domain.events import (
    ArtifactReference,
    EventPointer,
    JourneyEvent,
    resolve_event_pointer,
)
from traceome.domain.evidence import CardCheck, Claim, EvidenceIndex, VariantCard
from traceome.domain.grounding import Cited
from traceome.domain.handoffs import InvestigationOutcome, TargetList, TargetSite
from traceome.domain.observations import (
    GVCF_OBSERVATION_TABLE_EVENT,
    FindingTuple,
    InvestigationFindings,
    InvestigationTable,
    ObservedTargetRow,
    ReplacedClaim,
    TargetEvidence,
    target_id_sort_key,
)
from traceome.domain.ports import ArtifactReader
from traceome.domain.provenance import ArtifactIndex, FactReferences
from traceome.domain.publication import finding_label
from traceome.domain.report import (
    REPORT_FORMAT,
    ExcludedTargetRecord,
    JourneyLogLine,
    PaperQuote,
    PaperSource,
    ReportEntryFact,
    ReportGroup,
    ReportPreferences,
    ReportSections,
    ReportThresholds,
    RunMetadata,
    report_basis_digest,
)
from traceome.domain.request_scope import PaperCoverageTuple
from traceome.domain.vocab import (
    FLAGGED_SECTION,
    UNOBSERVED_KEYS,
    ObservationStatus,
    SectionKey,
    TargetSource,
)
from traceome.workflows.evidence import (
    ObservationSourceError,
    claim_for,
    decoded_gt,
    record_details,
    record_scope,
    recorded_genotype,
    review_comparisons,
    value_range,
)
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.journey_feed import build_journey_feed
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.papers import PaperTextExtractedPayload, verify_citations
from traceome.workflows.policies import INVESTIGATION_POLICY, InvestigationPolicy
from traceome.workflows.reporting.models import FrozenReportBasis, PreparedReportBasis

INLINE_ENTRIES_PREVIEW_CAP = 50
CONSERVATION_INVARIANT = "ADR-0005"
"""The ``invariant_id`` of a freeze stopped by an unresolved pointer or a conservation failure."""

FLAGGED_CAPTION = "These items were flagged for review. See the investigation for the reasons."


def measurement_ranges(
    rows: Sequence[ReportEntryFact], *, scope: Literal["group", "report", "v0"]
) -> Sequence[tuple[str, str]]:
    """Name the measured population for each range. Version zero replays its original text."""
    result: list[tuple[str, str]] = []
    for field, label, values in (
        ("depth", "DP", [r.depth for r in rows]),
        ("genotype_quality", "GQ", [r.genotype_quality for r in rows]),
    ):
        measured = [v for v in values if v is not None]
        if measured:
            coverage = "" if scope == "group" else " for all items"
            if scope != "v0" and len(measured) < len(rows):
                coverage = f" ({len(measured)} of {len(rows)} rows)"
            result.append((field, f"{label} {value_range(measured)}{coverage}"))
    return tuple(result)


def group_facts(rows: Sequence[ReportEntryFact]) -> str:
    """A group's facts from its rows: count, genotype counts and DP/GQ ranges (ADR 0007)."""
    parts = ["1 row" if len(rows) == 1 else f"{len(rows)} rows"]
    called = Counter(r.genotype for r in rows if r.genotype)
    if called:
        parts.append(
            "file GT "
            + ", ".join(
                f"{gt} ×{n}" for gt, n in sorted(called.items(), key=lambda i: (-i[1], i[0]))
            )
        )
    parts.extend(text for _, text in measurement_ranges(rows, scope="group"))
    parts.extend(record_scope(rows))
    return " · ".join(parts)


def group_caption(section: SectionKey, rows: Sequence[ReportEntryFact]) -> str:
    """The group's caption: its fixed claim sentence, then its facts (never agent text)."""
    sentence = FLAGGED_CAPTION if section == FLAGGED_SECTION else claim_for(section)
    return f"{sentence} {group_facts(rows).removesuffix('.')}."


def exception_facts(entry: ReportEntryFact, thresholds: ReportThresholds) -> str:
    """Self-contained code-written factual summary for one exception row against ``thresholds``."""
    parts: list[str] = [finding_label(entry.status)]
    if entry.status == "no_coverage" or entry.record_kind == "overlap":
        parts.append(f"record kind {finding_label(entry.record_kind)}")
    if entry.verdict != "verified":
        parts.append(f"verdict={entry.verdict}")
    if entry.differences:
        parts.append("differences " + ", ".join(entry.differences))
    call = recorded_genotype(entry)
    if entry.genotype is not None:
        decoded = (
            f" = {decoded_gt(entry.genotype, call.alleles)}"
            if call.alleles and entry.status not in UNOBSERVED_KEYS
            else ""
        )
        parts.append(f"File GT {entry.genotype}{decoded}")
    checks = thresholds.checks(entry)
    if (
        call.includes_expected is not None
        and not entry.failed_filter
        and all(check.state == "meets_limit" for check in checks)
        and entry.status not in UNOBSERVED_KEYS
    ):
        membership = "is" if call.includes_expected else "is NOT"
        parts.append(f"expected ALT {entry.expected_alt} {membership} in the file GT")
    for check in checks:
        if check.value is not None:
            rel = "<" if check.state == "below_limit" else ">="
            parts.append(f"{check.field} {check.value} ({rel} {check.minimum})")
    parts.extend(record_details(entry))
    if entry.allele_concordance not in {"exact_match", "not_applicable"}:
        parts.append(f"concordance {entry.allele_concordance}")
        obs_alt = entry.observed_alt
        if entry.observed_ref is not None or obs_alt is not None:
            parts.append(f"observed {entry.observed_ref or '?'}>{obs_alt or '?'}")
    return " · ".join(parts)


ASSERTED_BY_SOURCE: Mapping[TargetSource, str] = {
    "user_request": "researcher",
    "database_resolved": "database",
    "paper_discovered": "paper",
}
"""Who stated a target without a numbered paper citation, by its ``TargetSite.source``."""


class ReportConservationError(ValueError):
    """The observed table, the findings and the cards disagree: the report is never published."""


class UnsupportedReportFormat(ReportConservationError):
    """An intact report requires a different version of its reader."""


def report_id(digest: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"traceome:report:{digest}"))


def check_conservation(
    findings: InvestigationFindings,
    table: InvestigationTable,
    *,
    target_list: TargetList,
    index: EvidenceIndex,
) -> None:
    """Check that each approved claim has exactly one row or a recorded removal."""
    row_ids = {row.target_id: row.key for row in table.rows}
    accounted = Counter(findings.accounted_ids())
    repeated = sorted((t for t, n in accounted.items() if n > 1), key=target_id_sort_key)
    unknown = sorted(accounted.keys() - row_ids.keys(), key=target_id_sort_key)
    missing = [t for t in row_ids if t not in accounted]
    misplaced = [
        t
        for section in findings.sections
        for t in section.target_ids
        if t in row_ids and row_ids[t] != section.key
    ]

    decided: dict[str, CardCheck] = {}
    universe = {Claim.of(t).claim_id: t.label for t in target_list.targets}
    for cid in index.claim_ids():
        card = index.card(cid)
        check = next((c for c in card.checks if c.method == "researcher_approved"), None)
        if check is not None and check.evidence_event_id is not None:
            decided[cid] = check
            universe.setdefault(cid, card.stated.label)

    def approved(cid: str) -> bool:
        check = decided.get(cid)
        return check is not None and check.outcome == "pass"

    rows = {row.claim_id: row.label for row in table.rows}
    unreported = {u.claim_id: u for u in findings.unreported}
    both = sorted(u.label for u in findings.unreported if u.claim_id in rows)
    claim_ids = Counter(u.claim_id for u in findings.unreported)
    twice = sorted({u.label for u in findings.unreported if claim_ids[u.claim_id] > 1})
    lost = sorted(
        label for cid, label in universe.items() if cid not in rows and cid not in unreported
    )
    foreign_rows = sorted(label for cid, label in rows.items() if not approved(cid))
    foreign_unreported = sorted(
        u.label
        for u in findings.unreported
        if (check := decided.get(u.claim_id)) is None
        or u.label != universe.get(u.claim_id)
        or (check.removed, check.evidence_event_id) != (u.reason, u.decision_event_id)
    )
    problems = [
        f"{what}: {', '.join(ids)}"
        for what, ids in (
            ("rows the findings place twice", repeated),
            ("findings name rows the table does not have", unknown),
            ("table rows the findings never place", missing),
            ("rows assigned to a different outcome", misplaced),
            ("unreported targets that still have a row", both),
            ("unreported records repeated", twice),
            ("approved targets with neither a row nor an unreported record", lost),
            ("rows no gate approved", foreign_rows),
            ("unreported items without a matching Gate 2 removal decision", foreign_unreported),
        )
        if ids
    ]
    if problems:
        raise ReportConservationError("report conservation failed — " + "; ".join(problems))

    for row in table.rows:
        if not index.card(row.claim_id).matches_row(row):
            raise ReportConservationError(
                f"{row.target_id} observation disagrees with its recorded claim or placement"
            )


def _evidence_for_table(
    outcome: InvestigationOutcome,
    table: InvestigationTable,
    history: InvestigationHistory,
    milestones: RunMilestones,
) -> EvidenceIndex:
    """Read only checks through the exact table event that this investigation cites."""
    ref = outcome.findings.table_artifact_ref
    source = history.by_id.get(ref.source_event_id)
    if source is None:
        raise ReportConservationError("Missing observation table event")
    outputs = milestones.verified_outputs
    if (
        source.event_type != GVCF_OBSERVATION_TABLE_EVENT
        or ref not in source.artifact_references
        or EventPointer.at(source) not in outcome.evidence_pointers
        or not (source.journey_id == ref.journey_id == outcome.run_id == table.run_id)
        or table.target_list_id != outcome.target_list_id
        or table.reference_genome != outcome.reference_genome
        or outputs is None
        or outputs.run_id != table.run_id
        or outputs.reference_genome != table.reference_genome
        or sum(p.location == table.vcf_uri for p in outputs.outputs) != 1
    ):
        raise ReportConservationError("Observation table does not match the recorded investigation")
    return EvidenceIndex.from_events(history.through(source.event_id))


def _asserted_by(card: VariantCard, papers: Mapping[str, str]) -> tuple[str, ...]:
    numbered = sorted(
        {papers[c.source_event_id] for c in card.stated.citations if c.source_event_id in papers},
        key=target_id_sort_key,
    )
    if card.stated.source == "paper_discovered" and numbered:
        return tuple(numbered)
    return (ASSERTED_BY_SOURCE[card.stated.source], *numbered)


def _entry(
    row: ObservedTargetRow,
    card: VariantCard,
    *,
    section: SectionKey,
    note: str | None,
    papers: Mapping[str, str],
    review_event_id: str | None,
    earlier_claims: tuple[ReplacedClaim, ...],
) -> ReportEntryFact:
    return ReportEntryFact(
        target_id=row.target_id,
        label=row.label,
        claim_id=row.claim_id,
        section=section,
        status=row.key,
        **row.model_dump(include=set(TargetEvidence.model_fields) - {"verdict"}),
        verdict=card.verdict,
        differences=card.differences,
        note=note,
        check_notes=card.notes if card.verdict != "verified" else (),
        claim=claim_for(row.key),
        asserted_by=_asserted_by(card, papers),
        citations=row.citations,
        earlier_claims=earlier_claims,
        approved_by=tuple(
            c.evidence_event_id
            for c in card.checks
            if c.method == "researcher_approved" and c.outcome == "pass" and c.evidence_event_id
        ),
        review_event_id=review_event_id,
        translation_note=row.translation_note,
    )


def build_entries(
    outcome: InvestigationOutcome,
    table: InvestigationTable,
    papers: Mapping[str, str],
    *,
    milestones: RunMilestones,
    history: InvestigationHistory,
) -> tuple[tuple[ReportEntryFact, ...], Mapping[str, TargetSite], PaperCoverageTuple]:
    """Join each row to the checked card, retaining its original site for read-time grouping."""
    index = _evidence_for_table(outcome, table, history, milestones)
    target_list = milestones.target_list
    if target_list is None or target_list.target_list_id != outcome.target_list_id:
        raise ReportConservationError("the outcome's target list is not the active TargetList")
    check_conservation(
        outcome.findings,
        table,
        target_list=target_list,
        index=index,
    )
    try:
        selection = history.selection(
            milestones, through=outcome.findings.table_artifact_ref.source_event_id
        )
    except ValueError as exc:
        raise ReportConservationError(str(exc)) from exc
    flagged = outcome.findings.flagged
    receipt = outcome.approval_receipt
    entries: list[ReportEntryFact] = []
    sites: dict[str, TargetSite] = {}
    for row in table.rows:
        if not index.has_claim(row.claim_id):
            raise ReportConservationError(f"{row.target_id} has no recorded claim {row.claim_id}")
        card = index.card(row.claim_id)
        sites[row.claim_id] = card.stated
        entries.append(
            _entry(
                row,
                card,
                section=FLAGGED_SECTION if row.target_id in flagged else row.key,
                note=row.resolution_note,
                papers=papers,
                earlier_claims=selection.earlier_claims.get(row.claim_id, ()),
                review_event_id=receipt.decision_event_id if receipt is not None else None,
            )
        )
    return tuple(entries), sites, selection.proposal.scope.paper_coverage


def number_papers(
    citations: Sequence[Cited],
    events: Sequence[JourneyEvent],
) -> dict[str, str]:
    """``P1``, ``P2``… per cited source event, in Journey order (unknown sources last)."""
    position = {ev.event_id: idx for idx, ev in enumerate(events)}
    sources = sorted(
        {c.source_event_id for c in citations},
        key=lambda sid: (position.get(sid, len(position)), sid),
    )
    return {sid: f"P{idx}" for idx, sid in enumerate(sources, start=1)}


def _paper_label(event: JourneyEvent) -> str:
    source = PaperTextExtractedPayload.from_event(event)
    return source.pmcid or f"attached paper {source.paper_index + 1}"


def build_papers_section(
    entries: Sequence[ReportEntryFact],
    rows: Mapping[str, ObservedTargetRow],
    outcome_citations: Sequence[Cited],
    papers: Mapping[str, str],
    events_by_id: Mapping[str, JourneyEvent],
) -> tuple[PaperSource, ...]:
    """Verbatim paper quotes grouped by paper, each listing the rows it asserts."""
    quotes: dict[str, dict[tuple[str, str], list[str]]] = {sid: {} for sid in papers}
    for entry in entries:
        row = rows.get(entry.target_id)
        for cited in row.citations if row is not None else ():
            bucket = quotes.setdefault(cited.source_event_id, {})
            ids = bucket.setdefault((cited.value, cited.line), [])
            if entry.target_id not in ids:
                ids.append(entry.target_id)
    for cited in outcome_citations:
        quotes.setdefault(cited.source_event_id, {}).setdefault((cited.value, cited.line), [])
    result: list[PaperSource] = []
    for sid, label in sorted(papers.items(), key=lambda kv: target_id_sort_key(kv[1])):
        bucket = quotes.get(sid, {})
        if not bucket:
            continue
        result.append(
            PaperSource(
                paper=label,
                label=_paper_label(events_by_id[sid]),
                source_event_id=sid,
                quotes=tuple(
                    PaperQuote(value=value, quote=line, target_ids=tuple(ids))
                    for (value, line), ids in bucket.items()
                ),
            )
        )
    return tuple(result)


def build_groups(entries: Sequence[ReportEntryFact]) -> tuple[ReportGroup, ...]:
    """Group by observation or failed identity checks, then list flagged items separately."""
    groups: list[ReportGroup] = []
    for status in get_args(ObservationStatus):
        rows = [e for e in entries if e.block == "verified" and e.status == status]
        if rows:
            groups.append(
                ReportGroup(
                    block="verified",
                    section=status,
                    caption=group_caption(status, rows),
                    target_ids=tuple(e.target_id for e in rows),
                )
            )
    red: dict[tuple[str, tuple[str, ...]], list[ReportEntryFact]] = {}
    for e in entries:
        if e.block == "not_verified":
            red.setdefault((e.verdict, e.differences), []).append(e)
    for _key, members in sorted(red.items()):
        groups.append(
            ReportGroup(
                block="not_verified",
                section=members[0].status,
                differences=members[0].differences,
                caption=group_caption(members[0].status, members),
                target_ids=tuple(e.target_id for e in members),
            )
        )
    flagged = [e for e in entries if e.block == "flagged"]
    if flagged:
        groups.append(
            ReportGroup(
                block="flagged",
                section=FLAGGED_SECTION,
                caption=group_caption(FLAGGED_SECTION, flagged),
                target_ids=tuple(e.target_id for e in flagged),
            )
        )
    return tuple(groups)


def _log_line(item: FeedItem, event: JourneyEvent | None) -> JourneyLogLine:
    return JourneyLogLine(
        seq=item.seq,
        event_id=item.event_id,
        event_type=item.event_type,
        phase=item.phase,
        level=item.level,
        title=item.title,
        details=item.details,
        artifact_ids=tuple(r.artifact_id for r in event.artifact_references) if event else (),
    )


def build_journey_log(
    events: Sequence[JourneyEvent],
) -> tuple[tuple[JourneyLogLine, ...], tuple[JourneyLogLine, ...]]:
    """Build the decision flow and full report log from one feed with evidence links."""
    feed = build_journey_feed(events, include_agent_context=False)
    by_id = {ev.event_id: ev for ev in events}
    flow_ids = {item.event_id for item in feed.decision_flow}
    full = tuple(_log_line(item, by_id.get(item.event_id)) for item in feed.items)
    return tuple(line for line in full if line.event_id in flow_ids), full


def _verified_pointers(
    outcome: InvestigationOutcome,
    milestones: RunMilestones,
    history: InvestigationHistory,
    table: InvestigationTable,
) -> tuple[EventPointer, ...]:
    """Resolve the investigation evidence and upstream milestones at this prefix."""
    pointers: list[EventPointer] = []
    seen: set[str] = set()
    events_by_id = history.by_id
    for pointer in outcome.evidence_pointers:
        resolve_event_pointer(events_by_id.get(pointer.source_event_id), pointer)
        seen.add(pointer.source_event_id)
        pointers.append(pointer)
    try:
        history.verify_outcome(outcome, milestones, table)
    except (KeyError, ValueError) as exc:
        raise ReportConservationError(
            "Investigation approval or evidence cannot be verified"
        ) from exc
    for ev_id in (
        milestones.run_request_event_id,
        milestones.approved_plan_event_id,
        milestones.target_list_event_id,
        milestones.verified_outputs_event_id,
        milestones.investigation_outcome_event_id,
    ):
        if ev_id is not None and ev_id not in seen and ev_id in events_by_id:
            seen.add(ev_id)
            pointers.append(EventPointer.at(events_by_id[ev_id]))
    return tuple(pointers)


@dataclass(frozen=True)
class ReportEvidence:
    tables: Mapping[ArtifactReference, InvestigationTable]
    pointers: tuple[EventPointer, ...]
    metadata: RunMetadata
    entries: tuple[ReportEntryFact, ...]
    sites: Mapping[str, TargetSite]
    exclusions: tuple[ExcludedTargetRecord, ...]
    findings: FindingTuple
    comparisons: FactReferences
    groups: tuple[ReportGroup, ...]
    papers: tuple[PaperSource, ...]


def report_evidence(
    outcome: InvestigationOutcome,
    table: InvestigationTable,
    milestones: RunMilestones,
    history: InvestigationHistory,
    excluded_targets: Sequence[ExcludedTargetRecord],
    *,
    recorded: FactReferences | None = None,
) -> ReportEvidence:
    """Derive the structured evidence for both an initial freeze and an independent read."""
    events, artifacts = history.events, history.artifacts
    events_by_id = history.by_id

    row_citations = [c for row in table.rows for c in row.citations]
    citations = (*row_citations, *outcome.citations)
    papers = number_papers(citations, events)
    raw_entries, sites, coverage = build_entries(
        outcome, table, papers, milestones=milestones, history=history
    )
    earlier = tuple(prior for e in raw_entries for prior in e.earlier_claims)
    previous = tuple(c for prior in earlier for c in prior.citations)
    try:
        verify_citations((*citations, *previous), events_by_id, artifacts, sites=sites.values())
    except (OSError, ValueError) as exc:
        raise ReportConservationError(
            "Cannot verify a paper quote against the recorded extraction"
        ) from exc
    pointers = _verified_pointers(outcome, milestones, history, table)
    linked = {pointer.source_event_id for pointer in pointers}
    sources = dict.fromkeys(
        [
            *papers,
            *(c.source_event_id for c in previous),
            *(prior.decision_event_id for prior in earlier),
        ]
    )
    pointers += tuple(EventPointer.at(events_by_id[uid]) for uid in sources if uid not in linked)

    excluded_map = {rec.target_id: rec for rec in excluded_targets}
    all_entries = tuple(e for e in raw_entries if e.target_id not in excluded_map)
    exclusions = tuple(
        ExcludedTargetRecord(
            target_id=e.target_id, label=e.label, reason=excluded_map[e.target_id].reason
        )
        for e in raw_entries
        if e.target_id in excluded_map
    )
    if len(all_entries) + len(exclusions) != len(table.rows):
        raise ReportConservationError("a Gate 3 exclusion names no row of the observed table")

    request = milestones.run_request
    if request is None or request.run_id != outcome.run_id:
        raise ReportConservationError("Report requires the original request")
    if not table.matches_sample(request.sample_id):
        raise ReportConservationError("The file column does not identify the requested sample")
    if milestones.verified_outputs is None:
        raise ReportConservationError("Report requires the verified run assembly")
    try:
        comparisons = review_comparisons(
            table, outcome.findings.summary, exclude=excluded_map, recorded=recorded
        )
    except ValueError as exc:
        raise ReportConservationError("Report comparisons differ from the selected rows") from exc
    return ReportEvidence(
        tables=history.checked_tables(),
        pointers=pointers,
        metadata=RunMetadata(
            paper_coverage=coverage,
            run_id=outcome.run_id,
            sample_id=request.sample_id,
            file_sample=table.selected_sample,
            research_question=request.research_question,
            reference_genome=outcome.reference_genome,
            assembly_label=milestones.verified_outputs.run_assembly.label,
            target_list_id=outcome.target_list_id,
            investigation_basis_digest=outcome.basis_digest,
        ),
        entries=all_entries,
        sites=sites,
        exclusions=exclusions,
        findings=tuple(
            fact.validated_copy(update={"target_ids": ids})
            for fact in outcome.findings.results
            if (ids := tuple(t for t in fact.target_ids if t not in excluded_map))
        ),
        comparisons=comparisons,
        groups=build_groups(all_entries),
        papers=build_papers_section(
            all_entries, table.by_id, outcome.citations, papers, events_by_id
        ),
    )


def freeze_report_basis(
    outcome: InvestigationOutcome,
    milestones: RunMilestones,
    history: InvestigationHistory,
    *,
    excluded_targets: Sequence[ExcludedTargetRecord] = (),
    preferences: ReportPreferences | None = None,
    synthesis_requested: bool = True,
    defaults: InvestigationPolicy = INVESTIGATION_POLICY,
) -> PreparedReportBasis:
    """Freeze the rows and decisions checked at one Journey prefix."""
    events = history.events
    try:
        table = history.table(outcome.findings.table_artifact_ref.source_event_id)
    except ObservationSourceError as exc:
        raise ReportConservationError(str(exc)) from exc
    evidence = report_evidence(outcome, table, milestones, history, excluded_targets)
    pointers, all_entries = evidence.pointers, evidence.entries
    decision_flow, journey_log = build_journey_log(events)
    inline_entries = all_entries[:INLINE_ENTRIES_PREVIEW_CAP]
    if milestones.verified_outputs is None:
        raise ReportConservationError("No verified execution outputs for this report")
    sections = ReportSections(
        format_version=REPORT_FORMAT,
        run_metadata=evidence.metadata,
        thresholds=ReportThresholds(
            minimum_depth=table.minimum_depth,
            minimum_genotype_quality=table.minimum_genotype_quality,
            default_minimum_depth=defaults.minimum_depth,
            default_minimum_genotype_quality=defaults.minimum_genotype_quality,
            amended=(
                table.minimum_depth != defaults.minimum_depth
                or table.minimum_genotype_quality != defaults.minimum_genotype_quality
            ),
        ),
        execution_provenance=milestones.verified_outputs.execution_summary,
        findings=evidence.findings,
        comparisons=evidence.comparisons,
        table_artifact_ref=outcome.findings.table_artifact_ref,
        entries_digest=canonical_json_digest([e.model_dump(mode="json") for e in all_entries]),
        entry_count=len(all_entries),
        entries=inline_entries,
        entries_truncated=len(all_entries) > len(inline_entries),
        excluded_targets=evidence.exclusions,
        preferences=preferences,
        unreported=outcome.findings.unreported,
        groups=evidence.groups,
        papers=evidence.papers,
        key_decision_flow=decision_flow,
        artifacts=ArtifactIndex.from_events(events).cards,
        journey_log_count=len(journey_log),
        journey_log_digest=canonical_json_digest(
            [line.model_dump(mode="json") for line in journey_log]
        ),
    )
    basis_digest = report_basis_digest(sections, pointers, outcome.citations)
    basis = FrozenReportBasis(
        synthesis_requested=synthesis_requested,
        investigation_digest=canonical_json_digest(outcome.model_dump(mode="json")),
        report_id=report_id(basis_digest),
        run_id=outcome.run_id,
        basis_digest=basis_digest,
        evidence_pointers=pointers,
        citations=outcome.citations,
        sections=sections,
    )
    return PreparedReportBasis(basis=basis, all_entries=all_entries, journey_log=journey_log)


def serialize_entries_json(entries: Sequence[ReportEntryFact]) -> bytes:
    """Serialize all deterministic ``ReportEntryFact``s to canonical UTF-8 JSON for ArtifactStore."""
    return canonical_json([e.model_dump(mode="json") for e in entries]).encode("utf-8")


def serialize_journey_log_json(lines: Sequence[JourneyLogLine]) -> bytes:
    """Serialize the complete log appendix."""
    return canonical_json([line.model_dump(mode="json") for line in lines]).encode("utf-8")


def read_frozen_report(event: JourneyEvent, artifacts: ArtifactReader) -> PreparedReportBasis:
    """Read and verify the exact recorded bundle, independently of any later Journey events."""
    basis = FrozenReportBasis.model_validate(event.payload)
    sections = basis.sections
    if sections.format_version not in (0, REPORT_FORMAT):
        raise UnsupportedReportFormat(
            "Unsupported report format. Use a compatible TraceOme reader."
        )
    refs = event.artifact_references
    if (
        len(refs) != 3
        or refs[:2] != (sections.entries_artifact_ref, sections.journey_log_artifact_ref)
        or any(ref.media_type != "application/json" for ref in refs[:2])
        or refs[2].media_type != "text/markdown"
        or any(
            ref.source_event_id != event.event_id or ref.journey_id != event.journey_id
            for ref in refs
        )
    ):
        raise ReportConservationError("The frozen report has inconsistent artifact references")
    content = [artifacts.get_bytes(ref) for ref in refs]
    for ref, data in zip(refs, content, strict=True):
        if not ref.matches_bytes(data):
            raise ReportConservationError("The frozen report has a changed artifact")
    entries = TypeAdapter(tuple[ReportEntryFact, ...]).validate_json(content[0])
    lines = TypeAdapter(tuple[JourneyLogLine, ...]).validate_json(content[1])
    if (
        len(entries) != sections.entry_count
        or entries[: len(sections.entries)] != sections.entries
        or len(lines) != sections.journey_log_count
        or ContentId.parse(refs[0].artifact_id).digest != sections.entries_digest
        or ContentId.parse(refs[1].artifact_id).digest != sections.journey_log_digest
    ):
        raise ReportConservationError("The review preview and complete report artifacts disagree")
    return PreparedReportBasis(basis=basis, all_entries=entries, journey_log=lines)
