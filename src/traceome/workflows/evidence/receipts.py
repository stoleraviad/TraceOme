"""Resolve investigation reviews, drafts and tables against the original recorded evidence."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Self

from traceome.agents.guards import result_fingerprint
from traceome.agents.packets import check_packet_rows
from traceome.domain.agent_records import (
    AGENT_RUN_STARTED_EVENT,
    AcceptedOutput,
    AgentRecordError,
    AgentRun,
    project_agent_runs,
)
from traceome.domain.brief import AgentBrief
from traceome.domain.contracts import canonical_json, canonical_json_digest, changed_inputs
from traceome.domain.events import ArtifactReference, EventPointer, JourneyEvent
from traceome.domain.faults import ObservationSourceError
from traceome.domain.handoffs import InvestigationOutcome, TargetList, VerifiedExecutionOutputs
from traceome.domain.observations import (
    GVCF_OBSERVATION_TABLE_EVENT,
    INVESTIGATION_DRAFT_BUILT_EVENT,
    GvcfObservationTablePayload,
    InvestigationFindings,
    InvestigationTable,
    UnreportedTarget,
    summarize_table,
)
from traceome.domain.ports import ArtifactReader
from traceome.domain.review import (
    REVIEW_DECISION_RECORDED_EVENT,
    REVIEW_REQUESTED_EVENT,
    ReviewDecisionPayload,
    ReviewRequest,
)
from traceome.domain.review_subjects import FaultSubject, Gate2Subject
from traceome.workflows.agent_loop import agent_review_request
from traceome.workflows.evidence.comparisons import review_comparisons
from traceome.workflows.evidence.facts import investigation_results
from traceome.workflows.evidence.record import (
    STATEMENT_FORMAT,
    FlagRows,
    InvestigationAcceptance,
    InvestigationDraft,
    InvestigationSummaryOutput,
    finding_sections,
    flag_result,
    gate2_skip,
    grouping_digest,
    grouping_inputs,
    investigation_basis_digest,
    investigation_findings,
    investigation_state,
    read_observations,
    recorded_gate2_skip,
    review_notes,
)
from traceome.workflows.evidence.references import (
    REPLY_MODE,
    REPLY_TOOL,
    reply_page,
    verify_reply_reads,
)
from traceome.workflows.fault_review import STAGE_CRASH_STEP
from traceome.workflows.milestones import INVESTIGATION_OUTCOME_RECORDED_EVENT, RunMilestones
from traceome.workflows.selection import (
    AGENT_AMENDMENT,
    STAGE3_AMENDABLE_FIELDS,
    VerifiedSelection,
    review_items,
    verify_inclusion_receipts,
)

_ROLE = "investigation_agent"


@dataclass(frozen=True, slots=True)
class RecordedDraft:
    event: JourneyEvent
    draft: InvestigationDraft
    table: InvestigationTable
    completion: JourneyEvent | None
    flag_events: Mapping[str, str]

    def flag_events_for(self, table: InvestigationTable) -> dict[str, str]:
        """Follow the original flag receipt by claim even when row numbers change."""
        events = {self.table.by_id[tid].claim_id: uid for tid, uid in self.flag_events.items()}
        return {r.target_id: events[r.claim_id] for r in table.rows if r.claim_id in events}

    def historical_source(self, table: InvestigationTable) -> str | None:
        return self.draft.findings.historical_draft_event_id or (
            self.event.event_id if self.table != table else None
        )

    def carry(
        self,
        table: InvestigationTable,
        ref: ArtifactReference,
        unreported: Iterable[UnreportedTarget],
    ) -> InvestigationFindings:
        """Reapply the decision while keeping old wording on the table that justified it."""
        old = self.draft.findings
        historical = self.historical_source(table)
        return investigation_findings(
            table,
            ref,
            historical_draft_event_id=historical,
            summary=None if historical else old.summary,
            flags=dict.fromkeys(self.flag_events_for(table)) if historical else old.flagged,
            inspections={} if historical else {n.target_id: n.notes for n in old.deep_dive_notes},
            unreported=unreported,
        )


def _flag_receipts(
    draft: InvestigationDraft,
    attempts: list[AgentRun],
) -> tuple[dict[str, str], dict[str, str]]:
    flags = draft.findings.flagged
    found: dict[str, str] = {}
    reasons: dict[str, str] = {}
    for run in attempts:
        for event_id, call in run.tools.items():
            if (
                call.tool_name != "flag_for_researcher_review"
                or call.status != "succeeded"
                or call.refusal_reason
            ):
                continue
            try:
                request = FlagRows.model_validate(call.args)
            except ValueError as exc:
                raise ObservationSourceError("Invalid investigation flag arguments") from exc
            ids = request.target_ids
            if result_fingerprint(flag_result(ids)) != call.result_fingerprint:
                continue
            for tid in ids:
                if tid in flags:
                    found[tid] = event_id
                    reasons[tid] = " ".join(request.reason.split())
    if found.keys() != flags.keys():
        raise ObservationSourceError("Missing flag receipt for original investigation note")
    return found, reasons


def verify_saved_replies(
    attempts: Sequence[AgentRun], table: InvestigationTable, artifacts: ArtifactReader
) -> InvestigationSummaryOutput:
    """Check the same delivered pages before restoring an answer or opening a saved draft."""
    first, last = attempts[0], attempts[-1]
    brief = first.inputs.brief
    if not brief or not brief.questions or not last.turns:
        raise ObservationSourceError("Missing context for reply evidence")
    if (
        not last.result
        or not last.result.accepted
        or any((a.inputs.sources or {}).get("reply_mode") != REPLY_MODE for a in attempts)
    ):
        raise ObservationSourceError("Missing accepted reply evidence")
    targets = tuple(q.target_id for q in brief.questions)
    output = InvestigationSummaryOutput.model_validate(last.result.accepted.output)
    if check_packet_rows(targets, [r.target_id for r in output.replies]):
        raise ObservationSourceError("Missing or unrequested reply evidence")
    claims = {r.target_id: r.claim_id for r in table.rows}
    if any(claims.get(q.target_id) != q.claim_id for q in brief.questions):
        raise ObservationSourceError("The reply evidence belongs to another claim")
    final_request = next(reversed(last.turns.values())).request_number
    pages = []
    for attempt in attempts:
        for call in attempt.tools.values():
            if (
                call.tool_name != REPLY_TOOL
                or call.refusal_reason
                or call.status not in ("succeeded", "replayed")
            ):
                continue
            target = call.args.get("target_id")
            if not isinstance(target, str) or target not in targets or len(call.args) != 1:
                raise ObservationSourceError("Invalid target in reply evidence receipt")
            page = reply_page(table, target)
            ref = call.result_ref
            if (
                ref is None
                or ref.media_type != "application/json"
                or call.result_fingerprint != canonical_json_digest(page)
            ):
                raise ObservationSourceError("Saved reply evidence differs from the table")
            try:
                data = artifacts.get_bytes(ref)
            except (OSError, ValueError) as exc:
                raise ObservationSourceError("Cannot read saved reply evidence") from exc
            if not ref.matches_bytes(data) or data != canonical_json(page).encode():
                raise ObservationSourceError("Saved reply evidence differs from the table")
            if attempt is not last or call.request_number < final_request:
                pages.append(page)
    try:
        verify_reply_reads(table, targets, pages)
    except ValueError as exc:
        raise ObservationSourceError("Missing reply evidence before the final answer") from exc
    return output


def _check_output(
    draft: InvestigationDraft,
    accepted: AcceptedOutput,
    brief: AgentBrief,
    table: InvestigationTable,
    flags: Mapping[str, str],
    output: InvestigationSummaryOutput,
    statement_format: str | None,
) -> None:
    run_id = draft.agent_run_event_id
    findings = draft.findings
    rows = {tid: section.key for section in findings.sections for tid in section.target_ids}
    inspections = {entry.target_id: entry.notes for entry in findings.deep_dive_notes}
    groups = investigation_state(grouping_digest(rows, flags), inspections)
    if statement_format == STATEMENT_FORMAT:
        statements = InvestigationAcceptance.model_validate(accepted.state).checked(output, groups)
    elif statement_format is None and accepted.state == groups:
        statements = output.bind(table, flags)
    else:
        raise ObservationSourceError("Unknown investigation statement format or changed grouping")
    if findings.summary != statements.summary.note(_ROLE, run_id) or findings.flagged != {
        tid: text.note(_ROLE, run_id) for tid, text in statements.flags.items()
    }:
        raise ObservationSourceError("Investigation statements differ from the accepted result")
    try:
        replies = statements.consultations(brief.questions, run_id)
    except ValueError as exc:
        raise ObservationSourceError("Unrequested investigation reply") from exc
    if not draft.review:
        if output.review_reason or replies:
            raise ObservationSourceError("Missing requested investigation review")
        return
    subject = Gate2Subject.model_validate(draft.review.subject)
    if (
        draft.review.agent_notes != review_notes(statements.review_reason(run_id), findings.flagged)
        or subject.consultations != replies
        or ("agent" in subject.initiators) != bool(flags or output.review_reason)
        or subject.agent_request_event_id != (run_id if output.review_reason else None)
    ):
        raise ObservationSourceError("Investigation review differs from the accepted notes")


def _original(
    event: JourneyEvent,
    draft: InvestigationDraft,
    order: Mapping[str, int],
    runs: Mapping[str, AgentRun],
    table: InvestigationTable,
    artifacts: ArtifactReader,
) -> RecordedDraft:
    table_id = draft.table_event_id
    run = runs[draft.agent_run_event_id]
    if not draft.agent_rerun or event.parent_ids != (table_id, run.start.event_id):
        raise ObservationSourceError("Investigation draft belongs to another attempt")
    attempts = [runs[uid] for uid in run.chain]
    reply_mode = (run.inputs.sources or {}).get("reply_mode")
    parents = (table_id,)
    inputs_digest = canonical_json_digest(draft.inputs_digest)
    for attempt in attempts:
        start, end, inputs = attempt.start, attempt.finish, attempt.inputs
        if (
            end is None
            or start.parent_ids != parents
            or start.journey_id != event.journey_id
            or not order[parents[-1]]
            < order[start.event_id]
            < order[end.event_id]
            < order[event.event_id]
            or inputs.stage != "investigation"
            or inputs.role != _ROLE
        ):
            raise ObservationSourceError("Investigation continuation does not match its attempt")
        sources = inputs.sources
        if (
            not sources
            or sources.get("table_event_id") != table_id
            or sources.get("table") != draft.findings.table_artifact_ref.artifact_id
            or sources.get("inputs") != inputs_digest
            or sources.get("reply_mode") != reply_mode
        ):
            raise ObservationSourceError("Investigation work does not match the recorded inputs")
        parents = (table_id, end.event_id)
    brief = attempts[0].inputs.brief
    if not brief or not run.result or not run.result.accepted:
        raise ObservationSourceError("Missing original investigation context or accepted result")
    flag_events, reasons = _flag_receipts(draft, attempts)
    if reply_mode is None:
        output = InvestigationSummaryOutput.model_validate(run.result.accepted.output)
        if output.replies:
            raise ObservationSourceError("A saved item reply requires delivered evidence")
    elif reply_mode == REPLY_MODE:
        output = verify_saved_replies(attempts, table, artifacts)
    else:
        raise ObservationSourceError("Unknown investigation reply mode")
    _check_output(
        draft,
        run.result.accepted,
        brief,
        table,
        reasons,
        output,
        (run.inputs.sources or {}).get("statements"),
    )
    return RecordedDraft(event, draft, table, run.finish, flag_events)


def _carried(
    event: JourneyEvent,
    draft: InvestigationDraft,
    table: InvestigationTable,
    previous: RecordedDraft | None,
) -> RecordedDraft:
    if (
        previous is None
        or draft.agent_rerun
        or changed_inputs(previous.draft.inputs_digest, draft.inputs_digest)
        or draft.agent_run_event_id != previous.draft.agent_run_event_id
        or draft.agent_request_event_id != previous.draft.agent_request_event_id
        or event.parent_ids != (draft.table_event_id, draft.carried_from_draft_event_id)
    ):
        raise ObservationSourceError("Broken carried investigation grouping")
    before, after = previous.draft.findings, draft.findings
    flags = previous.flag_events_for(table)
    if after.flagged.keys() != flags.keys():
        raise ObservationSourceError("Carried flag changed claim")
    if after.historical_draft_event_id != previous.historical_source(table):
        raise ObservationSourceError("Investigation cites the wrong historical draft")
    if not after.historical_draft_event_id and (
        before.summary != after.summary
        or before.flagged != after.flagged
        or before.deep_dive_notes != after.deep_dive_notes
        or before.table_artifact_ref.artifact_id != after.table_artifact_ref.artifact_id
    ):
        raise ObservationSourceError("Carried investigation statements changed")
    if draft.review and (
        draft.review.agent_notes != review_notes(None, after.flagged) or draft.consultations
    ):
        raise ObservationSourceError("A carried investigation cannot add an agent statement")
    return RecordedDraft(event, draft, table, None, flags)


def _parent(event: JourneyEvent, by_id: Mapping[str, JourneyEvent], kind: str) -> JourneyEvent:
    if len(event.parent_ids) == 1:
        parent = by_id.get(event.parent_ids[0])
        if parent and parent.event_type == kind and parent.journey_id == event.journey_id:
            return parent
    raise ObservationSourceError(f"Missing unique {kind} parent of {event.event_type}")


def observation_source(
    state: RunMilestones, outputs: VerifiedExecutionOutputs, targets: TargetList
) -> str:
    """The exact output and target list editions used to create or reuse a table."""
    return canonical_json_digest(
        {
            "verified_outputs_event_id": state.verified_outputs_event_id,
            "outputs": outputs.model_dump(mode="json"),
            "target_list_event_id": state.target_list_event_id,
            "target_list": targets.model_dump(mode="json"),
        }
    )


def observation_record(source: JourneyEvent) -> GvcfObservationTablePayload:
    try:
        return GvcfObservationTablePayload.model_validate(source.payload)
    except ValueError as exc:
        raise ObservationSourceError("Invalid observation table receipt") from exc


def original_review(by_id: Mapping[str, JourneyEvent], request_id: str) -> JourneyEvent:
    """A correction answers the original question, even with intervening bookmarks."""
    request = by_id.get(request_id)
    visited: set[str] = set()
    while request and request.event_type == REVIEW_REQUESTED_EVENT:
        review = ReviewRequest.model_validate(request.payload)
        if review.stage != "investigation" or request.event_id in visited:
            break
        kind = review.kind
        if kind == "fault":
            subject = review.typed_subject
            if (
                not isinstance(subject, FaultSubject)
                or subject.step != STAGE_CRASH_STEP
                or len(request.parent_ids) != 1
            ):
                return request
            cause = by_id.get(request.parent_ids[0])
            if cause is None or cause.event_type != REVIEW_DECISION_RECORDED_EVENT:
                return request
        elif kind != "amendment_validation":
            return request
        visited.add(request.event_id)
        decision = _parent(request, by_id, REVIEW_DECISION_RECORDED_EVENT)
        answer = ReviewDecisionPayload.model_validate(decision.payload)
        prior = _parent(decision, by_id, REVIEW_REQUESTED_EVENT)
        if answer.request_event_id != prior.event_id:
            raise ObservationSourceError("Review decision has no matching request")
        if kind == "fault":
            previous = ReviewRequest.model_validate(prior.payload)
            link = (answer.decision.action, previous.kind)
            if (
                link not in {("approve", "gate2"), ("retry", "fault")}
                or previous.stage != "investigation"
            ):
                return request
        elif answer.decision.action != "amend":
            raise ObservationSourceError("Correction must follow an amendment")
        request = prior
    raise ObservationSourceError("No matching investigation review for this amendment")


@dataclass(frozen=True, slots=True)
class PauseSource:
    table: JourneyEvent
    run: AgentRun


def pause_source(
    by_id: Mapping[str, JourneyEvent], request: JourneyEvent, runs: Mapping[str, AgentRun]
) -> PauseSource:
    """Trace the displayed question to the exact table and paused attempt."""
    start = _parent(request, by_id, AGENT_RUN_STARTED_EVENT)
    run = runs[start.event_id]
    sources = run.inputs.sources
    if not sources or not run.finish or not run.result or not run.result.pause:
        raise ObservationSourceError("Missing investigation inputs or pause")
    end = run.finish
    tables = [
        e
        for key in start.parent_ids
        if (e := by_id.get(key)) and e.event_type == GVCF_OBSERVATION_TABLE_EVENT
    ]
    if len(tables) != 1 or end.event_id not in by_id:
        raise ObservationSourceError("Missing unique table or completion for this pause")
    table = tables[0]
    order = {key: i for i, key in enumerate(by_id)}
    if (
        not order[table.event_id]
        < order[start.event_id]
        < order[end.event_id]
        < order[request.event_id]
        or not table.journey_id == end.journey_id == request.journey_id
        or sources.get("table_event_id") != table.event_id
        or len(table.artifact_references) != 1
        or sources.get("table") != table.artifact_references[0].artifact_id
        or run.inputs.stage != "investigation"
        or run.inputs.role != "investigation_agent"
    ):
        raise ObservationSourceError("Agent pause belongs to another investigation attempt")
    review = ReviewRequest.model_validate(request.payload)
    if review != agent_review_request(
        run.result.pause,
        amendable_fields=STAGE3_AMENDABLE_FIELDS,
        amend_consequence=AGENT_AMENDMENT,
    ):
        raise ObservationSourceError("The review differs from the recorded pause")
    return PauseSource(table, run)


class InvestigationHistory:
    """Read each table at most once within one immutable Journey prefix."""

    @classmethod
    def read(cls, events: Sequence[JourneyEvent], artifacts: ArtifactReader) -> Self:
        snapshot = tuple(events)
        try:
            attempts = project_agent_runs(snapshot)
        except AgentRecordError as exc:
            raise ObservationSourceError(f"Investigation history is incomplete. {exc}") from exc
        except ValueError as exc:
            raise ObservationSourceError(
                "Invalid agent activity or continuation in the investigation history"
            ) from exc
        return cls(snapshot, artifacts, attempts)

    def __init__(
        self,
        events: tuple[JourneyEvent, ...],
        artifacts: ArtifactReader,
        runs: Mapping[str, AgentRun],
    ) -> None:
        self.events = events
        self.by_id = MappingProxyType({e.event_id: e for e in events})
        self.positions = MappingProxyType({uid: i for i, uid in enumerate(self.by_id)})
        if len(self.by_id) != len(events):
            raise ObservationSourceError("Repeated investigation event identity")
        self.runs = runs
        self.artifacts = artifacts
        self._drafts: dict[str, dict[str, RecordedDraft]] = {}
        self._tables: dict[str, InvestigationTable] = {}
        self._pauses: dict[str, PauseSource] = {}
        self._reviews: dict[str, tuple[str, InvestigationTable] | None] = {}

    def evidence_before(self, cutoff: JourneyEvent) -> "InvestigationHistory":
        """Only a finished attempt can supply evidence at the time a draft was frozen."""
        if self.by_id.get(cutoff.event_id) != cutoff:
            raise ObservationSourceError("The cutoff is outside this Journey")
        end = self.positions[cutoff.event_id]
        prefix = self.events[:end]
        finished = {
            uid: run
            for uid, run in self.runs.items()
            if run.finish and self.positions[run.finish.event_id] < end
        }
        earlier = InvestigationHistory(prefix, self.artifacts, finished)
        earlier.reuse_checked_tables(
            {
                ref: table
                for ref, table in self.checked_tables().items()
                if ref.source_event_id in earlier.by_id
            }
        )
        return earlier

    def through(self, event_id: str) -> tuple[JourneyEvent, ...]:
        """The inclusive prefix for a recorded source. Never substitute the current head."""
        try:
            return self.events[: self.positions[event_id] + 1]
        except KeyError as exc:
            raise ObservationSourceError("Missing event at evidence cutoff") from exc

    def selection(self, state: RunMilestones, *, through: str | None = None) -> VerifiedSelection:
        """Bind every edit in the selected prefix to the table that the researcher reviewed."""
        prefix = self.events if through is None else self.through(through)
        return verify_inclusion_receipts(prefix, state, runs=self.runs, table_for=self.for_review)

    def latest_table(
        self, *, source: str, target_list_id: str, reference_genome: str, sample_id: str | None
    ) -> tuple[JourneyEvent, InvestigationTable, tuple[str, ...]] | None:
        """Use the latest observation from these inputs even if no agent finished a draft."""
        event = next(
            (e for e in reversed(self.events) if e.event_type == GVCF_OBSERVATION_TABLE_EVENT),
            None,
        )
        if event is None:
            return None
        receipt = observation_record(event)
        if receipt.source != source:
            return None
        table = self.table(event.event_id)
        if table.target_list_id != target_list_id or table.reference_genome != reference_genome:
            raise ObservationSourceError("The observation inputs disagree with the table")
        if not table.matches_sample(sample_id):
            raise ObservationSourceError("The file column does not identify the requested sample")
        return event, table, receipt.retry_decision_ids

    def table(self, event_id: str) -> InvestigationTable:
        if event_id in self._tables:
            return self._tables[event_id]
        source = self.by_id.get(event_id)
        if (
            source is None
            or source.event_type != GVCF_OBSERVATION_TABLE_EVENT
            or len(source.artifact_references) != 1
        ):
            raise ObservationSourceError("Missing unique observation table source")
        table = read_observations(source.artifact_references[0], self.artifacts, self.events)
        self._check_table(source, table)
        return table

    def _check_table(self, source: JourneyEvent, table: InvestigationTable) -> None:
        event_id = source.event_id
        payload = observation_record(source)
        (ref,) = source.artifact_references
        if (
            ref.source_event_id != event_id
            or not (table.run_id == source.journey_id == ref.journey_id)
            or payload.target_list_id != table.target_list_id
            or payload.reference_genome != table.reference_genome
            or payload.vcf_uri != table.vcf_uri
            or payload.total_targets != len(table.rows)
            or payload.summary != summarize_table(table)
        ):
            raise ObservationSourceError("Observation table does not match its source event")
        self._tables[event_id] = table

    def checked_tables(self) -> Mapping[ArtifactReference, InvestigationTable]:
        return {
            self.by_id[uid].artifact_references[0]: table for uid, table in self._tables.items()
        }

    def reuse_checked_tables(self, tables: Mapping[ArtifactReference, InvestigationTable]) -> None:
        """Share verified bytes within a read. Check each source again at this cutoff."""
        for ref, table in tables.items():
            source = self.by_id.get(ref.source_event_id)
            if (
                source is None
                or source.event_type != GVCF_OBSERVATION_TABLE_EVENT
                or source.artifact_references != (ref,)
            ):
                raise ObservationSourceError("Verified report table is outside this Journey")
            self._check_table(source, table)

    def verify_outcome(
        self, outcome: InvestigationOutcome, milestones: RunMilestones, table: InvestigationTable
    ) -> None:
        """Match the handoff to its saved draft and the action that released that draft."""
        event = self.by_id.get(milestones.investigation_outcome_event_id or "")
        if (
            event is None
            or event.event_type != INVESTIGATION_OUTCOME_RECORDED_EVENT
            or outcome != milestones.investigation_outcome
            or InvestigationOutcome.model_validate(event.payload) != outcome
        ):
            raise ObservationSourceError("Missing or changed investigation outcome")
        ref = outcome.findings.table_artifact_ref
        source = self.by_id.get(ref.source_event_id)
        if (
            source is None
            or source.event_type != GVCF_OBSERVATION_TABLE_EVENT
            or source.artifact_references != (ref,)
        ):
            raise ObservationSourceError("Missing investigation table source")
        if table != self.table(ref.source_event_id):
            raise ObservationSourceError("Investigation outcome uses a different observation table")
        drafts = self.drafts(outcome.target_list_id)
        if not drafts:
            raise ObservationSourceError("Missing investigation draft")
        uid = tuple(drafts)[-1]
        draft_event = self.by_id[uid]
        draft = drafts[uid].draft
        if (
            outcome.evidence_pointers != (EventPointer.at(source), EventPointer.at(draft_event))
            or draft.basis_digest != outcome.basis_digest
            or draft.findings != outcome.findings
            or draft.citations != outcome.citations
        ):
            raise ObservationSourceError("Investigation outcome differs from its draft")
        order = self.positions
        receipt = outcome.approval_receipt
        if draft.review:
            if (
                receipt is None
                or receipt not in milestones.reviews.receipts
                or event.parent_ids != (uid, receipt.decision_event_id)
                or self.by_id[receipt.request_event_id].parent_ids != (uid,)
                or self.for_review(receipt.request_event_id) is None
                or not order[uid]
                < order[receipt.request_event_id]
                < order[receipt.decision_event_id]
                < order[event.event_id]
            ):
                raise ObservationSourceError("Missing Gate 2 approval for this investigation draft")
        else:
            skip = recorded_gate2_skip(
                self.by_id.values(), uid, gate2_skip(draft.basis_digest, len(table.rows))
            )
            if (
                receipt is not None
                or skip is None
                or event.parent_ids != (skip.event_id,)
                or (milestones.run_request is not None and milestones.run_request.review_checkpoint)
                or not order[uid] < order[skip.event_id] < order[event.event_id]
            ):
                raise ObservationSourceError(
                    "Missing explicit Gate 2 skip for this investigation draft"
                )

    def _read_drafts(self, target_list_id: str) -> dict[str, RecordedDraft]:
        checked: dict[str, RecordedDraft] = {}
        for event in self.events:
            if event.event_type != INVESTIGATION_DRAFT_BUILT_EVENT:
                continue
            draft = InvestigationDraft.model_validate(event.payload)
            if draft.target_list_id != target_list_id:
                continue
            table = self._draft_table(event, draft)
            if draft.carried_from_draft_event_id is None:
                record = _original(
                    event,
                    draft,
                    self.positions,
                    self.runs,
                    table,
                    self.artifacts,
                )
            else:
                record = _carried(
                    event, draft, table, checked.get(draft.carried_from_draft_event_id)
                )
            checked[event.event_id] = record
        return checked

    def drafts(self, target_list_id: str) -> Mapping[str, RecordedDraft]:
        if target_list_id not in self._drafts:
            try:
                self._drafts[target_list_id] = self._read_drafts(target_list_id)
            except ObservationSourceError:
                raise
            except (KeyError, ValueError) as exc:
                raise ObservationSourceError("Invalid investigation receipt") from exc
        return self._drafts[target_list_id]

    def _draft_table(self, event: JourneyEvent, draft: InvestigationDraft) -> InvestigationTable:
        """Validate the table and question once for every reader of the recorded draft."""
        table = self.table(draft.table_event_id)
        source = self.by_id[draft.table_event_id]
        receipt = observation_record(source)
        if (
            draft.inputs_digest
            != grouping_inputs(table, receipt.source, draft.inputs_digest["feedback"])
            or self.positions[source.event_id] >= self.positions[event.event_id]
            or source.artifact_references != (draft.findings.table_artifact_ref,)
            or table.run_id != event.journey_id
            or table.target_list_id != draft.target_list_id
            or table.reference_genome != draft.reference_genome
            or [(r.key, r.target_ids) for r in draft.findings.results]
            != [(r.key, r.target_ids) for r in investigation_results(table)]
            or draft.findings.sections != finding_sections(table, draft.findings.flagged)
            or sorted(draft.findings.accounted_ids()) != sorted(table.by_id)
            or investigation_basis_digest(
                table.run_id, table.target_list_id, table.reference_genome, draft.findings
            )
            != draft.basis_digest
        ):
            raise ObservationSourceError("Draft and table disagree")
        if draft.review:
            question = Gate2Subject.model_validate(draft.review.subject)
            if (
                question.table_event_id != source.event_id
                or question.items != review_items(table)
                or question.agent_rerun != draft.agent_rerun
                or question.historical_draft_event_id != draft.findings.historical_draft_event_id
                or question.table_summary != receipt.summary
                or question.findings != draft.findings.results
                or question.comparisons
                != review_comparisons(table, draft.findings.summary, recorded=question.comparisons)
                or question.investigation_summary != draft.findings.summary
                or question.flagged_targets != tuple(sorted(draft.findings.flagged))
            ):
                raise ObservationSourceError(
                    "Investigation review shows different items or evidence"
                )
        return table

    def pause(self, request: JourneyEvent) -> PauseSource:
        if request.event_id not in self._pauses:
            self._pauses[request.event_id] = pause_source(self.by_id, request, self.runs)
        return self._pauses[request.event_id]

    def for_review(self, request_id: str) -> tuple[str, InvestigationTable] | None:
        event = original_review(self.by_id, request_id)
        if event.event_id not in self._reviews:
            self._reviews[event.event_id] = self._review_source(event)
        return self._reviews[event.event_id]

    def _review_source(self, event: JourneyEvent) -> tuple[str, InvestigationTable] | None:
        review = ReviewRequest.model_validate(event.payload)
        if review.kind == "fault":
            return None
        if review.kind == "gate2":
            parent = _parent(event, self.by_id, INVESTIGATION_DRAFT_BUILT_EVENT)
            draft = InvestigationDraft.model_validate(parent.payload)
            if draft.review != review:
                raise ObservationSourceError("Gate 2 request differs from the saved question")
            record = self.drafts(draft.target_list_id)[parent.event_id]
            return draft.table_event_id, record.table
        if review.kind == "agent_work":
            table = self.pause(event).table
            return table.event_id, self.table(table.event_id)
        raise ObservationSourceError("Amendment has no matching review or agent pause")
