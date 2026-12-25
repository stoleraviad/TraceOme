"""Apply research decisions, record verified observations and present Gate 2."""

import uuid
from collections.abc import Mapping, Sequence

from traceome.agents.outcomes import AgentCompleted, Continuation
from traceome.domain.agent_records import tool_calls_of
from traceome.domain.brief import BriefItem
from traceome.domain.contracts import (
    canonical_json_digest,
    changed_inputs,
)
from traceome.domain.events import EventPointer, JourneyEvent
from traceome.domain.faults import Fault, ProviderError
from traceome.domain.grounding import Cited
from traceome.domain.handoffs import (
    InvestigationOutcome,
    StageCompleted,
    StageOutcome,
    StagePausedForReview,
    StageStopped,
    TargetList,
    VerifiedExecutionOutputs,
)
from traceome.domain.observations import (
    GVCF_OBSERVATION_TABLE_EVENT,
    INVESTIGATION_DRAFT_BUILT_EVENT,
    GvcfObservationTablePayload,
    InvestigationFindings,
    InvestigationTable,
    ObservedTargetRow,
    summarize_table,
)
from traceome.domain.ports import JourneyStore
from traceome.domain.provenance import (
    AgentNote,
)
from traceome.domain.review import ReviewReceipt, standing_approval
from traceome.domain.review_subjects import (
    AmbiguousRowItem,
    Gate2Subject,
    ReviewInitiator,
    UnverifiedGroupItem,
    UnverifiedTargetItem,
)
from traceome.domain.steering import ItemConsultation, ItemQuestion
from traceome.engine.review import ReviewEngine, new_review_request
from traceome.workflows.agent_loop import (
    AgentReviewPolicy,
    BriefContext,
    pending_continuation,
    run_stage_agent,
    work_checkpoint,
)
from traceome.workflows.amendments import AmendmentInvalid, Gate2Amendment
from traceome.workflows.briefing import MAX_ITEMS
from traceome.workflows.coordinator import InvestigationStageRunner
from traceome.workflows.evidence import (
    GATE2_NOT_REQUIRED_EVENT,
    REPLY_MODE,
    ROW_INPUT,
    STATEMENT_FORMAT,
    InvestigationDraft,
    InvestigationSummaryOutput,
    ObservationSourceError,
    gate2_skip,
    grouping_inputs,
    investigation_basis_digest,
    investigation_findings,
    recorded_gate2_skip,
    review_comparisons,
    review_notes,
)
from traceome.workflows.evidence.receipts import (
    InvestigationHistory,
    RecordedDraft,
    observation_source,
    verify_saved_replies,
)
from traceome.workflows.fault_review import (
    FaultOptions,
    open_amendment_validation_review,
    route_stage_fault,
)
from traceome.workflows.investigation.agents import (
    InvestigationAgentDeps,
    build_investigation_agent,
    build_investigation_prompt,
    investigation_task,
    restore_investigation_deps,
)
from traceome.workflows.investigation.models import InvestigationDeps
from traceome.workflows.investigation.table_build import (
    RecordedObservations,
    ReviewedTargets,
    record_table,
    review_targets,
)
from traceome.workflows.milestones import (
    INVESTIGATION_OUTCOME_RECORDED_EVENT,
    RunMilestones,
    project_milestones,
)
from traceome.workflows.policies import InvestigationPolicy
from traceome.workflows.selection import (
    AGENT_AMENDMENT,
    STAGE3_AMENDABLE_FIELDS,
    review_items,
)

INVESTIGATION_FAULT_OPTIONS = FaultOptions(
    change="amend",
    change_consequence=(
        "Supply updated targets or GQ/DP thresholds and re-query the existing gVCF."
    ),
    retry_consequence="Retry Stage 3 investigation.",
    amendable_fields=STAGE3_AMENDABLE_FIELDS,
)


def _draft_stale_reason(
    previous: RecordedDraft | None,
    inputs: Mapping[str, str],
    feedback: str | None,
    table: InvestigationTable,
) -> str | None:
    """Why the previous draft's grouping no longer holds (``None``: none yet, or carried)."""
    if previous is None:
        return None
    changed = changed_inputs(previous.draft.inputs_digest, inputs)
    label_of = {row.claim_id: row.label for row in table.rows}
    rows = [
        label_of.get(claim_id, claim_id)
        for name in changed
        if name.startswith(ROW_INPUT) and (claim_id := name.removeprefix(ROW_INPUT))
    ]
    reasons = [f"row status changed or added: {', '.join(rows)}"] if rows else []
    if "feedback" in changed:
        reasons.append(feedback or "review feedback changed")
    return "; ".join(reasons) or None


def _unverified_groups(rows: Sequence[ObservedTargetRow]) -> tuple[UnverifiedGroupItem, ...]:
    groups: dict[tuple[str, tuple[str, ...]], list[ObservedTargetRow]] = {}
    for row in rows:
        groups.setdefault((row.verdict, row.differences), []).append(row)
    return tuple(
        UnverifiedGroupItem.model_validate(
            {
                "verdict": verdict,
                "differences": codes,
                "targets": tuple(
                    UnverifiedTargetItem(
                        target_id=r.target_id,
                        label=r.label,
                        stated_assembly=r.stated_assembly,
                        note=r.translation_note or r.resolution_note,
                    )
                    for r in members
                ),
            }
        )
        for (verdict, codes), members in sorted(groups.items())
    )


def _ambiguous_rows(rows: Sequence[ObservedTargetRow]) -> tuple[AmbiguousRowItem, ...]:
    return tuple(
        AmbiguousRowItem.model_validate(row, from_attributes=True)
        for row in rows
        if row.key == "ambiguous_finding"
    )


def _collect_citations(table: InvestigationTable) -> tuple[Cited, ...]:
    collected: list[Cited] = []
    for row in table.rows:
        collected.extend(row.citations)
    return tuple(collected)


def _draft_from_grouping(
    table: InvestigationTable,
    findings: InvestigationFindings,
    milestones: RunMilestones,
    *,
    policy: InvestigationPolicy,
    agent_run_event_id: str,
    draft_inputs: dict[str, str],
    review_reason: AgentNote | None = None,
    responses: tuple[ItemConsultation, ...] = (),
    earlier_questions: int = 0,
    carried_from: RecordedDraft | None = None,
    stale_reason: str | None = None,
) -> InvestigationDraft:
    """Build the Gate 2 question and the draft it commits to in one operation."""
    earlier_request = carried_from.draft.agent_request_event_id if carried_from else None
    agent_request = agent_run_event_id if review_reason else earlier_request
    rerun_agent = carried_from is None
    flagged = findings.flagged
    citations = _collect_citations(table)
    basis_digest = investigation_basis_digest(
        table.run_id, table.target_list_id, table.reference_genome, findings
    )
    anomaly_ids = [r.target_id for r in table.rows if r.key == "different_allele_or_anomaly"]
    ambiguous_ids = [r.target_id for r in table.rows if r.key == "ambiguous_finding"]
    no_coverage_ids = [r.target_id for r in table.rows if r.key == "no_coverage"]
    unverified = [r for r in table.rows if r.verdict != "verified"]
    trigger_ids = [r.target_id for r in table.rows if r.key in policy.gate2_trigger_keys]
    flagged_share = len(flagged) / len(table.rows) if table.rows else 0.0
    exceeded_share = policy.exception_share is not None and flagged_share > policy.exception_share
    checkpoint = milestones.run_request.review_checkpoint if milestones.run_request else None
    policy_reasons: list[str] = []
    if policy.require_gate2:
        policy_reasons.append("Review required for every investigation")
    if trigger_ids:
        policy_reasons.append("One or more findings require review")
    if exceeded_share:
        policy_reasons.append("Flagged share exceeds the review threshold")
    initiators: list[ReviewInitiator] = []
    if checkpoint or responses or earlier_questions:
        initiators.append("researcher")
    if flagged or agent_request:
        initiators.append("agent")
    if policy_reasons:
        initiators.append("policy")

    gate2 = None
    if initiators:
        verdict_counts = ", ".join(
            f"{sum(1 for r in unverified if r.verdict == v)} {v}"
            for v in ("stated", "conflicted", "unresolvable")
        )
        reason = (
            f"Stage 3 Gate 2 review: {len(flagged)} flagged, "
            f"{len(unverified)} unverified ({verdict_counts}), {len(anomaly_ids)} allele "
            f"anomaly, {len(ambiguous_ids)} ambiguous finding, {len(no_coverage_ids)} "
            f"without a usable call out of {len(table.rows)} target(s)"
            + (". The investigation agent asked for review." if review_reason else ".")
            + (
                " Astra's earlier request for review remains open. Check the revised findings."
                if earlier_request
                else ""
            )
            + (" You requested a checkpoint before reporting." if checkpoint else "")
            + (f" You asked about {len(responses)} item(s)." if responses else "")
            + (" Previous item questions still await your review." if earlier_questions else "")
        )
        gate2 = new_review_request(
            request_id=str(uuid.uuid4()),
            kind="gate2",
            stage="investigation",
            reason=reason,
            basis_digest=basis_digest,
            actions={
                "approve": (
                    "stage",
                    "Accept investigation observations (carrying any flagged/unresolved items "
                    "transparently) and proceed to Stage 4 Reporting.",
                ),
                "amend": (
                    "stage",
                    "React in bulk (drop_all_unresolved, retry_targets=True) or per-item "
                    "(reconsider, drop_targets, replace_targets, target_hints, minimum_depth/GQ) on the "
                    "existing gVCF ($0 GPU). DP/GQ changes reclassify stored rows in memory; only "
                    "new or retried targets are looked up again.",
                ),
                "abort": ("stop", "Stop run cleanly."),
            },
            amendable_fields=STAGE3_AMENDABLE_FIELDS,
            subject=Gate2Subject(
                basis_digest=basis_digest,
                table_event_id=findings.table_artifact_ref.source_event_id,
                items=review_items(table),
                consultations=tuple(responses),
                earlier_questions=earlier_questions,
                review_checkpoint=checkpoint,
                checkpoint_event_id=milestones.run_request_event_id if checkpoint else None,
                initiators=tuple(initiators),
                agent_request_event_id=agent_request,
                policy_reasons=tuple(policy_reasons),
                flagged_count=len(flagged),
                flagged_targets=tuple(sorted(flagged)),
                historical_draft_event_id=findings.historical_draft_event_id,
                allele_anomaly_targets=tuple(anomaly_ids),
                ambiguous_finding_targets=tuple(ambiguous_ids),
                ambiguous_finding_rows=_ambiguous_rows(table.rows),
                no_coverage_targets=tuple(no_coverage_ids),
                unverified_groups=_unverified_groups(unverified),
                gate2_trigger_targets=tuple(trigger_ids),
                table_summary=summarize_table(table),
                findings=findings.results,
                comparisons=review_comparisons(table, findings.summary),
                investigation_summary=findings.summary,
                agent_rerun=rerun_agent,
            ),
            agent_notes=review_notes(review_reason, flagged),
        )

    return InvestigationDraft(
        table_event_id=findings.table_artifact_ref.source_event_id,
        target_list_id=table.target_list_id,
        reference_genome=table.reference_genome,
        basis_digest=basis_digest,
        findings=findings,
        citations=citations,
        flagged_count=len(flagged),
        agent_rerun=rerun_agent,
        agent_run_event_id=agent_run_event_id,
        carried_from_draft_event_id=carried_from.event.event_id if carried_from else None,
        inputs_digest=draft_inputs,
        stale_reason=stale_reason,
        review=gate2,
    )


def _deliver_draft(
    journey: JourneyStore,
    milestones: RunMilestones,
    *,
    table_event: JourneyEvent,
    draft_event: JourneyEvent,
    draft: InvestigationDraft,
    run_id: str,
    approval: ReviewReceipt | None,
) -> StageOutcome[InvestigationOutcome]:
    """Finish exactly the outstanding action of the saved draft, including an explicit skip."""
    if (
        table_event.event_id != draft.table_event_id
        or table_event.event_type != GVCF_OBSERVATION_TABLE_EVENT
        or table_event.artifact_references != (draft.findings.table_artifact_ref,)
        or table_event.event_id not in draft_event.parent_ids
        or investigation_basis_digest(
            run_id, draft.target_list_id, draft.reference_genome, draft.findings
        )
        != draft.basis_digest
    ):
        raise ValueError("The investigation draft no longer matches its source table")
    question = draft.review
    if approval is not None:
        if (
            question is None
            or question.request_id != approval.decision.request_id
            or milestones.reviews.request_for(approval.request_event_id) != question
        ):
            raise ValueError("Gate 2 approval belongs to a different draft")
        parents: tuple[str, ...] = (draft_event.event_id, approval.decision_event_id)
    elif question is not None:
        ReviewEngine(journey).ensure_review(question, parent_ids=(draft_event.event_id,))
        return StagePausedForReview(review_request=question)
    else:
        targets = GvcfObservationTablePayload.model_validate(table_event.payload).total_targets
        reason = gate2_skip(draft.basis_digest, targets)
        skip = recorded_gate2_skip(journey.events(), draft_event.event_id, reason)
        if skip is None:
            skip = journey.append(
                GATE2_NOT_REQUIRED_EVENT,
                reason.model_dump(mode="json"),
                parent_ids=(draft_event.event_id,),
            )
        parents = (skip.event_id,)
    prior = milestones.investigation_outcome
    outcome = InvestigationOutcome(
        run_id=run_id,
        target_list_id=draft.target_list_id,
        reference_genome=draft.reference_genome,
        findings=draft.findings,
        citations=draft.citations,
        evidence_pointers=(EventPointer.at(table_event), EventPointer.at(draft_event)),
        basis_digest=draft.basis_digest,
        approval_receipt=approval,
        supersedes_event_id=milestones.investigation_outcome_event_id,
    )
    if prior is not None and prior.evidence_pointers == outcome.evidence_pointers:
        if prior != outcome.validated_copy(
            update={"supersedes_event_id": prior.supersedes_event_id}
        ):
            raise ValueError("Stored investigation disagrees with its draft")
        return StageCompleted(handoff=prior)
    journey.append(
        INVESTIGATION_OUTCOME_RECORDED_EVENT, outcome.model_dump(mode="json"), parent_ids=parents
    )
    return StageCompleted(handoff=outcome)


async def run_investigation(
    outputs: VerifiedExecutionOutputs,
    target_list: TargetList,
    journey: JourneyStore,
    deps: InvestigationDeps,
) -> StageOutcome[InvestigationOutcome]:
    """Execute Stage 3 (Investigation) over verified gVCF outputs and ``TargetList``."""
    try:
        return await _Investigation(outputs, target_list, journey, deps).run()
    except ObservationSourceError as exc:
        return StageStopped(
            fault=Fault(
                stage="investigation",
                step="review_source",
                fault_class="invariant",
                original_class="invariant",
                route="stop",
                detail=str(exc),
                invariant_id="ADR-0005",
            )
        )


class _Investigation:
    """One incoming Journey revision for review recovery, amendments and agent work."""

    def __init__(
        self,
        outputs: VerifiedExecutionOutputs,
        target_list: TargetList,
        journey: JourneyStore,
        deps: InvestigationDeps,
    ) -> None:
        events = journey.events()
        milestones = project_milestones(events)
        if outputs != milestones.verified_outputs:
            raise ObservationSourceError("Investigation received different execution outputs")
        history = InvestigationHistory.read(events, deps.artifacts)
        if milestones.approved_plan or milestones.execution_proposal_event_id:
            if target_list != milestones.target_list:
                raise ObservationSourceError("Investigation received a different selection")
            history.selection(milestones)

        self.journey, self.deps = journey, deps
        self.outputs, self.targets = outputs, target_list
        self.state, self.history = milestones, history
        self.source = observation_source(milestones, outputs, target_list)
        self.receipts = milestones.reviews.receipts_for_stage("investigation")
        self.drafts = tuple(history.drafts(target_list.target_list_id).values())
        offset = history.positions[self.drafts[-1].event.event_id] + 1 if self.drafts else 0
        self.after = events[offset:]
        self.after_ids = {event.event_id for event in self.after}

    def _resume(self) -> StageOutcome[InvestigationOutcome] | None:
        """Deliver an unchanged draft or its exact approval after interruption."""
        pending = self.state.reviews.pending_for_stage("investigation")
        if pending:
            return StagePausedForReview(review_request=pending[0].request)
        if not self.drafts or any(e.event_type == GVCF_OBSERVATION_TABLE_EVENT for e in self.after):
            return None
        latest = self.drafts[-1]
        draft = latest.draft
        if draft.inputs_digest["source"] != self.source:
            return None
        approval = standing_approval(
            self.receipts, since_event_ids=self.after_ids, basis_digest=draft.basis_digest
        )
        if any(
            r.decision_event_id in self.after_ids and r.decision.action != "retry"
            for r in self.receipts
            if r != approval
        ):
            return None
        if approval:
            answered = self.history.by_id[approval.request_event_id]
            if (
                answered.parent_ids != (latest.event.event_id,)
                or self.history.for_review(answered.event_id) is None
            ):
                raise ObservationSourceError("Approval belongs to a different investigation")
        return _deliver_draft(
            self.journey,
            self.state,
            table_event=self.history.by_id[draft.table_event_id],
            draft_event=latest.event,
            draft=draft,
            run_id=self.outputs.run_id,
            approval=approval,
        )

    async def run(self) -> StageOutcome[InvestigationOutcome]:
        resumed = self._resume()
        if resumed is not None:
            return resumed
        journey, deps, outputs = self.journey, self.deps, self.outputs
        plan = self.state.approved_plan
        try:
            selection = review_targets(
                self.receipts,
                since_draft=self.after_ids,
                history=self.history,
                base_targets=self.targets.targets,
                approved_at=plan.approval_receipt.decision_event_id if plan else None,
                reference_genome=outputs.reference_genome,
                policy=deps.policy,
            )
        except AmendmentInvalid as exc:
            return open_amendment_validation_review(
                journey=journey,
                stage="investigation",
                model=Gate2Amendment,
                error=exc,
                parent_ids=(self.receipts[-1].decision_event_id,),
                amend_consequence=(
                    "Supply corrected Stage 3 amendment values and re-query the existing gVCF."
                ),
            )

        try:
            recorded_table = record_table(
                selection,
                outputs,
                self.history,
                journey,
                deps,
                target_list_id=self.targets.target_list_id,
                sample_id=self.state.run_request.sample_id if self.state.run_request else None,
                source=self.source,
            )
        except ProviderError as exc:
            head = journey.head()
            return route_stage_fault(
                journey,
                INVESTIGATION_FAULT_OPTIONS,
                stage="investigation",
                step="gvcf_observation",
                fault_class=exc.fault_class,
                reason=f"Stage 3 gvcf_observation requires researcher input: {exc.detail}",
                detail=exc.detail,
                parent_ids=(head.event_id,) if head else (),
            )
        if recorded_table is None:
            return StageStopped(
                fault=Fault(
                    stage="investigation",
                    step="locate_gvcf",
                    fault_class="invariant",
                    original_class="invariant",
                    route="stop",
                    detail="VerifiedExecutionOutputs contains no gVCF/VCF artifact to investigate",
                    invariant_id="ADR-0029",
                )
            )

        draft = await self._draft(recorded_table, selection)
        if not isinstance(draft, InvestigationDraft):
            return draft
        draft_event = journey.append(
            INVESTIGATION_DRAFT_BUILT_EVENT,
            draft.model_dump(mode="json"),
            parent_ids=(
                draft.table_event_id,
                draft.carried_from_draft_event_id or draft.agent_run_event_id,
            ),
        )
        return _deliver_draft(
            journey,
            self.state,
            table_event=recorded_table.event,
            draft_event=draft_event,
            draft=draft,
            run_id=outputs.run_id,
            approval=None,
        )

    def _reuse(
        self,
        table: InvestigationTable,
        inputs: Mapping[str, str],
        feedback: str | None,
    ) -> tuple[RecordedDraft | None, str | None]:
        """Prefer the latest surviving grouping. A reversion may match an earlier draft."""
        candidates = (
            record
            for record in reversed(self.drafts)
            if record.draft.inputs_digest["source"] == self.source
            and record.draft.reference_genome == table.reference_genome
        )
        latest = next(candidates, None)
        reason = _draft_stale_reason(latest, inputs, feedback, table)
        if reason is None:
            return latest, None
        return next((r for r in candidates if r.draft.inputs_digest == inputs), None), reason

    async def _draft(
        self, recorded: RecordedObservations, selection: ReviewedTargets
    ) -> InvestigationDraft | StageStopped | StagePausedForReview:
        table = recorded.table
        table_ref = recorded.event.artifact_references[0]
        draft_inputs = grouping_inputs(
            table, self.source, canonical_json_digest(list(selection.feedback))
        )
        carry_from, stale_reason = self._reuse(table, draft_inputs, selection.last_feedback)
        history, deps = self.history, self.deps
        continuation = pending_continuation(
            history.events, "investigation_agent", reviews=self.state.reviews
        )
        questions, earlier_questions = selection.questions.bind(table)
        if continuation is not None or questions:
            carry_from = None
        responses: tuple[ItemConsultation, ...] = ()
        review_reason = None
        if carry_from is None:
            agent_deps = InvestigationAgentDeps(
                table=table,
                question_ids=tuple(q.target_id for q in questions),
                read_window=recorded.read_window,
                variants=deps.variants,
                papers=deps.papers,
                policy=deps.policy,
            )
            agent_outcome = await self._request_grouping(
                recorded, agent_deps, draft_inputs, questions, selection.notes, continuation
            )
            if not isinstance(agent_outcome, AgentCompleted):
                return agent_outcome
            agent_run_event_id = agent_outcome.run_event_id
            if saved := history.runs.get(agent_run_event_id):
                if questions:
                    verify_saved_replies(
                        [history.runs[uid] for uid in saved.chain], table, deps.artifacts
                    )
                restore_investigation_deps(
                    agent_deps, tool_calls_of(history.runs, saved.chain), deps.artifacts
                )
            statements = agent_deps.accepted(agent_outcome)
            findings = investigation_findings(
                table,
                table_ref,
                summary=statements.summary.note("investigation_agent", agent_run_event_id),
                flags={
                    tid: reason.note("investigation_agent", agent_run_event_id)
                    for tid, reason in statements.flags.items()
                },
                inspections=agent_deps.deep_dive_notes,
                unreported=selection.removed.values(),
            )
            review_reason = statements.review_reason(agent_run_event_id)
            responses = statements.consultations(questions, agent_run_event_id)
        else:
            findings = carry_from.carry(table, table_ref, selection.removed.values())
            agent_run_event_id = carry_from.draft.agent_run_event_id

        return _draft_from_grouping(
            table,
            findings,
            self.state,
            policy=deps.policy,
            agent_run_event_id=agent_run_event_id,
            draft_inputs=draft_inputs,
            review_reason=review_reason,
            responses=responses,
            earlier_questions=earlier_questions,
            carried_from=carry_from,
            stale_reason=stale_reason,
        )

    async def _request_grouping(
        self,
        recorded: RecordedObservations,
        agent_deps: InvestigationAgentDeps,
        draft_inputs: Mapping[str, str],
        questions: tuple[ItemQuestion, ...],
        notes: str,
        continuation: Continuation | None,
    ) -> AgentCompleted[InvestigationSummaryOutput] | StagePausedForReview | StageStopped:
        table, table_event = recorded.table, recorded.event
        table_ref = table_event.artifact_references[0]
        history, milestones, deps = self.history, self.state, self.deps
        sources = {
            "source": self.source,
            "table_event_id": table_event.event_id,
            "table": table_ref.artifact_id,
            "inputs": canonical_json_digest(draft_inputs),
            "statements": STATEMENT_FORMAT,
        }
        if questions:
            sources["reply_mode"] = REPLY_MODE
        prompt = build_investigation_prompt(
            table=table, amendment_notes=notes, has_questions=bool(questions)
        )

        if continuation is not None:
            chain = history.runs[continuation.paused_run_event_id].chain
            restore_investigation_deps(
                agent_deps, tool_calls_of(history.runs, chain), deps.artifacts
            )

        focused = {q.claim_id for q in questions}
        preview = (
            sorted(table.rows, key=lambda r: r.claim_id not in focused) if focused else table.rows
        )
        return await run_stage_agent(
            build_investigation_agent(has_questions=bool(questions)),
            brief_context=BriefContext(
                questions=questions,
                item_count=len(table.rows),
                sources=(
                    milestones.approved_plan_event_id,
                    milestones.target_list_event_id,
                    milestones.verified_outputs_event_id,
                    table_event.event_id,
                ),
                items=tuple(
                    BriefItem(
                        label=r.label,
                        claim_id=r.claim_id,
                        target_id=r.target_id,
                        verdict=r.verdict,
                        status=r.status,
                    )
                    for r in preview[:MAX_ITEMS]
                ),
            ),
            checkpoint=work_checkpoint(
                milestones.reviews, sources, capture=agent_deps.capture_statements
            ),
            prompt=prompt,
            user_prompt=investigation_task(table),
            deps=agent_deps,
            journey=self.journey,
            stage="investigation",
            model=deps.model,
            parent_ids=(table_event.event_id,),
            continuation=continuation,
            artifacts=deps.artifacts,
            review_policy=AgentReviewPolicy(
                amendable_fields=STAGE3_AMENDABLE_FIELDS,
                amend_consequence=AGENT_AMENDMENT,
            ),
        )


def make_investigation_runner(deps: InvestigationDeps) -> InvestigationStageRunner:
    """Bind ``deps`` into a narrow ``InvestigationStageRunner`` callable for ``Coordinator``."""

    async def _runner(
        outputs: VerifiedExecutionOutputs,
        target_list: TargetList,
        journey: JourneyStore,
    ) -> StageOutcome[InvestigationOutcome]:
        return await run_investigation(outputs, target_list, journey, deps)

    return _runner
