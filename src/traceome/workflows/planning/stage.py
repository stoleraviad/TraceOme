"""Apply planning decisions, recover prior work and present the proposal for review."""

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import JsonValue

from traceome.agents.outcomes import AgentCompleted, Continuation
from traceome.domain.agent_records import project_agent_runs
from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import JourneyEvent
from traceome.domain.faults import Fault, FaultClass, ProviderError
from traceome.domain.handoffs import (
    RunRequest,
    StageCompleted,
    StageOutcome,
    StagePausedForReview,
    StageStopped,
    TargetList,
)
from traceome.domain.ports import JourneyStore
from traceome.domain.proposal import (
    CompiledProposal,
    InputsInspected,
    PaperTargetsFact,
)
from traceome.domain.reference import AssemblySummary, PendingReference, ReferenceChoice
from traceome.domain.review import standing_approval
from traceome.domain.review_subjects import FaultSubject
from traceome.engine.review import ReviewEngine
from traceome.workflows.agent_loop import (
    AgentReviewPolicy,
    BriefContext,
    pending_continuation,
    run_stage_agent,
    work_checkpoint,
)
from traceome.workflows.amendments import (
    Gate1Amendment,
    amendable_fields,
)
from traceome.workflows.coordinator import PlanningHandoff, PlanningStageRunner
from traceome.workflows.fault_review import (
    FaultOptions,
    open_amendment_validation_review,
    route_stage_fault,
)
from traceome.workflows.milestones import (
    EXECUTION_PLAN_APPROVED_EVENT,
    EXECUTION_PROPOSAL_COMPILED_EVENT,
    PAPER_TARGETS_EXTRACTED_EVENT,
    TARGET_LIST_PUBLISHED_EVENT,
    project_milestones,
)
from traceome.workflows.papers import (
    PAPER_TEXT_EXTRACTED_EVENT,
    PaperDocumentRecord,
    PaperTextExtractedPayload,
    read_extraction,
    record_extraction,
)
from traceome.workflows.planning.agents import (
    PaperReaderDeps,
    ReferencePlannerDeps,
    build_paper_reader_agent,
    build_paper_reader_prompt,
    build_reference_planner_agent,
    build_reference_planner_prompt,
)
from traceome.workflows.planning.decisions import PlanningInputs, planning_inputs, stale_reason
from traceome.workflows.planning.estimator import (
    compile_execution_proposal,
    estimate_parameters,
    pull_rates,
)
from traceome.workflows.planning.models import PaperRead, PlanningDeps
from traceome.workflows.planning.paper_intake import PaperIntakeError, extract_paper_text
from traceome.workflows.planning.reference import RecordedReference
from traceome.workflows.planning.reuse import execution_offer, source_withdrawn
from traceome.workflows.selection import (
    approved_handoff,
    effective_targets,
    planning_readings,
    reviewed_selection,
)

INPUTS_INSPECTED_EVENT = "InputsInspected"

PLANNING_AMENDABLE_FIELDS: tuple[str, ...] = amendable_fields(Gate1Amendment)
_AGENT_AMEND_CONSEQUENCE = "Provide clarifying guidance or reference/target/paper overrides."
_AMEND_VALIDATION_CONSEQUENCE = (
    "Supply corrected Gate 1 amendment values (reference_genome, targets, execution_choices, "
    "paper_artifacts — pass [] to proceed without optional papers) and re-verify."
)

PLANNING_FAULT_OPTIONS = FaultOptions(
    change="amend",
    change_consequence=_AMEND_VALIDATION_CONSEQUENCE,
    retry_consequence="Retry Stage 1 planning.",
    amendable_fields=PLANNING_AMENDABLE_FIELDS,
)

_CITATION_RE = re.compile(r"\b(?:PMC[0-9]{4,}|10\.\d{4,9}/[^\s,;]+)\b", re.IGNORECASE)


def _has_paper_citation(research_question: str, hints: Sequence[str]) -> bool:
    if _CITATION_RE.search(research_question):
        return True
    return any(_CITATION_RE.search(h) for h in hints)


def _route_intake_error(
    *,
    journey: JourneyStore,
    step: str,
    fault_class: FaultClass,
    detail: str,
    parent_ids: Sequence[str],
) -> StagePausedForReview | StageStopped:
    return route_stage_fault(
        journey,
        PLANNING_FAULT_OPTIONS,
        stage="planning",
        step=step,
        fault_class=fault_class,
        reason=f"Stage 1 {step} requires researcher input: {detail}",
        detail=detail,
        parent_ids=parent_ids,
    )


def _reuse_lookup_fault(
    journey: JourneyStore, exc: ProviderError, *, parent_ids: Sequence[str]
) -> StagePausedForReview | StageStopped:
    fault_class = exc.fault_class
    return _route_intake_error(
        journey=journey,
        step="stage2_reuse_lookup",
        fault_class=fault_class,
        detail=str(exc),
        parent_ids=parent_ids,
    )


def _prior_paper_extractions(
    events: Sequence[JourneyEvent],
    inspection: str,
    continuation: Continuation | None,
) -> tuple[dict[int, JourneyEvent], list[JourneyEvent]]:
    """Recover papers in the reader's original index order, scoped to its own attempts."""
    by_id = {e.event_id: e for e in events}
    attempts: set[str] = set()
    ends: set[str] = set()
    if continuation:
        runs = project_agent_runs(events)
        chain = runs[continuation.paused_run_event_id].chain
        attempts = set(chain)
        ends = {end.event_id for uid in chain if (end := runs[uid].finish)}
        (parent,) = runs[chain[0]].start.parent_ids
        source = by_id[parent]
        if source.event_type == PAPER_TEXT_EXTRACTED_EVENT:
            original = PaperTextExtractedPayload.from_event(source).inspection
            if original is None:
                raise ValueError("Missing original paper inspection")
            inspection = original
        else:
            inspection = parent
    attached: dict[int, JourneyEvent] = {}
    fetched: list[JourneyEvent] = []
    active = False
    for event in events:
        if event.event_id in attempts:
            active = True
        if event.event_id in ends:
            active = False
        if event.event_type != PAPER_TEXT_EXTRACTED_EVENT:
            continue
        paper = PaperTextExtractedPayload.from_event(event)
        if paper.inspection == inspection:
            if paper.paper_index in attached:
                raise ValueError("Repeated attached paper index")
            attached[paper.paper_index] = event
        elif active and paper.pmcid:
            if paper.paper_index != len(attached) + len(fetched):
                raise ValueError("Missing or out-of-order paper in continued work")
            fetched.append(event)
    return attached, fetched


def _invalid_input(step: str, detail: str) -> StageStopped:
    return StageStopped(
        fault=Fault(
            stage="planning",
            step=step,
            fault_class="invariant",
            original_class="invariant",
            route="stop",
            detail=detail,
            invariant_id="planning-inputs",
        )
    )


class _Planning:
    """One stage invocation. Make every reuse decision against the same incoming Journey."""

    def __init__(self, request: RunRequest, journey: JourneyStore, deps: PlanningDeps) -> None:
        self.request = request
        self.journey = journey
        self.deps = deps
        self.events = journey.events()
        self.positions = {ev.event_id: idx for idx, ev in enumerate(self.events)}
        self.state = project_milestones(self.events)
        self.receipts = self.state.reviews.receipts_for_stage("planning")
        self.latest = self.receipts[-1] if self.receipts else None
        self.request_digest = canonical_json_digest(request.model_dump(mode="json"))
        self.total_fastq_bytes = sum(fq.byte_count for fq in request.fastq_inputs)
        self.proposal_event = self.recorded(self.state.execution_proposal_event_id)
        self.previous = (
            CompiledProposal.model_validate(self.proposal_event.payload)
            if self.proposal_event
            else None
        )
        self.replanned: list[str] = []

    def recorded(self, uid: str | None) -> JourneyEvent | None:
        return self.events[self.positions[uid]] if uid else None

    def ask(self, proposal: CompiledProposal, event: JourneyEvent) -> StagePausedForReview:
        ReviewEngine(self.journey).ensure_review(
            proposal.review_request, parent_ids=(event.event_id,)
        )
        return StagePausedForReview(review_request=proposal.review_request)

    def resume(self) -> StageOutcome[PlanningHandoff] | Literal["source_withdrawn"] | None:
        """Recover an interrupted review or publish both records bound to the current approval."""
        compiled, source, milestones = self.previous, self.proposal_event, self.state
        if compiled is None or source is None:
            return None
        if not any(
            r.request.request_id == compiled.review_request.request_id
            for r in milestones.reviews.requests
        ):
            return self.ask(compiled, source)
        event_id = source.event_id
        post_compile_ids = {ev.event_id for ev in self.events[self.positions[event_id] + 1 :]}
        approval_receipt = standing_approval(
            self.receipts, since_event_ids=post_compile_ids, basis_digest=compiled.plan_digest
        )
        if approval_receipt is None:
            return None
        if compiled.review_request.request_id != approval_receipt.decision.request_id:
            raise ValueError("Gate 1 approval belongs to a different proposal")
        reviewed_selection(self.events, milestones, approval_receipt.request_event_id)
        recorded = milestones.approved_plan
        if recorded and recorded.approval_receipt != approval_receipt:
            recorded = None
        if recorded is None:
            try:
                if source_withdrawn(compiled, milestones, self.deps.reuse_lookup):
                    return "source_withdrawn"
            except ProviderError as exc:
                return _reuse_lookup_fault(
                    self.journey, exc, parent_ids=(self.events[-1].event_id,)
                )
        approved_plan = approved_handoff(
            compiled,
            approval_receipt,
            recorded.supersedes_event_id if recorded else milestones.approved_plan_event_id,
        )
        active = milestones.target_list if recorded else None
        target_list = TargetList(
            target_list_id=compiled.target_list_id,
            run_id=compiled.run_id,
            targets=compiled.targets,
            basis_digest=compiled.targets_basis_digest,
            supersedes_event_id=active.supersedes_event_id
            if active
            else milestones.target_list_event_id,
        )
        parents = (event_id, approval_receipt.decision_event_id)
        if recorded is None:
            self.journey.append(
                EXECUTION_PLAN_APPROVED_EVENT,
                approved_plan.model_dump(mode="json"),
                parent_ids=parents,
            )
        elif recorded != approved_plan:
            raise ValueError("Stored plan disagrees with the approved proposal")
        if active is None:
            self.journey.append(
                TARGET_LIST_PUBLISHED_EVENT,
                target_list.model_dump(mode="json"),
                parent_ids=parents,
            )
        elif active != target_list:
            raise ValueError("Stored target list disagrees with the approved proposal")
        return StageCompleted(
            handoff=PlanningHandoff(approved_plan=approved_plan, target_list=target_list)
        )

    def inspect(self, ctx: PlanningInputs) -> JourneyEvent | StageStopped:
        work_id = work_checkpoint(
            self.state.reviews,
            {"request": self.request_digest, "papers": ctx.paper_inputs["paper_artifacts"]},
        ).work_id(self.journey.journey_id, "planning", "inspection")
        expected = InputsInspected(
            work_id=work_id,
            sample_id=self.request.sample_id,
            fastq_count=len(self.request.fastq_inputs),
            total_fastq_bytes=self.total_fastq_bytes,
            paper_count=len(ctx.papers),
        )
        for event in reversed(self.events):
            if event.event_type != INPUTS_INSPECTED_EVENT:
                continue
            try:
                observed = InputsInspected.model_validate(event.payload)
            except ValueError:
                break
            if observed.work_id != expected.work_id:
                continue
            if observed == expected:
                return event
            break
        else:
            return self.journey.append(
                INPUTS_INSPECTED_EVENT,
                expected.model_dump(mode="json"),
                parent_ids=(self.events[-1].event_id,) if self.events else (),
            )
        return _invalid_input(
            "inspection", "The saved inspection does not match the recorded inputs."
        )

    def _paper_documents(
        self, ctx: PlanningInputs, parent_event_id: str, continuation: Continuation | None
    ) -> list[PaperDocumentRecord] | StagePausedForReview | StageStopped:
        """Recover or record each paper at its original tool index before running the reader."""
        journey, deps = self.journey, self.deps
        last_event_id = parent_event_id
        paper_records: list[PaperDocumentRecord] = []
        prior_attached, prior_fetched = _prior_paper_extractions(
            self.events, parent_event_id, continuation
        )
        for idx, paper_ref in enumerate(ctx.papers):
            prior = prior_attached.get(idx)
            if prior is not None:
                if prior.artifact_references[0] != paper_ref:
                    raise ValueError("The attached paper has changed since inspection")
                paper_records.append(read_extraction(prior, deps.artifacts))
                last_event_id = prior.event_id
                continue
            if continuation:
                raise ValueError("Missing attached paper for a continued reader")
            try:
                raw_bytes = deps.artifacts.get_bytes(paper_ref)
                extracted = extract_paper_text(
                    raw_bytes, paper_ref.media_type, policy=deps.paper_policy
                )
            except (PaperIntakeError, ValueError) as exc:
                fault_cls: FaultClass = (
                    exc.fault_class if isinstance(exc, PaperIntakeError) else "rejected"
                )
                detail = exc.detail if isinstance(exc, PaperIntakeError) else str(exc)
                return _route_intake_error(
                    journey=journey,
                    step="paper_intake",
                    fault_class=fault_cls,
                    detail=detail,
                    parent_ids=(last_event_id,),
                )

            paper = record_extraction(
                journey,
                deps.artifacts,
                parent_event_id=last_event_id,
                paper_index=idx,
                extracted=extracted,
                original=paper_ref,
                inspection=parent_event_id,
            )
            last_event_id = paper.source_event_id
            paper_records.append(paper)

        for fetched in prior_fetched:
            paper_records.append(read_extraction(fetched, deps.artifacts))
        return paper_records

    async def papers(
        self, ctx: PlanningInputs, inspection: JourneyEvent
    ) -> JourneyEvent | StagePausedForReview | StageStopped | None:
        """Read cited or attached papers only when the earlier reading no longer applies."""
        request, journey, deps = self.request, self.journey, self.deps
        if not ctx.papers and (
            deps.papers is None
            or not _has_paper_citation(request.research_question, request.target_hints)
        ):
            return None
        latest = self.recorded(self.state.paper_targets_event_id)
        inputs_digest = ctx.paper_inputs
        prior = PaperTargetsFact.model_validate(latest.payload) if latest else None
        why = stale_reason(prior, inputs_digest, ctx.paper_decisions)
        if latest and why is None:
            return latest
        continuation = pending_continuation(self.events, "paper_reader", reviews=self.state.reviews)
        paper_records = self._paper_documents(ctx, inspection.event_id, continuation)
        if not isinstance(paper_records, list):
            return paper_records
        last_event_id = paper_records[-1].source_event_id if paper_records else inspection.event_id
        reader_deps = PaperReaderDeps(
            papers=paper_records,
            artifacts=deps.artifacts,
            journey=journey,
            parent_event_id=last_event_id,
            paper_source=deps.papers,
            policy=deps.paper_policy,
        )
        user_msg = (
            f"Extract all candidate targets and stated reference assembly from the "
            f"{len(paper_records)} attached paper(s) with verbatim quotes."
            if paper_records
            else (
                "No local paper was attached, but the research question/hints cite a PMCID/DOI. "
                "Load 'europe_pmc_lookup' to fetch and read the cited paper with verbatim quotes."
            )
        )

        reader_outcome = await run_stage_agent(
            build_paper_reader_agent(),
            brief_context=BriefContext(
                sources=tuple(p.source_event_id for p in paper_records),
            ),
            checkpoint=work_checkpoint(
                self.state.reviews,
                {**inputs_digest, "request": self.request_digest},
                capture=lambda _: reader_deps.read.model_dump(mode="json"),
            ),
            prompt=build_paper_reader_prompt(
                research_question=request.research_question,
                target_hints=request.target_hints,
                paper_count=len(paper_records),
                researcher_notes=ctx.reader_notes,
            ),
            user_prompt=user_msg,
            deps=reader_deps,
            journey=journey,
            stage="planning",
            model=deps.model,
            parent_ids=(last_event_id,),
            continuation=continuation,
            artifacts=deps.artifacts,
            review_policy=AgentReviewPolicy(
                amendable_fields=PLANNING_AMENDABLE_FIELDS,
                amend_consequence=_AGENT_AMEND_CONSEQUENCE,
            ),
        )
        if not isinstance(reader_outcome, AgentCompleted):
            return reader_outcome

        read = PaperRead.model_validate(reader_outcome.state)
        fact = PaperTargetsFact(
            target_count=len(read.targets),
            coverage=read.coverage,
            stated_assembly=reader_outcome.output.stated_assembly,
            rationale=reader_outcome.output.rationale,
            question_parts=reader_outcome.output.question_parts,
            targets=read.targets,
            paper_artifact_ids=tuple(ref.artifact_id for ref in ctx.papers),
            rejected_targets=ctx.rejected_targets,
            supersedes_event_id=self.state.paper_targets_event_id,
            inputs_digest=inputs_digest,
            stale_reason=why,
        )
        self.replanned.append("paper_reader")
        return journey.append(
            PAPER_TARGETS_EXTRACTED_EVENT,
            fact.model_dump(mode="json"),
            parent_ids=(reader_outcome.run_event_id,),
        )

    async def _choose_reference(
        self,
        ctx: PlanningInputs,
        paper_event: JourneyEvent | None,
        paper_notes: str,
        ref_inputs: dict[str, str],
        last_event_id: str,
    ) -> PendingReference | StagePausedForReview | StageStopped:
        """A metadata retry keeps the accepted choice while the planner's inputs still match."""
        if self.latest and self.latest.decision.action == "retry":
            fault = self.state.reviews.request_for(self.latest.request_event_id)
            if fault.kind == "fault":
                pending = FaultSubject.model_validate(fault.subject).pending_reference
                if pending and pending.inputs_digest == ref_inputs:
                    return pending
        request, journey, deps = self.request, self.journey, self.deps
        ref_deps = ReferencePlannerDeps(
            references=deps.references,
            paper_notes=paper_notes,
            required_accession=ctx.required_accession,
            required_assembly=ctx.required_assembly,
            rejected_accessions=ctx.rejected_accessions,
            policy=deps.paper_policy,
        )

        def capture_reference(_output: JsonValue) -> JsonValue:
            if ref_deps.observed is None:
                raise ValueError("Reference selection lacks its validated observation")
            return ref_deps.observed.model_dump(mode="json")

        ref_outcome = await run_stage_agent(
            build_reference_planner_agent(),
            brief_context=BriefContext(
                sources=(paper_event.event_id if paper_event else None,),
            ),
            checkpoint=work_checkpoint(
                self.state.reviews,
                {
                    **ref_inputs,
                    "request": self.request_digest,
                },
                capture=capture_reference,
            ),
            prompt=build_reference_planner_prompt(
                sample_id=request.sample_id,
                research_question=request.research_question,
                target_hints=request.target_hints,
                amendment_notes=ctx.planner_notes,
            ),
            user_prompt=(
                f"Resolve and verify the best NCBI reference genome assembly for sample {request.sample_id!r} and "
                f"question: {request.research_question}"
            ),
            deps=ref_deps,
            journey=journey,
            stage="planning",
            model=deps.model,
            parent_ids=(last_event_id,),
            continuation=pending_continuation(
                self.events, "reference_planner", reviews=self.state.reviews
            ),
            artifacts=deps.artifacts,
            review_policy=AgentReviewPolicy(
                amendable_fields=PLANNING_AMENDABLE_FIELDS,
                amend_consequence=_AGENT_AMEND_CONSEQUENCE,
            ),
        )
        if not isinstance(ref_outcome, AgentCompleted):
            return ref_outcome
        self.replanned.append("reference_planner")
        return PendingReference(
            choice=ReferenceChoice(
                accession=ref_outcome.output.accession, rationale=ref_outcome.output.rationale
            ),
            question_parts=ref_outcome.output.question_parts,
            observed=AssemblySummary.model_validate(ref_outcome.state),
            run_event_id=ref_outcome.run_event_id,
            inputs_digest=ref_inputs,
        )

    async def reference(
        self,
        ctx: PlanningInputs,
        prior: RecordedReference | None,
        paper_event: JourneyEvent | None,
        last_event_id: str,
    ) -> RecordedReference | StagePausedForReview | StageStopped:
        paper_notes = (
            PaperTargetsFact.model_validate(paper_event.payload).reference_notes
            if paper_event
            else ""
        )
        inputs = ctx.reference_inputs(paper_notes)
        why = stale_reason(prior.fact if prior else None, inputs, ctx.reference_decisions)
        if prior and why is None:
            return prior
        pending = await self._choose_reference(ctx, paper_event, paper_notes, inputs, last_event_id)
        if not isinstance(pending, PendingReference):
            return pending
        try:
            return RecordedReference.record(
                pending,
                references=self.deps.references,
                artifacts=self.deps.artifacts,
                journey=self.journey,
                rejected=ctx.rejected_accessions,
                supersedes_event_id=self.state.reference_selected_event_id,
                stale_reason=why,
            )
        except ProviderError as exc:
            return route_stage_fault(
                self.journey,
                PLANNING_FAULT_OPTIONS,
                stage="planning",
                step="ncbi_reference_metadata",
                fault_class=exc.fault_class,
                reason=f"NCBI metadata unavailable for {pending.choice.accession}. {exc.detail} Retry this assembly or amend reference_genome to choose another.",
                detail=exc.detail,
                retry_consequence="Fetch metadata for the same assembly without running the reference planner again.",
                subject={"pending_reference": pending.model_dump(mode="json")},
                parent_ids=(pending.run_event_id,),
            )

    def propose(
        self,
        ctx: PlanningInputs,
        paper_event: JourneyEvent | None,
        reference: RecordedReference,
        last_event_id: str,
        *,
        withdrawn: bool,
    ) -> StagePausedForReview | StageStopped:
        """Reprice the current selection and request review against its exact inputs."""
        request, journey, deps = self.request, self.journey, self.deps
        milestones, compiled_event, previous = self.state, self.proposal_event, self.previous
        selection = reference.fact.selection()
        ref_event = reference.event
        readings = planning_readings(paper_event, ref_event)
        first = readings[0].fact

        all_targets = effective_targets(
            first.targets if isinstance(first, PaperTargetsFact) else (),
            hints=request.target_hints,
            rejected=ctx.rejected_targets,
            selection=ctx.selection,
            stated_assembly=selection.assembly_name,
            previous=previous.targets if previous else (),
        )

        parameters = estimate_parameters(
            fastq_bytes=self.total_fastq_bytes,
            reference_bases=selection.reference_bases,
            chosen=ctx.choices,
            policy=deps.estimator_policy,
        )
        proposal_revision = (
            sum(1 for ev in self.events if ev.event_type == EXECUTION_PROPOSAL_COMPILED_EVENT) + 1
        )

        try:
            offer = execution_offer(
                request,
                selection,
                parameters,
                milestones,
                deps,
                metadata=reference.metadata,
                previous=previous
                if compiled_event and ref_event.event_id in compiled_event.parent_ids
                else None,
                latest=self.latest.decision if self.latest else None,
                requested_route=ctx.index_route,
                reuse_declined=ctx.reuse_declined,
            )
        except ProviderError as exc:
            return _reuse_lookup_fault(journey, exc, parent_ids=(ref_event.event_id,))
        if withdrawn:
            self.replanned.append(
                "stage2_reuse_source (the offered earlier run changed or is gone)"
            )
        rates, price_problem = (
            ((), None) if offer.reuses_outputs else pull_rates(deps.prices, parameters)
        )
        proposal = compile_execution_proposal(
            readings=readings,
            request_event_id=milestones.run_request_event_id,
            last_selection_event_id=ctx.selection.receipt.decision_event_id
            if ctx.selection
            else None,
            request=request,
            offer=offer,
            targets=all_targets,
            parameters=parameters,
            proposal_revision=proposal_revision,
            rates=rates,
            price_problem=price_problem,
            policy=deps.estimator_policy,
            replanned=self.replanned,
            supersedes=(compiled_event.event_id, previous) if compiled_event and previous else None,
        )
        event = journey.append(
            EXECUTION_PROPOSAL_COMPILED_EVENT,
            proposal.model_dump(mode="json"),
            parent_ids=tuple(dict.fromkeys((last_event_id, ref_event.event_id))),
        )
        return self.ask(proposal, event)


async def run_planning(
    request: RunRequest,
    journey: JourneyStore,
    deps: PlanningDeps,
) -> StageOutcome[PlanningHandoff]:
    """Resume an existing Gate 1 or derive a new proposal from the current decisions."""
    planning = _Planning(request, journey, deps)
    reviews = planning.state.reviews
    if pending := reviews.pending_for_stage("planning"):
        return StagePausedForReview(review_request=pending[0].request)

    latest_ref = planning.recorded(planning.state.reference_selected_event_id)
    try:
        prior = RecordedReference.read(latest_ref, deps.artifacts) if latest_ref else None
    except (OSError, ValueError, KeyError):
        return _invalid_input(
            "reference_evidence", "The saved metadata does not match the selected reference."
        )
    resumed = planning.resume()
    if isinstance(resumed, (StageCompleted, StagePausedForReview, StageStopped)):
        return resumed

    ctx = planning_inputs(
        planning.receipts,
        positions=planning.positions,
        requests=reviews.requests_by_event,
        base_choices=deps.execution_choices,
        base_papers=request.paper_artifacts,
    )
    if ctx.invalid is not None:
        return open_amendment_validation_review(
            journey=journey,
            stage="planning",
            model=Gate1Amendment,
            error=ctx.invalid,
            parent_ids=(planning.receipts[-1].decision_event_id,),
            amend_consequence=_AMEND_VALIDATION_CONSEQUENCE,
        )

    inspection = planning.inspect(ctx)
    if isinstance(inspection, StageStopped):
        return inspection
    paper = await planning.papers(ctx, inspection)
    if isinstance(paper, (StagePausedForReview, StageStopped)):
        return paper
    parent = paper if paper and paper.event_id not in planning.positions else inspection
    reference = await planning.reference(ctx, prior, paper, parent.event_id)
    if not isinstance(reference, RecordedReference):
        return reference
    return planning.propose(
        ctx, paper, reference, parent.event_id, withdrawn=resumed == "source_withdrawn"
    )


def make_planning_runner(deps: PlanningDeps) -> PlanningStageRunner:
    """Bind ``deps`` into a narrow ``PlanningStageRunner`` callable for ``Coordinator``."""

    async def _runner(
        request: RunRequest,
        journey: JourneyStore,
    ) -> StageOutcome[PlanningHandoff]:
        return await run_planning(request, journey, deps)

    return _runner
