"""Select the next stage from the recorded milestones and outstanding reviews."""

from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from traceome.domain.contracts import StrictFrozenContract
from traceome.domain.faults import Fault
from traceome.domain.handoffs import (
    ApprovedExecutionPlan,
    GroundedReport,
    InvestigationOutcome,
    RunRequest,
    StageCompleted,
    StageOutcome,
    StagePausedForReview,
    StageStopped,
    TargetList,
    VerifiedExecutionOutputs,
)
from traceome.domain.ports import JourneyStore
from traceome.domain.report import ExplanatorySynthesis
from traceome.domain.vocab import StageName
from traceome.observability import traced_span
from traceome.workflows.fault_review import FaultOptions, open_crash_review
from traceome.workflows.milestones import (
    MilestoneProjectionCursor,
    RunMilestones,
    aborted_fault,
)


class PlanningHandoff(StrictFrozenContract):
    """Combined Stage 1 milestone output authorizing execution and naming target sites."""

    approved_plan: ApprovedExecutionPlan
    target_list: TargetList


class ReportingHandoff(StrictFrozenContract):
    """Combined Stage 4 milestone output separating deterministic facts from optional prose."""

    grounded_report: GroundedReport
    explanatory_synthesis: ExplanatorySynthesis | None = None


class RunCompletion(StrictFrozenContract):
    """Terminal completed projection returned when all 4 stages hold active milestones."""

    grounded_report: GroundedReport
    explanatory_synthesis: ExplanatorySynthesis | None = None
    milestones: RunMilestones


type CoordinatorOutcome = StageOutcome[RunCompletion]


@runtime_checkable
class PlanningStageRunner(Protocol):
    """Narrow facade for Stage 1 (``workflows.planning``)."""

    async def __call__(
        self,
        request: RunRequest,
        journey: JourneyStore,
    ) -> StageOutcome[PlanningHandoff]: ...


@runtime_checkable
class ExecutionStageRunner(Protocol):
    """Narrow facade for Stage 2 (``workflows.execution`` — synchronous, zero LLM)."""

    def __call__(
        self,
        plan: ApprovedExecutionPlan,
        journey: JourneyStore,
    ) -> StageOutcome[VerifiedExecutionOutputs]: ...


@runtime_checkable
class InvestigationStageRunner(Protocol):
    """Narrow facade for Stage 3 (``workflows.investigation``)."""

    async def __call__(
        self,
        outputs: VerifiedExecutionOutputs,
        target_list: TargetList,
        journey: JourneyStore,
    ) -> StageOutcome[InvestigationOutcome]: ...


@runtime_checkable
class ReportingStageRunner(Protocol):
    """Narrow facade for Stage 4 (``workflows.reporting``)."""

    async def __call__(
        self,
        outcome: InvestigationOutcome,
        journey: JourneyStore,
    ) -> StageOutcome[ReportingHandoff]: ...


@dataclass(frozen=True, slots=True)
class StageRunners:
    """Wired stage facades injected into ``Coordinator`` at the composition root."""

    planning: PlanningStageRunner
    execution: ExecutionStageRunner
    investigation: InvestigationStageRunner
    reporting: ReportingStageRunner
    fault_options: Mapping[StageName, FaultOptions]
    """What each stage's fault review offers, also after a crash."""


def _invariant_stop(step: str, detail: str, invariant_id: str = "ADR-0001") -> StageStopped:
    return StageStopped(
        fault=Fault(
            stage="coordinator",
            step=step,
            fault_class="invariant",
            original_class="invariant",
            route="stop",
            detail=detail,
            invariant_id=invariant_id,
        )
    )


class Coordinator:
    """Thin left-to-right Coordinator advancing a Journey across the 4 scientific stages."""

    def __init__(self, runners: StageRunners) -> None:
        self._runners = runners

    async def _execution(
        self, plan: ApprovedExecutionPlan, journey: JourneyStore
    ) -> StageOutcome[VerifiedExecutionOutputs]:
        return self._runners.execution(plan, journey)

    async def _run_stage[HandoffT](
        self,
        stage: StageName,
        journey: JourneyStore,
        running: Awaitable[StageOutcome[HandoffT]],
    ) -> StageOutcome[HandoffT]:
        """Run one stage under its span; an exception it did not handle becomes its fault review."""
        try:
            with traced_span(f"traceome.stage.{stage}", run_id=journey.journey_id):
                return await running
        # Fault boundary: A stage crash must leave a review that the researcher can resume.
        except Exception as exc:  # noqa: BLE001
            return open_crash_review(
                journey, self._runners.fault_options[stage], stage=stage, error=exc
            )

    async def advance(
        self,
        journey: JourneyStore,
        *,
        cursor: MilestoneProjectionCursor | None = None,
    ) -> CoordinatorOutcome:
        """Project active milestones from ``journey`` and advance until completion, pause, or stop."""
        active_cursor = cursor if cursor is not None else MilestoneProjectionCursor(journey)
        state = active_cursor.current()

        if state.run_request is None:
            return _invariant_stop(
                "advance",
                "Journey has no RunRequested event; cannot advance Coordinator",
            )

        if state.stop is not None:
            return StageStopped(fault=state.stop)

        if state.first_pending_review is not None:
            return StagePausedForReview(review_request=state.first_pending_review.request)

        if state.approved_plan is None or state.target_list is None:
            stage1 = await self._run_stage(
                "planning", journey, self._runners.planning(state.run_request, journey)
            )
            if not isinstance(stage1, StageCompleted):
                return stage1
            with traced_span("traceome.coordinator.projection"):
                state = active_cursor.current()
            if state.approved_plan is None or state.target_list is None:
                return _invariant_stop(
                    "planning",
                    "Stage 1 returned Completed without publishing ApprovedExecutionPlan and TargetList",
                )
            if state.first_pending_review is not None:
                return StagePausedForReview(review_request=state.first_pending_review.request)

        if state.verified_outputs is None:
            stage2 = await self._run_stage(
                "execution", journey, self._execution(state.approved_plan, journey)
            )
            if not isinstance(stage2, StageCompleted):
                return stage2
            with traced_span("traceome.coordinator.projection"):
                state = active_cursor.current()
            if state.verified_outputs is None:
                return _invariant_stop(
                    "execution",
                    "Stage 2 returned Completed without publishing VerifiedExecutionOutputs",
                )
            if state.first_pending_review is not None:
                return StagePausedForReview(review_request=state.first_pending_review.request)

        if state.investigation_outcome is None:
            if state.target_list is None:
                return _invariant_stop(
                    "investigation",
                    "TargetList is missing before Stage 3 Investigation",
                )
            stage3 = await self._run_stage(
                "investigation",
                journey,
                self._runners.investigation(state.verified_outputs, state.target_list, journey),
            )
            if not isinstance(stage3, StageCompleted):
                return stage3
            with traced_span("traceome.coordinator.projection"):
                state = active_cursor.current()
            if state.investigation_outcome is None:
                return _invariant_stop(
                    "investigation",
                    "Stage 3 returned Completed without publishing InvestigationOutcome",
                )
            if state.first_pending_review is not None:
                return StagePausedForReview(review_request=state.first_pending_review.request)

        if state.published_report is None:
            stage4 = await self._run_stage(
                "reporting", journey, self._runners.reporting(state.investigation_outcome, journey)
            )
            if not isinstance(stage4, StageCompleted):
                return stage4
            with traced_span("traceome.coordinator.projection"):
                state = active_cursor.current()
            if state.published_report is None:
                return _invariant_stop(
                    "reporting",
                    "Stage 4 returned Completed without publishing GroundedReport",
                )
            if state.first_pending_review is not None:
                return StagePausedForReview(review_request=state.first_pending_review.request)

        return StageCompleted(
            handoff=RunCompletion(
                grounded_report=state.published_report,
                explanatory_synthesis=state.explanatory_synthesis,
                milestones=state,
            )
        )


__all__ = [
    "Coordinator",
    "CoordinatorOutcome",
    "ExecutionStageRunner",
    "InvestigationStageRunner",
    "PlanningHandoff",
    "PlanningStageRunner",
    "ReportingHandoff",
    "ReportingStageRunner",
    "RunCompletion",
    "StageRunners",
    "aborted_fault",
]
