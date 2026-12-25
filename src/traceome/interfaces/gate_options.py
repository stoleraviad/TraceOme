"""Resolve Gate 1 options and explicit resets for the CLI and browser."""

from dataclasses import dataclass
from typing import Literal

from traceome.domain.execution import CostRate, Stage2ReusePointer
from traceome.domain.index_source import IndexRoute
from traceome.domain.review_subjects import Gate1Subject
from traceome.domain.vocab import GPU_CAPACITY_LABELS, GpuCapacity
from traceome.workflows.amendments import ExecutionChoices, Gate1Amendment

Stage2Choice = Literal["reuse", "full"]


class GateOptionRefused(ValueError):
    """The requested option does not apply to this Gate 1 review."""


@dataclass(frozen=True, slots=True)
class Gate1Options:
    """What the Gate 1 option controls show, derived from one ``Gate1Subject``."""

    reuse_offer: Stage2ReusePointer | None
    """The earlier run Gate 1 can reuse, whether chosen or declined (``None``: no toggle)."""
    stage2: Stage2Choice
    gpu_capacity: GpuCapacity | None
    gpu_rates: tuple[CostRate, ...]
    stage2_path: str
    index_alternatives: tuple[IndexRoute, ...]

    @property
    def gpu_enabled(self) -> bool:
        """Capacity has no effect while reusing: no GPU job runs and no rates are pulled."""
        return self.stage2 == "full"


def gate1_options(subject: Gate1Subject) -> Gate1Options:
    reuse_offer = subject.reuse_source or subject.declined_reuse_source
    stage2: Stage2Choice = "reuse" if subject.reuses_stage2_outputs else "full"
    if subject.reuse_source is not None:
        path = f"Reuse earlier run {subject.reuse_source.label}"
    elif subject.reuses_stage2_outputs:
        path = "Reuse this run's verified Stage 2 outputs"
    elif subject.index_source.kind == "prepared":
        path = "Reuse prepared S3 reference"
    elif subject.index_source.kind == "galaxy":
        path = f"Galaxy prebuilt index pull ({subject.index_source.accession})"
    else:
        path = "CPU BWA index build"
    rates = subject.cost_estimate.gpu_rates
    return Gate1Options(
        reuse_offer=reuse_offer,
        stage2=stage2,
        gpu_capacity=subject.parameters.gpu_capacity,
        gpu_rates=rates,
        stage2_path=path,
        index_alternatives=tuple(
            route
            for route in subject.index_routes
            if stage2 == "reuse" or route != subject.index_source.kind
        ),
    )


def other_gpu_capacity(capacity: GpuCapacity | None) -> GpuCapacity:
    return "on_demand" if capacity == "preemptible" else "preemptible"


def gate1_option_amendment(
    subject: Gate1Subject,
    *,
    gpu_capacity: GpuCapacity | None = None,
    stage2: Stage2Choice | None = None,
    index_route: str | None = None,
) -> Gate1Amendment:
    """Build the ``Gate1Amendment`` payload for the chosen options, refusing ones that don't apply.

    The planner applies the requested fields using the recorded edit semantics.
    """
    options = gate1_options(subject)
    if index_route is not None:
        if index_route not in options.index_alternatives or stage2 or gpu_capacity:
            raise GateOptionRefused("choose one available reference preparation route")
        return Gate1Amendment.model_validate({"index_route": index_route})
    if gpu_capacity is None and stage2 is None:
        raise GateOptionRefused("choose a GPU capacity or reuse vs full run")
    reuse = None
    choices = None
    if stage2 is not None:
        if options.reuse_offer is None:
            raise GateOptionRefused("no earlier run's Stage 2 outputs are offered on this plan")
        if stage2 == options.stage2:
            raise GateOptionRefused(f"the plan already chose the {stage2} Stage 2 option")
        reuse = stage2 == "reuse"
    if gpu_capacity is not None:
        if (stage2 or options.stage2) == "reuse":
            raise GateOptionRefused(
                "GPU capacity does not apply while reusing verified Stage 2 outputs (no GPU job)"
            )
        if stage2 is None and gpu_capacity == options.gpu_capacity:
            raise GateOptionRefused(f"the plan already uses {GPU_CAPACITY_LABELS[gpu_capacity]}")
        choices = ExecutionChoices(gpu_capacity=gpu_capacity)
    return Gate1Amendment(reuse_stage2_outputs=reuse, execution_choices=choices)


__all__ = [
    "GPU_CAPACITY_LABELS",
    "Gate1Options",
    "GateOptionRefused",
    "Stage2Choice",
    "gate1_option_amendment",
    "gate1_options",
    "other_gpu_capacity",
]
