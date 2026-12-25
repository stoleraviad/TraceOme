"""Define workflow defaults for investigation, reporting and external work."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from traceome.domain.contracts import ARTIFACT_IO_POLICY, ArtifactIOPolicy
from traceome.domain.execution import OutputOptions
from traceome.domain.faults import FailurePolicy
from traceome.domain.observations import ObservationThresholds
from traceome.domain.vocab import (
    AGENT_ROLES,
    ROW_KEYS,
    AgentRole,
    GpuCapacity,
    RowKey,
)

DEFAULT_WORKFLOW_FAILURE_POLICY = FailurePolicy()
"""Global default retry/routing policy shared across workflow stages unless overridden."""

KNOWN_AGENT_ROLES: frozenset[str] = AGENT_ROLES


@dataclass(frozen=True, slots=True)
class ExecutionEstimatorPolicy:
    """Reference preparation and Parabricks sizing, polling and timeout defaults."""

    h100_min_disk_gib: int = 250
    cpu_min_disk_gib: int = 100
    disk_step_gib: int = 50
    disk_safety_multiplier: int = 2
    index_bytes_per_base: int = 3
    bam_spill_ratio: float = 1.2
    time_base_minutes: int = 15
    time_minutes_per_fastq_gb: float = 1.5
    gpu_timeout_seconds: int = 14_400
    cpu_timeout_seconds: int = 14_400
    gpu_hardware: str = "h100:1"
    cpu_hardware: str = "amd:16"
    default_gpu_capacity: GpuCapacity = "preemptible"
    outputs: OutputOptions = field(default_factory=OutputOptions)
    log_tail_lines: int = 100
    poll_interval_seconds: float = 30.0
    poll_queue_allowance_seconds: int = 1_800
    max_poll_checks: int | None = None
    job_slug_max_len: int = 18
    staged_inputs_prefix: str = "staged-inputs"
    required_worker_secret_env: tuple[str, ...] = (
        "TRACEOME_S3_ACCESS_KEY_ID",
        "TRACEOME_S3_SECRET_ACCESS_KEY",
    )
    worker_failure_tail_lines: int = 1_000
    price_usd_per_hour: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({"h100:1": 4.50, "amd:16": 0.53}),
        hash=False,
    )
    spot_price_usd_per_hour: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({"h100:1": 0.79}),
        hash=False,
    )
    cpu_index_prep_estimated_minutes: int = 60
    cpu_prebuilt_pull_estimated_minutes: int = 15
    price_note: str = (
        "Estimate only: hourly rate x estimated minutes; excludes storage, egress and queueing. "
        "Spot rates are uncapped and can change every 15 minutes; actual billing may differ."
    )

    def __post_init__(self) -> None:
        if self.h100_min_disk_gib < 50 or self.cpu_min_disk_gib < 50:
            raise ValueError("minimum disk sizes must be at least 50 GiB")
        if self.disk_step_gib < 1 or self.disk_safety_multiplier < 1:
            raise ValueError("disk rounding step and multiplier must be positive")
        if self.gpu_timeout_seconds < 300 or self.cpu_timeout_seconds < 300:
            raise ValueError("compute timeouts must be at least 300 seconds")
        if self.poll_interval_seconds < 0 or self.poll_queue_allowance_seconds < 0:
            raise ValueError("poll_interval_seconds and poll_queue_allowance_seconds must be >= 0")
        if self.max_poll_checks is not None and self.max_poll_checks < 1:
            raise ValueError("max_poll_checks must be >= 1 when set")
        if self.job_slug_max_len < 4:
            raise ValueError("job_slug_max_len out of range")
        prices = (*self.price_usd_per_hour.values(), *self.spot_price_usd_per_hour.values())
        if any(price < 0 for price in prices):
            raise ValueError("price_usd_per_hour values must be >= 0")
        if (
            self.cpu_index_prep_estimated_minutes < 0
            or self.cpu_prebuilt_pull_estimated_minutes < 0
        ):
            raise ValueError("CPU estimated minutes must be >= 0")

    def effective_max_poll_checks(self, job_timeout_seconds: int | None) -> int:
        """Allow for queue time when deriving the poll limit."""
        if self.max_poll_checks is not None:
            return self.max_poll_checks
        runtime_budget = job_timeout_seconds if job_timeout_seconds is not None else 86_400
        total_seconds = runtime_budget + self.poll_queue_allowance_seconds
        if self.poll_interval_seconds <= 0:
            return max(1, total_seconds)
        return max(
            1, int((total_seconds + self.poll_interval_seconds - 1) // self.poll_interval_seconds)
        )


EXECUTION_ESTIMATOR_POLICY = ExecutionEstimatorPolicy()


@dataclass(frozen=True, slots=True)
class PaperIntakePolicy:
    """Monitored baselines for optional Stage 1 paper text extraction and tool bounds."""

    max_paper_bytes: int = 64 * 1024 * 1024
    max_pages: int = 250
    id_chunk_size: int = 10
    default_window_chars: int = 6_000
    page_window_chars: int = 12_000
    summary_clip_chars: int = 4_000
    max_tool_items: int = 20

    def __post_init__(self) -> None:
        if self.max_paper_bytes < 1 or self.max_pages < 1 or self.id_chunk_size < 1:
            raise ValueError("paper intake limits must be positive")
        if not (256 <= self.default_window_chars <= self.page_window_chars):
            raise ValueError("default_window_chars must be in [256, page_window_chars]")
        if self.summary_clip_chars < 256 or self.max_tool_items < 1:
            raise ValueError("summary_clip_chars and max_tool_items out of range")


PAPER_INTAKE_POLICY = PaperIntakePolicy()


@dataclass(frozen=True, slots=True)
class InvestigationPolicy:
    """Monitored baselines for Stage 3 normalization, C bcftools observation, and table queries."""

    minimum_genotype_quality: int = 20
    minimum_depth: int = 10
    min_allowed_genotype_quality: int = 1
    min_allowed_depth: int = 1
    window_flank_bases: int = 100
    max_window_flank_bases: int = 1_000
    deep_dive_flank_bases: int = 250
    region_record_limit: int = 50
    detail_flanking_limit: int = 6
    """Maximum number of nearest flanking records in a default target detail."""
    region_max_bases: int = 10_000
    default_page_limit: int = 25
    max_page_limit: int = 50
    max_variant_lookup_results: int = 20
    default_paper_page_size: int = 5
    max_paper_page_size: int = 10
    open_row_turns: int = 3
    lookups_in_flight: int = 3
    exception_share: float | None = None
    require_gate2: bool = False
    gate2_trigger_keys: frozenset[RowKey] = frozenset(
        {
            "stated",
            "conflicted",
            "unresolvable",
            "different_allele_or_anomaly",
            "ambiguous_finding",
            "no_coverage",
        }
    )

    def thresholds(
        self, minimum_depth: int | None = None, minimum_genotype_quality: int | None = None
    ) -> ObservationThresholds:
        """Apply the same floors to the first observation and every amendment."""
        return ObservationThresholds(
            minimum_depth=max(
                self.min_allowed_depth,
                self.minimum_depth if minimum_depth is None else minimum_depth,
            ),
            minimum_genotype_quality=max(
                self.min_allowed_genotype_quality,
                self.minimum_genotype_quality
                if minimum_genotype_quality is None
                else minimum_genotype_quality,
            ),
        )

    def __post_init__(self) -> None:
        if self.min_allowed_genotype_quality < 1 or self.min_allowed_depth < 1:
            raise ValueError("min_allowed GQ and DP floors must be at least 1 (0 is unobserved)")
        if (
            self.minimum_genotype_quality < self.min_allowed_genotype_quality
            or self.minimum_depth < self.min_allowed_depth
        ):
            raise ValueError("minimum GQ and DP must meet or exceed min_allowed floors (>= 1)")
        if not (0 <= self.window_flank_bases <= self.max_window_flank_bases):
            raise ValueError("window_flank_bases must be within [0, max_window_flank_bases]")
        if self.window_flank_bases * 2 + 1 > self.region_max_bases or self.region_record_limit < 1:
            raise ValueError("Each observation window needs room for the target and its records")
        if not (0 <= self.deep_dive_flank_bases <= self.max_window_flank_bases):
            raise ValueError("deep_dive_flank_bases must be within [0, max_window_flank_bases]")
        if not (1 <= self.default_page_limit <= self.max_page_limit):
            raise ValueError("default_page_limit must be within [1, max_page_limit]")
        if not (1 <= self.default_paper_page_size <= self.max_paper_page_size):
            raise ValueError("default_paper_page_size must be within [1, max_paper_page_size]")
        if self.max_variant_lookup_results < 1:
            raise ValueError("max_variant_lookup_results must be >= 1")
        if self.open_row_turns < 1 or self.lookups_in_flight < 1 or self.detail_flanking_limit < 1:
            raise ValueError(
                "open_row_turns, lookups_in_flight and detail_flanking_limit must be >= 1"
            )
        if not self.gate2_trigger_keys <= ROW_KEYS:
            unknown = sorted(self.gate2_trigger_keys - ROW_KEYS)
            raise ValueError(f"gate2_trigger_keys outside the row keys: {unknown}")
        if self.exception_share is not None and not (0.0 < self.exception_share <= 1.0):
            raise ValueError("exception_share must be in (0, 1] when set")


INVESTIGATION_POLICY = InvestigationPolicy()


@dataclass(frozen=True, slots=True)
class ReportingPolicy:
    """Monitored baselines for Stage 4 deterministic GroundedReport & bounded synthesis."""

    explanation_exception_cap: int = 25
    explanation_group_example_cap: int = 5
    mandatory_disclaimer: str = (
        "The agent selected these observations. Check the complete table and source text. "
        "The researcher decides what the evidence means."
    )

    def __post_init__(self) -> None:
        if self.explanation_exception_cap < 1 or self.explanation_group_example_cap < 1:
            raise ValueError("explanation caps must be at least 1")
        if not self.mandatory_disclaimer.strip():
            raise ValueError("mandatory_disclaimer must not be blank")


REPORTING_POLICY = ReportingPolicy()


__all__ = [
    "AGENT_ROLES",
    "ARTIFACT_IO_POLICY",
    "ArtifactIOPolicy",
    "AgentRole",
    "DEFAULT_WORKFLOW_FAILURE_POLICY",
    "EXECUTION_ESTIMATOR_POLICY",
    "ExecutionEstimatorPolicy",
    "INVESTIGATION_POLICY",
    "InvestigationPolicy",
    "KNOWN_AGENT_ROLES",
    "PAPER_INTAKE_POLICY",
    "PaperIntakePolicy",
    "REPORTING_POLICY",
    "ReportingPolicy",
]
