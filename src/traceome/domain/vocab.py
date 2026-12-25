"""Share the closed terms used in Journey events, reviews and reports."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal, get_args

ObservationStatus = Literal[
    "variant_present",
    "reference_confirmed",
    "different_allele_or_anomaly",
    "ambiguous_finding",
    "low_confidence",
    "no_coverage",
]
"""Interpretation at a verified site under the reviewed limits. Raw fields stay on the row."""

OBSERVATION_STATUSES: Final[frozenset[str]] = frozenset(get_args(ObservationStatus))

CONFIDENT_STATUSES: Final[frozenset[ObservationStatus]] = frozenset(
    {"variant_present", "reference_confirmed"}
)

ObservationRecordKind = Literal["none", "exact_record", "reference_block", "overlap"]
"""Only a record starting at the target supplies its explicit REF."""


ClaimVerdict = Literal["stated", "verified", "conflicted", "unresolvable"]
"""How the source claim maps to this assembly, independently of the sample call."""

UnusableVerdict = Literal["stated", "conflicted", "unresolvable"]

UNUSABLE_VERDICTS: Final[frozenset[str]] = frozenset(get_args(UnusableVerdict))

RowKey = ObservationStatus | UnusableVerdict
"""A verified row groups by status. Other rows group by the placement verdict."""

ROW_KEYS: Final[frozenset[str]] = OBSERVATION_STATUSES | UNUSABLE_VERDICTS

UNOBSERVED_KEYS: Final[frozenset[str]] = frozenset({"low_confidence", "no_coverage"}) | (
    UNUSABLE_VERDICTS
)

CheckMethod = Literal[
    "researcher_approved",
    "dbsnp_current",
    "rsid_vs_coords",
    "assembly_on_run",
    "spdi_on_run",
    "ref_on_run_fasta",
]

CheckOutcome = Literal["pass", "conflict", "unresolvable", "not_applicable"]

DifferenceCode = Literal[
    "rsid_merged",
    "rsid_differs",
    "assembly_differs",
    "position_moved",
    "rsid_withdrawn",
    "ref_mismatch",
    "multiple_placements",
    "merge_cycle",
]

FlaggedSection = Literal["flagged_for_review"]
FLAGGED_SECTION: Final[FlaggedSection] = "flagged_for_review"

SectionKey = RowKey | FlaggedSection
"""A review flag takes precedence over the normal group in the report."""

SECTION_KEYS: Final[frozenset[str]] = ROW_KEYS | {FLAGGED_SECTION}

AlleleConcordance = Literal[
    "exact_match",
    "different_alt",
    "ref_mismatch",
    "spanning_deletion",
    "overlap",
    "unresolved_call",
    "competing_call",
    "ambiguous",
    "not_applicable",
]

UnreportedReason = Literal["dropped_at_gate2", "replaced_at_gate2"]
"""A removed or replaced claim retains its Gate 2 decision."""

ReportBlock = Literal["verified", "not_verified", "flagged"]

AgentRole = Literal[
    "paper_reader",
    "reference_planner",
    "investigation_agent",
    "report_explainer",
]

AGENT_ROLES: Final[frozenset[str]] = frozenset(get_args(AgentRole))

IntegrityCheck = Literal[
    "byte_count_only", "crc32c_composite", "crc32c_full", "sha256", "receipt_trusted"
]
"""Record the check actually performed. Receipt reuse does not imply a fresh byte comparison."""

ArtifactAction = Literal["created", "reused", "staged_in_place", "copied", "downloaded"]

ArtifactActor = Literal["worker", "host"]

PauseCause = Literal["stuck", "budget", "question", "truncated"]

FinishReason = Literal["stop", "length", "content_filter", "tool_call", "error"]
"""Pydantic AI reports a reply cut short by its token cap as length."""

AgentRunOutcome = Literal["completed", "paused_for_review", "stopped", "interrupted"]

ToolCallStatus = Literal[
    "succeeded",
    "replayed",
    "blocked_repeat",
    "conflicted",
    "provider_failed",
    "failed",
    "asked_researcher",
]

FaultClass = Literal[
    "transient",
    "exhausted",
    "rejected",
    "worker_failed",
    "semantic",
    "invariant",
]

GpuCapacity = Literal["preemptible", "on_demand"]

GPU_CAPACITY_LABELS: Final[dict[GpuCapacity, str]] = {
    "preemptible": "Spot (preemptible)",
    "on_demand": "On-demand",
}

JobFailureReason = Literal[
    "image_pull_failed",
    "preempted",
    "start_failed",
    "stopped",
    "container_failed",
    "provider_failed",
]
"""Only preempted indicates loss of a spot VM. Other cancellations fall under stopped."""

JOB_FAILURE_LABELS: Final[dict[JobFailureReason, str]] = {
    "image_pull_failed": "the worker image could not be pulled",
    "preempted": "the spot (preemptible) VM was preempted",
    "start_failed": "the job could not start",
    "stopped": "the job was stopped from outside before it finished",
    "container_failed": "the worker container failed",
    "provider_failed": "the provider gave no cause TraceOme recognizes",
}

TargetSource = Literal["user_request", "paper_discovered", "database_resolved"]

ReviewAction = Literal["approve", "reject", "amend", "retry", "replan", "continue", "abort"]

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "unknown"]

ReferenceSourceKind = Literal["ncbi_datasets", "ncbi_eutils_fallback", "fake"]

ReviewKind = Literal[
    "gate1",
    "gate2",
    "gate3",
    "execution",
    "agent_work",
    "amendment_validation",
    "fault",
]

FeedLevel = Literal["key", "step", "quiet", "noise"]
StageName = Literal["planning", "execution", "investigation", "reporting"]
FeedPhase = Literal["request", StageName]

RunMode = Literal["live", "demo"]

RunState = Literal["paused", "completed", "stopped", "ready"]
"""Ready means the run can advance without a pending decision."""

AgentStage = StageName | Literal["agent"]

AGENT_STAGES: Final[Mapping[str, StageName]] = MappingProxyType(
    {
        "paper_reader": "planning",
        "reference_planner": "planning",
        "investigation_agent": "investigation",
        "report_explainer": "reporting",
    }
)

STAGE_LABELS: Final[dict[StageName, str]] = {
    "planning": "Planning",
    "execution": "Execution",
    "investigation": "Investigation",
    "reporting": "Reporting",
}

RunPathStageStatus = Literal["completed", "active", "paused", "stopped", "not_executed"]
