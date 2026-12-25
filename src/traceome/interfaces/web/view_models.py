"""Project the current browser view and construct typed amendments."""

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from operator import attrgetter
from typing import Final, Literal

from pydantic import JsonValue

from traceome.domain.activity import FeedItem
from traceome.domain.comparison import ComparisonPlan
from traceome.domain.contracts import is_uuid
from traceome.domain.observations import ObservedTargetRow
from traceome.domain.ports import JobObservation
from traceome.domain.report import ReportEntryFact, ReportSections, RunPathStage
from traceome.domain.review_subjects import (
    AgentPauseSubject,
    AmbiguousRowItem,
    AmendmentValidationSubject,
    Gate1Subject,
    Gate2Subject,
    Gate3Subject,
    UnverifiedGroupItem,
    UnverifiedTargetItem,
)
from traceome.domain.steering import ReviewItem, label_key, review_selectors
from traceome.domain.vocab import (
    UNOBSERVED_KEYS,
    FeedLevel,
    GpuCapacity,
    RunPathStageStatus,
)
from traceome.interfaces.commands import PendingReviewView, RunOptions, RunSummary

RUN_PATH_STYLES: Final[dict[RunPathStageStatus, tuple[str, str]]] = {
    "completed": ("teal-8", "check_circle"),
    "active": ("primary", "autorenew"),
    "paused": ("amber-8", "front_hand"),
    "stopped": ("red-8", "block"),
    "not_executed": ("grey-5", "radio_button_unchecked"),
}
"""(Quasar color, Material icon) per Run Path stage status."""


def run_path_style(node: RunPathStage, *, active: bool) -> tuple[str, str]:
    """A node's (color, icon): a paused stage the run is already advancing past shows as active."""
    status: RunPathStageStatus = "active" if node.status == "paused" and active else node.status
    return RUN_PATH_STYLES[status]


def merge_feed_item(items: list[FeedItem], item: FeedItem) -> bool:
    """Insert or replace ``item`` in ``items`` ordered by ``seq``; return False iff unchanged.

    Canonical ``JourneyFeed`` items update in place when later events answer a review
    (``needs_you`` flips to False) or supersede a fact (``superseded_by_event_id`` is populated).
    """
    if not items or items[-1].seq < item.seq:
        items.append(item)
        return True
    index = item.seq - 1
    if index >= len(items) or items[index].seq != item.seq:
        index = bisect_left(items, item.seq, key=attrgetter("seq"))
    previous = items[index]
    if previous.seq != item.seq:
        items.insert(index, item)
    elif previous == item or previous.change_seq > item.change_seq:
        return False
    else:
        items[index] = item
    return True


def filter_feed_items(
    items: Sequence[FeedItem],
    levels: set[FeedLevel],
    *,
    query: str = "",
    reviews_only: bool = False,
) -> tuple[FeedItem, ...]:
    """Search the visible Journey levels, retaining their original sequence numbers."""
    phrase = query.strip().casefold()
    exact_id = is_uuid(phrase)

    def matches(item: FeedItem) -> bool:
        if item.level not in levels or (reviews_only and item.review_kind is None):
            return False
        if not phrase:
            return True
        if exact_id:
            return item.event_id == phrase
        if phrase.startswith("#") and phrase[1:].isdecimal():
            return phrase == f"#{item.seq}"
        fields = (
            item.event_id,
            item.event_type,
            item.phase,
            item.title,
            item.review_kind,
            item.stale_reason,
            *item.details,
        )
        return any(phrase in field.casefold() for field in fields if field)

    return tuple(item for item in items if matches(item))


def feed_lineage_label(item: FeedItem) -> str | None:
    """Render ``stale_reason`` and superseding lineage for a feed row (returns None if none)."""
    parts: list[str] = []
    if item.stale_reason:
        parts.append(f"stale: {item.stale_reason}")
    if item.supersedes_event_id:
        parts.append(f"replaces {item.supersedes_event_id[:8]}")
    if item.superseded_by_event_id:
        parts.append(f"replaced by {item.superseded_by_event_id[:8]}")
    return " · ".join(parts) if parts else None


def format_heartbeat(obs: JobObservation) -> str:
    """Format a Stage 2 ``JobObservation`` SSE heartbeat for the workspace status bar."""
    parts = [f"{obs.name} ({obs.job_id})", obs.status]
    if obs.reused:
        parts.append("reused")
    if obs.detail:
        parts.append(obs.detail)
    if obs.exit_code is not None:
        parts.append(f"exit {obs.exit_code}")
    return " · ".join(parts)


type _LocusRow = ObservedTargetRow | ReportEntryFact | AmbiguousRowItem


def format_entry_alleles(row: _LocusRow) -> str:
    """Label the target and the file independently, including a missing target REF."""
    values = []
    alt = None if isinstance(row, AmbiguousRowItem) else row.expected_alt
    if row.record_alts and not alt:
        alt = f"{','.join(row.record_alts)} (record)"
    if row.expected_ref or alt:
        values.append(f"expected {row.expected_ref or '?'}>{alt or '?'}")
    if row.observed_alt:
        ref = f"{row.observed_ref}>" if row.observed_ref else ""
        values.append(f"observed {ref}{row.observed_alt}")
    return " · ".join(values)


def format_locus_metrics(row: _LocusRow) -> str:
    """Show the literal file fields separately from whether the call is usable."""
    if isinstance(row, AmbiguousRowItem):
        position = f"{row.contig}:{row.position}" if row.contig and row.position else None
        status = "ambiguous_finding"
    else:
        position, status = row.position_label, row.status
    values = [position] if position else []
    genotype, depth, genotype_quality = row.genotype, row.depth, row.genotype_quality
    if genotype is not None or depth is not None or genotype_quality is not None:
        values.append(f"File GT {genotype if genotype is not None else '—'}")
        values.append(f"DP {depth if depth is not None else '—'}")
        values.append(f"GQ {genotype_quality if genotype_quality is not None else '—'}")
        if status is None or status in UNOBSERVED_KEYS:
            values.append("No genotype conclusion")
    else:
        values.append("No sample metrics recorded")
    return " · ".join(values)


def parse_gate1_subject(review: PendingReviewView) -> Gate1Subject:
    return Gate1Subject.model_validate(review.subject)


def parse_gate2_subject(review: PendingReviewView) -> Gate2Subject:
    return Gate2Subject.model_validate(review.subject)


def parse_gate3_subject(review: PendingReviewView) -> Gate3Subject:
    return Gate3Subject.model_validate(review.subject)


def parse_agent_pause_subject(review: PendingReviewView) -> AgentPauseSubject:
    return AgentPauseSubject.model_validate(review.subject)


def parse_amendment_validation_subject(review: PendingReviewView) -> AmendmentValidationSubject:
    return AmendmentValidationSubject.model_validate(review.subject)


def _split_lines(raw: str) -> list[str]:
    return [line.strip() for line in raw.splitlines() if line.strip()]


def whole_number(value: int | float | str | None, label: str, *, minimum: int = 0) -> int:
    """Accept whole browser values without rounding a researcher's threshold."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        value = int(value)
    text = str(value).strip()
    if text.isascii() and text.isdecimal() and len(text) <= 16 and minimum <= int(text) < 2**53:
        return int(text)
    raise ValueError(f"Enter a whole number of {minimum} or more for {label}.")


def replacement_lines(text: str, items: Sequence[ReviewItem]) -> dict[str, str]:
    selectors = review_selectors(items)
    seen: set[str] = set()
    changes: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        key, _, target = line.partition("=")
        key = key.strip()
        if not key or not target.strip():
            raise ValueError(f"Invalid replacement line (expected target_id=new_hint): {line!r}")
        row = selectors.get(label_key(key))
        identity = row.claim_id if row else label_key(key)
        if identity in seen:
            raise ValueError("Supply only one replacement per item.")
        changes[key] = target.strip()
        seen.add(identity)
    return changes


def build_gate1_amendment(
    *,
    reference_genome: str = "",
    targets_text: str = "",
    h100_disk_gib: int | float | None = None,
    cpu_disk_gib: int | float | None = None,
    gpu_timeout_seconds: int | float | None = None,
    cpu_timeout_seconds: int | float | None = None,
    bam_download: bool | None = None,
    duplicate_metrics: bool | None = None,
    gpu_capacity: GpuCapacity | None = None,
    drop_papers: bool = False,
    reset_execution_choices: bool = False,
) -> dict[str, JsonValue]:
    """Build a typed ``Gate1Amendment`` JSON object matching ``ExecutionChoices`` exactly."""
    payload: dict[str, JsonValue] = {}
    if reference_genome.strip():
        payload["reference_genome"] = reference_genome.strip()
    targets: list[JsonValue] = list(_split_lines(targets_text))
    if targets:
        payload["targets"] = targets
    choices: dict[str, JsonValue] = {}
    if h100_disk_gib is not None:
        choices["h100_disk_gib"] = whole_number(h100_disk_gib, "H100 disk", minimum=0)
    if cpu_disk_gib is not None:
        choices["cpu_disk_gib"] = whole_number(cpu_disk_gib, "CPU disk", minimum=0)
    if gpu_timeout_seconds is not None:
        choices["gpu_timeout_seconds"] = whole_number(gpu_timeout_seconds, "GPU timeout", minimum=0)
    if cpu_timeout_seconds is not None:
        choices["cpu_timeout_seconds"] = whole_number(cpu_timeout_seconds, "CPU timeout", minimum=0)
    if bam_download is not None:
        choices["bam_download"] = bam_download
    if duplicate_metrics is not None:
        choices["duplicate_metrics"] = duplicate_metrics
    if gpu_capacity:
        choices["gpu_capacity"] = gpu_capacity
    if choices:
        payload["execution_choices"] = choices
    if reset_execution_choices:
        payload["reset_execution_choices"] = True
    if drop_papers:
        payload["paper_artifacts"] = []
    return payload


def build_gate2_amendment(
    *,
    reconsider: Mapping[str, str] | None = None,
    drop_all_unresolved: bool = False,
    retry_all: bool = False,
    retry_targets: Sequence[str] = (),
    drop_targets: Sequence[str] = (),
    replace_targets: Mapping[str, str] | None = None,
    add_hints_text: str = "",
    minimum_depth: int | float | None = None,
    minimum_genotype_quality: int | float | None = None,
) -> dict[str, JsonValue]:
    """Build a typed ``Gate2Amendment`` JSON object from bulk + per-item form inputs."""
    payload: dict[str, JsonValue] = {}
    if reconsider:
        payload["reconsider"] = dict(reconsider)
    if drop_all_unresolved:
        payload["drop_all_unresolved"] = True
    if retry_all:
        payload["retry_targets"] = True
    elif retry_targets:
        retry_list: list[JsonValue] = [t.strip() for t in retry_targets if t.strip()]
        if retry_list:
            payload["retry_targets"] = retry_list
    cleaned_drops: list[JsonValue] = [t.strip() for t in drop_targets if t.strip()]
    if cleaned_drops:
        payload["drop_targets"] = cleaned_drops
    if replace_targets:
        cleaned_repl: dict[str, JsonValue] = {
            k.strip(): v.strip() for k, v in replace_targets.items() if k.strip() and v.strip()
        }
        if cleaned_repl:
            payload["replace_targets"] = cleaned_repl
    hints: list[JsonValue] = list(_split_lines(add_hints_text))
    if hints:
        payload["target_hints"] = hints
    if minimum_depth is not None:
        payload["minimum_depth"] = whole_number(minimum_depth, "DP", minimum=1)
    if minimum_genotype_quality is not None:
        payload["minimum_genotype_quality"] = whole_number(
            minimum_genotype_quality, "GQ", minimum=1
        )
    return payload


def build_gate3_amendment(
    *,
    excluded_target_ids_text: str = "",
    restore_target_ids_text: str = "",
    include_synthesis: bool | None = None,
    comparison: ComparisonPlan | Literal["clear"] | None = None,
) -> dict[str, JsonValue]:
    """Convert current report edits to a single, atomic amendment."""
    payload: dict[str, JsonValue] = {}

    def ids(text: str) -> list[str]:
        return [part.strip() for part in text.replace(",", "\n").splitlines() if part.strip()]

    excluded = ids(excluded_target_ids_text)
    restored = ids(restore_target_ids_text)
    if {x.casefold() for x in restored} & {x.casefold() for x in excluded}:
        raise ValueError("Choose either exclude or restore for each item.")
    if excluded:
        payload["excluded_target_ids"] = list(excluded)
    if restored:
        payload["restore_target_ids"] = list(restored)
    if include_synthesis is not None:
        payload["include_synthesis"] = include_synthesis
    if comparison is not None:
        payload["comparison"] = (
            comparison.model_dump(mode="json")
            if isinstance(comparison, ComparisonPlan)
            else comparison
        )
    return payload


def entries_by_target_id(sections: ReportSections) -> dict[str, ReportEntryFact]:
    """Index ``ReportSections.entries`` by ``target_id`` without re-grouping or re-counting."""
    return {entry.target_id: entry for entry in sections.entries}


def format_usd_cents(cents: int | None) -> str:
    """Format an integer USD-cent amount or ``—`` when unknown."""
    if cents is None:
        return "—"
    return f"${cents / 100:.2f}"


def should_show_setup_guide(options: RunOptions | None, runs: Sequence[RunSummary]) -> bool:
    """Show missing live prerequisites on a fresh workspace."""
    return options is not None and not options.setup.live_ready and not runs


__all__ = [
    "AgentPauseSubject",
    "AmbiguousRowItem",
    "AmendmentValidationSubject",
    "Gate1Subject",
    "Gate2Subject",
    "Gate3Subject",
    "RUN_PATH_STYLES",
    "UnverifiedGroupItem",
    "UnverifiedTargetItem",
    "build_gate1_amendment",
    "build_gate2_amendment",
    "build_gate3_amendment",
    "entries_by_target_id",
    "feed_lineage_label",
    "filter_feed_items",
    "format_entry_alleles",
    "format_heartbeat",
    "format_locus_metrics",
    "whole_number",
    "replacement_lines",
    "format_usd_cents",
    "merge_feed_item",
    "parse_agent_pause_subject",
    "parse_amendment_validation_subject",
    "parse_gate1_subject",
    "parse_gate2_subject",
    "parse_gate3_subject",
    "run_path_style",
    "should_show_setup_guide",
]
