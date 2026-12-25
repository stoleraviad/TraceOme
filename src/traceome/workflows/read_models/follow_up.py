"""Build a choice of starting points from verified records. No parent state is mutated."""

from collections import defaultdict
from collections.abc import Sequence

from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import EventPointer, JourneyEvent
from traceome.domain.handoffs import RunRequest, target_hint_problem
from traceome.domain.item_trace import ItemTrace
from traceome.domain.lineage import FollowUpChoice, ParentComparison, SourceKind, label_difference
from traceome.domain.observations import target_id_sort_key
from traceome.workflows.milestones import GROUNDED_REPORT_PUBLISHED_EVENT, RunMilestones


def selection_digest(choice: FollowUpChoice) -> str:
    return canonical_json_digest({"labels": list(choice.labels), "claims": list(choice.claim_ids)})


def starting_points(
    events: Sequence[JourneyEvent],
    state: RunMilestones,
    trace: ItemTrace,
) -> tuple[FollowUpChoice, ...]:
    """Offer named intake hints, each numbered table and only the included publication rows."""
    request = state.run_request
    report = state.published_report
    publication_event_id = state.grounded_report_event_id
    if (
        request is None
        or report is None
        or publication_event_id is None
        or trace.scope != "published"
    ):
        raise ValueError("Only the published parent supplies a starting point")
    by_id = {e.event_id: e for e in events}
    publication = by_id[publication_event_id]
    if (
        publication.event_type != GROUNDED_REPORT_PUBLISHED_EVENT
        or not (publication.journey_id == report.run_id == request.run_id == trace.run_id)
        or state.run_request_event_id != trace.request_event_id
        or report.report_id != trace.anchor_id
        or report.basis_digest != trace.basis_digest
    ):
        raise ValueError("Publication and item trace disagree")
    result = [
        FollowUpChoice(
            kind="intake",
            source=EventPointer.at(by_id[trace.request_event_id]),
            labels=request.target_hints,
        )
    ]
    tables: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    included: list[tuple[str, str, str]] = []
    for item in trace.items:
        for appearance in item.versions:
            row = appearance.observation
            tables[appearance.draft_event_id].append((row.target_id, row.label, row.claim_id))
        if item.current_target_id is not None and not item.excluded_from_report:
            included.append((item.current_target_id, item.card.stated.label, item.card.claim_id))

    def add(kind: SourceKind, event_id: str, rows: list[tuple[str, str, str]]) -> None:
        rows.sort(key=lambda row: target_id_sort_key(row[0]))
        labels = tuple(label for _, label, _ in rows)
        result.append(
            FollowUpChoice(
                kind=kind,
                source=EventPointer.at(by_id[event_id]),
                labels=labels,
                claim_ids=tuple(claim for _, _, claim in rows),
                needs_edit=tuple(label for label in labels if target_hint_problem(label)),
            )
        )

    for revision in trace.revisions:
        add("investigation", revision.draft_event_id, tables[revision.draft_event_id])
    add("publication", publication_event_id, included)
    return tuple(result)


def compare_requests(
    request: RunRequest,
    parent: RunRequest,
    choices: Sequence[FollowUpChoice],
    *,
    through: EventPointer,
    report_id: str,
    advanced: bool,
) -> ParentComparison:
    origin = request.origin
    if (
        origin is None
        or origin.parent_run_id != parent.run_id
        or origin.parent_run_id == request.run_id
    ):
        raise ValueError("Wrong parent")
    point = next((c for c in choices if c.source == origin.source), None)
    copied = origin.copied_paper_count
    if (
        origin.report_id != report_id
        or origin.publication != choices[-1].source
        or through != origin.through
        or point is None
        or origin.kind != point.kind
        or origin.selection_digest != selection_digest(point)
        or origin.source_count != len(point.labels)
        or origin.selection_changed != (point.labels != request.target_hints)
        or parent.fastq_inputs != request.fastq_inputs
        or parent.sample_id != request.sample_id
        or copied not in (0, len(parent.paper_artifacts))
        or len(request.paper_artifacts) < copied
        or any(
            (a.artifact_id, a.media_type, a.byte_count)
            != (b.artifact_id, b.media_type, b.byte_count)
            for a, b in zip(
                parent.paper_artifacts[:copied], request.paper_artifacts[:copied], strict=True
            )
        )
    ):
        raise ValueError("Child request does not match the recorded source")
    return ParentComparison(
        run_id=request.run_id,
        origin=origin,
        parent_advanced=advanced,
        parent_question=parent.research_question,
        research_question=request.research_question,
        source_labels=point.labels,
        proposed_labels=request.target_hints,
        added=label_difference(request.target_hints, point.labels),
        left_out=label_difference(point.labels, request.target_hints),
    )
