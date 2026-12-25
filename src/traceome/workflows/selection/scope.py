"""Compare the original request and the proposed scope without inferring scientific identity."""

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import JourneyEvent
from traceome.domain.evidence import Claim
from traceome.domain.handoffs import RunRequest, TargetSite, parse_target_hint
from traceome.domain.proposal import PaperTargetsFact, ReferenceSelectedFact
from traceome.domain.provenance import AgentNoteTuple, agent_note
from traceome.domain.request_scope import (
    PaperCoverageTuple,
    RequestScope,
    ScopeReading,
    TargetProvenance,
    coverage_warnings,
)
from traceome.domain.review import ReviewReceipt, ReviewRequest
from traceome.domain.review_subjects import Gate1Subject
from traceome.domain.steering import label_key
from traceome.workflows.amendments import SELECTORS_CONTEXT, Gate1Amendment, parse_amendment


@dataclass(frozen=True, slots=True)
class ReadingSource:
    """A recorded contribution to Gate 1 and the attempt that supplied it."""

    event: JourneyEvent
    fact: PaperTargetsFact | ReferenceSelectedFact

    @property
    def role(self) -> Literal["paper_reader", "reference_planner"]:
        return "paper_reader" if isinstance(self.fact, PaperTargetsFact) else "reference_planner"

    @property
    def run_id(self) -> str:
        if len(self.event.parent_ids) != 1:
            raise ValueError("Missing planning attempt for a selection")
        return self.event.parent_ids[0]


def planning_readings(
    paper: JourneyEvent | None, reference: JourneyEvent | None
) -> tuple[ReadingSource, ...]:
    """The reference planner's saved inputs identify whether a paper still applies."""
    if reference is None:
        return ()
    fact = ReferenceSelectedFact.model_validate(reference.payload)
    planner = ReadingSource(reference, fact)
    context = fact.inputs_digest.get("paper_notes")
    if context == canonical_json_digest(""):
        return (planner,)
    if paper is None:
        raise ValueError("Missing paper in the recorded plan")
    read = PaperTargetsFact.model_validate(paper.payload)
    if context != canonical_json_digest(read.reference_notes):
        raise ValueError("The paper and reference plan disagree")
    return ReadingSource(paper, read), planner


def planning_notes(readings: Sequence[ReadingSource]) -> AgentNoteTuple:
    return tuple(
        note
        for r in readings
        if (note := agent_note(r.role, r.fact.rationale, r.run_id)) is not None
    )


@dataclass(frozen=True, slots=True)
class PlanningDecision:
    """A planning receipt interpreted against the last Gate 1 the researcher saw."""

    receipt: ReviewReceipt
    amendment: Gate1Amendment | None
    targets: tuple[str, ...] | None
    merge_choices: bool = False

    @classmethod
    def read(
        cls,
        receipt: ReviewReceipt,
        positions: Mapping[str, int],
        requests: Mapping[str, ReviewRequest],
    ) -> "PlanningDecision":
        decision = receipt.decision
        if decision.action != "amend":
            return cls(receipt, None, None)
        at = positions[receipt.decision_event_id]
        before = max(
            (
                (positions[uid], request)
                for uid, request in requests.items()
                if request.kind == "gate1" and positions.get(uid, at) < at
            ),
            key=lambda pair: pair[0],
            default=None,
        )
        shown = {}
        prior = Gate1Subject.model_validate(before[1].subject) if before else None
        if prior and decision.amendments.get("paper_artifacts") is None:
            shown = {label_key(label): label for label in prior.target_labels}
        edit = parse_amendment(
            Gate1Amendment,
            decision.amendments,
            gate="Gate 1",
            context={SELECTORS_CONTEXT: shown},
        )
        targets = None
        if edit.targets is not None:
            targets = tuple(shown.get(label_key(t), " ".join(t.split())) for t in edit.targets)
        return cls(receipt, edit, targets, prior is not None and prior.execution_edit == "merge")


def selecting_decision(decisions: Sequence[PlanningDecision]) -> PlanningDecision | None:
    """Explicit labels override paper defaults until a later decision resets the list."""
    for item in reversed(decisions):
        decision, edit = item.receipt.decision, item.amendment
        if decision.action in {"reject", "replan"}:
            return None
        if edit is None:
            continue
        if item.targets is not None:
            return item
        if edit.paper_artifacts is not None or (
            decision.reason and not edit.model_dump(exclude_none=True)
        ):
            return None
    return None


def effective_targets(
    papers: Sequence[TargetSite],
    *,
    hints: Sequence[str],
    rejected: Sequence[str],
    selection: PlanningDecision | None,
    stated_assembly: str,
    previous: Sequence[TargetSite],
) -> tuple[TargetSite, ...]:
    """Bind editable labels once. An intake coordinate always keeps the requested alleles."""
    excluded = {label_key(label) for label in rejected}
    defaults = {label_key(t.label): t for t in papers if label_key(t.label) not in excluded}
    for hint in hints:
        named = parse_target_hint(hint, stated_assembly=stated_assembly)
        key = label_key(hint)
        if named.position is not None or key not in defaults:
            defaults[key] = named
    if selection is None or selection.targets is None:
        return tuple(defaults.values())
    pool = {label_key(t.label): t for t in papers}
    if selection.amendment is None or selection.amendment.paper_artifacts is None:
        pool.update((label_key(t.label), t) for t in previous)
    pool.update(defaults)
    chosen: dict[str, TargetSite] = {}
    for label in selection.targets:
        key = label_key(label)
        if key not in chosen:
            chosen[key] = pool.get(key) or parse_target_hint(label, stated_assembly=stated_assembly)
    return tuple(chosen.values())


def compare_scope(
    request: RunRequest,
    targets: Sequence[TargetSite],
    *,
    request_event_id: str | None,
    last_selection_event_id: str | None,
    readings: Sequence[ReadingSource],
) -> RequestScope:
    named = {label_key(label) for label in request.target_hints}
    selected = {label_key(t.label) for t in targets}
    unmatched = tuple(label for label in request.target_hints if label_key(label) not in selected)
    added = tuple(t.label for t in targets if label_key(t.label) not in named)
    cautions: list[str] = []
    if unmatched:
        cautions.append(
            "Some originally named labels are outside this proposal. Check the selection."
        )
    if not targets:
        cautions.append("No items are selected. Check whether this plan answers the question.")
    if any(t.source == "paper_discovered" and label_key(t.label) not in named for t in targets):
        cautions.append(
            "Check that the paper findings belong in the investigation or narrow the list."
        )
    question = request.research_question
    parts: list[ScopeReading] = []
    coverage: PaperCoverageTuple = ()
    for reading in readings:
        fact = reading.fact
        if isinstance(fact, PaperTargetsFact):
            coverage = fact.coverage
            cautions.extend(coverage_warnings(coverage))
        for part in fact.question_parts:
            start = question.find(part.excerpt)
            unique = start >= 0 and start == question.rfind(part.excerpt)
            missing = tuple(label for label in part.labels if label_key(label) not in selected)
            parts.append(
                ScopeReading(
                    role=reading.role,
                    run_event_id=reading.run_id,
                    part=part,
                    excerpt_start=start if unique else None,
                    unmatched=missing,
                )
            )
            if not unique:
                cautions.append(
                    "An agent quotation could not be located uniquely in the original question."
                )
            if missing:
                cautions.append("An interpretation refers to labels outside the proposal.")
            if part.intent in {"conditional", "source_only", "background", "unclear"}:
                cautions.append(
                    "Astra identified a possible constraint. Check it before authorizing sample work."
                )
    return RequestScope(
        request_event_id=request_event_id,
        question=question,
        named=request.target_hints,
        paper_coverage=coverage,
        unmatched=unmatched,
        additional=added,
        last_selection_event_id=last_selection_event_id,
        readings=tuple(parts),
        cautions=tuple(dict.fromkeys(cautions)),
    )


@dataclass(frozen=True, slots=True)
class SelectionIdentity:
    targets_basis_digest: str
    target_list_id: str
    request_id: str


def selection_identity(
    run_id: str, plan_digest: str, targets: Sequence[TargetSite], proposal_revision: int
) -> SelectionIdentity:
    """Execution can be reused across selections. Each ordered proposal gets its own review."""
    targets_basis = {
        "run_id": run_id,
        "targets": [t.model_dump(mode="json") for t in targets],
        "proposal_revision": proposal_revision,
    }
    targets_basis_digest = canonical_json_digest(targets_basis)
    target_list_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"traceome:targets:{targets_basis_digest}"))

    request_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"traceome:gate1:{run_id}:{plan_digest}:{targets_basis_digest}:{proposal_revision}",
        )
    )
    return SelectionIdentity(targets_basis_digest, target_list_id, request_id)


def target_provenance(
    targets: Sequence[TargetSite],
    *,
    scope: RequestScope,
) -> tuple[TargetProvenance, ...]:
    """Identify the source of each selected target and preserve cited wording."""
    named = {label_key(label) for label in scope.named}
    items: list[TargetProvenance] = []
    for target in targets:
        claim_id = Claim.of(target).claim_id
        if target.source == "paper_discovered" and target.citations:
            cited = target.citations[0]
            location = target.label
            if target.position is not None:
                location = f"{target.contig}:{target.position}"
                if target.ref or target.alt:
                    location += f" {target.ref or '?'}>{target.alt or '?'}"
            elif target.gene:
                location = f"{target.gene} {target.change or ''}".strip()

            items.append(
                TargetProvenance(
                    label=target.label,
                    claim_id=claim_id,
                    source="paper_quote",
                    proposed_site=f"{target.stated_assembly or 'assembly unstated'} · {location}",
                    quote=cited.line,
                    assembly_quote=next(
                        (c.line for c in target.citations[1:] if c.value == target.stated_assembly),
                        None,
                    ),
                    quote_source_event_id=cited.source_event_id,
                )
            )
        elif target.source == "user_request":
            items.append(
                TargetProvenance(
                    label=target.label,
                    claim_id=claim_id,
                    source="researcher_hint",
                    hint_origin=(
                        "gate1_amendment"
                        if scope.last_selection_event_id and label_key(target.label) not in named
                        else "run_request"
                    ),
                )
            )
        else:
            items.append(TargetProvenance(label=target.label, claim_id=claim_id, source="database"))
    return tuple(items)
