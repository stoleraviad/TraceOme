"""Apply Gate 1 decisions and explain which recorded work they invalidate."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from traceome.domain.assembly_names import ACCESSION_RE, assembly_key
from traceome.domain.contracts import canonical_json_digest, changed_inputs
from traceome.domain.events import ArtifactReference
from traceome.domain.proposal import CompiledProposal, PaperTargetsFact, ReferenceSelectedFact
from traceome.domain.review import ReviewReceipt, ReviewRequest
from traceome.domain.review_subjects import Gate1Subject
from traceome.workflows.amendments import AmendmentInvalid, ExecutionChoices
from traceome.workflows.selection import PlanningDecision, selecting_decision


@dataclass(frozen=True, slots=True)
class PlanningInputs:
    """Effective inputs and the decision IDs each planning fact depends on."""

    choices: ExecutionChoices | None
    papers: tuple[ArtifactReference, ...]
    required_accession: str | None = None
    required_assembly: str | None = None
    selection: PlanningDecision | None = None
    paper_decisions: tuple[tuple[str, str], ...] = ()
    reference_decisions: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()
    reject_reasons: tuple[str, ...] = ()
    rejected_accessions: tuple[str, ...] = ()
    rejected_targets: tuple[str, ...] = ()
    invalid: AmendmentInvalid | None = None
    index_route: str | None = None
    reuse_declined: bool = False

    @property
    def paper_inputs(self) -> dict[str, str]:
        return {
            "paper_artifacts": canonical_json_digest([p.artifact_id for p in self.papers]),
            "decisions": _decisions_digest(self.paper_decisions),
        }

    def reference_inputs(self, paper_notes: str) -> dict[str, str]:
        return {
            "paper_notes": canonical_json_digest(paper_notes),
            "decisions": _decisions_digest(self.reference_decisions),
        }

    @property
    def reader_notes(self) -> str:
        return " | ".join(
            n
            for n in (_rejected_line(self.rejected_targets), *self.reject_reasons, *self.notes)
            if n
        )

    @property
    def planner_notes(self) -> str:
        return " | ".join(
            n
            for n in (*self.notes, *self.reject_reasons, _rejected_line(self.rejected_accessions))
            if n
        )


def planning_inputs(
    receipts: Sequence[ReviewReceipt],
    *,
    positions: Mapping[str, int],
    requests: Mapping[str, ReviewRequest],
    base_choices: ExecutionChoices | None,
    base_papers: tuple[ArtifactReference, ...],
) -> PlanningInputs:
    """Apply valid Gate 1 decisions and execution replans in Journey order."""
    latest = receipts[-1] if receipts else None
    choices = base_choices
    papers = base_papers
    required_accession: str | None = None
    required_assembly: str | None = None
    paper_decisions: list[tuple[str, str]] = []
    reference_decisions: list[tuple[str, str]] = []

    accepted: list[PlanningDecision] = []

    def _papers_read(decision_id: str, why: str) -> None:
        paper_decisions.append((decision_id, why))
        reference_decisions.append((decision_id, why))

    notes: list[str] = []
    reject_reasons: list[str] = []
    rejected_accessions: list[str] = []
    rejected_targets: list[str] = []
    invalid: AmendmentInvalid | None = None
    reuse_declined = False
    index_route = None

    for receipt in receipts:
        dec = receipt.decision
        try:
            item = PlanningDecision.read(receipt, positions, requests)
        except AmendmentInvalid as exc:
            if receipt is latest:
                invalid = exc
            continue
        accepted.append(item)
        if (amendment := item.amendment) is not None:
            if amendment.index_route is not None:
                index_route = amendment.index_route
                reuse_declined = True
            if amendment.reference_genome is not None:
                index_route = None
                cleaned = amendment.reference_genome.strip()
                notes.append(f"Researcher amended reference_genome: {cleaned}")
                is_acc = ACCESSION_RE.fullmatch(cleaned) is not None
                required_accession = cleaned if is_acc else None
                required_assembly = None if is_acc else assembly_key(cleaned)
                rejected_accessions = [a for a in rejected_accessions if a != cleaned]
                reference_decisions.append(
                    (
                        receipt.decision_event_id,
                        f"the researcher amended the reference to {cleaned}",
                    )
                )
            if amendment.reset_execution_choices:
                choices = base_choices
            if amendment.execution_choices is not None:
                choices = amendment.execution_choices.apply_to(
                    choices if item.merge_choices else base_choices, merge=item.merge_choices
                )
            if amendment.reuse_stage2_outputs is not None:
                reuse_declined = not amendment.reuse_stage2_outputs
                if not reuse_declined:
                    index_route = None
            if amendment.paper_artifacts is not None:
                papers = amendment.paper_artifacts
                _papers_read(receipt.decision_event_id, "the researcher amended the papers")
            if dec.reason and not amendment.model_dump(exclude_none=True):
                _papers_read(receipt.decision_event_id, "the researcher added a Gate 1 note")
            if dec.reason:
                notes.append(f"Amendment note: {dec.reason}")
        elif dec.action == "reject":
            request = requests.get(receipt.request_event_id)
            if request is not None:
                rejected = Gate1Subject.model_validate(request.subject)
                if rejected.reference_genome not in rejected_accessions:
                    rejected_accessions.append(rejected.reference_genome)
                if required_accession == rejected.reference_genome:
                    required_accession = None
                if required_assembly == assembly_key(rejected.assembly_name):
                    required_assembly = None
                rejected_targets.extend(
                    item.label
                    for item in rejected.targets
                    if item.source == "paper_quote" and item.label not in rejected_targets
                )
            _papers_read(receipt.decision_event_id, "the researcher rejected the Gate 1 proposal")
            if dec.reason:
                reject_reasons.append(f"Rejection feedback: {dec.reason}")
        elif dec.action == "replan":
            _papers_read(receipt.decision_event_id, "Stage 2 sent the run back to planning")
            if dec.reason:
                notes.append(f"Replan note from Stage 2: {dec.reason}")

    selected = selecting_decision(accepted)
    return PlanningInputs(
        choices=choices,
        papers=papers,
        required_accession=required_accession,
        required_assembly=required_assembly,
        selection=selected,
        paper_decisions=tuple(paper_decisions),
        reference_decisions=tuple(reference_decisions),
        notes=tuple(notes),
        reject_reasons=tuple(reject_reasons),
        rejected_accessions=tuple(rejected_accessions),
        rejected_targets=tuple(rejected_targets),
        invalid=invalid,
        reuse_declined=reuse_declined,
        index_route=index_route,
    )


def _rejected_line(items: Sequence[str]) -> str | None:
    return f"rejected: {', '.join(items)}" if items else None


_INPUT_LABELS = {
    "paper_artifacts": "the papers changed",
    "paper_notes": "the paper targets it read changed",
    "reference": "the selected reference changed",
    "targets": "the target list changed",
    "parameters": "the execution parameters changed",
}


def _decisions_digest(decisions: Sequence[tuple[str, str]]) -> str:
    return canonical_json_digest([decision_id for decision_id, _ in decisions])


def stale_reason(
    previous: PaperTargetsFact | ReferenceSelectedFact | CompiledProposal | None,
    inputs: Mapping[str, str],
    decisions: Sequence[tuple[str, str]] = (),
) -> str | None:
    """The latest cumulative decision explains a change to the decision digest."""
    if previous is None:
        return None
    changed = changed_inputs(previous.inputs_digest, inputs)
    reasons = [
        decisions[-1][1] if name == "decisions" and decisions else _INPUT_LABELS.get(name, name)
        for name in changed
    ]
    return "; ".join(dict.fromkeys(reasons)) or None
