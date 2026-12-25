"""Derive claim verdicts and variant cards from recorded checks."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Literal

from pydantic import Field, StrictInt, StrictStr, model_validator

from traceome.domain.contracts import (
    Digest,
    JsonTuple,
    NonEmptyTuple,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_json_digest,
)
from traceome.domain.events import JourneyEvent
from traceome.domain.handoffs import TargetSite
from traceome.domain.observations import DifferenceTuple, ObservedTargetRow, require_alternatives
from traceome.domain.vocab import (
    CheckMethod,
    CheckOutcome,
    ClaimVerdict,
    DifferenceCode,
    UnreportedReason,
)

CLAIM_RECORDED_EVENT: Final = "ClaimRecorded"
CHECK_BATCH_RAN_EVENT: Final = "CheckBatchRan"

PLACING_METHODS: Final[tuple[CheckMethod, ...]] = (
    "rsid_vs_coords",
    "dbsnp_current",
    "assembly_on_run",
    "spdi_on_run",
)
"""Checks that can place a claim on the run, in precedence order: an rsID with stated coordinates
is placed by comparing both, never by the coordinates alone."""


class Claim(StrictFrozenContract):
    """One stated scientific fact. ``claim_id`` digests kind + the stated value + its source.

    The stated value is the F1-normalized ``TargetSite`` (closed hint shape, citations included),
    so the same statement from the same source is one claim however often it is restated.
    """

    claim_id: Digest
    kind: Literal["target_site"] = "target_site"
    stated: TargetSite

    @classmethod
    def of(cls, site: TargetSite) -> "Claim":
        stated = site.model_dump(mode="json")
        return cls(
            claim_id=canonical_json_digest({"kind": "target_site", "stated": stated}), stated=site
        )

    @model_validator(mode="after")
    def _id_is_the_digest(self) -> "Claim":
        expected = canonical_json_digest(
            {"kind": self.kind, "stated": self.stated.model_dump(mode="json")}
        )
        if self.claim_id != expected:
            raise ValueError("claim_id must digest the claim's kind and stated value")
        return self


class ClaimRecordedPayload(StrictFrozenContract):
    claims: NonEmptyTuple[Claim]


class RunPlacement(StrictFrozenContract):
    """Where a claim sits on the run: the gVCF header ``contig`` and, when known, NCBI's
    ``sequence`` accession for it (what ``ref_on_run_fasta`` reads)."""

    contig: OneLine
    position: StrictInt = Field(ge=1)
    ref: StrictStr | None = None
    alt: StrictStr | None = None
    sequence: OneLine | None = None
    spdi: OneLine | None = None
    record_alts: OneLineTuple = ()

    @model_validator(mode="after")
    def _distinct_alleles(self) -> "RunPlacement":
        require_alternatives(self.ref, self.alt, self.record_alts)
        return self


class ReferenceSpan(StrictFrozenContract):
    """The exact range and value returned by the reference check."""

    sequence: OneLine
    position: StrictInt = Field(ge=1)
    length: StrictInt = Field(ge=1)
    bases: OneLine

    @model_validator(mode="after")
    def _exact_length(self) -> "ReferenceSpan":
        if len(self.bases) != self.length:
            raise ValueError("The reference sequence must match the span length")
        return self


class CheckAnswer(StrictFrozenContract):
    """One checker's answer for one claim. ``note`` states both values when they differ."""

    claim_id: Digest
    outcome: CheckOutcome
    differences: DifferenceTuple = ()
    placement: RunPlacement | None = None
    note: Text | None = None
    reference_span: ReferenceSpan | None = None
    evidence_event_id: Uuid | None = None
    """The Journey event the check relied on (``researcher_approved``: the decision)."""
    removed: UnreportedReason | None = None
    """The latest Gate 2 decision determines whether this claim remains excluded."""

    @model_validator(mode="after")
    def _placement_only_on_pass(self) -> "CheckAnswer":
        if self.placement is not None and self.outcome != "pass":
            raise ValueError("only a passing check places a claim")
        span = self.reference_span
        if span is not None:
            if self.outcome not in ("pass", "conflict"):
                raise ValueError("Only a completed reference check records a span")
            if self.outcome == "pass" and (
                self.placement is None
                or self.placement.sequence != span.sequence
                or self.placement.position != span.position
                or (self.placement.ref and self.placement.ref.upper() != span.bases.upper())
            ):
                raise ValueError("Reference span differs from the checked placement")
        if self.removed is not None and (
            self.outcome != "not_applicable" or self.evidence_event_id is None
        ):
            raise ValueError("a removal is a not_applicable answer naming the removing decision")
        return self


class CheckBatch(StrictFrozenContract):
    """``CheckBatchRan`` payload: one checker over N claims, one answer per claim."""

    method: CheckMethod
    call_id: Uuid
    answers: NonEmptyTuple[CheckAnswer]

    @property
    def claim_ids(self) -> tuple[str, ...]:
        return tuple(a.claim_id for a in self.answers)

    @model_validator(mode="after")
    def _one_answer_per_claim(self) -> "CheckBatch":
        if len(set(self.claim_ids)) != len(self.answers):
            raise ValueError("a check batch answers each claim once")
        if self.method != "ref_on_run_fasta" and any(a.reference_span for a in self.answers):
            raise ValueError("Only a reference check can record a reference span")
        if self.method != "researcher_approved" and any(a.removed for a in self.answers):
            raise ValueError("only researcher_approved records a removal")
        return self


class Pointer(StrictFrozenContract):
    """An item inside a Journey event: ``(event_id, index)``."""

    event_id: Uuid
    index: StrictInt = Field(ge=0)


class CardCheck(StrictFrozenContract):
    """One check on a card: where its answer is, plus the outcome, codes and note copied from it."""

    method: CheckMethod
    reference_span: ReferenceSpan | None = Field(default=None, exclude_if=lambda v: v is None)
    outcome: CheckOutcome
    differences: DifferenceTuple = ()
    note: Text | None = None
    evidence_event_id: Uuid | None = None
    """Source event of the answer, including the decision for an approval."""
    removed: UnreportedReason | None = None
    """Gate 2 removal recorded on the approval answer."""
    at: Pointer


class VariantCard(StrictFrozenContract):
    """One claim's trail: pointers to its claim and check items plus the verdict derived from them.

    Values stay in the events pointed at; the verdict, placement and the copies on each check are
    derived for the readers (Stage 3, Gate 2, the report).
    """

    claim_id: Digest
    claim_at: Pointer
    stated: TargetSite
    checks: JsonTuple[CardCheck] = ()
    verdict: ClaimVerdict
    placement: RunPlacement | None = None

    @model_validator(mode="after")
    def _identity_and_placement(self) -> "VariantCard":
        if (self.placement is not None) != (self.verdict == "verified"):
            raise ValueError(
                "A verified card requires a placement and only a verified card may have one"
            )
        if self.claim_id != Claim.of(self.stated).claim_id:
            raise ValueError("The card's claim does not match its statement")
        return self

    def matches_row(self, row: ObservedTargetRow) -> bool:
        """Bind the row to its exact statement and the placement available at this revision."""
        location = self.placement or self.stated
        return (
            row.claim_id == self.claim_id
            and row.label == self.stated.label
            and row.gene == self.stated.gene
            and row.change == self.stated.change
            and row.stated_assembly == self.stated.stated_assembly
            and row.citations == self.stated.citations
            and row.verdict == self.verdict
            and row.differences == self.differences
            and row.contig == location.contig
            and row.position == location.position
            and row.expected_ref == location.ref
            and row.expected_alt == location.alt
            and row.record_alts == (self.placement.record_alts if self.placement else ())
        )

    @property
    def reference_bases(self) -> str | None:
        """The successful run-sequence check, also for targets with no stated REF."""
        return next(
            (
                c.reference_span.bases
                for c in self.checks
                if c.reference_span and c.outcome == "pass"
            ),
            None,
        )

    @property
    def differences(self) -> tuple[DifferenceCode, ...]:
        return tuple(dict.fromkeys(d for c in self.checks for d in c.differences))

    @property
    def notes(self) -> tuple[str, ...]:
        return tuple(c.note for c in self.checks if c.note)


def proposed_placement(answers: Mapping[CheckMethod, CheckAnswer]) -> RunPlacement | None:
    """Select the placement to check and to bind when the reference answer arrives."""
    for method in PLACING_METHODS:
        if (answer := answers.get(method)) and answer.placement:
            return answer.placement
    return None


def derive_verdict(
    answers: Mapping[CheckMethod, CheckAnswer],
) -> tuple[ClaimVerdict, RunPlacement | None]:
    """The single verdict rule. ``verified`` needs a placing check and the REF on the run sequence.

    Any conflict wins; otherwise a placement whose REF the run sequence confirmed is verified; an
    undecidable check leaves the claim ``unresolvable``; a claim nothing could check stays
    ``stated``.
    """
    if any(a.outcome == "conflict" for a in answers.values()):
        return "conflicted", None
    placed = proposed_placement(answers)
    ref = answers.get("ref_on_run_fasta")
    if placed is not None and ref is not None and ref.outcome == "pass":
        checked = ref.placement
        if checked and not placed.sequence and checked.sequence:
            placed = placed.validated_copy(update={"sequence": checked.sequence})
        if placed != checked:
            return "unresolvable", None
        return "verified", placed
    if any(a.outcome == "unresolvable" for a in answers.values()):
        return "unresolvable", None
    return "stated", None


def require_usable(card: VariantCard) -> RunPlacement:
    """The single fail-closed rule: only a ``verified`` claim has a placement anything may use."""
    if card.verdict != "verified":
        raise ValueError(f"claim {card.claim_id} is {card.verdict}, not verified; never observed")
    if card.placement is None:
        raise ValueError(f"claim {card.claim_id} has no run placement; never observed")
    return card.placement


type RecordedCheck = tuple[CheckMethod, CheckAnswer, Pointer]


class EvidenceIndex:
    """Every claim and its latest answer per checker, rebuilt in one pass over the Journey."""

    def __init__(self) -> None:
        self._claims: dict[str, tuple[Claim, Pointer]] = {}
        self._answers: dict[str, dict[CheckMethod, tuple[CheckAnswer, Pointer]]] = {}

    @classmethod
    def from_events(cls, events: Iterable[JourneyEvent]) -> "EvidenceIndex":
        index = cls()
        for event in events:
            index.apply(event)
        return index

    def apply(self, event: JourneyEvent) -> list[RecordedCheck]:
        """Update the current cards and return this event's answers before any are superseded."""
        if event.event_type == CLAIM_RECORDED_EVENT:
            recorded = ClaimRecordedPayload.model_validate(event.payload)
            self.add_claims(event.event_id, recorded.claims)
        elif event.event_type == CHECK_BATCH_RAN_EVENT:
            return self.add_batch(event.event_id, CheckBatch.model_validate(event.payload))
        return []

    def add_claims(self, event_id: str, claims: Sequence[Claim]) -> None:
        """Index the claims one ``ClaimRecorded`` event holds (the first record of a claim wins)."""
        for i, claim in enumerate(claims):
            self._claims.setdefault(claim.claim_id, (claim, Pointer(event_id=event_id, index=i)))

    def add_batch(self, event_id: str, batch: CheckBatch) -> list[RecordedCheck]:
        if any(answer.claim_id not in self._claims for answer in batch.answers):
            raise ValueError("Each check must follow its recorded claim")
        changes: list[RecordedCheck] = []
        for i, answer in enumerate(batch.answers):
            pointer = Pointer(event_id=event_id, index=i)
            self._answers.setdefault(answer.claim_id, {})[batch.method] = (answer, pointer)
            changes.append((batch.method, answer, pointer))
        return changes

    def has_claim(self, claim_id: str) -> bool:
        return claim_id in self._claims

    def claim_ids(self) -> tuple[str, ...]:
        """Every recorded claim id, in the order first recorded."""
        return tuple(self._claims)

    def answer(self, method: CheckMethod, claim_id: str) -> CheckAnswer | None:
        found = self._answers.get(claim_id, {}).get(method)
        return found[0] if found is not None else None

    def answers_for(self, claim_id: str) -> dict[CheckMethod, CheckAnswer]:
        """Current answers at this point in the Journey, before any later retries."""
        return {method: answer for method, (answer, _) in self._answers.get(claim_id, {}).items()}

    def card(self, claim_id: str) -> VariantCard:
        claim, at = self._claims[claim_id]
        recorded = self._answers.get(claim_id, {})
        verdict, placement = derive_verdict(self.answers_for(claim_id))
        return VariantCard(
            claim_id=claim_id,
            claim_at=at,
            stated=claim.stated,
            checks=tuple(
                CardCheck(
                    method=method,
                    outcome=answer.outcome,
                    reference_span=answer.reference_span,
                    differences=answer.differences,
                    note=answer.note,
                    evidence_event_id=answer.evidence_event_id,
                    removed=answer.removed,
                    at=pointer,
                )
                for method, (answer, pointer) in recorded.items()
            ),
            verdict=verdict,
            placement=placement,
        )

    def cards(self, claim_ids: Sequence[str]) -> tuple[VariantCard, ...]:
        return tuple(self.card(cid) for cid in claim_ids)
