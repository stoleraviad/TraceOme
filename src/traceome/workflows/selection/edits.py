"""One interpretation of the names in an amendment for the stage and every later reader."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from traceome.domain.evidence import Claim
from traceome.domain.handoffs import TargetSite, parse_target_hint
from traceome.domain.observations import InvestigationTable, UnreportedTarget
from traceome.domain.review import ReviewReceipt
from traceome.domain.steering import (
    MAX_QUESTIONS,
    ItemQuestion,
    ReviewItem,
    label_key,
    review_selectors,
    unique_labels,
)
from traceome.domain.vocab import UnreportedReason
from traceome.workflows.amendments import (
    SELECTORS_CONTEXT,
    AmendmentFieldError,
    AmendmentInvalid,
    Gate2Amendment,
    amendable_fields,
    parse_amendment,
)
from traceome.workflows.policies import InvestigationPolicy

STAGE3_AMENDABLE_FIELDS = amendable_fields(Gate2Amendment)
AGENT_AMENDMENT = "Adjust targets or GQ/DP thresholds and resume investigation."


def review_items(table: InvestigationTable) -> tuple[ReviewItem, ...]:
    """Project displayed Gate 2 review items from one verified observation table."""
    return tuple(
        ReviewItem(
            claim_id=r.claim_id,
            label=r.label,
            target_id=r.target_id,
            status=r.key,
            verdict=r.verdict,
        )
        for r in table.rows
    )


def _invalid_question(detail: str) -> AmendmentInvalid:
    return AmendmentInvalid(
        "Gate 2",
        [AmendmentFieldError(field="reconsider", message=detail, error_type="question_scope")],
    )


@dataclass
class QuestionRound:
    """Active until approval. Only a question without a draft goes to a new attempt."""

    pending: dict[str, ItemQuestion] = field(default_factory=dict)
    earlier: set[str] = field(default_factory=set)

    def add(
        self,
        requested: Mapping[str, str],
        receipt: ReviewReceipt,
        *,
        table_id: str | None,
        by_selector: Mapping[str, ReviewItem],
        discarded: set[str],
        already_presented: bool,
    ) -> None:
        if not table_id:
            raise _invalid_question(
                "Reconsideration needs a recorded table. Wait for investigation review."
            )
        batch: dict[str, ItemQuestion] = {}
        for selector, text in requested.items():
            row = by_selector[label_key(selector)]
            if row.claim_id in discarded:
                raise _invalid_question(
                    f"{row.target_id} cannot be removed or replaced and reconsidered together"
                )
            if row.claim_id in batch:
                raise _invalid_question(
                    f"Ask one question per item. {row.target_id} was named twice."
                )
            question = ItemQuestion(
                request_event_id=receipt.request_event_id,
                decision_event_id=receipt.decision_event_id,
                table_event_id=table_id,
                claim_id=row.claim_id,
                label=row.label,
                selector=selector,
                original_target_id=row.target_id,
                target_id=row.target_id,
                asked_by=receipt.decision.decided_by,
                text=text,
            )
            receipt.verify_question(question)
            batch[row.claim_id] = question
        if already_presented:
            self.earlier.update(batch)
        elif len(self.pending.keys() | batch.keys()) > MAX_QUESTIONS:
            raise _invalid_question(
                f"At most {MAX_QUESTIONS} items can be reconsidered in one round."
            )
        else:
            self.pending.update(batch)

    def bind(self, table: InvestigationTable) -> tuple[tuple[ItemQuestion, ...], int]:
        active = {r.claim_id: r for r in table.rows}
        pending = tuple(
            q.validated_copy(update={"target_id": active[claim_id].target_id})
            for claim_id, q in self.pending.items()
            if claim_id in active
        )
        earlier = self.earlier.intersection(active).difference(self.pending)
        return pending, len(earlier)


@dataclass(frozen=True, slots=True)
class EditedTargets:
    targets: dict[str, TargetSite]
    added: frozenset[str]
    removed: Mapping[str, UnreportedReason]
    replaced_by: Mapping[str, str]

    def unreported(
        self, previous: Mapping[str, TargetSite], decision: str
    ) -> dict[str, UnreportedTarget]:
        return {
            cid: UnreportedTarget(
                label=previous[cid].label, claim_id=cid, reason=reason, decision_event_id=decision
            )
            for cid, reason in self.removed.items()
        }


@dataclass(frozen=True, slots=True)
class Selection:
    items: Mapping[str, ReviewItem]
    amendment: Gate2Amendment
    dropped: frozenset[str]
    replacements: Mapping[str, str]
    retry: frozenset[str]

    @property
    def removals(self) -> dict[str, UnreportedReason]:
        reasons: dict[str, UnreportedReason] = dict.fromkeys(self.dropped, "dropped_at_gate2")
        reasons.update(dict.fromkeys(self.replacements, "replaced_at_gate2"))
        return reasons

    def bind_questions(
        self,
        receipt: ReviewReceipt,
        *,
        table_id: str | None,
        questions: QuestionRound,
        already_presented: bool = False,
    ) -> None:
        """Bind any ``reconsider`` item questions from this selection before row renumbering."""
        if self.amendment.reconsider:
            questions.add(
                self.amendment.reconsider,
                receipt,
                table_id=table_id,
                by_selector=self.items,
                discarded=set(self.removals),
                already_presented=already_presented,
            )

    def apply_to(self, targets: Mapping[str, TargetSite], reference: str) -> EditedTargets:
        """Keep replacements in position and append new labels in request order."""
        leaving = self.removals
        if leaving.keys() - targets.keys():
            raise _invalid_replacement("An item to remove is outside the current selection")
        labels = {label_key(site.label) for cid, site in targets.items() if cid not in leaving}
        revised: dict[str, TargetSite] = {}
        added: set[str] = set()
        replaced_by: dict[str, str] = {}
        for cid, site in targets.items():
            if cid in self.dropped:
                continue
            if cid in self.replacements:
                site = parse_target_hint(self.replacements[cid], stated_assembly=reference)
                if label_key(site.label) in labels:
                    raise _invalid_replacement(
                        f"replacement {site.label} would duplicate a target the amendment keeps"
                    )
                labels.add(label_key(site.label))
                original, cid = cid, Claim.of(site).claim_id
                if original != cid:
                    replaced_by[original] = cid
                added.add(cid)
            revised[cid] = site
        for hint in self.amendment.target_hints or ():
            site = parse_target_hint(hint, stated_assembly=reference)
            if label_key(site.label) in labels:
                continue
            labels.add(label_key(site.label))
            cid = Claim.of(site).claim_id
            revised[cid] = site
            added.add(cid)
        return EditedTargets(
            revised,
            frozenset(added),
            {key: leaving[key] for key in targets if key in leaving and key not in revised},
            replaced_by,
        )


def selection_for(
    receipt: ReviewReceipt,
    table: InvestigationTable | None,
    *,
    labels: Mapping[str, str],
    policy: InvestigationPolicy | None = None,
) -> Selection:
    rows = review_items(table) if table is not None else ()
    selected = review_selectors(rows)
    if table is not None:
        lookup = {key: item.claim_id for key, item in selected.items()}
        shown = {key: item.target_id for key, item in selected.items()}
    else:
        lookup = unique_labels((label, cid) for cid, label in labels.items())
        shown = {key: labels[cid] for key, cid in lookup.items()}
    amendment = parse_amendment(
        Gate2Amendment,
        receipt.decision.amendments,
        gate="Gate 2",
        context={"policy": policy, SELECTORS_CONTEXT: shown},
    )

    def identity(selector: str) -> str:
        return lookup[label_key(selector)]

    unresolved = {r.claim_id for r in rows if r.verdict in {"stated", "unresolvable"}}
    drop = {identity(k) for k in amendment.drop_targets or ()}
    replacements = {identity(k): v for k, v in (amendment.replace_targets or {}).items()}
    if len(replacements) != len(amendment.replace_targets or ()):
        raise _invalid_replacement("Supply only one replacement per item")
    if drop & replacements.keys():
        raise _invalid_replacement("An item cannot be dropped and replaced at the same time")
    if amendment.drop_all_unresolved:
        drop.update(unresolved - replacements.keys())
    retry = amendment.retry_targets
    retry_ids = unresolved if retry is True else {identity(x) for x in retry or ()}
    return Selection(selected, amendment, frozenset(drop), replacements, frozenset(retry_ids))


def _invalid_replacement(message: str) -> AmendmentInvalid:
    return AmendmentInvalid(
        "Gate 2",
        [
            AmendmentFieldError(
                field="replace_targets", message=message, error_type="replacement_label_clash"
            )
        ],
    )
