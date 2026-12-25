"""Apply publication preferences by claim, always against the review that displayed each ID."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Self

from traceome.domain.comparison import ComparisonPlan, ReviewedComparison
from traceome.domain.contracts import canonical_json_digest
from traceome.domain.events import JourneyEvent
from traceome.domain.observations import InvestigationTable, ObservedTargetRow
from traceome.domain.report import (
    ExcludedTargetRecord,
    ReportPreference,
    ReportPreferences,
    ReportRow,
)
from traceome.domain.review import ReviewReceipt, ReviewRequest
from traceome.domain.review_subjects import Gate3Subject
from traceome.workflows.amendments import (
    SELECTORS_CONTEXT,
    AmendmentFieldError,
    AmendmentInvalid,
    Gate3Amendment,
    parse_amendment,
    rejected_amendments,
)
from traceome.workflows.comparison import evaluate
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.reporting.basis import ReportConservationError
from traceome.workflows.reporting.models import FrozenReportBasis


def _selectable_rows(
    table: InvestigationTable, *, outputs_event_id: str | None
) -> tuple[ReportRow, ...]:
    """Include all rows. A display number may change without changing the evidence."""
    context = {
        "reference": table.reference_genome,
        "input": table.vcf_uri,
        "outputs": outputs_event_id,
        "window": table.window_flank_bases,
        "samples": list(table.sample_names),
        **table.model_dump(mode="json", include={"selected_sample"}),
        "depth": table.minimum_depth,
        "quality": table.minimum_genotype_quality,
    }
    return tuple(
        ReportRow(
            claim_id=r.claim_id,
            label=r.label,
            target_id=r.target_id,
            status=r.key,
            verdict=r.verdict,
            evidence_digest=canonical_json_digest(
                {
                    **context,
                    "row": r.model_dump(mode="json", exclude={"target_id"}),
                }
            ),
        )
        for r in table.rows
    )


@dataclass(frozen=True)
class ReportReviews:
    """Only decisions from the reporting stage can change publication preferences."""

    requests: Mapping[str, ReviewRequest]
    receipts: tuple[ReviewReceipt, ...]
    rejected: frozenset[str]
    outputs_event_id: str | None

    @classmethod
    def from_history(cls, events: Sequence[JourneyEvent], state: RunMilestones) -> Self:
        return cls(
            state.reviews.requests_by_event,
            state.reviews.receipts_for_stage("reporting"),
            frozenset(rejected_amendments(events, state.reviews, "reporting")),
            state.verified_outputs_event_id,
        )

    def select(
        self,
        table: InvestigationTable,
        *,
        default_synthesis: bool,
        previous: FrozenReportBasis | None,
        investigation_digest: str,
    ) -> tuple[tuple[ReportRow, ...], ReportPreferences]:
        """Bind the displayed items and comparison to the same evidence at this cutoff."""
        rows = _selectable_rows(table, outputs_event_id=self.outputs_event_id)
        prefs = _report_preferences(
            rows,
            self,
            table,
            default_synthesis=default_synthesis,
            previous_report_id=previous.report_id if previous else None,
            investigation_changed=previous is not None
            and previous.investigation_digest != investigation_digest,
        )
        return rows, prefs


def _invalid(message: str, field: str = "restore_target_ids") -> AmendmentInvalid:
    return AmendmentInvalid(
        "Gate 3",
        [
            AmendmentFieldError(
                field=field,
                message=message,
                error_type="invalid_comparison" if field == "comparison" else "invalid_restoration",
            )
        ],
    )


def _remap(
    choices: dict[str, ReportPreference],
    rows: Sequence[ReportRow],
) -> None:
    current = {r.claim_id: r for r in rows}
    for cid, old in choices.items():
        row = current.get(cid)
        state = old.state
        if row is None:
            state = "absent"
        elif old.state != "expired" and (
            old.state == "absent" or old.evidence_digest != row.evidence_digest
        ):
            state = "changed"
        choices[cid] = old.validated_copy(
            update={"target_id": row.target_id if row else None, "state": state}
        )


def _included[T: ReportRow | ObservedTargetRow](
    rows: Sequence[T], choices: Mapping[str, ReportPreference]
) -> tuple[T, ...]:
    return tuple(
        r for r in rows if r.claim_id not in choices or choices[r.claim_id].state != "excluded"
    )


def _scope_digest(
    plan: ComparisonPlan, rows: Sequence[ReportRow], choices: Mapping[str, ReportPreference]
) -> str:
    selected = plan.select(_included(rows, choices))
    return canonical_json_digest([(r.target_id, r.claim_id, r.evidence_digest) for r in selected])


def _still_current(
    proposal: ReviewedComparison,
    rows: Sequence[ReportRow],
    choices: Mapping[str, ReportPreference],
) -> bool:
    try:
        return _scope_digest(proposal.plan, rows, choices) == proposal.scope_digest
    except ValueError:
        return False


def _apply(
    choices: dict[str, ReportPreference],
    receipt: ReviewReceipt,
    subject: Gate3Subject | None,
    reassigned: frozenset[str],
) -> tuple[bool | None, ReviewedComparison | Literal["clear"] | None]:
    decision = receipt.decision
    rows = {r.target_id.casefold(): r for r in subject.items} if subject else {}
    amendment = parse_amendment(
        Gate3Amendment,
        decision.amendments,
        gate="Gate 3",
        context={SELECTORS_CONTEXT: {key: row.target_id for key, row in rows.items()}},
    )
    exclude = {item.casefold() for item in amendment.excluded_target_ids or ()}
    restore = {item.casefold() for item in amendment.restore_target_ids or ()}
    if exclude & restore:
        raise _invalid("An item cannot be both excluded and restored in one amendment.")
    for key in restore:
        previous = choices.get(rows[key].claim_id)
        if previous is None or previous.action != "exclude":
            raise _invalid(f"{rows[key].target_id} has no preceding exclusion.")
    for key, row in rows.items():
        if key not in exclude and key not in restore:
            continue
        action: Literal["exclude", "restore"] = "exclude" if key in exclude else "restore"
        choices[row.claim_id] = ReportPreference(
            claim_id=row.claim_id,
            label=row.label,
            original_target_id=row.target_id,
            target_id=row.target_id,
            action=action,
            state="excluded" if action == "exclude" else "restored",
            evidence_digest=row.evidence_digest,
            request_event_id=receipt.request_event_id,
            decision_event_id=receipt.decision_event_id,
            decided_by=decision.decided_by,
            reason=decision.reason,
        )
    if isinstance(amendment.comparison, ComparisonPlan):
        if subject is None or subject.thresholds is None:
            raise _invalid("A comparison needs a draft with the recorded limits.", "comparison")
        try:
            plan = amendment.comparison
            if subject.format_version or plan.claims:
                plan = plan.bind(_included(subject.items, choices), reassigned=reassigned)
            digest = _scope_digest(plan, subject.items, choices)
        except ValueError as exc:
            raise _invalid(str(exc), "comparison") from exc
        return amendment.include_synthesis, ReviewedComparison(
            plan=plan,
            request_event_id=receipt.request_event_id,
            decision_event_id=receipt.decision_event_id,
            decided_by=decision.decided_by,
            scope_digest=digest,
            reviewed_minima=subject.thresholds.minima,
            result=None,
        )
    return amendment.include_synthesis, amendment.comparison


def _report_preferences(
    rows: Sequence[ReportRow],
    reviews: ReportReviews,
    table: InvestigationTable,
    *,
    default_synthesis: bool,
    previous_report_id: str | None,
    investigation_changed: bool,
) -> ReportPreferences:
    """Rejected amendments never apply in part. A correction uses the same original numbers."""
    choices: dict[str, ReportPreference] = {}
    synthesis, source = default_synthesis, None
    subject: Gate3Subject | None = None
    proposal: ReviewedComparison | None = None
    active = False
    original_claims: dict[str, str] = {}
    reassigned: set[str] = set()
    for receipt in reviews.receipts:
        request = reviews.requests[receipt.request_event_id]
        if request.kind == "gate3":
            subject = Gate3Subject.model_validate(request.subject)
            for item in subject.items:
                if original_claims.setdefault(item.target_id, item.claim_id) != item.claim_id:
                    reassigned.add(item.target_id)
            _remap(choices, subject.items)
            if proposal and active:
                active = _still_current(proposal, subject.items, choices)
            if receipt.decision.action == "approve":
                choices = {
                    cid: choice.validated_copy(update={"state": "expired"})
                    for cid, choice in choices.items()
                }
                synthesis, source = default_synthesis, None
                proposal = None
        if receipt.decision.action != "amend" or receipt.decision_event_id in reviews.rejected:
            continue
        try:
            setting, change = _apply(choices, receipt, subject, frozenset(reassigned))
        except AmendmentInvalid as exc:
            if receipt is reviews.receipts[-1]:
                raise
            raise ReportConservationError(
                f"An earlier amendment has no recorded rejection · {exc}"
            ) from exc
        if change is not None:
            proposal = change if isinstance(change, ReviewedComparison) else None
            active = proposal is not None
        if setting is not None:
            synthesis = setting
            source = receipt
    _remap(choices, rows)
    if proposal and active and _still_current(proposal, rows, choices):
        result = evaluate(proposal.plan, _included(table.rows, choices), table.minima)
        proposal = proposal.validated_copy(update={"result": result})
    return ReportPreferences(
        comparison=proposal,
        previous_report_id=previous_report_id,
        investigation_changed=investigation_changed,
        include_synthesis=synthesis,
        synthesis_decision_event_id=source.decision_event_id if source else None,
        synthesis_decided_by=source.decision.decided_by if source else None,
        synthesis_reason=source.decision.reason if source else None,
        items=tuple(choices.values()),
    )


def exclusions(prefs: ReportPreferences) -> tuple[ExcludedTargetRecord, ...]:
    return tuple(
        ExcludedTargetRecord(
            target_id=item.target_id, label=item.label, reason=item.reason or "No reason supplied."
        )
        for item in prefs.items
        if item.target_id is not None and item.state == "excluded"
    )
