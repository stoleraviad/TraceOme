"""Replay Gate 2 edits against their original evidence and commit one observation table."""

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from traceome.domain.contracts import canonical_json
from traceome.domain.events import JourneyEvent
from traceome.domain.evidence import (
    CHECK_BATCH_RAN_EVENT,
    CLAIM_RECORDED_EVENT,
    CheckAnswer,
    CheckBatch,
    Claim,
    ClaimRecordedPayload,
    EvidenceIndex,
)
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import TargetSite, VerifiedExecutionOutputs
from traceome.domain.observations import (
    GVCF_OBSERVATION_TABLE_EVENT,
    FlankingRecord,
    GvcfObservationTablePayload,
    InvestigationTable,
    ObservationThresholds,
    ObservedTargetRow,
    UnreportedTarget,
    summarize_table,
)
from traceome.domain.ports import JourneyStore, VcfRegionQuery
from traceome.domain.review import ReviewReceipt
from traceome.workflows.amendments import AmendmentInvalid
from traceome.workflows.evidence import ObservationSourceError, reclassify_row
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.investigation.models import InvestigationDeps
from traceome.workflows.investigation.normalizer import place_targets
from traceome.workflows.investigation.observer import (
    ObservationContext,
    observe_targets_in_gvcf,
    read_sample_records,
)
from traceome.workflows.investigation.source import locate_gvcf, verified_input
from traceome.workflows.policies import InvestigationPolicy
from traceome.workflows.selection import QuestionRound, selection_for


@dataclass(frozen=True, slots=True)
class ReviewedTargets:
    """Gate 2 choices keyed by claim so a later table can safely renumber the rows."""

    targets: Mapping[str, TargetSite]
    approvals: Mapping[str, str]
    thresholds: ObservationThresholds
    retries: Mapping[str, frozenset[str]]
    removed: Mapping[str, UnreportedTarget]
    removed_sites: Mapping[str, TargetSite]
    notes: str
    feedback: tuple[str, ...]
    """Saved grouping digests put Gate 2 feedback before returns from reporting."""
    last_feedback: str | None
    questions: QuestionRound


def review_targets(
    receipts: Sequence[ReviewReceipt],
    *,
    since_draft: set[str],
    history: InvestigationHistory,
    base_targets: Sequence[TargetSite],
    approved_at: str | None,
    reference_genome: str,
    policy: InvestigationPolicy,
) -> ReviewedTargets:
    """Resolve each amendment against the table displayed for its decision."""
    targets = {Claim.of(t).claim_id: t for t in base_targets}
    min_dp = policy.minimum_depth
    min_gq = policy.minimum_genotype_quality
    notes: list[str] = []
    retries: dict[str, frozenset[str]] = {}
    approvals = dict.fromkeys(targets, approved_at) if approved_at else {}
    feedback: list[str] = []
    returns: list[str] = []
    last_feedback = None
    removed: dict[str, UnreportedTarget] = {}
    removed_sites: dict[str, TargetSite] = {}
    questions = QuestionRound()
    for receipt in receipts:
        dec = receipt.decision
        if receipt.requests_replan:
            last_feedback = "Stage 4 sent the run back for deeper checks"
            returns.append(receipt.decision_event_id)
            if dec.reason and receipt.decision_event_id in since_draft:
                notes.append(f"Returned from Stage 4 Reporting: {dec.reason}")
            continue
        if dec.action == "approve":
            questions = QuestionRound()
        if dec.action != "amend":
            continue
        original = history.for_review(receipt.request_event_id)
        try:
            selection = selection_for(
                receipt,
                original[1] if original else None,
                labels={} if original else {cid: t.label for cid, t in targets.items()},
                policy=policy,
            )
            changes = selection.apply_to(targets, reference_genome)
            amendment = selection.amendment
            selection.bind_questions(
                receipt,
                table_id=original[0] if original else None,
                questions=questions,
                already_presented=receipt.decision_event_id not in since_draft,
            )
        except AmendmentInvalid:
            if receipt is receipts[-1]:
                raise
            continue
        if amendment.reconsider:
            feedback.append(receipt.decision_event_id)
            last_feedback = "the researcher asked about specific items"

        removed_sites.update((cid, targets[cid]) for cid in changes.removed)
        removed.update(changes.unreported(targets, receipt.decision_event_id))
        targets = changes.targets
        approvals.update(dict.fromkeys(changes.added, receipt.decision_event_id))

        if amendment.retry_targets:
            retries[receipt.decision_event_id] = selection.retry

        if amendment.minimum_depth is not None:
            min_dp = amendment.minimum_depth
        if amendment.minimum_genotype_quality is not None:
            min_gq = amendment.minimum_genotype_quality
        if dec.reason and not amendment.model_dump(exclude_none=True):
            feedback.append(receipt.decision_event_id)
            last_feedback = "the researcher added a Gate 2 note"
            if receipt.decision_event_id in since_draft:
                notes.append(f"Researcher amendment: {dec.reason}")

    kept = targets.keys()
    return ReviewedTargets(
        targets=targets,
        thresholds=policy.thresholds(min_dp, min_gq),
        notes=" | ".join(notes),
        questions=questions,
        retries=retries,
        approvals={cid: approvals[cid] for cid in kept if cid in approvals},
        feedback=(*feedback, *returns),
        last_feedback=last_feedback,
        removed={k: v for k, v in removed.items() if k not in kept},
        removed_sites={k: v for k, v in removed_sites.items() if k not in kept},
    )


def _record_evidence(
    journey: JourneyStore,
    parents: tuple[str, ...],
    *,
    claims: tuple[Claim, ...],
    claims_event_id: str,
    batches: tuple[CheckBatch, ...],
) -> tuple[str, ...]:
    """Persist claims before their answers under the IDs already used by the evidence index."""
    if claims:
        event = journey.append(
            CLAIM_RECORDED_EVENT,
            ClaimRecordedPayload(claims=claims).model_dump(mode="json"),
            parent_ids=parents,
            event_id=claims_event_id,
        )
        parents = (event.event_id,)
    for batch in batches:
        event = journey.append(
            CHECK_BATCH_RAN_EVENT,
            batch.model_dump(mode="json"),
            parent_ids=parents,
            event_id=batch.call_id,
        )
        parents = (event.event_id,)
    return parents


def _sync_approvals(
    journey: JourneyStore,
    index: EvidenceIndex,
    selection: ReviewedTargets,
    parents: tuple[str, ...],
) -> tuple[tuple[str, ...], bool]:
    """Update each claim card with the decision that kept, changed or removed it."""
    answers: list[CheckAnswer] = []
    for cid, decision in selection.approvals.items():
        previous = index.answer("researcher_approved", cid)
        if previous is None:
            continue
        if previous.outcome != "pass" or previous.evidence_event_id != decision:
            answers.append(CheckAnswer(claim_id=cid, outcome="pass", evidence_event_id=decision))
    unrecorded = tuple(
        Claim(claim_id=cid, stated=site)
        for cid, site in selection.removed_sites.items()
        if not index.has_claim(cid)
    )
    for cid, gone in selection.removed.items():
        previous = index.answer("researcher_approved", cid)
        if previous is not None and (previous.removed, previous.evidence_event_id) == (
            gone.reason,
            gone.decision_event_id,
        ):
            continue
        answers.append(
            CheckAnswer(
                claim_id=cid,
                outcome="not_applicable",
                evidence_event_id=gone.decision_event_id,
                removed=gone.reason,
                note=f"{gone.label} {gone.reason.replace('_', ' ')} by the researcher",
            )
        )
    if not unrecorded and not answers:
        return parents, False

    claim_event = str(uuid.uuid4())
    index.add_claims(claim_event, unrecorded)
    batches = ()
    if answers:
        batch = CheckBatch(
            method="researcher_approved", call_id=str(uuid.uuid4()), answers=tuple(answers)
        )
        index.add_batch(batch.call_id, batch)
        batches = (batch,)
    tip = _record_evidence(
        journey, parents, claims=unrecorded, claims_event_id=claim_event, batches=batches
    )
    return tip, bool(answers)


class RecordedObservations(NamedTuple):
    """The table, its durable event and a bounded reader bound to the same proven input."""

    event: JourneyEvent
    table: InvestigationTable
    read_window: Callable[[VcfRegionQuery], tuple[FlankingRecord, ...]]


def record_table(
    selection: ReviewedTargets,
    outputs: VerifiedExecutionOutputs,
    history: InvestigationHistory,
    journey: JourneyStore,
    deps: InvestigationDeps,
    *,
    target_list_id: str,
    sample_id: str | None,
    source: str,
) -> RecordedObservations | None:
    """Reuse checked rows by claim. Only new placements and unapplied retries need the file."""
    vcf, index = locate_gvcf(outputs)
    if vcf is None:
        return None
    gvcf_uri = vcf.location
    base = history.latest_table(
        sample_id=sample_id,
        target_list_id=target_list_id,
        reference_genome=outputs.reference_genome,
        source=source,
    )
    base_event, base_table, applied = base if base else (None, None, ())
    old_rows = {row.claim_id: row for row in base_table.rows} if base_table else {}
    pending = selection.retries.keys() - set(applied)
    retry_ids = {
        cid
        for decision in pending
        for cid in selection.retries[decision]
        if cid in old_rows and old_rows[cid].verdict != "verified"
    }
    to_observe = [
        target
        for cid, target in selection.targets.items()
        if cid not in old_rows or cid in retry_ids
    ]
    try:
        evidence = EvidenceIndex.from_events(history.events)
    except ValueError as exc:
        raise ObservationSourceError("The recorded claims and checks are inconsistent.") from exc
    parents = (history.events[-1].event_id,) if history.events else ()
    parents, approvals_changed = _sync_approvals(journey, evidence, selection, parents)
    source_table = base_table
    fresh_rows: dict[str, ObservedTargetRow] = {}
    if to_observe or source_table is None:
        with verified_input(vcf, index, journey, deps, parents) as (local_index, parents):
            header = deps.biotools.read_vcf_header(
                gvcf_uri,
                index_path=local_index,
                s3_env=deps.s3_env,
            )
            if base_table is not None and header.samples != base_table.sample_names:
                raise ProviderError("semantic", "observation_sample_columns_changed")
            placement = place_targets(
                to_observe,
                run_assembly=outputs.run_assembly,
                header_contigs=header.contigs,
                variants=deps.variants,
                index=evidence,
                approvals=selection.approvals,
                retry_ids=frozenset(retry_ids),
                policy=deps.policy,
            )
            parents = _record_evidence(
                journey,
                parents,
                claims=placement.new_claims,
                claims_event_id=placement.claims_event_id,
                batches=placement.batches,
            )
            source_table = observe_targets_in_gvcf(
                placement.targets,
                ObservationContext(
                    header=header,
                    run_id=outputs.run_id,
                    target_list_id=target_list_id,
                    reference_genome=outputs.reference_genome,
                    vcf_uri=gvcf_uri,
                    index_path=local_index,
                    s3_env=deps.s3_env,
                    minimum_depth=selection.thresholds.minimum_depth,
                    minimum_genotype_quality=selection.thresholds.minimum_genotype_quality,
                    sample_id=sample_id,
                ),
                biotools=deps.biotools,
                policy=deps.policy,
            )
        fresh_rows = {row.claim_id: row for row in source_table.rows}

    rows: list[ObservedTargetRow] = []
    reclassified = 0
    for i, cid in enumerate(selection.targets, start=1):
        row = fresh_rows.get(cid)
        if row is None:
            old = old_rows[cid]
            row = reclassify_row(old, selection.thresholds)
            reclassified += row.key != old.key
        target_id = f"T-{i:04d}"
        if row.target_id != target_id:
            row = row.validated_copy(update={"target_id": target_id})
        rows.append(row)
    table = source_table.validated_copy(
        update={**selection.thresholds.model_dump(), "rows": tuple(rows)}
    )

    if base_event and base_table == table and not pending and not approvals_changed:
        table_event = base_event
    else:
        table_event_id = str(uuid.uuid4())
        body = canonical_json(table.model_dump(mode="json")).encode("utf-8")
        table_ref = deps.artifacts.put_bytes(
            body,
            media_type="application/json",
            journey_id=journey.journey_id,
            source_event_id=table_event_id,
        )
        if not table_ref.matches_bytes(body):
            raise ObservationSourceError("Stored observation table differs from the reviewed data")
        table_event = journey.append(
            GVCF_OBSERVATION_TABLE_EVENT,
            GvcfObservationTablePayload(
                vcf_uri=gvcf_uri,
                source=source,
                total_targets=len(table.rows),
                reference_genome=outputs.reference_genome,
                target_list_id=target_list_id,
                summary=summarize_table(table),
                base_table_event_id=base_event.event_id if base_event else None,
                retry_decision_ids=tuple(selection.retries),
                observed_targets=len(fresh_rows),
                reused_rows=len(table.rows) - len(fresh_rows),
                reclassified_rows=reclassified,
            ).model_dump(mode="json"),
            parent_ids=parents,
            artifact_references=(table_ref,),
            event_id=table_event_id,
        )

    def read_window(region: VcfRegionQuery) -> tuple[FlankingRecord, ...]:
        with verified_input(vcf, index, journey, deps, (table_event.event_id,)) as (path, _):
            return read_sample_records(
                deps.biotools,
                gvcf_uri,
                (region,),
                samples=table.sample_names,
                sample_id=table.selected_sample,
                index_path=path,
                s3_env=deps.s3_env,
            )

    return RecordedObservations(table_event, table, read_window)
