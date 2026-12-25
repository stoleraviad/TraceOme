"""Resolve target claims to verified placements and retain failed checks."""

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from traceome.domain.evidence import (
    CheckBatch,
    Claim,
    EvidenceIndex,
    VariantCard,
    require_usable,
)
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import RunAssembly, TargetSite
from traceome.domain.ports import VariantSourcePort
from traceome.workflows.investigation.checkers import CheckContext, run_checks
from traceome.workflows.investigation.models import NormalizedTarget
from traceome.workflows.policies import INVESTIGATION_POLICY, InvestigationPolicy


@dataclass(frozen=True, slots=True)
class Placement:
    """The new evidence to record and the placements in original target order."""

    claims_event_id: str
    new_claims: tuple[Claim, ...]
    batches: tuple[CheckBatch, ...]
    targets: tuple[NormalizedTarget, ...]


def normalized_from_card(target_id: str, card: VariantCard) -> NormalizedTarget:
    """Read one ``NormalizedTarget`` off a card: the verified placement, else the stated values.

    ``require_usable`` is the one gate that hands out a run placement; an unverified card shows its
    stated values for display only and is never observed.
    """
    site = card.stated
    p = require_usable(card) if card.verdict == "verified" else None
    translation = next((c.note for c in card.checks if "assembly_differs" in c.differences), None)
    return NormalizedTarget(
        target_id=target_id,
        label=site.label,
        gene=site.gene,
        change=site.change,
        stated_assembly=site.stated_assembly,
        contig=p.contig if p is not None else site.contig,
        position=p.position if p is not None else site.position,
        ref=p.ref if p is not None else site.ref,
        alt=p.alt if p is not None else site.alt,
        spdi=p.spdi if p is not None else None,
        record_alts=p.record_alts if p is not None else (),
        reference_bases=card.reference_bases,
        claim_id=card.claim_id,
        verdict=card.verdict,
        differences=card.differences,
        note="; ".join(card.notes) or None,
        translation_note=translation,
        citations=site.citations,
    )


def place_targets(
    targets: Sequence[TargetSite],
    *,
    run_assembly: RunAssembly,
    header_contigs: Sequence[str],
    variants: VariantSourcePort,
    index: EvidenceIndex | None = None,
    approvals: Mapping[str, str] | None = None,
    retry_ids: frozenset[str] = frozenset(),
    policy: InvestigationPolicy = INVESTIGATION_POLICY,
) -> Placement:
    """Claim, check (cached per ``(method, claim_id)``) and read the cards of ``targets``.

    The approval receipts and retry selection are keyed by claim ID.
    """
    index = index if index is not None else EvidenceIndex()
    claims = tuple(Claim.of(t) for t in targets)
    claims_event_id = str(uuid.uuid4())
    new_claims = tuple({c.claim_id: c for c in claims if not index.has_claim(c.claim_id)}.values())
    index.add_claims(claims_event_id, new_claims)
    try:
        aliases = variants.fetch_eva_contig_aliases(run_assembly.accession) if claims else {}
    except ProviderError:
        aliases = {}
    ctx = CheckContext(
        run=run_assembly,
        header_contigs=frozenset(header_contigs),
        aliases=aliases,
        variants=variants,
        policy=policy,
        approvals=approvals or {},
    )
    batches = run_checks(claims, index=index, ctx=ctx, retry=retry_ids)
    cards = index.cards([c.claim_id for c in claims])
    return Placement(
        claims_event_id=claims_event_id,
        new_claims=new_claims,
        batches=batches,
        targets=tuple(normalized_from_card(f"T-{i + 1:04d}", card) for i, card in enumerate(cards)),
    )


def normalize_targets(
    targets: Sequence[TargetSite],
    *,
    run_assembly: RunAssembly,
    header_contigs: Sequence[str],
    variants: VariantSourcePort,
    policy: InvestigationPolicy = INVESTIGATION_POLICY,
) -> tuple[NormalizedTarget, ...]:
    """Place ``targets`` with a fresh evidence index (no Journey), in input order."""
    return place_targets(
        targets,
        run_assembly=run_assembly,
        header_contigs=header_contigs,
        variants=variants,
        policy=policy,
    ).targets
