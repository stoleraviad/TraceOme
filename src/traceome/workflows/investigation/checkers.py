"""Batch placement, assembly and sequence checks for investigation claims."""

import re
import uuid
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

from traceome.domain.assembly_names import assembly_key, is_accession, match_contig
from traceome.domain.evidence import (
    CheckAnswer,
    CheckBatch,
    Claim,
    EvidenceIndex,
    ReferenceSpan,
    RunPlacement,
    proposed_placement,
)
from traceome.domain.faults import ProviderError
from traceome.domain.grounding import HGVS_RE, RSID_RE
from traceome.domain.handoffs import RunAssembly, TargetSite
from traceome.domain.observations import same_allele
from traceome.domain.ports import VariantPlacement, VariantSourcePort
from traceome.domain.vocab import CheckMethod
from traceome.workflows.policies import InvestigationPolicy

_SEQUENCE_RE = re.compile(r"^[A-Z]{1,2}_?[0-9]+\.[0-9]+$")

CHECK_ORDER: tuple[CheckMethod, ...] = (
    "researcher_approved",
    "dbsnp_current",
    "rsid_vs_coords",
    "assembly_on_run",
    "spdi_on_run",
    "ref_on_run_fasta",
)


def rsid_of(site: TargetSite) -> str | None:
    match = RSID_RE.search(site.label) or (RSID_RE.search(site.change) if site.change else None)
    return match.group(1).lower() if match is not None else None


def hgvs_of(site: TargetSite) -> str | None:
    match = HGVS_RE.search(site.change or site.label)
    return match.group(1) if match is not None else None


@dataclass(frozen=True, slots=True)
class _Record:
    """``rsid``'s current dbSNP record after following merges."""

    asked: str
    state: Literal["current", "absent", "withdrawn", "split", "cycle", "fault"]
    current: str
    placements: tuple[VariantPlacement, ...] = ()
    chain: tuple[str, ...] = ()
    note: str | None = None


@dataclass
class CheckContext:
    """Share run identity, file contigs and cached source lookups across a batch."""

    run: RunAssembly
    header_contigs: frozenset[str]
    aliases: Mapping[str, str]
    variants: VariantSourcePort
    policy: InvestigationPolicy
    approvals: Mapping[str, str] = field(default_factory=dict)
    """claim_id -> the decision event that approved the claim's target (``researcher_approved``)."""
    _records: dict[str, _Record] = field(default_factory=dict)
    _eva: dict[str, tuple[VariantPlacement, ...] | ProviderError] = field(default_factory=dict)
    _stated_aliases: dict[str, Mapping[str, str] | ProviderError] = field(default_factory=dict)

    def denotes_run(self, stated: str) -> bool:
        """``stated`` is the run's accession, its paired accession, or the record's name."""
        cleaned = stated.strip()
        if cleaned in self.run.accessions:
            return True
        return self.run.assembly_name is not None and assembly_key(cleaned) == assembly_key(
            self.run.assembly_name
        )

    def sequence_for(self, contig: str) -> str | None:
        """NCBI's sequence accession for a run contig (EVA aliases are ``{accession: name}``)."""
        if _SEQUENCE_RE.fullmatch(contig) and not is_accession(contig):
            return contig
        found = sorted(
            key
            for key, name in self.aliases.items()
            if match_contig(contig, frozenset({name}), {}) is not None
            or match_contig(name, frozenset({contig}), {}) is not None
        )
        refseq = [k for k in found if k.startswith(("NC_", "NT_", "NW_"))]
        return (refseq or found or [None])[0]

    def on_run_sequence(self, sequence: str) -> str | None:
        """The header contig for an NCBI sequence that belongs to the run, else ``None``."""
        if sequence not in self.aliases and sequence not in self.header_contigs:
            return None
        return match_contig(sequence, self.header_contigs, self.aliases)

    def parallel[K: Hashable, V](self, fn: Callable[[K], V], keys: Iterable[K]) -> dict[K, V]:
        distinct = list(dict.fromkeys(keys))
        if not distinct:
            return {}

        workers = max(1, min(self.policy.lookups_in_flight, len(distinct)))
        if workers == 1:
            return {k: fn(k) for k in distinct}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return dict(zip(distinct, pool.map(fn, distinct), strict=True))

    def records(self, rsids: Iterable[str]) -> dict[str, _Record]:
        todo = [r for r in dict.fromkeys(rsids) if r not in self._records]
        self._records.update(self.parallel(self._follow, todo))
        return self._records

    def _follow(self, rsid: str) -> _Record:
        """Follow an unambiguous merge chain to the current record."""
        chain = [rsid]
        current = rsid
        while True:
            try:
                if len(chain) > 32:
                    raise ProviderError("semantic", "refsnp_merge_limit_reached")
                placements = self.variants.fetch_refsnp(current)
                if any(p.variant_id.casefold() != current.casefold() for p in placements):
                    raise ProviderError("semantic", "refsnp_identity_mismatch")
                return _Record(
                    asked=rsid,
                    state="current",
                    current=current,
                    placements=placements,
                    chain=tuple(chain),
                )
            except ProviderError as exc:
                state = exc.evidence.get("state")
                into = exc.evidence.get("merged_into")
                if state == "withdrawn":
                    note = f"dbSNP lists {current} as withdrawn"
                    return _Record(rsid, "withdrawn", current, chain=tuple(chain), note=note)
                if state != "merged" or not isinstance(into, list) or not into:
                    note = f"dbSNP {current} ({exc.fault_class}: {exc.detail})"
                    return _Record(rsid, "fault", current, chain=tuple(chain), note=note)
                targets = [str(t) for t in into]
                if len(targets) > 1:
                    note = f"dbSNP merged {current} into several records: {', '.join(targets)}"
                    return _Record(rsid, "split", current, chain=tuple(chain), note=note)
                if targets[0] in chain:
                    note = "dbSNP merge records form a cycle: " + " -> ".join((*chain, targets[0]))
                    return _Record(rsid, "cycle", current, chain=tuple(chain), note=note)
                current = targets[0]
                chain.append(current)

    def stated_aliases(self, assembly: str) -> Mapping[str, str] | ProviderError:
        """EVA's contig names for a *stated* (non-run) assembly, read once per assembly."""
        if assembly not in self._stated_aliases:
            try:
                self._stated_aliases[assembly] = self.variants.fetch_eva_contig_aliases(assembly)
            except ProviderError as exc:
                self._stated_aliases[assembly] = exc
        return self._stated_aliases[assembly]

    def eva(self, rsid: str) -> tuple[VariantPlacement, ...] | ProviderError:
        if rsid not in self._eva:
            try:
                placements = self.variants.fetch_eva_variant(self.run.accession, rsid)
                if any(p.variant_id.casefold() != rsid.casefold() for p in placements):
                    raise ProviderError("semantic", "eva_clustered_identity_mismatch")
                self._eva[rsid] = placements
            except ProviderError as exc:
                self._eva[rsid] = exc
        return self._eva[rsid]


_UNANCHORED = "An insertion or deletion requires an equivalent anchored file allele"


@dataclass(frozen=True, slots=True)
class _UnmatchedPlacements:
    """Source contigs on the run assembly that could not be linked to the file."""

    contigs: frozenset[str]

    def explain(self, rsid: str, run: RunAssembly) -> str:
        if not self.contigs:
            return f"No placement found for {rsid} on {run.label}"
        name = next(iter(self.contigs)) if len(self.contigs) == 1 else "any source contig"
        return (
            f"{rsid} has a placement on {run.label}, but the available aliases "
            f"could not link {name} to the gVCF header"
        )


def _pick_on_run(
    ctx: CheckContext,
    placements: Sequence[VariantPlacement],
    *,
    expected_alt: str | None,
    allele_index: int | None = None,
) -> tuple[VariantPlacement, str] | _UnmatchedPlacements | Literal["many", "unanchored"]:
    """Exactly one locus on the run (or its paired accession) mapped to the gVCF header."""
    same = [p for p in placements if p.assembly_accession in ctx.run.accessions]
    if allele_index is not None:
        same = [p for p in same if p.allele_index == allele_index]
    if expected_alt:
        exact = [p for p in same if (p.alt or "").upper() == expected_alt.upper()]
        same = exact or same
    matched = [
        (p, mapped)
        for p in same
        if (mapped := match_contig(p.contig, ctx.header_contigs, ctx.aliases)) is not None
    ]
    if not matched:
        return _UnmatchedPlacements(frozenset(p.contig for p in same))
    if len({(mapped, p.position) for p, mapped in matched}) > 1:
        return "many"
    if any(p.ref == "" or p.alt == "" for p, _ in matched):
        return "unanchored"
    if len({(p.contig, p.ref) for p, _ in matched}) > 1:
        return "many"
    return matched[0]


def _placement(p: VariantPlacement, mapped: str, record_alts: Sequence[str] = ()) -> RunPlacement:
    several = len(record_alts) > 1
    return RunPlacement(
        contig=mapped,
        position=p.position,
        ref=p.ref,
        alt=None if several else p.alt,
        sequence=p.contig if _SEQUENCE_RE.fullmatch(p.contig) else None,
        spdi=None if several else p.spdi,
        record_alts=tuple(record_alts) if several else (),
    )


def _locus_alts(
    ctx: CheckContext, placements: Sequence[VariantPlacement], picked: VariantPlacement
) -> tuple[str, ...]:
    """Keep all source alternatives at this locus when the target specifies none."""
    return tuple(
        sorted(
            {
                p.alt.upper()
                for p in placements
                if p.alt
                and p.assembly_accession in ctx.run.accessions
                and p.contig == picked.contig
                and p.position == picked.position
            }
        )
    )


def _alts_note(rsid: str, p: VariantPlacement, mapped: str, alts: Sequence[str]) -> str | None:
    if len(alts) < 2:
        return None
    return (
        f"no ALT stated; {rsid} at {mapped}:{p.position} has REF {p.ref or '?'} and ALTs "
        f"{', '.join(alts)}"
    )


def _locus(site: TargetSite) -> str:
    alleles = f" {site.ref or '?'}>{site.alt}" if site.alt else ""
    return f"{site.contig}:{site.position}{alleles}"


def _pass(claim: Claim, placement: RunPlacement | None = None, **kw: object) -> CheckAnswer:
    return CheckAnswer.model_validate(
        {"claim_id": claim.claim_id, "outcome": "pass", "placement": placement, **kw}
    )


def _answer(claim: Claim, outcome: str, note: str, *codes: str) -> CheckAnswer:
    return CheckAnswer.model_validate(
        {"claim_id": claim.claim_id, "outcome": outcome, "note": note, "differences": codes}
    )


def _researcher_approved(ctx: CheckContext, claims: Sequence[Claim]) -> list[CheckAnswer]:
    """Record inclusion independently of the placement verdict."""
    answers = []
    for claim in claims:
        decision = ctx.approvals.get(claim.claim_id)
        answers.append(
            _pass(claim, evidence_event_id=decision)
            if decision is not None
            else _answer(claim, "not_applicable", "no researcher decision approved this target")
        )
    return answers


def _dbsnp_current(ctx: CheckContext, claims: Sequence[Claim]) -> list[CheckAnswer]:
    """The rsID's current record (merges followed). Places an rsID-only claim on the run."""
    rsids = [rsid_of(c.stated) or "" for c in claims]
    records = ctx.records(rsids)
    answers = []
    for claim, rsid in zip(claims, rsids, strict=True):
        rec = records[rsid]
        site = claim.stated
        merged = ("rsid_merged",) if len(rec.chain) > 1 else ()
        via = f"{rsid} is now {rec.current} (merged)" if merged else None
        if rec.state == "withdrawn":
            answers.append(_answer(claim, "conflict", rec.note or "", "rsid_withdrawn"))
            continue
        if rec.state == "split":
            answers.append(_answer(claim, "conflict", rec.note or "", "rsid_merged"))
            continue
        if rec.state == "cycle":
            answers.append(_answer(claim, "unresolvable", rec.note or "", "merge_cycle"))
            continue
        if rec.state == "fault":
            answers.append(_answer(claim, "unresolvable", rec.note or "", *merged))
            continue
        if site.position is not None:
            answers.append(_pass(claim, differences=merged, note=via))
            continue
        placements = rec.placements
        picked = _pick_on_run(ctx, placements, expected_alt=site.alt)
        error = ""
        if isinstance(picked, _UnmatchedPlacements):
            eva = ctx.eva(rec.current)
            if isinstance(eva, ProviderError):
                error = f". EVA {rec.current} ({eva.fault_class}: {eva.detail})"
            elif eva:
                fallback = _pick_on_run(ctx, eva, expected_alt=site.alt)
                if isinstance(fallback, _UnmatchedPlacements):
                    picked = _UnmatchedPlacements(picked.contigs | fallback.contigs)
                else:
                    placements, picked = eva, fallback
        if picked == "unanchored":
            answers.append(_answer(claim, "unresolvable", _UNANCHORED, *merged))
        elif picked == "many":
            note = f"{rec.current} has several loci on {ctx.run.label}"
            answers.append(_answer(claim, "conflict", note, "multiple_placements", *merged))
        elif isinstance(picked, _UnmatchedPlacements):
            note = picked.explain(rec.current, ctx.run) + error
            answers.append(_answer(claim, "unresolvable", note, *merged))
        else:
            p, mapped = picked
            differs = _stated_alleles_differ(site, p, rec.current, mapped)
            alts = () if site.alt else _locus_alts(ctx, placements, p)
            notes = "; ".join(n for n in (via, _alts_note(rec.current, p, mapped, alts)) if n)
            if differs is not None:
                answers.append(_answer(claim, "conflict", differs, "rsid_differs", *merged))
            else:
                answers.append(
                    _pass(
                        claim,
                        _claim_ref(_placement(p, mapped, alts), site),
                        differences=merged,
                        note=notes or None,
                    )
                )
    return answers


def _claim_ref(placement: RunPlacement, site: TargetSite) -> RunPlacement:
    """Retain the stated REF for the FASTA check when the source omits it."""
    if placement.ref is None and site.ref:
        return placement.validated_copy(update={"ref": site.ref})
    return placement


def _stated_alleles_differ(
    site: TargetSite, p: VariantPlacement, rsid: str, mapped: str
) -> str | None:
    """Describe conflicts between explicit alleles on the claim and source record."""
    ref_differs = site.ref and p.ref is not None and site.ref.upper() != p.ref.upper()
    alt_differs = site.alt and p.alt and site.alt.upper() != p.alt.upper()
    if ref_differs or alt_differs or same_allele(site.ref, p.alt):
        return f"stated {_locus(site)}; {rsid} at {mapped}:{p.position} is {p.ref or '?'}>{p.alt}"
    return None


def _translate(
    ctx: CheckContext,
    site: TargetSite,
    rsid: str,
    placements: Sequence[VariantPlacement],
) -> tuple[RunPlacement, str] | str:
    """Match the stated allele on its assembly and follow its index to the run assembly."""
    stated = (site.stated_assembly or "").strip()
    key = assembly_key(stated)
    on_stated = [
        p
        for p in placements
        if p.assembly_accession not in ctx.run.accessions
        and (
            p.assembly_accession == stated
            or (p.assembly_name is not None and assembly_key(p.assembly_name) == key)
        )
    ]
    run_label = ctx.run.label
    if not on_stated:
        return f"{rsid} has no placement on the stated assembly {stated}; not translated to {run_label}"
    stated_contig = site.contig or ""
    faults: list[str] = []

    def same_contig(q: VariantPlacement) -> bool:
        if match_contig(stated_contig, frozenset({q.contig}), {}) is not None:
            return True
        aliases = ctx.stated_aliases(q.assembly_accession or "")
        if isinstance(aliases, ProviderError):
            faults.append(f"EVA contig names ({aliases.fault_class}: {aliases.detail})")
            return False
        return match_contig(stated_contig, frozenset({q.contig}), aliases) is not None

    indexes = {
        p.allele_index
        for p in on_stated
        if p.allele_index is not None
        and p.position == site.position
        and (not site.ref or (p.ref is not None and site.ref.upper() == p.ref.upper()))
        and (not site.alt or (p.alt is not None and site.alt.upper() == p.alt.upper()))
        and same_contig(p)
    }
    if not indexes:
        why = f" ({'; '.join(dict.fromkeys(faults))})" if faults else ""
        return (
            f"stated allele {_locus(site)} on {stated} is not among {rsid}'s placements there{why}"
        )
    if len(indexes) > 1:
        return f"stated allele {_locus(site)} on {stated} matches several {rsid} alleles"
    (index,) = indexes
    picked = _pick_on_run(ctx, placements, expected_alt=None, allele_index=index)
    if picked == "unanchored":
        return _UNANCHORED
    if isinstance(picked, _UnmatchedPlacements) and picked.contigs:
        return picked.explain(rsid, ctx.run)
    if not isinstance(picked, tuple):
        return f"{rsid} has no single corresponding allele on {run_label} for {_locus(site)}"
    p, mapped = picked
    missing = [n for n, s, v in (("REF", site.ref, p.ref), ("ALT", site.alt, p.alt)) if s and not v]
    if missing:
        return (
            f"{rsid}'s allele on {run_label} at {mapped}:{p.position} has no "
            f"{' or '.join(missing)} to translate {_locus(site)}"
        )
    alleles = f" {p.ref or '?'}>{p.alt}" if p.alt else ""
    note = (
        f"stated on {stated} ({_locus(site)}) → translated to {run_label} "
        f"({mapped}:{p.position}{alleles}) via {rsid}"
    )
    return _placement(p, mapped), note


def _rsid_vs_coords(ctx: CheckContext, claims: Sequence[Claim]) -> list[CheckAnswer]:
    """Verify the stated coordinates against the rsID before using a run location."""
    rsids = [rsid_of(c.stated) or "" for c in claims]
    records = ctx.records(rsids)
    answers = []
    for claim, rsid in zip(claims, rsids, strict=True):
        rec = records[rsid]
        site = claim.stated
        if rec.state in {"withdrawn", "split", "cycle"}:
            answers.append(_answer(claim, "not_applicable", "dbsnp_current decides this record"))
            continue
        if rec.state == "fault" or not rec.placements:
            why = rec.note or f"dbSNP has no record for {rec.current}"
            note = f"{why}; stated {_locus(site)} cannot be checked against it"
            answers.append(_answer(claim, "unresolvable", note))
            continue
        stated = site.stated_assembly
        if stated is not None and not ctx.denotes_run(stated):
            translated = _translate(ctx, site, rec.current, rec.placements)
            if isinstance(translated, str):
                answers.append(_answer(claim, "unresolvable", translated, "assembly_differs"))
            else:
                placement, note = translated
                answers.append(
                    _pass(claim, placement, differences=("assembly_differs",), note=note)
                )
            continue
        picked = _pick_on_run(ctx, rec.placements, expected_alt=site.alt)
        if picked == "unanchored":
            answers.append(_answer(claim, "unresolvable", _UNANCHORED))
            continue
        if picked == "many":
            note = f"{rec.current} has several loci on {ctx.run.label}"
            answers.append(_answer(claim, "conflict", note, "multiple_placements"))
            continue
        if isinstance(picked, _UnmatchedPlacements):
            note = f"{picked.explain(rec.current, ctx.run)}. Cannot compare {_locus(site)}"
            answers.append(_answer(claim, "unresolvable", note))
            continue
        p, mapped = picked
        stated_contig = match_contig(site.contig or "", ctx.header_contigs, ctx.aliases)
        if stated_contig is None:
            note = f"Could not match stated contig {site.contig} to the gVCF header"
            answers.append(_answer(claim, "unresolvable", note))
        elif (stated_contig, site.position) != (mapped, p.position):
            note = f"stated {_locus(site)}; {rec.current} is at {mapped}:{p.position} on the run"
            answers.append(_answer(claim, "conflict", note, "position_moved"))
        elif (differs := _stated_alleles_differ(site, p, rec.current, mapped)) is not None:
            answers.append(_answer(claim, "conflict", differs, "rsid_differs"))
        elif site.alt and not p.alt:
            note = f"stated {_locus(site)}; {rec.current} at {mapped}:{p.position} states no ALT"
            answers.append(_answer(claim, "unresolvable", note))
        else:
            alts = () if site.alt else _locus_alts(ctx, rec.placements, p)
            note = _alts_note(rec.current, p, mapped, alts)
            answers.append(_pass(claim, _claim_ref(_placement(p, mapped, alts), site), note=note))
    return answers


def _assembly_on_run(ctx: CheckContext, claims: Sequence[Claim]) -> list[CheckAnswer]:
    """Require a matching assembly and contig for coordinates without an rsID."""
    answers = []
    for claim in claims:
        site = claim.stated
        stated = site.stated_assembly
        assert site.contig is not None and site.position is not None
        if stated is None:
            note = f"{_locus(site)} states no assembly; not assumed to be {ctx.run.label}"
            answers.append(_answer(claim, "unresolvable", note))
        elif ctx.denotes_run(stated):
            mapped = match_contig(site.contig, ctx.header_contigs, ctx.aliases)
            if mapped is None:
                note = f"contig {site.contig} is not in the run's gVCF header"
                answers.append(_answer(claim, "unresolvable", note))
                continue
            placement = RunPlacement(
                contig=mapped,
                position=site.position,
                ref=site.ref,
                alt=site.alt,
                sequence=ctx.sequence_for(site.contig) or ctx.sequence_for(mapped),
            )
            moved = f"Mapped contig {site.contig} -> {mapped}" if mapped != site.contig else None
            answers.append(_pass(claim, placement, note=moved))
        elif not is_accession(stated) and ctx.run.assembly_name is None:
            note = f"stated on {stated}; the run record names no assembly to match it against"
            answers.append(_answer(claim, "unresolvable", note))
        else:
            note = (
                f"stated on {stated}; no rsID to translate {site.label!r} to {ctx.run.label} "
                "(coordinates are not reused across assemblies)"
            )
            answers.append(_answer(claim, "unresolvable", note, "assembly_differs"))
    return answers


def _split_spdi(spdi: str) -> tuple[str, int, str, str] | None:
    parts = spdi.split(":")
    if (
        len(parts) != 4
        or not parts[1].isascii()
        or not parts[1].isdecimal()
        or same_allele(parts[2], parts[3])
    ):
        return None
    return parts[0], int(parts[1]), parts[2], parts[3]


def _spdi_on_run(ctx: CheckContext, claims: Sequence[Claim]) -> list[CheckAnswer]:
    """Require one same-length match across the contextual SPDI and all its equivalents."""
    hgvs = [hgvs_of(c.stated) or "" for c in claims]

    def contextuals(expr: str) -> tuple[str, ...] | ProviderError:
        try:
            return ctx.variants.fetch_hgvs_contextuals(expr)
        except ProviderError as exc:
            return exc

    def equivalents(spdi: str) -> tuple[str, ...] | ProviderError:
        try:
            return ctx.variants.fetch_spdi_equivalents(spdi)
        except ProviderError as exc:
            return exc

    found = ctx.parallel(contextuals, hgvs)
    spdis = [
        s for r in found.values() if not isinstance(r, ProviderError) for s in r if _split_spdi(s)
    ]
    equivalent = ctx.parallel(equivalents, spdis)
    answers = []
    for claim, expr in zip(claims, hgvs, strict=True):
        context = found[expr]
        if isinstance(context, ProviderError):
            note = f"HGVS {expr} ({context.fault_class}: {context.detail})"
            answers.append(_answer(claim, "unresolvable", note))
            continue
        loci: dict[tuple[str, int, str, str], RunPlacement] = {}
        errors = []
        for spdi in context:
            parts = _split_spdi(spdi)
            if parts is None:
                errors.append("invalid SPDI")
                continue
            if not parts[2] or not parts[3]:
                errors.append(_UNANCHORED)
                continue
            more = equivalent.get(spdi, ())
            if isinstance(more, ProviderError):
                errors.append(f"SPDI {spdi} ({more.fault_class}: {more.detail})")
                continue
            for candidate in (spdi, *more):
                cand = _split_spdi(candidate)
                if cand is None:
                    errors.append("invalid SPDI")
                    continue
                if not cand[2] or not cand[3]:
                    errors.append(_UNANCHORED)
                    continue
                if len(cand[2]) != len(parts[2]):
                    continue
                mapped = ctx.on_run_sequence(cand[0])
                if mapped is not None:
                    loci.setdefault(
                        (mapped, cand[1] + 1, cand[2].upper(), cand[3].upper()),
                        RunPlacement(
                            contig=mapped,
                            position=cand[1] + 1,
                            ref=cand[2],
                            alt=cand[3],
                            sequence=cand[0],
                            spdi=candidate,
                        ),
                    )
        if errors:
            note = f"{expr}: equivalents could not all be read; {'; '.join(errors)}"
            answers.append(_answer(claim, "unresolvable", note))
        elif len(loci) == 1:
            answers.append(_pass(claim, next(iter(loci.values()))))
        elif loci:
            note = f"{expr} has {len(loci)} equivalent loci on {ctx.run.label}"
            answers.append(_answer(claim, "conflict", note, "multiple_placements"))
        else:
            note = f"{expr} has no equivalent on {ctx.run.label}'s sequences"
            answers.append(_answer(claim, "unresolvable", note))
    return answers


def _ref_on_run_fasta(
    ctx: CheckContext,
    claims: Sequence[Claim],
    placements: Mapping[str, RunPlacement],
) -> list[CheckAnswer]:
    """The placed REF must equal the run sequence there (NCBI ``fetch_reference_span``)."""
    spans: dict[str, tuple[str, int, int] | str] = {}
    for claim in claims:
        p = placements[claim.claim_id]
        sequence = p.sequence or ctx.sequence_for(p.contig)
        if sequence is None:
            spans[claim.claim_id] = f"no NCBI sequence accession is known for contig {p.contig}"
        else:
            spans[claim.claim_id] = (sequence, p.position, max(1, len(p.ref or "")))

    def fetch(span: tuple[str, int, int]) -> str | ProviderError:
        try:
            return ctx.variants.fetch_reference_span(*span)
        except ProviderError as exc:
            return exc

    fetched = ctx.parallel(fetch, (s for s in spans.values() if isinstance(s, tuple)))
    answers = []
    for claim in claims:
        p = placements[claim.claim_id]
        span = spans[claim.claim_id]
        if isinstance(span, str):
            answers.append(_answer(claim, "unresolvable", span))
            continue
        bases = fetched[span]
        if isinstance(bases, ProviderError):
            note = f"reference span {span[0]}:{span[1]} ({bases.fault_class}: {bases.detail})"
            answers.append(_answer(claim, "unresolvable", note))
            continue
        observed = ReferenceSpan(sequence=span[0], position=span[1], length=span[2], bases=bases)
        if p.ref and bases.upper() != p.ref.upper():
            note = f"REF {p.ref} at {p.contig}:{p.position}; the run sequence has {bases}"
            answer = _answer(claim, "conflict", note, "ref_mismatch")
            answers.append(answer.validated_copy(update={"reference_span": observed}))
        else:
            note = None if p.ref else f"no REF stated; the run sequence has {bases} there"
            answers.append(
                _pass(
                    claim,
                    p.validated_copy(update={"sequence": span[0]}),
                    note=note,
                    reference_span=observed,
                )
            )
    return answers


_Checker = Callable[[CheckContext, Sequence[Claim]], list[CheckAnswer]]

_CHECKERS: Mapping[CheckMethod, _Checker] = {
    "researcher_approved": _researcher_approved,
    "dbsnp_current": _dbsnp_current,
    "rsid_vs_coords": _rsid_vs_coords,
    "assembly_on_run": _assembly_on_run,
    "spdi_on_run": _spdi_on_run,
}


def _applies(method: CheckMethod, site: TargetSite) -> bool:
    rsid = rsid_of(site)
    if method == "researcher_approved":
        return True
    if method == "dbsnp_current":
        return rsid is not None
    if method == "rsid_vs_coords":
        return rsid is not None and site.position is not None
    if method == "assembly_on_run":
        return rsid is None and site.position is not None
    if method == "spdi_on_run":
        return rsid is None and site.position is None and hgvs_of(site) is not None
    return False


def run_checks(
    claims: Sequence[Claim],
    *,
    index: EvidenceIndex,
    ctx: CheckContext,
    retry: frozenset[str] = frozenset(),
) -> tuple[CheckBatch, ...]:
    """Run every checker over the claims it applies to and has not answered yet.

    ``retry`` (claim ids a researcher asked to retry) re-runs answers that were ``unresolvable``.
    Apply each batch to the index in check order and return those batches for recording.
    """

    def due(method: CheckMethod, claim: Claim) -> bool:
        previous = index.answer(method, claim.claim_id)
        return previous is None or (claim.claim_id in retry and previous.outcome == "unresolvable")

    batches: list[CheckBatch] = []
    rerun: set[str] = set()
    distinct = list({c.claim_id: c for c in claims}.values())
    for method in CHECK_ORDER:
        if method == "ref_on_run_fasta":
            placed: dict[str, RunPlacement] = {}
            for claim in distinct:
                answers = index.answers_for(claim.claim_id)
                if any(a.outcome == "conflict" for a in answers.values()):
                    continue
                placing = proposed_placement(answers)
                if placing is not None and (due(method, claim) or claim.claim_id in rerun):
                    placed[claim.claim_id] = placing
            todo = [c for c in distinct if c.claim_id in placed]
            answers_out = _ref_on_run_fasta(ctx, todo, placed) if todo else []
        else:
            todo = [c for c in distinct if _applies(method, c.stated) and due(method, c)]
            answers_out = _CHECKERS[method](ctx, todo) if todo else []
        if not answers_out:
            continue
        batch = CheckBatch(method=method, call_id=str(uuid.uuid4()), answers=tuple(answers_out))
        index.add_batch(batch.call_id, batch)
        batches.append(batch)
        rerun.update(batch.claim_ids)
    return tuple(batches)
