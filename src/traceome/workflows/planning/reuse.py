"""Choose a compatible reference route and recheck any external result at approval."""

from dataclasses import dataclass

from traceome.domain.execution import ExecutionParameters, ReferenceSelection, Stage2ReusePointer
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import RunRequest
from traceome.domain.index_source import BuildFromFasta, IndexSource
from traceome.domain.proposal import CheckedIndexes, CompiledProposal
from traceome.domain.review import ReviewDecision
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.planning.models import PlanningDeps, ReuseMiss, Stage2ReuseLookup
from traceome.workflows.planning.reference import ReferenceMetadata
from traceome.workflows.selection import execution_plan_digest, stage2_reuse_key


@dataclass(frozen=True, slots=True)
class ExecutionOffer:
    """The exact inputs to price, display and bind in one proposal."""

    reference: ReferenceSelection
    source: Stage2ReusePointer | None = None
    indexes: CheckedIndexes | None = None
    lookup_note: str = ""
    verified_here: bool = False

    @property
    def reuses_outputs(self) -> bool:
        return self.verified_here or self.source is not None


def source_withdrawn(
    compiled: CompiledProposal,
    milestones: RunMilestones,
    lookup: Stage2ReuseLookup | None,
) -> bool:
    """Check that the approved external reuse offer still identifies the same source."""
    if compiled.reuse_source is None:
        return False
    verified = milestones.verified_outputs
    if verified is not None and verified.plan_digest == compiled.plan_digest:
        return False
    return (
        lookup is None
        or compiled.stage2_reuse_key is None
        or lookup(compiled.stage2_reuse_key, compiled.fastq_inputs, compiled.reference_selection)
        != compiled.reuse_source
    )


def _index_routes(
    deps: PlanningDeps, selection: ReferenceSelection, metadata: ReferenceMetadata
) -> tuple[list[IndexSource], bool]:
    routes: list[IndexSource] = []
    prepared = deps.prepared_lookup(selection) if deps.prepared_lookup else None
    if prepared:
        why = "A verified prepared S3 reference is also available."
    elif deps.prepared_lookup:
        why = "No matching prepared S3 reference."
    else:
        why = "Prepared S3 reuse disabled."
    failed = False
    try:
        galaxy = deps.references.galaxy_manifest(selection.accession, metadata.sequences)
    except ProviderError as exc:
        failed = True
        reason = f"Galaxy lookup failed ({exc.detail}). Retry to check again."
    else:
        if isinstance(galaxy, str):
            reason = {
                "no_catalogue_match": "Galaxy BRC has no unique FASTA and BWA pair for this accession.",
                "contig_mismatch": "Galaxy BRC contig names or lengths differ from the NCBI assembly.",
                "missing_file": "Galaxy BRC is missing a required reference file.",
            }[galaxy]
        else:
            routes.append(galaxy.validated_copy(update={"rationale": f"{why} {galaxy.rationale}"}))
            reason = "A verified Galaxy pull is also available."
    routes.append(BuildFromFasta(rationale=f"{why} {reason} Build from NCBI FASTA."))
    if prepared:
        routes.insert(
            0, prepared.validated_copy(update={"rationale": f"{prepared.rationale} {reason}"})
        )
    return routes, failed


def execution_offer(
    request: RunRequest,
    selection: ReferenceSelection,
    parameters: ExecutionParameters,
    milestones: RunMilestones,
    deps: PlanningDeps,
    *,
    metadata: ReferenceMetadata,
    previous: CompiledProposal | None,
    latest: ReviewDecision | None,
    requested_route: str | None,
    reuse_declined: bool,
) -> ExecutionOffer:
    """A saved index check can survive a target edit. An external offer needs a working lookup."""
    cached = previous.checked_indexes if previous and latest and latest.action == "amend" else None
    if cached:
        routes, galaxy_failed = list(cached.routes), cached.galaxy_failed
    else:
        routes, galaxy_failed = _index_routes(deps, selection, metadata)
    route = next((r for r in routes if r.kind == requested_route), routes[0])
    selection = selection.validated_copy(update={"index_source": route})
    approved = milestones.approved_plan
    prior = approved.reuse_source if approved and not reuse_declined else None
    outputs = milestones.verified_outputs
    verified = (
        outputs is not None
        and outputs.reference_genome == selection.accession
        and outputs.plan_digest
        == execution_plan_digest(
            request=request,
            reference=selection,
            parameters=parameters,
            reuse_source=prior,
        )
    )
    source = prior if verified else None
    declined: Stage2ReusePointer | None = None
    notes: list[str] = []
    lookup = deps.reuse_lookup
    if not verified and lookup is not None:
        if (
            cached
            and previous
            and latest
            and not {"index_route", "reuse_stage2_outputs"}.intersection(latest.amendments)
            and previous.stage2_reuse_key
            == stage2_reuse_key(request.fastq_inputs, previous.reference_selection, parameters)
        ):
            return ExecutionOffer(
                previous.reference_selection, previous.reuse_source, cached, previous.lookup_note
            )
        checked: set[str] = set()
        for candidate in routes:
            alternative = selection.validated_copy(update={"index_source": candidate})
            key = stage2_reuse_key(request.fastq_inputs, alternative, parameters)
            if key in checked:
                continue
            checked.add(key)
            try:
                found = lookup(key, request.fastq_inputs, alternative)
            except ProviderError as exc:
                if not reuse_declined:
                    raise
                notes.append(f"Finished result lookup failed ({exc.detail})")
                continue
            if isinstance(found, ReuseMiss):
                notes.append(found.reason)
                continue
            if found is None or found.run_id == request.run_id:
                continue
            try:
                found.require_match(key, alternative.accession)
            except ValueError as exc:
                if not reuse_declined:
                    raise ProviderError("semantic", "stage2_reuse_pointer_mismatch") from exc
                notes.append("An earlier result did not match the requested inputs.")
                continue
            if reuse_declined:
                declined = found
            else:
                selection, source = alternative, found
            break
    snapshot = CheckedIndexes(
        routes=tuple(routes),
        galaxy_failed=galaxy_failed,
        result_notes=tuple(notes),
        declined_source=declined,
    )
    if requested_route and requested_route != route.kind:
        notes.append(f"Requested {requested_route} route unavailable. Review the alternative")
    return ExecutionOffer(
        reference=selection,
        source=source,
        indexes=snapshot,
        lookup_note=". ".join(notes) if source is None else "",
        verified_here=verified,
    )
