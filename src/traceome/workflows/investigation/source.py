"""Only verified Stage 2 data and its paired index can supply a new observation."""

from collections.abc import Iterator
from contextlib import contextmanager

from traceome.domain.contracts import ArtifactProof, crc32c_base64, sha256_bytes
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import VerifiedExecutionOutputs, split_s3_uri
from traceome.domain.observations import GVCF_INDEX_DOWNLOADED_EVENT, GvcfIndexDownloadedPayload
from traceome.domain.ports import JourneyStore
from traceome.domain.provenance import ArtifactLineRecord, crc_check
from traceome.domain.vocab import IntegrityCheck
from traceome.workflows.evidence import ObservationSourceError
from traceome.workflows.investigation.models import InvestigationDeps


def locate_gvcf(
    outputs: VerifiedExecutionOutputs,
) -> tuple[ArtifactProof | None, ArtifactProof | None]:
    vcf, index = outputs.proof("gvcf"), outputs.proof("gvcf_index")
    if not vcf or not vcf.location.endswith((".vcf.gz", ".vcf", ".gvcf.gz")):
        return None, None
    if not index:
        return vcf, None
    matching = {vcf.location + suffix for suffix in (".tbi", ".csi")}
    if vcf.location.startswith("s3://") and index.location.startswith("/"):
        return vcf, index if any(
            index.location.endswith("/" + name.rsplit("/", 1)[-1]) for name in matching
        ) else None
    return vcf, index if index.location in matching else None


@contextmanager
def verified_input(
    vcf: ArtifactProof,
    index: ArtifactProof | None,
    journey: JourneyStore,
    deps: InvestigationDeps,
    parents: tuple[str, ...],
) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Release new observations only if the data and the local index still match their proofs."""
    if index is None:
        raise ProviderError("semantic", "gvcf_index_has_no_stage2_proof")
    path, download = _verified_index(index, journey, deps)
    if download:
        event = journey.append(
            GVCF_INDEX_DOWNLOADED_EVENT,
            download.model_dump(mode="json"),
            parent_ids=parents,
        )
        parents = (event.event_id,)
    _verify_vcf(vcf, deps)
    yield path, parents
    _verify_vcf(vcf, deps)
    deps.biotools.verify_input(index.validated_copy(update={"location": path}))


def _verify_vcf(proof: ArtifactProof, deps: InvestigationDeps) -> None:
    remote = None
    if proof.location.startswith("s3://") and deps.storage:
        remote = deps.storage.head(*split_s3_uri(proof.location))
    deps.biotools.verify_input(proof, remote)


def _verified_index(
    proof: ArtifactProof,
    journey: JourneyStore,
    deps: InvestigationDeps,
) -> tuple[str, GvcfIndexDownloadedPayload | None]:
    """Recheck cached bytes locally. A remote index is downloaded once per content identity."""
    index_uri = proof.location
    if not index_uri.startswith("s3://"):
        deps.biotools.verify_input(proof)
        return index_uri, None
    name = index_uri.rsplit("/", 1)[-1]
    expected = proof.identity
    check: IntegrityCheck
    if crc_check(expected.crc32c) == "crc32c_full":
        check = "crc32c_full"
    elif expected.crc32c is None and expected.sha256 is not None:
        check = "sha256"
    else:
        raise ProviderError("semantic", "gvcf_index_proof_has_no_full_crc32c", {"uri": index_uri})
    for event in reversed(journey.events()):
        if event.event_type != GVCF_INDEX_DOWNLOADED_EVENT:
            continue
        try:
            receipt = GvcfIndexDownloadedPayload.model_validate(event.payload)
        except ValueError as exc:
            raise ObservationSourceError("Invalid index download receipt") from exc
        if (
            receipt.index_uri == index_uri
            and receipt.byte_count == expected.byte_count
            and receipt.crc32c == expected.crc32c
            and (expected.sha256 is None or receipt.sha256 == expected.sha256)
        ):
            cached = deps.biotools.cached_index(name, receipt.sha256)
            if cached is not None:
                return cached, None
            break
    if deps.storage is None:
        raise ProviderError("rejected", "gvcf_index_needs_storage_port", {"uri": index_uri})
    bucket, key = split_s3_uri(index_uri)
    head = deps.storage.head(bucket, key)
    if head is None:
        raise ProviderError("semantic", "gvcf_index_missing", {"uri": index_uri})
    head_matches = (
        expected.crc32c in (head.crc32c, head.full_crc32c)
        if check == "crc32c_full"
        else head.sha256 == expected.sha256
    )
    if head.byte_count != expected.byte_count or not head_matches:
        raise ProviderError("semantic", "gvcf_index_differs_from_its_proof", {"uri": index_uri})
    data = deps.storage.read_small(bucket, key)
    if len(data) != expected.byte_count:
        raise ProviderError("semantic", "gvcf_index_short_read", {"uri": index_uri})
    sha256 = sha256_bytes(data)
    if check == "crc32c_full" and crc32c_base64(data) != expected.crc32c:
        raise ProviderError("semantic", "gvcf_index_crc32c_mismatch", {"uri": index_uri})
    if expected.sha256 is not None and sha256 != expected.sha256:
        raise ProviderError("semantic", "gvcf_index_sha256_mismatch", {"uri": index_uri})
    local = deps.biotools.place_index(name, data)
    line = ArtifactLineRecord(
        location=index_uri,
        action="downloaded",
        check=check,
        actor="host",
        byte_count=expected.byte_count,
        crc32c=expected.crc32c,
        sha256=sha256,
    )
    return local, GvcfIndexDownloadedPayload(
        index_uri=index_uri,
        local_path=local,
        byte_count=expected.byte_count,
        crc32c=expected.crc32c,
        sha256=sha256,
        artifact_lines=(line,),
    )
