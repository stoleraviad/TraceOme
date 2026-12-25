"""Verify worker provenance and publish reusable sources only after their outputs check out."""

import json
import re

from pydantic import ValidationError

from traceome.domain.contracts import (
    ArtifactIdentity,
    ArtifactProof,
    canonical_json,
    canonical_json_digest,
)
from traceome.domain.execution import (
    WORKER_CONTRACT_VERSION,
    Stage2ReusePointer,
    WorkerOperation,
    WorkerToolVersions,
    reuse_pointer_key,
)
from traceome.domain.faults import ProviderCode, ProviderError
from traceome.domain.handoffs import (
    ApprovedExecutionPlan,
)
from traceome.domain.index_source import PrebuiltGalaxyManifest, ReusePreparedS3Index
from traceome.domain.ports import (
    ObjectReceipt,
    ObjectStorePort,
)
from traceome.workflows.execution.models import (
    WORKER_TOOL_VERSIONS,
    ExecutionDeps,
    WorkerObjectSpec,
    WorkerReceipt,
    WorkerRequest,
)
from traceome.workflows.policies import EXECUTION_ESTIMATOR_POLICY

_DIGEST_PINNED_IMAGE_RE = re.compile(r"^[^@\s]+@sha256:[0-9a-f]{64}$")
# External constraint: Nebius copies image refs into 64-char VM labels and rejects @sha256:.
_IMMUTABLE_BUILD_TAG_RE = re.compile(r"^[^:\s@]+:[a-z0-9]+-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8,}$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def pinned_image(image: str) -> bool:
    return bool(
        _DIGEST_PINNED_IMAGE_RE.fullmatch(image) or _IMMUTABLE_BUILD_TAG_RE.fullmatch(image)
    )


def _build_tag_sha_prefix(image: str) -> str | None:
    if _IMMUTABLE_BUILD_TAG_RE.fullmatch(image) is None:
        return None
    return image.rsplit("-", 1)[1]


def slug(value: str, *, max_len: int) -> str:
    cleaned = _SLUG_RE.sub("-", value.casefold()).strip("-")
    return (cleaned or "item")[:max_len].strip("-")


def prepared_reference_prefix(
    *,
    reference_genome: str,
    source_url: str | None,
    companion_md5: str | None,
    worker_image: str,
    tool_versions: WorkerToolVersions = WORKER_TOOL_VERSIONS,
    slug_max_len: int = EXECUTION_ESTIMATOR_POLICY.job_slug_max_len,
) -> str:
    """Bind the prepared index to its source, worker protocol, image and toolchain."""
    ref_slug = slug(reference_genome, max_len=slug_max_len)
    cache_digest = canonical_json_digest(
        {
            "reference_genome": reference_genome,
            "source_url": source_url,
            "companion_md5": companion_md5,
            "worker_image": worker_image,
            "tool_versions": tool_versions.model_dump(mode="json"),
            "worker_contract": WORKER_CONTRACT_VERSION,
        }
    )[:16]
    return f"prepared-references/{ref_slug}/{cache_digest}"


def find_prepared_reference(
    deps: ExecutionDeps, bucket: str, accession: str, fasta: str | None, md5: str | None
) -> ReusePreparedS3Index | None:
    base = prepared_reference_prefix(
        reference_genome=accession,
        source_url=fasta,
        companion_md5=md5,
        worker_image=deps.worker_image,
        slug_max_len=deps.policy.job_slug_max_len,
    )
    key = f"{base}/source.json"
    source = None
    if deps.storage.head(bucket, key):
        try:
            source = ReusePreparedS3Index.model_validate_json(deps.storage.read_small(bucket, key))
        except ValidationError as exc:
            raise ProviderError("semantic", "prepared_source_invalid") from exc
        if (
            source.bucket != bucket
            or not source.prefix.startswith(base + "/runs/")
            or (source.galaxy and source.galaxy.accession != accession)
        ):
            raise ProviderError("semantic", "prepared_source_mismatch")
    prefix = source.prefix if source else base
    verified = verify_prepared_reference_receipt(
        deps,
        bucket=bucket,
        prefix=prefix,
        reference_genome=accession,
        operation="pull_reference" if source and source.galaxy else "prepare_reference",
    )
    if verified is None:
        if source:
            raise ProviderError("semantic", "prepared_reference_receipt_missing")
        return None
    match = _prepared_source(bucket, prefix, verified[0], source.galaxy if source else None)
    if source and source.receipt_digest != match.receipt_digest:
        raise ProviderError("semantic", "prepared_reference_receipt_changed")
    return match


def _prepared_source(
    bucket: str, prefix: str, receipt: WorkerReceipt, galaxy: PrebuiltGalaxyManifest | None
) -> ReusePreparedS3Index:
    return ReusePreparedS3Index(
        bucket=bucket,
        prefix=prefix,
        receipt_digest=receipt.digest,
        galaxy=galaxy,
        rationale=f"Verified s3://{bucket}/{prefix}/receipt.json and all reference files for this assembly and worker. No CPU preparation is needed.",
    )


def verify_prepared_reference_receipt(
    deps: ExecutionDeps,
    *,
    bucket: str,
    prefix: str,
    reference_genome: str,
    operation: WorkerOperation,
) -> tuple[WorkerReceipt, tuple[ArtifactProof, ...]] | None:
    """Verify a reusable prepared-reference receipt without a per-run request."""
    return _read_verified_receipt(
        deps,
        bucket=bucket,
        receipt_key=f"{prefix}/receipt.json",
        expected_prefix=prefix,
        expected_reference_genome=reference_genome,
        operation=operation,
    )


def verify_attempt_receipt(
    deps: ExecutionDeps,
    *,
    bucket: str,
    receipt_key: str,
    prefix: str,
    reference_genome: str,
    operation: WorkerOperation,
    run_id: str,
    plan_id: str,
    request_key: str,
    request_digest: str | None = None,
    reuse_key: str | None = None,
) -> tuple[WorkerReceipt, tuple[ArtifactProof, ...]] | None:
    """Verify a current-run worker attempt against its plan and recorded request."""
    return _read_verified_receipt(
        deps,
        bucket=bucket,
        receipt_key=receipt_key,
        expected_prefix=prefix,
        expected_reference_genome=reference_genome,
        operation=operation,
        expected_run_id=run_id,
        expected_plan_id=plan_id,
        request_key=request_key,
        request_digest=request_digest,
        reuse_key=reuse_key,
    )


def verify_reuse_receipt(
    deps: ExecutionDeps,
    *,
    source: Stage2ReusePointer,
    reference_genome: str,
    reuse_key: str | None,
) -> tuple[WorkerReceipt, tuple[ArtifactProof, ...]] | None:
    """Verify an earlier run's Stage 2 outputs pointed to by a reuse pointer."""
    return _read_verified_receipt(
        deps,
        bucket=source.bucket,
        receipt_key=source.receipt_key,
        expected_prefix=source.output_prefix,
        expected_reference_genome=reference_genome,
        operation="consume_prepared_reference",
        expected_run_id=source.run_id,
        expected_plan_id=source.plan_id,
        source=source,
        request_key=f"{source.output_prefix}/request.json",
        reuse_key=reuse_key,
    )


def _read_verified_receipt(
    deps: ExecutionDeps,
    *,
    bucket: str,
    receipt_key: str,
    expected_prefix: str,
    expected_reference_genome: str,
    operation: WorkerOperation,
    expected_run_id: str | None = None,
    expected_plan_id: str | None = None,
    source: Stage2ReusePointer | None = None,
    request_key: str | None = None,
    reuse_key: str | None = None,
    request_digest: str | None = None,
) -> tuple[WorkerReceipt, tuple[ArtifactProof, ...]] | None:
    """Verify the approved origin, ordered inputs and every output at its recorded location."""
    if deps.storage.head(bucket, receipt_key) is None:
        return None
    try:
        if source and source.bioneb:
            if deps.read_legacy is None:
                raise ProviderError("semantic", "bioneb_reader_missing")
            receipt = deps.read_legacy(source)
        else:
            receipt = WorkerReceipt.model_validate_json(
                deps.storage.read_small(bucket, receipt_key)
            )
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise ProviderError(
            "semantic",
            f"worker_receipt_malformed ({type(exc).__name__})",
            {"receipt_key": receipt_key},
        ) from exc

    if receipt.operation != operation:
        raise ProviderError(
            "semantic",
            "worker_receipt_operation_mismatch",
            {"receipt_key": receipt_key, "operation": receipt.operation},
        )
    if receipt.reference_genome != expected_reference_genome:
        raise ProviderError(
            "semantic",
            "worker_receipt_reference_mismatch",
            {
                "expected": expected_reference_genome,
                "actual": receipt.reference_genome,
            },
        )
    if expected_run_id is not None and receipt.run_id != expected_run_id:
        raise ProviderError("semantic", "worker_receipt_run_id_mismatch")
    if expected_plan_id is not None and receipt.plan_id != expected_plan_id:
        raise ProviderError("semantic", "worker_receipt_plan_id_mismatch")
    if (
        receipt.image != source.image
        if source is not None
        else receipt.image != deps.worker_image or receipt.tool_versions != WORKER_TOOL_VERSIONS
    ):
        raise ProviderError(
            "semantic",
            "worker_receipt_toolchain_mismatch",
            {
                "receipt_key": receipt_key,
                "image": receipt.image,
                "tool_versions": canonical_json(receipt.tool_versions.model_dump(mode="json")),
            },
        )
    if source is not None and receipt.digest != source.receipt_digest:
        raise ProviderError("semantic", "reuse_receipt_changed", {"receipt_key": receipt_key})
    if source is None:
        actual = receipt.worker_sha256
        expected = deps.expected_worker_sha256
        tag_prefix = _build_tag_sha_prefix(deps.worker_image)
        if (
            not actual
            or (expected and actual != expected)
            or (tag_prefix and not actual.startswith(tag_prefix))
        ):
            raise ProviderError(
                "semantic",
                "worker_receipt_sha256_mismatch",
                {
                    "receipt_key": receipt_key,
                    "expected": tag_prefix
                    if expected == actual and tag_prefix
                    else expected or tag_prefix or "non-empty",
                    "actual": actual or "",
                },
            )

    if request_key is not None and not (source and (source.bioneb or source.adopted)):
        try:
            request = WorkerRequest.model_validate_json(
                deps.storage.read_small(bucket, request_key)
            )
            if (request.bucket, request.receipt_key, request.output_prefix, request.reuse_key) != (
                bucket,
                receipt_key,
                expected_prefix,
                reuse_key,
            ) or (request_digest and request.digest != request_digest):
                raise ValueError("wrong worker request")
            receipt.verify_request(request)
        except ValueError as exc:
            raise ProviderError(
                "semantic", "worker_receipt_request_mismatch", {"receipt_key": receipt_key}
            ) from exc
    clean_prefix = expected_prefix.strip("/") + "/"
    proofs: list[ArtifactProof] = []
    for item in receipt.outputs:
        if item.bucket != bucket or not item.key.startswith(clean_prefix):
            raise ProviderError(
                "semantic",
                "worker_output_outside_expected_prefix",
                {"bucket": item.bucket, "key": item.key, "expected_prefix": clean_prefix},
            )
        head = deps.storage.head(item.bucket, item.key)
        if head is None:
            raise ProviderError("semantic", "worker_output_missing", {"key": item.key})
        if head.byte_count <= 0:
            raise ProviderError("semantic", "worker_output_empty", {"key": item.key})
        if item.byte_count is None or head.byte_count != item.byte_count:
            raise ProviderError("semantic", "worker_output_byte_count_mismatch", {"key": item.key})

        try:
            ident, expected_ident = _output_identities(
                item, head, cross_run_reuse=source is not None
            )
            proof = ArtifactProof(
                identity=ident,
                location=item.location,
                producer=f"parabricks-worker:{receipt.operation}",
                expected_identity=expected_ident,
                source_proof=receipt_key,
            )
        except ValidationError as exc:
            raise ProviderError(
                "semantic",
                f"worker_output_proof_invalid ({exc.error_count()} error(s))",
                {"key": item.key},
            ) from exc
        proofs.append(proof)

    return receipt, tuple(proofs)


def _output_identities(
    item: WorkerObjectSpec, head: ObjectReceipt, *, cross_run_reuse: bool
) -> tuple[ArtifactIdentity, ArtifactIdentity]:
    """Adopted objects need both their recorded SHA-256 and a server checksum."""
    size = head.byte_count
    if item.crc32c is None and cross_run_reuse and item.sha256 is not None:
        if head.sha256 is None:
            raise ProviderError("semantic", "worker_output_sha256_missing", {"key": item.key})
        if head.sha256 != item.sha256:
            raise ProviderError("semantic", "worker_output_sha256_mismatch", {"key": item.key})
        if item.server_checksum is None or head.server_checksum != item.server_checksum:
            raise ProviderError(
                "semantic", "worker_output_server_checksum_mismatch", {"key": item.key}
            )
        return (
            ArtifactIdentity(byte_count=size, sha256=head.sha256),
            ArtifactIdentity(byte_count=size, sha256=item.sha256),
        )
    if item.crc32c is None:
        raise ProviderError("semantic", "worker_output_crc32c_missing", {"key": item.key})
    if "-" in item.crc32c:
        actual_crc = head.crc32c
    else:
        actual_crc = head.full_crc32c or (
            head.crc32c if head.crc32c and "-" not in head.crc32c else None
        )
    if actual_crc is None:
        raise ProviderError("semantic", "worker_output_crc32c_missing", {"key": item.key})
    if actual_crc != item.crc32c:
        raise ProviderError("semantic", "worker_output_crc32c_mismatch", {"key": item.key})
    return (
        ArtifactIdentity(byte_count=size, crc32c=actual_crc),
        ArtifactIdentity(byte_count=size, crc32c=item.crc32c),
    )


def find_reuse_pointer(
    storage: ObjectStorePort, bucket: str, reuse_key: str
) -> Stage2ReusePointer | None:
    """Distinguish a missing reusable source from a broken one before a proposal."""
    key = reuse_pointer_key(reuse_key)
    if storage.head(bucket, key) is None:
        return None
    try:
        pointer = Stage2ReusePointer.model_validate_json(storage.read_small(bucket, key))
    except ValidationError as exc:
        raise ProviderError(
            "semantic",
            f"stage2_reuse_pointer_malformed ({exc.error_count()} error(s))",
            {"key": key},
        ) from exc
    if pointer.reuse_key != reuse_key or pointer.bucket != bucket:
        raise ProviderError("semantic", "stage2_reuse_pointer_mismatch", {"key": key})
    return pointer


def publish_reuse_pointer(
    deps: ExecutionDeps,
    plan: ApprovedExecutionPlan,
    *,
    receipt: WorkerReceipt,
    receipt_key: str,
    output_prefix: str,
) -> None:
    """Write this run's pointer once; a pointer an earlier run wrote for the key is kept."""
    reuse_key = plan.stage2_reuse_key
    if reuse_key is None:
        return
    key = reuse_pointer_key(reuse_key)
    if deps.storage.head(deps.bucket, key) is not None:
        return
    pointer = Stage2ReusePointer(
        reuse_key=reuse_key,
        receipt_digest=receipt.digest,
        run_id=plan.run_id,
        plan_id=plan.plan_id,
        reference_genome=plan.reference_genome,
        bucket=deps.bucket,
        receipt_key=receipt_key,
        output_prefix=output_prefix,
        image=receipt.image,
    )
    try:
        deps.storage.put_bytes(
            deps.bucket,
            key,
            canonical_json(pointer.model_dump(mode="json")).encode("utf-8"),
            content_type="application/json",
        )
    except ProviderError as exc:
        if exc.code != ProviderCode.OBJECT_CONTENT_CONFLICT or (
            find_reuse_pointer(deps.storage, deps.bucket, reuse_key) is None
        ):
            raise


def publish_prepared_reference(
    deps: ExecutionDeps,
    base: str,
    prefix: str,
    receipt: WorkerReceipt,
    galaxy: PrebuiltGalaxyManifest | None,
) -> None:
    key = f"{base}/source.json"
    if deps.storage.head(deps.bucket, key) is not None:
        return
    entry = _prepared_source(deps.bucket, prefix, receipt, galaxy)
    try:
        deps.storage.put_bytes(
            deps.bucket,
            key,
            canonical_json(entry.model_dump(mode="json")).encode(),
            content_type="application/json",
        )
    except ProviderError as exc:
        if exc.code != ProviderCode.OBJECT_CONTENT_CONFLICT:
            raise
