"""Verify any earlier transfer before dispatch. Stage fresh inputs during reference preparation."""

import re

from pydantic import ValidationError

from traceome.domain.contracts import canonical_json
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import ApprovedExecutionPlan, FastqInput, split_s3_uri
from traceome.domain.provenance import crc_check
from traceome.workflows.execution.models import (
    ExecutionDeps,
    FastqStagingReceipt,
    WorkerObjectSpec,
    WorkerObjectTuple,
)
from traceome.workflows.execution_receipts import (
    FastqInputsStaged,
    TransferMode,
    TransferModes,
    staging_lines,
)
from traceome.workflows.inputs import inspect_fastq_input

_KEY_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _staged_key(plan: ApprovedExecutionPlan, deps: ExecutionDeps, idx: int, fq: FastqInput) -> str:
    safe_name = _KEY_SAFE_RE.sub("-", fq.basename).strip("-.") or "reads.fastq.gz"
    # External constraint: Parabricks fq2bam detects gzip by filename suffix, not magic bytes.
    if fq.media_type == "application/gzip" and not safe_name.lower().endswith(".gz"):
        safe_name = (
            f"{safe_name}.gz"
            if safe_name.lower().endswith((".fastq", ".fq"))
            else f"{safe_name}.fastq.gz"
        )
    return f"{deps.policy.staged_inputs_prefix}/{plan.run_id}/{idx:02d}-{safe_name}"


def _staging_receipt_key(plan: ApprovedExecutionPlan, deps: ExecutionDeps) -> str:
    return f"{deps.policy.staged_inputs_prefix}/{plan.run_id}/staging-receipt.json"


def _require_approved_input(recorded: FastqInput, deps: ExecutionDeps) -> None:
    observed = inspect_fastq_input(recorded.location, deps.storage)
    drift = []
    if observed.byte_count != recorded.byte_count:
        drift.append("byte_count")
    if recorded.mtime_ns is not None and observed.mtime_ns != recorded.mtime_ns:
        drift.append("mtime_ns")
    if recorded.crc32c is not None and observed.crc32c != recorded.crc32c:
        drift.append("crc32c")
    if recorded.etag is not None and observed.etag != recorded.etag:
        drift.append("etag")
    if drift:
        raise ProviderError(
            "semantic",
            "fastq_input_changed_since_intake",
            {"location": recorded.location, "fields": ", ".join(drift)},
        )


def _stage_one_fastq(
    plan: ApprovedExecutionPlan,
    deps: ExecutionDeps,
    idx: int,
    fq: FastqInput,
) -> tuple[WorkerObjectSpec, TransferMode]:
    """Use the original object when possible. Local inputs stay outside the artifact store."""
    role = f"fastq_{idx}"
    if fq.kind == "local":
        _require_approved_input(fq, deps)
        key = _staged_key(plan, deps, idx, fq)
        receipt = deps.storage.put_file(
            deps.bucket,
            key,
            fq.location,
            expected_byte_count=fq.byte_count,
        )
        _require_approved_input(fq, deps)
        mode = "uploaded"
    else:
        src_bucket, src_key = split_s3_uri(fq.location)
        if src_bucket == deps.bucket:
            return (
                WorkerObjectSpec(
                    role=role,
                    bucket=src_bucket,
                    key=src_key,
                    byte_count=fq.byte_count,
                    crc32c=fq.crc32c,
                    etag=fq.etag,
                ),
                "in_place",
            )
        key = _staged_key(plan, deps, idx, fq)
        receipt = deps.storage.copy_object(
            src_bucket, src_key, deps.bucket, key, expected_etag=fq.etag, expected_crc32c=fq.crc32c
        )
        mode = "copied"
    if (receipt.bucket, receipt.key) != (deps.bucket, key):
        raise ProviderError("semantic", "fastq_staging_receipt_mismatch")
    if (
        receipt.full_crc32c
        and crc_check(receipt.crc32c) == "crc32c_full"
        and receipt.full_crc32c != receipt.crc32c
    ):
        raise ProviderError("semantic", "staged_fastq_identity_invalid")
    try:
        item = WorkerObjectSpec(
            role=role,
            bucket=receipt.bucket,
            key=receipt.key,
            byte_count=receipt.byte_count,
            crc32c=receipt.full_crc32c or receipt.crc32c,
            etag=receipt.etag if not (receipt.full_crc32c or receipt.crc32c) else None,
        )
    except ValidationError as exc:
        raise ProviderError("semantic", "staged_fastq_identity_invalid") from exc
    return item, mode


def check_inputs(plan: ApprovedExecutionPlan, deps: ExecutionDeps) -> FastqStagingReceipt | None:
    """Refuse changed inputs before starting a new job, including after a retry."""
    receipt_key = _staging_receipt_key(plan, deps)
    if deps.storage.head(deps.bucket, receipt_key) is None:
        for fq in plan.fastq_inputs:
            _require_approved_input(fq, deps)
        return None
    try:
        existing = FastqStagingReceipt.model_validate_json(
            deps.storage.read_small(deps.bucket, receipt_key)
        )
    except ValidationError as exc:
        raise ProviderError(
            "semantic",
            f"fastq_staging_receipt_malformed ({type(exc).__name__})",
            {"receipt_key": receipt_key},
        ) from exc
    if existing.run_id != plan.run_id or existing.sources != plan.fastq_inputs:
        raise ProviderError(
            "semantic", "fastq_staging_receipt_mismatch", {"receipt_key": receipt_key}
        )
    for idx, (fq, item) in enumerate(zip(existing.sources, existing.objects, strict=True)):
        in_place = fq.kind == "s3" and split_s3_uri(fq.location)[0] == deps.bucket
        key = split_s3_uri(fq.location)[1] if in_place else _staged_key(plan, deps, idx, fq)
        if item.bucket != deps.bucket or item.key != key:
            raise ProviderError("semantic", "fastq_staging_receipt_mismatch")
        head = deps.storage.head(item.bucket, item.key)
        if head is None and not in_place:
            _require_approved_input(fq, deps)
            restored, _ = _stage_one_fastq(plan, deps, idx, fq)
            if restored != item:
                raise ProviderError("semantic", "staged_input_receipt_changed")
        else:
            if head is None or head.byte_count != item.byte_count:
                raise ProviderError("semantic", "staged_input_missing_or_changed")
            head.require_identity(etag=item.etag, crc32c=item.crc32c)
    return existing


def stage_inputs(
    plan: ApprovedExecutionPlan, deps: ExecutionDeps, checked: FastqStagingReceipt | None
) -> tuple[WorkerObjectTuple, FastqInputsStaged]:
    """Give the worker and the Journey their views of the same transfer."""
    receipt_key = _staging_receipt_key(plan, deps)
    modes: TransferModes | None = None
    if checked:
        receipt = checked
    else:
        staged = [_stage_one_fastq(plan, deps, idx, fq) for idx, fq in enumerate(plan.fastq_inputs)]
        try:
            receipt = FastqStagingReceipt(
                run_id=plan.run_id,
                sources=plan.fastq_inputs,
                objects=tuple(spec for spec, _ in staged),
            )
        except ValidationError as exc:
            raise ProviderError("semantic", "fastq_staging_receipt_mismatch") from exc
        deps.storage.put_bytes(
            deps.bucket,
            receipt_key,
            canonical_json(receipt.model_dump(mode="json")).encode("utf-8"),
            content_type="application/json",
        )
        modes = tuple(mode for _, mode in staged)
    objects = tuple(item.pointer() for item in receipt.objects)
    return receipt.objects, FastqInputsStaged(
        receipt_key=receipt_key,
        objects=objects,
        sources=tuple(fq.location for fq in receipt.sources),
        modes=modes,
        reused=modes is None,
        artifact_lines=staging_lines(objects, modes),
    )
