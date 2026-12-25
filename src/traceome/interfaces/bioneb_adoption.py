"""Read-only discovery and verification of finished BioNeb results for Gate 1 reuse."""

from __future__ import annotations

import re
import uuid
from collections import Counter
from datetime import UTC, datetime
from typing import Annotated, Final, Literal

from pydantic import AfterValidator, ConfigDict, Field, StrictInt

from traceome.domain.contracts import (
    Digest,
    FrozenContract,
    OneLine,
    ServerChecksum,
    StrictFrozenContract,
    sha256_bytes,
)
from traceome.domain.execution import (
    BioNebOrigin,
    ReferenceSelection,
    Stage2ReusePointer,
    WorkerToolVersions,
)
from traceome.domain.faults import ProviderCode, ProviderError
from traceome.domain.handoffs import FastqInput
from traceome.domain.immutable import ReadOnlyDict
from traceome.domain.index_source import GALAXY_FILES
from traceome.domain.ports import ObjectStorePort
from traceome.workflows.execution import WorkerObjectSpec, WorkerReceipt
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.planning import ReuseMiss, estimate_parameters
from traceome.workflows.selection import stage2_reuse_key

BIONEB_RUN_PREFIX: Final = "bio-neb-"
_ID_NAMESPACE: Final = uuid.UUID("5f0d3c1e-38b1-4c2a-9a38-0b10eb0ad0b7")
"""Fixed namespace so a BioNeb run folder always maps to the same origin run/plan ids."""

ADOPTED_ROLES: Final[dict[str, str]] = {
    "gVCF": "gvcf",
    "gvcf_index": "gvcf_index",
    "duplicate_metrics": "duplicate_metrics",
    "wgs_metrics": "bammetrics",
    "qc_metrics": "qc_metrics:qc-metrics.tar",
    "pbrun_log": "fq2bam_log",
}
"""BioNeb output role → TraceOme ``OUTPUT_CONTRACT`` role. The BAM is left out
(``bam_download`` defaults to false, so a TraceOme plan for these inputs never asks for it)."""

_READ_ROLES: Final = ("read_1", "read_2")
_RUN_STAMP: Final = re.compile(r"-(\d{8}t\d{6}z)-")


class _BioNebRecord(FrozenContract):
    """The foreign manifest and receipts can contain fields outside our contract."""

    model_config = ConfigDict(extra="ignore")


class _BioNebObject(_BioNebRecord):
    role: str
    bucket: str | None = None
    object_key: str
    local_target: str | None = None
    byte_count: StrictInt = Field(gt=0)
    sha256: Digest


class _BioNebManifest(_BioNebRecord):
    """The fields this adoption reads from ``bio-neb.execution-success-manifest/1``."""

    schema_version: Literal["bio-neb.execution-success-manifest/1"]
    outputs: tuple[_BioNebObject, ...]
    chain_outputs: tuple[_BioNebObject, ...]
    inputs: tuple[_BioNebObject, ...]
    worker_receipt: _BioNebObject
    worker_runtime_image: str = Field(min_length=1)
    pbrun_version: str = Field(min_length=1)
    parabricks_argv: tuple[str, ...] = ()


class _BioNebTool(_BioNebRecord):
    version: str = Field(min_length=1)


class _BioNebReceipt(_BioNebRecord):
    """The toolchain a BioNeb worker receipt recorded."""

    operation: Literal["consume_prepared_reference"]
    tools: Annotated[dict[str, _BioNebTool], AfterValidator(ReadOnlyDict)]


class AdoptedOutput(StrictFrozenContract):
    """One adopted output and the checks it passed."""

    role: OneLine
    bioneb_role: OneLine
    key: OneLine
    byte_count: StrictInt = Field(gt=0)
    sha256: Digest
    server_checksum: ServerChecksum


def adoption_ids(bioneb_run: str) -> tuple[str, str]:
    """The fixed origin ``(run_id, plan_id)`` a discovered BioNeb run is recorded under."""
    return (
        str(uuid.uuid5(_ID_NAMESPACE, f"{bioneb_run}:run")),
        str(uuid.uuid5(_ID_NAMESPACE, f"{bioneb_run}:plan")),
    )


def _translate_receipt(
    storage: ObjectStorePort,
    bucket: str,
    execution_prefix: str,
    manifest: _BioNebManifest,
    accession: str,
) -> tuple[WorkerReceipt, tuple[AdoptedOutput, ...]]:
    run_id, plan_id = adoption_ids(execution_prefix.split("/", 1)[0])
    if manifest.worker_receipt.object_key != f"{execution_prefix}/worker-receipt.json":
        raise ProviderError("semantic", "bioneb_receipt_outside_run")
    bioneb_receipt = _BioNebReceipt.model_validate_json(
        _read_recorded(
            storage,
            bucket,
            manifest.worker_receipt.object_key,
            sha256=manifest.worker_receipt.sha256,
        )
    )

    recorded = {item.role: item for item in (*manifest.outputs, *manifest.chain_outputs)}
    if len(recorded) != len(manifest.outputs) + len(manifest.chain_outputs):
        raise ProviderError("semantic", "bioneb_duplicate_output_role")
    missing = sorted(set(ADOPTED_ROLES) - set(recorded))
    if missing:
        raise ProviderError("semantic", "bioneb_output_not_recorded", {"roles": ", ".join(missing)})
    outputs = tuple(
        _check_output(storage, bucket, recorded[bioneb_role], role, execution_prefix)
        for bioneb_role, role in ADOPTED_ROLES.items()
    )

    receipt = WorkerReceipt(
        operation="consume_prepared_reference",
        run_id=run_id,
        plan_id=plan_id,
        reference_genome=accession,
        outputs=tuple(
            WorkerObjectSpec(
                role=item.role,
                bucket=bucket,
                key=item.key,
                byte_count=item.byte_count,
                sha256=item.sha256,
                server_checksum=item.server_checksum,
            )
            for item in outputs
        ),
        image=manifest.worker_runtime_image,
        tool_versions=WorkerToolVersions(
            parabricks=manifest.pbrun_version.removeprefix("pbrun:").strip(),
            bwa="not used (pbrun germline)",
            samtools=_tool_version(bioneb_receipt, "samtools"),
        ),
    )
    return receipt, outputs


def read_legacy_receipt(storage: ObjectStorePort, source: Stage2ReusePointer) -> WorkerReceipt:
    origin = source.bioneb
    if origin is None:
        raise ProviderError("semantic", "bioneb_origin_missing")
    raw = _read_recorded(storage, source.bucket, source.receipt_key, sha256=origin.manifest_sha256)
    manifest = _BioNebManifest.model_validate_json(raw)
    receipt, _ = _translate_receipt(
        storage, source.bucket, source.output_prefix, manifest, source.reference_genome
    )
    if receipt.digest != source.receipt_digest:
        raise ProviderError("semantic", "bioneb_receipt_changed")
    return receipt


def _legacy_sample(argv: tuple[str, ...], inputs: dict[str, _BioNebObject]) -> str | None:
    match argv:
        case [
            "pbrun",
            "germline",
            "--ref",
            ref,
            "--in-fq",
            first,
            second,
            "--out-bam",
            _,
            "--out-variants",
            _,
            "--read-group-sm",
            sample,
            "--num-gpus",
            "1",
            "--gvcf",
            "--out-duplicate-metrics",
            _,
            "--logfile",
            _,
        ]:
            targets = (ref, first, second)
            if (
                len(set(targets)) != 3
                or any(
                    role not in inputs or inputs[role].local_target != target
                    for role, target in zip(("genomic_fasta", *_READ_ROLES), targets, strict=True)
                )
                or any(
                    role not in inputs or inputs[role].local_target != ref + suffix
                    for role, suffix in GALAXY_FILES.items()
                )
            ):
                return None
            return sample
        case _:
            return None


def discover_legacy(
    storage: ObjectStorePort,
    bucket: str,
    key: str,
    fastqs: tuple[FastqInput, ...],
    reference: ReferenceSelection,
) -> Stage2ReusePointer | ReuseMiss:
    """Match the approved BioNeb recipe against a verified Galaxy bundle without writing keys."""
    galaxy = reference.galaxy
    miss = f"No matching finished results in s3://{bucket}"
    if galaxy is None:
        return ReuseMiss(f"No earlier result for the NCBI build in s3://{bucket}")
    if len(fastqs) != 2 or any(not fq.location.startswith(f"s3://{bucket}/") for fq in fastqs):
        return ReuseMiss(miss + " (BioNeb requires paired reads in that bucket)")
    defaults = estimate_parameters(
        fastq_bytes=sum(f.byte_count for f in fastqs), reference_bases=reference.reference_bases
    )
    if key != stage2_reuse_key(fastqs, reference, defaults):
        return ReuseMiss(miss + " (different output options)")
    refusals: Counter[str] = Counter()
    for folder in sorted(storage.list_folders(bucket, BIONEB_RUN_PREFIX)):
        if not _RUN_STAMP.search(folder):
            continue
        prefix = f"{folder}/execution/{folder.removeprefix(BIONEB_RUN_PREFIX)}"
        manifest_key = prefix + "/manifest.json"
        try:
            raw = storage.read_small(bucket, manifest_key)
            manifest = _BioNebManifest.model_validate_json(raw)
            inputs = {item.role: item for item in manifest.inputs}
            if any(
                role not in inputs or f"s3://{bucket}/{inputs[role].object_key}" != fq.location
                for role, fq in zip(_READ_ROLES, fastqs, strict=True)
            ):
                refusals["different FASTQs"] += 1
                continue
            sample = _legacy_sample(manifest.parabricks_argv, inputs)
            if (
                not sample
                or len(inputs) != len(manifest.inputs)
                or any(
                    item.bucket not in (None, bucket)
                    for item in (
                        *manifest.inputs,
                        *manifest.outputs,
                        *manifest.chain_outputs,
                        manifest.worker_receipt,
                    )
                )
            ):
                refusals["different recipe or input paths"] += 1
                continue
            if inputs["fasta_fai"].sha256 != galaxy.fai_sha256:
                refusals["different FASTA index"] += 1
                continue
            if not all(
                (head := storage.head(bucket, item.object_key))
                and head.source_digest == sha256_bytes(file.url.encode())
                and head.byte_count == file.byte_count == item.byte_count
                and head.sha256 == item.sha256
                for role, file in zip(GALAXY_FILES, galaxy.files, strict=True)
                for item in (inputs[role],)
            ):
                refusals["different Galaxy files"] += 1
                continue
            started = _run_started(folder)
            observed = tuple(
                _inspect_fastq(storage, bucket, inputs, role, started) for role in _READ_ROLES
            )
            if observed != fastqs:
                refusals["different FASTQs"] += 1
                continue
            receipt, _ = _translate_receipt(storage, bucket, prefix, manifest, reference.accession)
            return Stage2ReusePointer(
                reuse_key=key,
                run_id=receipt.run_id,
                plan_id=receipt.plan_id,
                reference_genome=reference.accession,
                bucket=bucket,
                receipt_key=manifest_key,
                output_prefix=prefix,
                image=receipt.image,
                receipt_digest=receipt.digest,
                bioneb=BioNebOrigin(
                    sample=sample,
                    manifest_sha256=sha256_bytes(raw),
                ),
            )
        except ProviderError as exc:
            if exc.fault_class not in ("semantic", "rejected"):
                raise
            if exc.code == ProviderCode.OBJECT_MISSING:
                refusals["missing manifest or receipt"] += 1
                continue
            if (
                not exc.detail.startswith("bioneb_")
                and exc.code != ProviderCode.OBJECT_EXCEEDS_READ_SMALL_LIMIT
            ):
                raise
            reason = {
                "bioneb_output_not_recorded": "missing output",
                "bioneb_output_missing": "missing output",
            }.get(exc.detail, exc.detail.removeprefix("bioneb_").replace("_", " "))
            refusals[reason] += 1
        except ValueError:
            refusals["invalid BioNeb record"] += 1
    details = ", ".join(f"{n} {why}" for why, n in refusals.items())
    count = refusals.total()
    noun = "candidate" if count == 1 else "candidates"
    return ReuseMiss(
        f"{miss} ({count} BioNeb {noun} refused" + (f", {details}" if details else "") + ")"
    )


def _read_recorded(storage: ObjectStorePort, bucket: str, key: str, *, sha256: str | None) -> bytes:
    """A small BioNeb JSON file, checked against the SHA-256 BioNeb recorded for it."""
    data = storage.read_small(bucket, key)
    if sha256 is not None and sha256_bytes(data) != sha256:
        raise ProviderError("semantic", "bioneb_record_sha256_mismatch", {"key": key})
    return data


def _check_output(
    storage: ObjectStorePort,
    bucket: str,
    item: _BioNebObject,
    role: str,
    execution_prefix: str,
) -> AdoptedOutput:
    """One output still matches BioNeb's record: size and SHA-256 metadata, and the store
    reports its own full-object checksum for Stage 2 to compare later."""
    if not item.object_key.startswith(f"{execution_prefix}/"):
        raise ProviderError("semantic", "bioneb_output_outside_run", {"key": item.object_key})
    head = storage.head(bucket, item.object_key)
    if head is None:
        raise ProviderError("semantic", "bioneb_output_missing", {"key": item.object_key})
    if head.byte_count != item.byte_count:
        raise ProviderError("semantic", "bioneb_output_byte_count_mismatch", {"key": head.key})
    if head.sha256 != item.sha256:
        raise ProviderError("semantic", "bioneb_output_sha256_mismatch", {"key": head.key})
    if head.server_checksum is None:
        raise ProviderError("semantic", "bioneb_output_server_checksum_missing", {"key": head.key})
    return AdoptedOutput(
        role=role,
        bioneb_role=item.role,
        key=item.object_key,
        byte_count=item.byte_count,
        sha256=item.sha256,
        server_checksum=head.server_checksum,
    )


def _run_started(bioneb_run: str) -> datetime:
    """When BioNeb created the run, from the UTC stamp it puts in every run folder name."""
    match = _RUN_STAMP.search(bioneb_run)
    if match is None:
        raise ProviderError("rejected", "bioneb_run_folder_invalid", {"run": bioneb_run})
    return datetime.strptime(match.group(1), "%Y%m%dt%H%M%Sz").replace(tzinfo=UTC)


def _inspect_fastq(
    storage: ObjectStorePort,
    bucket: str,
    by_role: dict[str, _BioNebObject],
    role: str,
    started: datetime,
) -> FastqInput:
    """The FASTQ as TraceOme's own intake observes it, trusted to be the bytes BioNeb read.

    Refuses a size change, SHA-256 metadata that contradicts the manifest, a last-modified time
    at or after the run's start, or a change between the two HEADs. Not a proof: a multipart
    write started before the run keeps that earlier time (the FASTQ trust limit, module docstring).
    """
    item = by_role.get(role)
    if item is None:
        raise ProviderError("semantic", "bioneb_input_not_recorded", {"role": role})
    head = storage.head(bucket, item.object_key)
    if head is None or head.byte_count != item.byte_count:
        raise ProviderError("semantic", "bioneb_input_byte_count_mismatch", {"role": role})
    if head.sha256 is not None and head.sha256 != item.sha256:
        raise ProviderError("semantic", "bioneb_input_sha256_mismatch", {"role": role})
    if head.last_modified is None or head.last_modified >= started:
        raise ProviderError("semantic", "bioneb_input_written_after_run_started", {"role": role})
    observed = inspect_fastq_input(f"s3://{bucket}/{item.object_key}", storage)
    if observed.byte_count != head.byte_count or observed.etag != head.etag:
        raise ProviderError("semantic", "bioneb_input_changed_during_adoption", {"role": role})
    return observed


def _tool_version(receipt: _BioNebReceipt, name: str) -> str:
    tool = receipt.tools.get(name)
    if tool is None:
        raise ProviderError("semantic", "bioneb_tool_not_recorded", {"tool": name})
    return tool.version.removeprefix(f"{name} ").strip() or tool.version
