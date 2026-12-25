"""Supply deterministic, stateful ports for local runs and tests."""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from traceome.adapters.identifiers import canonical_rsid, validated_accession
from traceome.adapters.policies import PUBLIC_SOURCE_LIMITS, S3_POLICY
from traceome.domain.contracts import crc32c_base64, sha256_bytes
from traceome.domain.faults import ProviderCode, ProviderError
from traceome.domain.index_source import GalaxyMiss, PrebuiltGalaxyManifest
from traceome.domain.ports import (
    AssemblyReportRecord,
    BucketReceipt,
    CompanionFile,
    ComputeRate,
    JobObservation,
    JobSpec,
    ObjectReceipt,
    ObjectSummary,
    SecretSelectorCheck,
    TaxonCandidate,
    VariantPlacement,
    compute_job_spec_digest,
)
from traceome.domain.reference import AssemblySummary
from traceome.domain.vocab import GpuCapacity, JobStatus

_FAKE_CREATED_AT = "2026-12-01T12:00:00Z"


class InMemoryObjectStore:
    """In-memory ``ObjectStorePort`` honoring ADR 0017 reuse, CRC32C, and write-once safety."""

    def __init__(self, *, region: str = "eu-north1") -> None:
        self._region = region
        self._buckets: dict[str, BucketReceipt] = {}
        self._objects: dict[tuple[str, str], tuple[bytes, ObjectReceipt]] = {}
        self._faults: dict[str, ProviderError] = {}

    def inject_fault(self, operation: str, error: ProviderError) -> None:
        """Schedule a one-shot ``ProviderError`` for the next call to ``operation``."""
        self._faults[operation] = error

    def _maybe_fail(self, operation: str) -> None:
        err = self._faults.pop(operation, None)
        if err is not None:
            raise err

    def ensure_bucket(self, name: str) -> BucketReceipt:
        self._maybe_fail("ensure_bucket")
        if not name.strip():
            raise ProviderError("rejected", "empty_bucket_name")
        existing = self._buckets.get(name)
        if existing is not None:
            return existing.validated_copy(update={"reused": True})
        receipt = BucketReceipt(
            name=name,
            provider_id=f"fake-bucket-{len(self._buckets) + 1}",
            region=self._region,
            resource_count=1,
            reused=False,
        )
        self._buckets[name] = receipt
        return receipt

    def put_bytes(
        self,
        bucket: str,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> ObjectReceipt:
        del content_type
        self._maybe_fail("put_bytes")
        crc = crc32c_base64(data)
        digest = sha256_bytes(data)
        existing = self._objects.get((bucket, key))
        if existing is not None:
            old_bytes, old_receipt = existing
            if old_bytes == data:
                return old_receipt.validated_copy(update={"reused": True})
            raise ProviderError("rejected", ProviderCode.OBJECT_CONTENT_CONFLICT, {"key": key})
        receipt = ObjectReceipt(
            bucket=bucket,
            key=key,
            byte_count=len(data),
            crc32c=crc,
            full_crc32c=crc,
            sha256=digest,
            etag=digest[:32],
            reused=False,
        )
        self._objects[(bucket, key)] = (data, receipt)
        return receipt

    def put_external(
        self,
        bucket: str,
        key: str,
        data: bytes,
        *,
        server_checksum: str,
        source_digest: str | None = None,
        sha256: str | None = None,
        last_modified: datetime | None = None,
    ) -> ObjectReceipt:
        """Seed or replace an external object with that writer's checksum metadata."""
        receipt = ObjectReceipt(
            bucket=bucket,
            key=key,
            byte_count=len(data),
            sha256=sha256_bytes(data) if sha256 is None else sha256,
            server_checksum=server_checksum,
            source_digest=source_digest,
            etag=sha256_bytes(data)[:32],
            last_modified=last_modified,
        )
        self._objects[(bucket, key)] = (data, receipt)
        return receipt

    def put_file(
        self,
        bucket: str,
        key: str,
        path: str,
        *,
        expected_byte_count: int | None = None,
        expected_crc32c: str | None = None,
        expected_sha256: str | None = None,
    ) -> ObjectReceipt:
        self._maybe_fail("put_file")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
            with os.fdopen(fd, "rb") as handle:
                data = handle.read()
        except OSError:
            raise ProviderError("rejected", "local_source_unreadable") from None
        if expected_byte_count is not None and len(data) != expected_byte_count:
            raise ProviderError("semantic", "source_identity_mismatch", {"reason": "byte_count"})
        if expected_crc32c is not None and crc32c_base64(data) != expected_crc32c:
            raise ProviderError("semantic", "source_identity_mismatch", {"reason": "crc32c"})
        if expected_sha256 is not None and sha256_bytes(data) != expected_sha256:
            raise ProviderError("semantic", "source_identity_mismatch", {"reason": "sha256"})
        return self.put_bytes(bucket, key, data)

    def get_file(
        self,
        bucket: str,
        key: str,
        path: str,
        *,
        expected_byte_count: int | None = None,
        expected_crc32c: str | None = None,
        expected_etag: str | None = None,
    ) -> ObjectReceipt:
        self._maybe_fail("get_file")
        item = self._objects.get((bucket, key))
        if item is None:
            raise ProviderError("rejected", ProviderCode.OBJECT_MISSING, {"key": key})
        data, receipt = item
        receipt.require_identity(etag=expected_etag, crc32c=None)
        if len(data) <= 0:
            raise ProviderError("semantic", "object_empty", {"key": key})
        if expected_byte_count is not None and len(data) != expected_byte_count:
            raise ProviderError(
                "semantic",
                "object_size_mismatch",
                {"key": key, "expected": expected_byte_count, "actual": len(data)},
            )
        whole_crc = crc32c_base64(data)
        if receipt.full_crc32c is not None and whole_crc != receipt.full_crc32c:
            raise ProviderError("semantic", "object_crc32c_mismatch", {"key": key})
        if expected_crc32c is not None:
            if "-" in expected_crc32c:
                if receipt.crc32c != expected_crc32c:
                    raise ProviderError("semantic", "object_crc32c_mismatch", {"key": key})
            elif whole_crc != expected_crc32c:
                raise ProviderError("semantic", "object_crc32c_mismatch", {"key": key})
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return receipt.validated_copy(update={"full_crc32c": whole_crc})

    def copy_object(
        self,
        source_bucket: str,
        source_key: str,
        dest_bucket: str,
        dest_key: str,
        *,
        expected_etag: str | None = None,
        expected_crc32c: str | None = None,
    ) -> ObjectReceipt:
        self._maybe_fail("copy_object")
        source = self._objects.get((source_bucket, source_key))
        if source is None:
            raise ProviderError("rejected", ProviderCode.OBJECT_MISSING, {"key": source_key})
        source[1].require_identity(etag=expected_etag, crc32c=expected_crc32c)
        return self.put_bytes(dest_bucket, dest_key, source[0])

    def list_folders(self, bucket: str, prefix: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    (prefix + relative.split("/", 1)[0]).rstrip("/")
                    for b, key in self._objects
                    if b == bucket
                    and key.startswith(prefix)
                    and "/" in (relative := key[len(prefix) :])
                }
            )
        )

    def list_objects(self, bucket: str, prefix: str) -> tuple[ObjectSummary, ...]:
        return tuple(
            ObjectSummary(bucket=b, key=k, byte_count=r.byte_count, last_modified=r.last_modified)
            for (b, k), (_, r) in self._objects.items()
            if b == bucket and k.startswith(prefix)
        )

    def head(self, bucket: str, key: str) -> ObjectReceipt | None:
        self._maybe_fail("head")
        item = self._objects.get((bucket, key))
        return item[1] if item is not None else None

    def read_small(
        self,
        bucket: str,
        key: str,
        *,
        max_bytes: int | None = None,
    ) -> bytes:
        self._maybe_fail("read_small")
        effective_max = S3_POLICY.small_read_max_bytes if max_bytes is None else max_bytes
        item = self._objects.get((bucket, key))
        if item is None:
            raise ProviderError("rejected", ProviderCode.OBJECT_MISSING, {"key": key})
        data = item[0]
        if len(data) > effective_max:
            raise ProviderError("rejected", ProviderCode.OBJECT_EXCEEDS_READ_SMALL_LIMIT)
        return data


class InMemoryComputeJobRunner:
    """In-memory ``ComputeJobPort`` honoring ADR 0017 idempotent job submission by name."""

    def __init__(
        self,
        *,
        project_id: str = "project-demo",
        default_status: JobStatus = "succeeded",
    ) -> None:
        self._project_id = project_id
        self._default_status: JobStatus = default_status
        self._jobs_by_name: dict[str, JobObservation] = {}
        self._jobs_by_id: dict[str, JobObservation] = {}
        self._specs: dict[str, JobSpec] = {}
        self._spec_digests: dict[str, str] = {}
        self._faults: dict[str, ProviderError] = {}

    @property
    def submitted_specs(self) -> Mapping[str, JobSpec]:
        """Inspect submitted specs by job name for assertions."""
        return dict(self._specs)

    def inject_fault(self, operation: str, error: ProviderError) -> None:
        self._faults[operation] = error

    def set_job_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        log_tail: str = "",
        exit_code: int | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        state_code: str | None = None,
        failure_origin: Literal["container", "provider"] | None = None,
        detail: str | None = None,
    ) -> None:
        """Advance a fake job's lifecycle state, log tail and provider timestamps for testing."""
        current = self._jobs_by_id[job_id]
        updated = current.validated_copy(
            update={
                "status": status,
                "log_tail": log_tail,
                "exit_code": exit_code,
                "state_code": state_code,
                "failure_origin": failure_origin,
                "detail": detail,
                "started_at": started_at or current.started_at,
                "finished_at": finished_at or current.finished_at,
            }
        )
        self._jobs_by_id[job_id] = updated
        self._jobs_by_name[updated.name] = updated

    def lookup(self, spec: JobSpec) -> JobObservation | None:
        existing = self._jobs_by_name.get(spec.name)
        if existing is not None:
            if self._spec_digests.get(spec.name) != compute_job_spec_digest(spec):
                raise ProviderError("rejected", "job_spec_mismatch", {"name": spec.name})
            return existing.validated_copy(update={"reused": True})
        return None

    def submit(self, spec: JobSpec) -> JobObservation:
        err = self._faults.pop("submit", None)
        if err is not None:
            raise err
        if existing := self.lookup(spec):
            return existing
        digest = compute_job_spec_digest(spec)
        if spec.dry_run:
            return JobObservation(
                job_id=f"dry-run:{spec.name}",
                name=spec.name,
                status="queued",
                resource_count=0,
                reused=False,
                detail="dry_run_validated",
            )
        job_id = f"fake-job-{digest}"
        obs = JobObservation(
            job_id=job_id,
            name=spec.name,
            status=self._default_status,
            resource_count=1,
            reused=False,
            exit_code=0 if self._default_status == "succeeded" else None,
            created_at=_FAKE_CREATED_AT,
        )
        self._jobs_by_name[spec.name] = obs
        self._jobs_by_id[job_id] = obs
        self._specs[spec.name] = spec
        self._spec_digests[spec.name] = digest
        return obs

    def observe(self, job_id: str, *, log_tail_lines: int = 100) -> JobObservation:
        err = self._faults.pop("observe", None)
        if err is not None:
            raise err
        if not job_id.strip():
            raise ProviderError("rejected", "empty_job_id")
        obs = self._jobs_by_id.get(job_id)
        if obs is None:
            raise ProviderError("rejected", "job_not_found", {"job_id": job_id})
        if log_tail_lines <= 0:
            return obs.validated_copy(update={"log_tail": ""})
        tail = "\n".join(obs.log_tail.splitlines()[-log_tail_lines:])
        return obs.validated_copy(update={"log_tail": tail})


class InMemoryPriceSource:
    """Fixed hourly rates with an explicit provider fault for missing prices."""

    def __init__(
        self,
        rates: Mapping[tuple[str, GpuCapacity], float],
        *,
        source: str = "fake price table",
        pulled_at: str = _FAKE_CREATED_AT,
    ) -> None:
        self._rates = dict(rates)
        self._source = source
        self._pulled_at = pulled_at

    def rate(self, hardware: str, *, capacity: GpuCapacity) -> ComputeRate:
        usd = self._rates.get((hardware, capacity))
        if usd is None:
            raise ProviderError("semantic", "no_spot_price", {"hardware": hardware})
        return ComputeRate(
            hardware=hardware,
            capacity=capacity,
            usd_per_hour=usd,
            source=self._source,
            pulled_at=self._pulled_at,
        )


class InMemorySecretStash:
    """In-memory ``SecretSelectorPort``: selectors resolve only when explicitly registered.

    Offline unit tests and local dev never contact MysteryBox; register the selectors a
    test expects to be ACTIVE (or another state) and every other selector resolves ``None``.
    """

    def __init__(self, selectors: Mapping[str, str] | None = None) -> None:
        self._states: dict[str, str] = dict(selectors or {})
        self.resolved: list[str] = []

    def register(self, selector: str, *, state: str = "ACTIVE") -> None:
        self._states[selector] = state

    def resolve(self, selector: str) -> SecretSelectorCheck | None:
        self.resolved.append(selector)
        state = self._states.get(selector)
        if state is None:
            return None
        secret_id, _, version_id = selector.partition("@")
        return SecretSelectorCheck(
            selector=selector,
            secret_id=secret_id,
            version_id=version_id or None,
            state=state,
        )


class InMemoryReferenceSource:
    """In-memory ``ReferenceSourcePort`` seeded with fixture taxa, assemblies, and indexes."""

    def __init__(
        self,
        *,
        taxa: Mapping[str, Sequence[TaxonCandidate]] | None = None,
        assemblies: Sequence[AssemblySummary] = (),
        sequences: Mapping[str, Sequence[AssemblyReportRecord]] | None = None,
        companions: Mapping[str, Sequence[CompanionFile]] | None = None,
        indexes: Sequence[PrebuiltGalaxyManifest] = (),
    ) -> None:
        self._taxa = {k.casefold(): tuple(v) for k, v in (taxa or {}).items()}
        self._assemblies = tuple(assemblies)
        self._sequences = {k: tuple(v) for k, v in (sequences or {}).items()}
        self._companions = {k: tuple(v) for k, v in (companions or {}).items()}
        self._indexes = tuple(indexes)

    def resolve_taxon(self, query: str) -> tuple[TaxonCandidate, ...]:
        if not query.strip():
            raise ProviderError("rejected", "empty_taxon_query")
        return self._taxa.get(query.strip().casefold(), ())

    def discover_assemblies(self, taxon_id: int, *, limit: int = 20) -> tuple[AssemblySummary, ...]:
        if taxon_id < 1 or limit < 1:
            raise ProviderError("rejected", "invalid_assembly_discovery_args")
        return tuple(a for a in self._assemblies if a.taxon_id == taxon_id)[:limit]

    def describe_assembly(self, accession: str) -> AssemblySummary | None:
        canonical = validated_accession(accession)
        for asm in self._assemblies:
            if asm.accession == canonical:
                return asm
        return None

    def fetch_assembly_sequences(self, accession: str) -> tuple[AssemblyReportRecord, ...]:
        canonical = validated_accession(accession)
        return self._sequences.get(canonical, ())

    def describe_companions(self, accession: str) -> tuple[CompanionFile, ...]:
        canonical = validated_accession(accession)
        return self._companions.get(canonical, ())

    def galaxy_manifest(
        self, accession: str, records: tuple[AssemblyReportRecord, ...]
    ) -> PrebuiltGalaxyManifest | GalaxyMiss:
        match = next((m for m in self._indexes if m.accession == accession), None)
        if match is None:
            return "no_catalogue_match"
        if not records or records != self._sequences.get(accession):
            return "contig_mismatch"
        return match


class InMemoryVariantSource:
    """Fixture dbSNP, SPDI and EVA records, including retired and merged identifiers."""

    def __init__(
        self,
        *,
        refsnp: Mapping[str, Sequence[VariantPlacement]] | None = None,
        reference_spans: Mapping[tuple[str, int, int], str] | None = None,
        spdi_equivalents: Mapping[str, Sequence[str]] | None = None,
        hgvs_contextuals: Mapping[str, Sequence[str]] | None = None,
        eva_variants: Mapping[tuple[str, str], Sequence[VariantPlacement]] | None = None,
        eva_regions: Mapping[tuple[str, str, int], Sequence[VariantPlacement]] | None = None,
        eva_aliases: Mapping[str, Mapping[str, str]] | None = None,
        merged: Mapping[str, str | Sequence[str]] | None = None,
        withdrawn: Collection[str] = (),
    ) -> None:
        self._refsnp = {canonical_rsid(k): tuple(v) for k, v in (refsnp or {}).items()}
        self._merged = {
            canonical_rsid(k): [canonical_rsid(t) for t in ((v,) if isinstance(v, str) else v)]
            for k, v in (merged or {}).items()
        }
        self._withdrawn = frozenset(canonical_rsid(k) for k in withdrawn)
        self._spans = dict(reference_spans or {})
        self._spdi = {k: tuple(v) for k, v in (spdi_equivalents or {}).items()}
        self._hgvs = {k: tuple(v) for k, v in (hgvs_contextuals or {}).items()}
        self._eva_variants = {
            (asm, canonical_rsid(vid)): tuple(v) for (asm, vid), v in (eva_variants or {}).items()
        }
        self._eva_regions = {k: tuple(v) for k, v in (eva_regions or {}).items()}
        self._eva_aliases = {k: dict(v) for k, v in (eva_aliases or {}).items()}

    def fetch_refsnp(self, rsid: str) -> tuple[VariantPlacement, ...]:
        canonical = canonical_rsid(rsid)
        if canonical in self._merged or canonical in self._withdrawn:
            evidence: dict[str, JsonValue] = {"rsid": canonical, "state": "withdrawn"}
            if canonical in self._merged:
                into: list[JsonValue] = list(self._merged[canonical])
                evidence.update(state="merged", merged_into=into)
            raise ProviderError("semantic", "refsnp_primary_snapshot_missing", evidence)
        return self._refsnp.get(canonical, ())

    def fetch_reference_span(self, accession: str, start: int, length: int) -> str:
        if (
            not accession.strip()
            or start < 1
            or length < 1
            or length > PUBLIC_SOURCE_LIMITS.ncbi_max_span_length
        ):
            raise ProviderError("rejected", "invalid_reference_span_args")
        span = self._spans.get((accession.strip(), start, length))
        if span is None:
            raise ProviderError("rejected", "reference_span_not_seeded")
        return span

    def fetch_spdi_equivalents(self, spdi: str) -> tuple[str, ...]:
        if not spdi.strip():
            raise ProviderError("rejected", "empty_spdi_query")
        return self._spdi.get(spdi.strip(), ())

    def fetch_hgvs_contextuals(self, hgvs: str) -> tuple[str, ...]:
        if not hgvs.strip():
            raise ProviderError("rejected", "empty_hgvs_query")
        return self._hgvs.get(hgvs.strip(), ())

    def fetch_eva_variant(
        self,
        assembly: str,
        variant_id: str,
    ) -> tuple[VariantPlacement, ...]:
        return self._eva_variants.get((assembly, canonical_rsid(variant_id)), ())

    def fetch_eva_region(
        self,
        assembly: str,
        contig: str,
        position: int,
    ) -> tuple[VariantPlacement, ...]:
        if position < 1:
            raise ProviderError("rejected", "eva_position_must_be_positive")
        return self._eva_regions.get((assembly, contig, position), ())

    def fetch_eva_contig_aliases(self, assembly: str) -> Mapping[str, str]:
        return dict(self._eva_aliases.get(assembly, {}))
