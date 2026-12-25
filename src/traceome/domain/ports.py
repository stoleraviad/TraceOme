"""Define the external operations a workflow can request and the evidence each returns."""

import re
from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import (
    AwareDatetime,
    Field,
    JsonValue,
    StrictInt,
    StrictStr,
    model_validator,
)

from traceome.domain.contracts import (
    ArtifactProof,
    ContentId,
    Digest,
    JsonTuple,
    OneLine,
    OneLineTuple,
    ServerChecksum,
    StrictFrozenContract,
    Text,
    canonical_json_digest,
    sha256_bytes,
)
from traceome.domain.events import (
    ArtifactReference,
    JourneyBundleIdentity,
    JourneyEvent,
)
from traceome.domain.faults import ProviderError
from traceome.domain.index_source import GalaxyMiss, PrebuiltGalaxyManifest
from traceome.domain.observations import require_alternatives
from traceome.domain.reference import AssemblySummary
from traceome.domain.vocab import GpuCapacity, JobStatus, ReferenceSourceKind


@runtime_checkable
class EventValidator(Protocol):
    """Validate each event against the Journey before appending it."""

    def validate_append(
        self,
        prefix: Sequence[JourneyEvent],
        candidate: JourneyEvent,
    ) -> None:
        """Raise ``ValueError`` if ``candidate`` violates a semantic invariant on ``prefix``."""
        ...


class ArtifactReader(Protocol):
    """Only verified reads are available to consumers of recorded evidence."""

    def get_bytes(self, reference: ArtifactReference) -> bytes:
        """Read and verify the exact bytes named by ``reference``."""
        ...


@runtime_checkable
class ArtifactStore(ArtifactReader, Protocol):
    """Store immutable artifacts by content and verify references on read."""

    def put_bytes(
        self,
        content: bytes,
        *,
        media_type: str,
        journey_id: str,
        source_event_id: str,
    ) -> ArtifactReference:
        """Store exact bytes once by SHA-256 and return its ``ArtifactReference``."""
        ...

    def exists(self, content_id: ContentId) -> bool:
        """Return whether ``content_id`` is currently retained in the store."""
        ...


@runtime_checkable
class JourneyStore(Protocol):
    """Append-only event-sourced Journey store (Single Source of Truth, ADR 0001)."""

    @property
    def journey_id(self) -> str:
        """Canonical UUID of the Journey managed by this store."""
        ...

    def append(
        self,
        event_type: str,
        payload: Mapping[str, JsonValue],
        *,
        parent_ids: Sequence[str] = (),
        artifact_references: Sequence[ArtifactReference] = (),
        occurred_at: str | None = None,
        event_id: str | None = None,
        expected_count: int | None = None,
    ) -> JourneyEvent:
        """Append atomically if the expected length of this append-only Journey still holds."""
        ...

    def events(self) -> tuple[JourneyEvent, ...]:
        """Return all admitted events in exact append order."""
        ...

    def get_event(self, event_id: str) -> JourneyEvent | None:
        """Return the admitted event with ``event_id``, or ``None`` if absent."""
        ...

    def head(self) -> JourneyEvent | None:
        """Return the most recently appended event, or ``None`` for an empty Journey."""
        ...

    def bundle_identity(self) -> JourneyBundleIdentity:
        """Compute the exact cryptographic identity of the Journey log and artifact manifest."""
        ...


OneLinePairTuple = JsonTuple[tuple[OneLine, OneLine]]

VariantSourceKind = Literal["ncbi_dbsnp", "ncbi_variation", "eva", "fake"]
"""Which upstream variant database answered a placement query."""

ToolName = Literal["bcftools"]
"""Supported bundled bioinformatics CLI tools."""


class BucketReceipt(StrictFrozenContract):
    """Secret-free receipt for an idempotent bucket ensure operation (ADR 0017)."""

    name: OneLine
    provider_id: OneLine
    region: OneLine
    resource_count: StrictInt = Field(default=1, ge=0)
    reused: bool = False


class ObjectReceipt(StrictFrozenContract):
    """Secret-free receipt for an object storage head, put, or copy operation."""

    bucket: OneLine
    key: OneLine
    byte_count: StrictInt = Field(ge=0)
    crc32c: OneLine | None = None
    full_crc32c: OneLine | None = None
    sha256: Digest | None = None
    source_digest: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    server_checksum: ServerChecksum | None = None
    """The store's own full-object CRC32/CRC64NVME when it computed one (never CRC32C)."""
    etag: OneLine | None = None
    last_modified: AwareDatetime | None = Field(default=None, exclude_if=lambda v: v is None)
    """S3 Last-Modified can reflect the start of a multipart upload."""
    reused: bool = False

    def require_identity(self, *, etag: str | None, crc32c: str | None) -> None:
        if etag is not None and etag != self.etag:
            raise ProviderError("semantic", "object_etag_mismatch")
        if crc32c is not None and crc32c not in (self.full_crc32c, self.crc32c):
            raise ProviderError("semantic", "object_crc32c_mismatch")


class ObjectSummary(StrictFrozenContract):
    """Object metadata safe to list during cleanup."""

    bucket: OneLine
    key: OneLine
    byte_count: StrictInt = Field(ge=0)
    last_modified: AwareDatetime | None = None


class JobSummary(StrictFrozenContract):
    """Compute job metadata safe to list during cleanup."""

    job_id: OneLine
    name: OneLine
    status: JobStatus
    created_at: AwareDatetime | None = None
    labels: OneLinePairTuple = ()


_SECRET_ENV_KEY_RE = re.compile(
    r"(?:^|_)(?:KEY|APIKEY|SECRET|TOKEN|PASS|PASSWD|PASSWORD|CREDENTIAL|CREDENTIALS|AUTH)(?:_|$)",
    re.IGNORECASE,
)


def is_secret_env_key(key: str) -> bool:
    """Identify environment keys that may expose credentials."""
    return bool(_SECRET_ENV_KEY_RE.search(key))


class JobSpec(StrictFrozenContract):
    """Layout-blind specification for submitting one Serverless AI container job.

    ``disk_size`` is required so Phase 4's run estimator supplies it explicitly.
    ``timeout_seconds`` defaults to ``None`` (omitting ``--timeout`` so the cloud
    provider's default applies, honoring donor D1) unless a stage explicitly sets one.
    """

    name: OneLine
    image: OneLine
    disk_size: OneLine
    args: JsonTuple[str] = ()
    gpu: OneLine | None = None
    cpu: OneLine | None = None
    shm_size: OneLine | None = None
    timeout_seconds: StrictInt | None = Field(default=None, ge=300, le=604800)
    env: JsonTuple[tuple[OneLine, str]] = ()
    secret_env: OneLinePairTuple = ()
    inject_files: OneLinePairTuple = ()
    labels: OneLinePairTuple = ()
    volumes: OneLineTuple = ()
    capacity: GpuCapacity = "on_demand"
    """Spot capacity applies only to GPU jobs."""
    dry_run: bool = False

    @model_validator(mode="after")
    def _validate_hardware_selector(self) -> "JobSpec":
        if self.gpu is not None and self.cpu is not None:
            raise ValueError("JobSpec cannot set both gpu and cpu selectors")
        if self.capacity == "preemptible" and self.gpu is None:
            raise ValueError("JobSpec capacity 'preemptible' requires a gpu selector")
        for env_key, _ in self.env:
            if is_secret_env_key(env_key):
                raise ValueError(
                    "JobSpec.env forbids secret-like keys; pass SecretStash selectors in secret_env"
                )
        env_keys = [key for key, _ in self.env] + [key for key, _ in self.secret_env]
        if len(set(env_keys)) != len(env_keys):
            raise ValueError("JobSpec env and secret_env keys must be unique")
        for label_key, label_val in self.labels:
            if "," in label_key or "=" in label_key or "," in label_val or "=" in label_val:
                raise ValueError("JobSpec.labels keys and values cannot contain ',' or '='")
        return self


_JOB_DIGEST_LENGTH = 16


def is_job_spec_digest(value: str) -> bool:
    return len(value) == _JOB_DIGEST_LENGTH and re.fullmatch("[0-9a-f]+", value) is not None


def compute_job_spec_digest(spec: JobSpec) -> str:
    """Bind reuse to the job's execution settings independently of its name and labels."""
    fields = spec.model_dump(mode="json", exclude={"name", "labels", "dry_run"})
    return canonical_json_digest(fields)[:_JOB_DIGEST_LENGTH]


class JobObservation(StrictFrozenContract):
    """Secret-free status snapshot and bounded log tail for one compute job.

    ``created_at`` / ``started_at`` / ``finished_at`` are the provider's own timestamps (E5):
    ``started_at - created_at`` is queue + provisioning + image pull, ``finished_at - started_at``
    is container wall time (the billed GPU/CPU window used for cost calibration).
    """

    job_id: OneLine
    name: OneLine
    status: JobStatus
    resource_count: StrictInt = Field(default=1, ge=0)
    reused: bool = False
    exit_code: StrictInt | None = None
    log_tail: str = ""
    detail: Text | None = None
    state_code: OneLine | None = None
    """The provider's machine-readable reason for the state (e.g. ``ContainerFailed``)."""
    failure_origin: Literal["container", "provider"] | None = None
    """Distinguish an unsuccessful container exit from a platform interruption."""
    created_at: OneLine | None = None
    started_at: OneLine | None = None
    finished_at: OneLine | None = None


class ComputeRate(StrictFrozenContract):
    """A provider quote used to estimate the cost of a hardware choice."""

    hardware: OneLine
    capacity: GpuCapacity
    usd_per_hour: float = Field(ge=0, allow_inf_nan=False)
    source: OneLine
    pulled_at: OneLine


class SecretSelectorCheck(StrictFrozenContract):
    """Secret-free proof that one SecretStash (MysteryBox) selector resolves (C5).

    Never carries payload bytes: only the resolved secret/version identity and state.
    """

    selector: OneLine
    secret_id: OneLine
    version_id: OneLine | None = None
    state: OneLine


class TaxonCandidate(StrictFrozenContract):
    """One NCBI taxonomy candidate returned for a species query."""

    taxon_id: StrictInt = Field(ge=1)
    scientific_name: OneLine
    common_name: OneLine | None = None
    rank: OneLine | None = None
    source: ReferenceSourceKind = "ncbi_datasets"
    fallback_from: ReferenceSourceKind | None = None
    attempts: StrictInt = Field(default=1, ge=1)


class AssemblyReportRecord(StrictFrozenContract):
    """One contig/chromosome row copied from an NCBI assembly report."""

    sequence_name: OneLine
    sequence_role: OneLine
    assigned_molecule: OneLine | None = None
    genbank_accession: OneLine | None = None
    refseq_accession: OneLine | None = None
    ucsc_name: OneLine | None = None
    sequence_length: StrictInt | None = Field(default=None, ge=1)
    source: ReferenceSourceKind = "ncbi_datasets"
    fallback_from: ReferenceSourceKind | None = None
    attempts: StrictInt = Field(default=1, ge=1)


class CompanionFile(StrictFrozenContract):
    """One downloadable companion file (e.g. genomic FASTA, GFF3) with publisher checksum."""

    filename: OneLine
    url: OneLine
    byte_count: StrictInt | None = Field(default=None, ge=0)
    md5: OneLine | None = None
    source: ReferenceSourceKind = "ncbi_datasets"
    fallback_from: ReferenceSourceKind | None = None
    attempts: StrictInt = Field(default=1, ge=1)


class VariantPlacement(StrictFrozenContract):
    """One placement from dbSNP, NCBI Variation or EVA.

    An omitted allele is unknown. An empty allele represents a zero-length sequence.
    dbSNP preserves allele order across placements of a RefSNP.
    """

    variant_id: OneLine
    assembly_accession: OneLine | None = None
    assembly_name: OneLine | None = None
    allele_index: StrictInt | None = Field(default=None, ge=0)
    contig: OneLine
    position: StrictInt = Field(ge=1)
    ref: StrictStr | None = None
    alt: StrictStr | None = None
    spdi: OneLine | None = None
    source: VariantSourceKind

    @model_validator(mode="after")
    def _validate_alleles(self) -> "VariantPlacement":
        require_alternatives(self.ref, self.alt)
        for field_name, allele in (("ref", self.ref), ("alt", self.alt)):
            if allele is None:
                continue
            if allele == "-" or "\n" in allele or "\r" in allele:
                raise ValueError(f"VariantPlacement.{field_name} cannot be '-' or contain newlines")
        return self


class PaperSearchResult(StrictFrozenContract):
    """One literature hit from Europe PMC search."""

    title: Text
    pmid: OneLine | None = None
    pmcid: OneLine | None = None
    doi: OneLine | None = None
    journal: OneLine | None = None
    pub_year: StrictInt | None = Field(default=None, ge=1800, le=2200)
    is_open_access: bool = False


class PaperDocument(StrictFrozenContract):
    """One downloaded open-access paper or supplementary artifact."""

    locator: OneLine
    media_type: OneLine
    byte_count: StrictInt = Field(ge=0)
    sha256: Digest
    content: bytes

    @model_validator(mode="after")
    def _matches_bytes(self) -> "PaperDocument":
        if len(self.content) != self.byte_count or sha256_bytes(self.content) != self.sha256:
            raise ValueError("Paper bytes disagree with the download receipt")
        return self


class ToolCommandResult(StrictFrozenContract):
    """Captured output of one bounded bioinformatics tool invocation."""

    tool: ToolName
    return_code: StrictInt
    stdout: bytes
    stderr: bytes


class VcfRegionQuery(StrictFrozenContract):
    """One 1-based inclusive genomic interval to extract from a VCF/gVCF."""

    contig: OneLine
    start: StrictInt = Field(ge=1)
    end: StrictInt = Field(ge=1)

    @model_validator(mode="after")
    def _validate_interval(self) -> "VcfRegionQuery":
        if self.end < self.start:
            raise ValueError("VcfRegionQuery end must be greater than or equal to start")
        return self


class VcfHeaderInfo(StrictFrozenContract):
    """Parsed samples and contigs extracted from a VCF/gVCF header."""

    samples: OneLineTuple = ()
    contigs: OneLineTuple = ()
    raw_header: str


@runtime_checkable
class ObjectStorePort(Protocol):
    """Write objects once and verify their contents on reuse."""

    def ensure_bucket(self, name: str) -> BucketReceipt:
        """Look up ``name`` and reuse if active, or create once (``resource_count=1``)."""
        ...

    def put_bytes(
        self,
        bucket: str,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> ObjectReceipt:
        """Write immutable bytes once with CRC32C/SHA-256 and reuse exact matches."""
        ...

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
        """Stream a local file once with transfer-edge CRC32C verification."""
        ...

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
        """Stream an object to ``path`` with transfer-edge byte-count and CRC32C verification.

        Verifies whole-object CRC32C when present, or per-part + composite CRC32C (``<b64>-<N>``)
        for multipart objects without ``checksum-crc32c-full`` metadata. Returns an
        ``ObjectReceipt`` whose ``full_crc32c`` is the computed whole-object CRC32C of the bytes.
        """
        ...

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
        """Copy an existing object write-once without overwriting conflicting bytes."""
        ...

    def list_folders(self, bucket: str, prefix: str) -> tuple[str, ...]:
        """Immediate folder names matching prefix, without a trailing slash."""
        ...

    def head(self, bucket: str, key: str) -> ObjectReceipt | None:
        """Return object metadata/checksums, or ``None`` if the key does not exist."""
        ...

    def read_small(
        self,
        bucket: str,
        key: str,
        *,
        max_bytes: int | None = None,
    ) -> bytes:
        """Read a small object (JSON manifest/receipt/index) up to ``max_bytes``."""
        ...


@runtime_checkable
class ComputeJobPort(Protocol):
    """Submit and inspect jobs without authority to cancel or delete them."""

    def lookup(self, spec: JobSpec) -> JobObservation | None:
        """Find the single matching name and specification without creating a job."""
        ...

    def submit(self, spec: JobSpec) -> JobObservation:
        """Look up ``spec.name`` before creating; reuse existing job (``resource_count=1``)."""
        ...

    def observe(self, job_id: str, *, log_tail_lines: int = 100) -> JobObservation:
        """Read current status and bounded log tail for an existing job."""
        ...


@runtime_checkable
class ComputePricePort(Protocol):
    """Read hourly prices for a hardware preset."""

    def rate(self, hardware: str, *, capacity: GpuCapacity) -> ComputeRate:
        """The current hourly rate of ``hardware`` bought as ``capacity``."""
        ...


@runtime_checkable
class SecretSelectorPort(Protocol):
    """Read SecretStash metadata without accessing secret payloads."""

    def resolve(self, selector: str) -> SecretSelectorCheck | None:
        """Resolve ``selector`` (name, secret ID or ``SECRET_ID@VERSION_ID``), or ``None``."""
        ...


@runtime_checkable
class ReferenceSourcePort(Protocol):
    """Public genomic reference discovery port (NCBI Datasets + E-utils fallback + Galaxy)."""

    def resolve_taxon(self, query: str) -> tuple[TaxonCandidate, ...]:
        """Resolve a species name or taxon ID to candidate NCBI taxa."""
        ...

    def discover_assemblies(
        self,
        taxon_id: int,
        *,
        limit: int = 20,
    ) -> tuple[AssemblySummary, ...]:
        """List candidate reference genome assemblies for ``taxon_id``."""
        ...

    def describe_assembly(self, accession: str) -> AssemblySummary | None:
        """Fetch metadata for one assembly accession, or ``None`` if absent."""
        ...

    def fetch_assembly_sequences(self, accession: str) -> tuple[AssemblyReportRecord, ...]:
        """Fetch and parse sequence/contig records from the assembly report."""
        ...

    def describe_companions(self, accession: str) -> tuple[CompanionFile, ...]:
        """List downloadable FASTA/annotation companion files and publisher MD5s."""
        ...

    def galaxy_manifest(
        self, accession: str, records: tuple[AssemblyReportRecord, ...]
    ) -> PrebuiltGalaxyManifest | GalaxyMiss:
        """Look up a matching complete Galaxy FASTA and BWA bundle."""
        ...


@runtime_checkable
class VariantSourcePort(Protocol):
    """Public variant placement & genomic coordinate resolution port (NCBI + EVA)."""

    def fetch_refsnp(self, rsid: str) -> tuple[VariantPlacement, ...]:
        """Fetch normalized genomic placements for a dbSNP rsID (e.g. ``rs1234``)."""
        ...

    def fetch_reference_span(self, accession: str, start: int, length: int) -> str:
        """Fetch 1-based reference nucleotide bases on ``accession``."""
        ...

    def fetch_spdi_equivalents(self, spdi: str) -> tuple[str, ...]:
        """Return canonical/equivalent SPDI expressions from NCBI Variation Services."""
        ...

    def fetch_hgvs_contextuals(self, hgvs: str) -> tuple[str, ...]:
        """Resolve an HGVS expression to contextual SPDI expressions via NCBI."""
        ...

    def fetch_eva_variant(
        self,
        assembly: str,
        variant_id: str,
    ) -> tuple[VariantPlacement, ...]:
        """Fetch clustered/submitted variant placements from EBI EVA."""
        ...

    def fetch_eva_region(
        self,
        assembly: str,
        contig: str,
        position: int,
    ) -> tuple[VariantPlacement, ...]:
        """Query EBI EVA for clustered variants at ``contig:position``."""
        ...

    def fetch_eva_contig_aliases(self, assembly: str) -> Mapping[str, str]:
        """Fetch EVA contig alias mappings for ``assembly``."""
        ...


@runtime_checkable
class PaperSourcePort(Protocol):
    """Search Europe PMC and retrieve open full-text articles."""

    def search_papers(self, query: str, *, page_size: int = 20) -> tuple[PaperSearchResult, ...]:
        """Search Europe PMC for matching open-access or indexed papers."""
        ...

    def fetch_full_text(self, pmcid: str) -> PaperDocument | None:
        """Fetch full-text XML for ``pmcid`` from Europe PMC, or ``None`` if unavailable."""
        ...


@runtime_checkable
class BioToolsPort(Protocol):
    """Local bioinformatics tool port wrapping vetted C tools (bcftools/htslib)."""

    def verify_input(self, proof: ArtifactProof, remote: ObjectReceipt | None = None) -> None:
        """Require the local file or the remote object at a read boundary to match its proof."""
        ...

    def place_index(self, name: str, data: bytes) -> str:
        """Write verified index bytes once into this port's run folder, outside every per-call
        folder, and return the local path to pass as ``index_path`` (ADR 0007)."""
        ...

    def cached_index(self, name: str, sha256: str) -> str | None:
        """Return the local path of an index placed earlier with this name and SHA-256 while its
        bytes still match, else ``None``."""
        ...

    def run_bcftools(
        self,
        args: Sequence[str],
        *,
        stdin: bytes | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> ToolCommandResult:
        """Run ``bcftools`` with strict argv, optional stdin, timeout, and secret-safe S3 env."""
        ...

    def read_vcf_header(
        self,
        vcf_uri: str,
        *,
        index_path: str | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> VcfHeaderInfo:
        """Read samples and contigs from a local or remote (s3:// / https://) VCF/gVCF."""
        ...

    def query_vcf_regions(
        self,
        vcf_uri: str,
        regions: Sequence[VcfRegionQuery],
        *,
        format_spec: str = "%CHROM\t%POS\t%REF\t%ALT[\t%GT\t%DP\t%GQ]\n",
        index_path: str | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> ToolCommandResult:
        """Query exact genomic intervals using native ``bcftools``/``htslib`` indexing."""
        ...
