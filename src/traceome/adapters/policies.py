"""Define service limits, allowlists, timeouts and retry defaults for adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, get_args

from traceome.domain.contracts import ARTIFACT_IO_POLICY, MIB, ArtifactIOPolicy
from traceome.domain.faults import FailurePolicy
from traceome.domain.vocab import ReferenceSourceKind
from traceome.settings import Settings

GIB = 1024 * MIB

DEFAULT_ADAPTER_FAILURE_POLICY = FailurePolicy()
"""Global default retry/routing policy shared across adapters unless explicitly overridden."""

HttpSurface = Literal[
    "ncbi_datasets",
    "ncbi_eutils",
    "ncbi_assembly_report",
    "ncbi_taxon_assemblies",
    "ncbi_variation",
    "eva_variant",
    "eva_contig_alias",
    "galaxy_prebuilt_index",
    "europe_pmc_search",
    "pmc_open_data_listing",
    "paper_document",
]
"""Closed set of named public HTTP surfaces contacted by ``traceome.adapters``."""

KNOWN_HTTP_SURFACES: frozenset[str] = frozenset(get_args(HttpSurface))


@dataclass(frozen=True, slots=True)
class HttpSurfacePolicy:
    """Declarative transport policy for one public HTTP surface."""

    failure_policy: FailurePolicy = DEFAULT_ADAPTER_FAILURE_POLICY
    timeout_seconds: float = 15.0
    max_response_bytes: int = 4 * MIB

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_response_bytes < 1:
            raise ValueError("max_response_bytes must be at least 1")


DEFAULT_HTTP_POLICY = HttpSurfacePolicy()
"""Global default policy inherited by any HTTP surface without an explicit override."""

HTTP_SURFACE_OVERRIDES: Mapping[HttpSurface, HttpSurfacePolicy] = MappingProxyType(
    {
        # External constraint: fragmented genome assembly reports (e.g. wheat 9 MB, pine 143 MB).
        "ncbi_assembly_report": HttpSurfacePolicy(
            timeout_seconds=30.0,
            max_response_bytes=256 * MIB,
        ),
        # External constraint: taxon-wide RefSeq listings and NCBI Variation responses can exceed 4 MiB.
        "ncbi_taxon_assemblies": HttpSurfacePolicy(max_response_bytes=16 * MIB),
        "ncbi_variation": HttpSurfacePolicy(max_response_bytes=16 * MIB),
        # External constraint: Open-access full text can include large figures.
        "paper_document": HttpSurfacePolicy(
            timeout_seconds=30.0,
            max_response_bytes=64 * MIB,
        ),
        # External constraint: Europe PMC broad literature search latency.
        "europe_pmc_search": HttpSurfacePolicy(timeout_seconds=30.0),
    }
)
"""Sparse per-surface overrides for HTTP endpoints that diverge from ``DEFAULT_HTTP_POLICY``."""

if not set(HTTP_SURFACE_OVERRIDES) <= KNOWN_HTTP_SURFACES:
    unknown = sorted(set(HTTP_SURFACE_OVERRIDES) - KNOWN_HTTP_SURFACES)
    raise ValueError(f"HTTP_SURFACE_OVERRIDES references unknown surfaces: {unknown}")

RateBudgetName = Literal["ncbi", "eva", "europe_pmc"]
"""Closed set of upstream request-rate budgets shared by the HTTP surfaces that draw on them."""


@dataclass(frozen=True, slots=True)
class RateBudget:
    """Minimum spacing between requests drawn from one budget, across every caller."""

    requests_per_second: float

    def __post_init__(self) -> None:
        if self.requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")


RATE_BUDGETS: Mapping[RateBudgetName, RateBudget] = MappingProxyType(
    {
        # External constraint: NCBI allows 3 req/s per IP without an API key (10 with one).
        # Variation Services publishes no official limit of its own; it shares this budget.
        "ncbi": RateBudget(3.0),
        # External constraint: EVA publishes no limit; 3 req/s is a polite default.
        "eva": RateBudget(3.0),
        # External constraint: Europe PMC allows 10 req/s per IP.
        "europe_pmc": RateBudget(10.0),
    }
)
if set(RATE_BUDGETS) != set(get_args(RateBudgetName)):
    raise ValueError("RATE_BUDGETS must define every RateBudgetName")


def rate_budgets(*, ncbi_keyed: bool) -> Mapping[RateBudgetName, RateBudget]:
    """The budgets for this process: NCBI's is raised when requests carry an API key."""
    if not ncbi_keyed:
        return RATE_BUDGETS
    return MappingProxyType({**RATE_BUDGETS, "ncbi": RateBudget(10.0)})


HTTP_SURFACE_BUDGETS: Mapping[HttpSurface, RateBudgetName | None] = MappingProxyType(
    {
        "ncbi_datasets": "ncbi",
        "ncbi_eutils": "ncbi",
        "ncbi_assembly_report": None,
        "ncbi_taxon_assemblies": "ncbi",
        "ncbi_variation": "ncbi",
        "eva_variant": "eva",
        "eva_contig_alias": "eva",
        "galaxy_prebuilt_index": None,
        "europe_pmc_search": "europe_pmc",
        "pmc_open_data_listing": None,
        "paper_document": None,
    }
)
"""The rate budget each surface draws on (``None``: static files, not rate-limited).

To give one surface its own rate, add a budget name and point that surface at it.
"""

if set(HTTP_SURFACE_BUDGETS) != KNOWN_HTTP_SURFACES:
    raise ValueError("HTTP_SURFACE_BUDGETS must name a budget (or None) for every HttpSurface")

OUTAGE_FALLBACKS: Mapping[ReferenceSourceKind, tuple[ReferenceSourceKind, ...]] = MappingProxyType(
    {
        "ncbi_datasets": ("ncbi_eutils_fallback",),
    }
)
"""Declarative outage recovery chains (``primary -> (fallbacks...)``)."""


@dataclass(frozen=True, slots=True)
class S3Policy:
    """Operational policy for ``NebiusObjectStore`` (S3 transfer & bucket lifecycle)."""

    failure_policy: FailurePolicy = DEFAULT_ADAPTER_FAILURE_POLICY
    multipart_threshold: int = 64 * MIB
    part_size: int = 64 * MIB
    copy_multipart_threshold: int = 5 * GIB
    copy_part_size: int = 64 * MIB
    small_read_max_bytes: int = 4 * MIB
    incomplete_mpu_lifecycle_days: int = 7
    staged_input_prefix: str = "staged-inputs/"
    staged_input_expiry_days: int = 14
    default_storage_class: str = "intelligent"

    def __post_init__(self) -> None:
        if (
            min(self.part_size, self.copy_part_size, self.small_read_max_bytes) < 1
            or min(self.multipart_threshold, self.copy_multipart_threshold) < 0
        ):
            raise ValueError("Transfer sizes must be positive and thresholds nonnegative")
        if self.incomplete_mpu_lifecycle_days < 1 or self.staged_input_expiry_days < 1:
            raise ValueError("lifecycle day counts must be >= 1")
        if not self.staged_input_prefix.endswith("/") or self.staged_input_prefix == "/":
            raise ValueError("staged_input_prefix must be a non-root prefix ending in '/'")


S3_POLICY = S3Policy()


@dataclass(frozen=True, slots=True)
class WorkerTransferPolicy:
    """Operational policy for streaming HTTP Range pulls in ``worker_transfer``."""

    failure_policy: FailurePolicy = field(default_factory=lambda: FailurePolicy(retry_attempts=4))
    timeout_seconds: float = 60.0
    range_chunk_bytes: int = 16 * MIB
    stream_read_bytes: int = ARTIFACT_IO_POLICY.copy_chunk_bytes
    user_agent: str = "traceome-worker/0.1"


WORKER_TRANSFER_POLICY = WorkerTransferPolicy()


@dataclass(frozen=True, slots=True)
class NebiusCliPolicy:
    """Timeouts and read-only transient retry policy for ``NebiusCli`` / ``NebiusJobRunner``."""

    default_timeout_seconds: float = 60.0
    create_timeout_seconds: float = 120.0
    logs_timeout_seconds: float = 30.0
    read_failure_policy: FailurePolicy = DEFAULT_ADAPTER_FAILURE_POLICY


NEBIUS_CLI_POLICY = NebiusCliPolicy()


@dataclass(frozen=True, slots=True)
class BioToolsPolicy:
    """Subprocess timeouts and stderr bounding for ``PysamBioToolsAdapter``."""

    default_timeout_seconds: float = 60.0
    probe_timeout_seconds: float = 30.0
    stderr_max_chars: int = 240


BIOTOOLS_POLICY = BioToolsPolicy()


@dataclass(frozen=True, slots=True)
class LlmClientPolicy:
    """Limits on every call to the default LLM backend.

    The values and their env overrides are ``Settings.default_model_*``; none is repeated here.
    """

    temperature: float
    max_tokens: int
    timeout_seconds: float
    connect_timeout_seconds: float
    max_retries: int = 0
    """OpenAI SDK retries: off, because the agent loop's ``FailurePolicy`` owns retries."""

    @classmethod
    def from_settings(cls, settings: Settings) -> LlmClientPolicy:
        """Resolve the policy from ``settings``."""
        return cls(
            temperature=settings.default_model_temperature,
            max_tokens=settings.default_model_max_tokens,
            timeout_seconds=settings.default_model_timeout_seconds,
            connect_timeout_seconds=settings.default_model_connect_timeout_seconds,
        )


@dataclass(frozen=True, slots=True)
class PublicSourceLimits:
    """Bounded pagination, span, and symlink limits for public scientific adapters."""

    eva_max_contig_pages: int = 20
    eva_contig_page_size: int = 1000
    ncbi_max_span_length: int = 500
    ncbi_taxon_search_retmax: int = 10
    ncbi_default_assembly_limit: int = 5
    papers_max_page_size: int = 100


PUBLIC_SOURCE_LIMITS = PublicSourceLimits()


__all__ = [
    "ARTIFACT_IO_POLICY",
    "ArtifactIOPolicy",
    "BIOTOOLS_POLICY",
    "BioToolsPolicy",
    "DEFAULT_ADAPTER_FAILURE_POLICY",
    "DEFAULT_HTTP_POLICY",
    "GIB",
    "HTTP_SURFACE_OVERRIDES",
    "HttpSurface",
    "HttpSurfacePolicy",
    "KNOWN_HTTP_SURFACES",
    "LlmClientPolicy",
    "MIB",
    "HTTP_SURFACE_BUDGETS",
    "NEBIUS_CLI_POLICY",
    "NebiusCliPolicy",
    "OUTAGE_FALLBACKS",
    "PUBLIC_SOURCE_LIMITS",
    "PublicSourceLimits",
    "RATE_BUDGETS",
    "RateBudget",
    "RateBudgetName",
    "S3_POLICY",
    "S3Policy",
    "WORKER_TRANSFER_POLICY",
    "WorkerTransferPolicy",
    "rate_budgets",
]
