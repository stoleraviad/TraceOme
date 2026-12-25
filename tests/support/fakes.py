"""Test-only port doubles and fault-injection helpers (kept out of production ``src/``)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from traceome.adapters.biotools.adapter import ALLOWED_S3_ENV_KEYS
from traceome.adapters.identifiers import canonical_rsid, validated_pmcid
from traceome.adapters.policies import BIOTOOLS_POLICY, PUBLIC_SOURCE_LIMITS
from traceome.domain.contracts import ArtifactProof, sha256_bytes
from traceome.domain.faults import ProviderError
from traceome.domain.ports import (
    ObjectReceipt,
    PaperDocument,
    PaperSearchResult,
    ToolCommandResult,
    VariantPlacement,
    VcfHeaderInfo,
    VcfRegionQuery,
)


def refsnp_alleles(
    rsid: str,
    *,
    assembly: str,
    contig: str,
    position: int,
    ref: str,
    alts: Sequence[str],
    assembly_name: str | None = None,
) -> tuple[VariantPlacement, ...]:
    """Build a (multi-ALT) RefSNP record as the dbSNP parser emits it: one placement per ALT."""
    return tuple(
        VariantPlacement(
            variant_id=canonical_rsid(rsid),
            assembly_accession=assembly,
            assembly_name=assembly_name,
            allele_index=index,
            contig=contig,
            position=position,
            ref=ref,
            alt=alt,
            spdi=f"{contig}:{position - 1}:{ref}:{alt}",
            source="fake",
        )
        for index, alt in enumerate(alts, start=1)
    )


class InMemoryPaperSource:
    """In-memory ``PaperSourcePort`` for offline literature tests."""

    def __init__(
        self,
        *,
        search_results: Sequence[PaperSearchResult] = (),
        full_texts: Mapping[str, PaperDocument] | None = None,
    ) -> None:
        self._search_results = tuple(search_results)
        self._full_texts = {k.upper(): v for k, v in (full_texts or {}).items()}

    def search_papers(self, query: str, *, page_size: int = 20) -> tuple[PaperSearchResult, ...]:
        needle = query.strip().casefold()
        if not needle:
            raise ProviderError("rejected", "empty_paper_search_query")
        if page_size < 1 or page_size > PUBLIC_SOURCE_LIMITS.papers_max_page_size:
            raise ProviderError("rejected", "paper_search_page_size_out_of_range")
        matches = [r for r in self._search_results if needle in r.title.casefold()]
        return tuple(matches[:page_size])

    def fetch_full_text(self, pmcid: str) -> PaperDocument | None:
        return self._full_texts.get(validated_pmcid(pmcid))


class InMemoryBioTools:
    """In-memory ``BioToolsPort`` returning seeded VCF headers and region query outputs."""

    def __init__(
        self,
        *,
        headers: Mapping[str, VcfHeaderInfo] | None = None,
        region_outputs: Mapping[str, bytes] | None = None,
    ) -> None:
        self._headers = dict(headers or {})
        self._region_outputs = dict(region_outputs or {})
        self.placed_indexes: dict[str, bytes] = {}
        """Local path -> bytes of every index placed through ``place_index``."""

    def verify_input(self, proof: ArtifactProof, remote: ObjectReceipt | None = None) -> None:
        """The fake serves immutable in-memory rows, with no backing file."""

    def place_index(self, name: str, data: bytes) -> str:
        path = f"/fake/indexes/{sha256_bytes(data)[:16]}-{name}"
        self.placed_indexes[path] = data
        return path

    def cached_index(self, name: str, sha256: str) -> str | None:
        path = f"/fake/indexes/{sha256[:16]}-{name}"
        data = self.placed_indexes.get(path)
        return path if data is not None and sha256_bytes(data) == sha256 else None

    def run_bcftools(
        self,
        args: Sequence[str],
        *,
        stdin: bytes | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> ToolCommandResult:
        del stdin
        _validate_biotool_call("bcftools", args, timeout_seconds=timeout_seconds, s3_env=s3_env)
        return ToolCommandResult(tool="bcftools", return_code=0, stdout=b"", stderr=b"")

    def read_vcf_header(
        self,
        vcf_uri: str,
        *,
        index_path: str | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> VcfHeaderInfo:
        del index_path
        _validate_biotool_call(
            "bcftools", ("view", "-h"), timeout_seconds=timeout_seconds, s3_env=s3_env
        )
        cleaned = vcf_uri.strip()
        if not cleaned:
            raise ProviderError("rejected", "empty_vcf_uri")
        if cleaned.startswith("-"):
            raise ProviderError("rejected", "vcf_uri_cannot_start_with_dash")
        header = self._headers.get(vcf_uri)
        if header is None:
            raise ProviderError("rejected", "vcf_not_seeded", {"vcf_uri": vcf_uri})
        return header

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
        del format_spec, index_path
        _validate_biotool_call(
            "bcftools", ("query",), timeout_seconds=timeout_seconds, s3_env=s3_env
        )
        cleaned = vcf_uri.strip()
        if not cleaned:
            raise ProviderError("rejected", "empty_vcf_uri")
        if cleaned.startswith("-"):
            raise ProviderError("rejected", "vcf_uri_cannot_start_with_dash")
        if not regions:
            raise ProviderError("rejected", "empty_vcf_region_query")
        output = self._region_outputs.get(vcf_uri, b"")
        return ToolCommandResult(tool="bcftools", return_code=0, stdout=output, stderr=b"")


class Faulty[P]:
    """Inject scripted failures at zero-based call numbers and record calls to the port."""

    def __init__(self, port: P, script: Mapping[tuple[str, int], Exception]) -> None:
        unknown = sorted({m for m, _ in script} - {n for n in dir(port) if not n.startswith("_")})
        if unknown:
            raise ValueError(f"Faulty script names unknown method(s): {', '.join(unknown)}")
        self.wrapped = port
        self.calls: list[tuple[str, int]] = []
        self._script = dict(script)
        self._counts: dict[str, int] = {}
        for name in dir(port):
            attr = getattr(port, name)
            if not name.startswith("_") and callable(attr):
                setattr(self, name, self._wrap(name, attr))

    @property
    def port(self) -> P:
        """This wrapper typed as the wrapped port (pass it wherever the port is expected)."""
        return cast(P, self)

    @property
    def unfired(self) -> tuple[tuple[str, int], ...]:
        """Scripted faults whose call never happened (a test usually asserts this is empty)."""
        fired = set(self.calls)
        return tuple(key for key in self._script if key not in fired)

    def _wrap(self, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            index = self._counts.get(name, 0)
            self._counts[name] = index + 1
            self.calls.append((name, index))
            fault = self._script.get((name, index))
            if fault is not None:
                raise fault
            return method(*args, **kwargs)

        return call


def _validate_biotool_call(
    tool: str,
    args: Sequence[str],
    *,
    timeout_seconds: float | None,
    s3_env: Mapping[str, str] | None,
) -> None:
    if not args:
        raise ProviderError("rejected", f"empty_biotool_args:{tool}")
    effective_timeout = (
        BIOTOOLS_POLICY.default_timeout_seconds if timeout_seconds is None else timeout_seconds
    )
    if effective_timeout <= 0:
        raise ProviderError("rejected", "biotool_timeout_must_be_positive")
    if s3_env:
        unknown = sorted(set(s3_env) - ALLOWED_S3_ENV_KEYS)
        if unknown:
            raise ProviderError(
                "rejected",
                "disallowed_biotool_env_keys",
                {"keys": ", ".join(unknown)},
            )
