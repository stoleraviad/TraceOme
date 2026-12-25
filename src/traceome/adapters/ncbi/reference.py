"""NCBI Reference discovery adapter: Datasets v2 primary with E-utilities fallback chain."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, TypeVar
from urllib.parse import quote, urlencode

from traceome.adapters.galaxy import GalaxyDatacacheAdapter
from traceome.adapters.http import HttpTransport
from traceome.adapters.identifiers import validated_accession
from traceome.adapters.ncbi.assembly_report import (
    assembly_report_url,
    extract_ftp_directory,
    parse_assembly_report,
    parse_md5checksums,
)
from traceome.adapters.policies import OUTAGE_FALLBACKS, PUBLIC_SOURCE_LIMITS
from traceome.domain.faults import ProviderError
from traceome.domain.index_source import GalaxyMiss, PrebuiltGalaxyManifest
from traceome.domain.ports import AssemblyReportRecord, CompanionFile, TaxonCandidate
from traceome.domain.reference import AssemblySummary
from traceome.domain.vocab import ReferenceSourceKind

NCBI_DATASETS_V2 = "https://api.ncbi.nlm.nih.gov/datasets/v2"
NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_T = TypeVar("_T")


def _is_source_outage(error: ProviderError) -> bool:
    """Return True only when an upstream outage warrants switching to E-utilities fallback."""
    return error.source_down or error.fault_class == "exhausted"


class NcbiReferenceAdapter:
    """Implements ``ReferenceSourcePort`` (NCBI Datasets v2 → declarative fallback + Galaxy)."""

    def __init__(
        self,
        transport: HttpTransport,
        *,
        galaxy: GalaxyDatacacheAdapter | None = None,
        ncbi_api_key: str | None = None,
        outage_fallbacks: Mapping[
            ReferenceSourceKind, tuple[ReferenceSourceKind, ...]
        ] = OUTAGE_FALLBACKS,
    ) -> None:
        self._transport = transport
        self._galaxy = galaxy or GalaxyDatacacheAdapter(transport)
        self._api_key = ncbi_api_key
        self._outage_fallbacks = dict(outage_fallbacks)

    def _run_with_outage_fallback(
        self,
        primary: Callable[[], _T],
        eutils_fallback: Callable[[int], _T],
    ) -> _T:
        """Execute primary Datasets call and switch to E-utils only if configured & outage occurs."""
        try:
            return primary()
        except ProviderError as exc:
            if not _is_source_outage(exc):
                raise
            fallbacks = self._outage_fallbacks.get("ncbi_datasets", ())
            if "ncbi_eutils_fallback" not in fallbacks:
                raise
            prior_attempts = exc.evidence.get("attempts")
            failed_attempts = (
                prior_attempts
                if isinstance(prior_attempts, int) and not isinstance(prior_attempts, bool)
                else 1
            )
            return eutils_fallback(failed_attempts)

    def _datasets_headers(self) -> dict[str, str]:
        return {"api-key": self._api_key} if self._api_key else {}

    def _eutils_url(self, utility: str, params: dict[str, str]) -> str:
        query = dict(params)
        query.setdefault("retmode", "json")
        if self._api_key:
            query["api_key"] = self._api_key
        return f"{NCBI_EUTILS}/{utility}.fcgi?{urlencode(query)}"

    def resolve_taxon(self, query: str) -> tuple[TaxonCandidate, ...]:
        """Resolve a species name or numeric taxon ID via Datasets v2, falling back to E-utils."""
        cleaned = query.strip()
        if not cleaned:
            raise ProviderError("rejected", "empty_taxon_query")
        return self._run_with_outage_fallback(
            lambda: self._resolve_taxon_datasets(cleaned),
            lambda prior: self._resolve_taxon_eutils(cleaned, prior_attempts=prior),
        )

    def discover_assemblies(
        self,
        taxon_id: int,
        *,
        limit: int = 20,
    ) -> tuple[AssemblySummary, ...]:
        """List reference assemblies for ``taxon_id`` via Datasets v2, falling back to E-utils."""
        if taxon_id < 1 or limit < 1:
            raise ProviderError("rejected", "invalid_assembly_discovery_args")
        return self._run_with_outage_fallback(
            lambda: self._discover_assemblies_datasets(taxon_id, limit=limit),
            lambda prior: self._discover_assemblies_eutils(
                taxon_id, limit=limit, prior_attempts=prior
            ),
        )

    def describe_assembly(self, accession: str) -> AssemblySummary | None:
        """Fetch one assembly summary by accession via Datasets v2, falling back to E-utils."""
        canonical = validated_accession(accession)
        return self._run_with_outage_fallback(
            lambda: self._describe_assembly_datasets(canonical),
            lambda prior: self._describe_assembly_eutils(canonical, prior_attempts=prior),
        )

    def fetch_assembly_sequences(self, accession: str) -> tuple[AssemblyReportRecord, ...]:
        """Fetch and parse the assembly's 10-column ``*_assembly_report.txt``."""
        canonical = validated_accession(accession)
        ftp_dir, source, fallback_from, ftp_attempts = self._resolve_ftp_directory(canonical)
        report = self._transport.get(
            assembly_report_url(ftp_dir),
            surface="ncbi_assembly_report",
        )
        total_attempts = ftp_attempts + report.attempts
        return tuple(
            rec.validated_copy(
                update={
                    "source": source,
                    "fallback_from": fallback_from,
                    "attempts": total_attempts,
                }
            )
            for rec in parse_assembly_report(report.body)
        )

    def describe_companions(self, accession: str) -> tuple[CompanionFile, ...]:
        """List downloadable FASTA/annotation companion files with publisher MD5 checksums."""
        canonical = validated_accession(accession)
        ftp_dir, source, fallback_from, ftp_attempts = self._resolve_ftp_directory(canonical)
        md5_resp = self._transport.get(
            f"{ftp_dir}/md5checksums.txt",
            surface="ncbi_datasets",
            accept_statuses=(404,),
        )
        if md5_resp.status_code == 404:
            return ()
        total_attempts = ftp_attempts + md5_resp.attempts
        return tuple(
            CompanionFile(
                filename=filename,
                url=url,
                md5=md5_hex,
                source=source,
                fallback_from=fallback_from,
                attempts=total_attempts,
            )
            for filename, url, md5_hex in parse_md5checksums(md5_resp.body, ftp_dir)
        )

    def galaxy_manifest(
        self, accession: str, records: tuple[AssemblyReportRecord, ...]
    ) -> PrebuiltGalaxyManifest | GalaxyMiss:
        return self._galaxy.galaxy_manifest(accession, records)

    def _resolve_taxon_datasets(self, query: str) -> tuple[TaxonCandidate, ...]:
        url = f"{NCBI_DATASETS_V2}/taxonomy/taxon/{quote(query, safe='')}/dataset_report"
        resp = self._transport.get(
            url,
            surface="ncbi_datasets",
            headers=self._datasets_headers(),
            accept_statuses=(404,),
        )
        if resp.status_code == 404:
            return ()
        payload = _parse_json(resp.body, "ncbi_taxonomy_invalid_json")
        reports = payload.get("reports", []) if isinstance(payload, dict) else []
        candidates: list[TaxonCandidate] = []
        for report in reports:
            if not isinstance(report, dict):
                continue
            taxon = report.get("taxonomy", {})
            if not isinstance(taxon, dict):
                continue
            tax_id = taxon.get("tax_id")
            cur_sci = taxon.get("current_scientific_name")
            sci_name = taxon.get("organism_name") or (
                cur_sci.get("name") if isinstance(cur_sci, dict) else None
            )
            if (
                isinstance(tax_id, int)
                and not isinstance(tax_id, bool)
                and tax_id >= 1
                and isinstance(sci_name, str)
                and sci_name.strip()
            ):
                common = taxon.get("curator_common_name") or taxon.get("common_name")
                rank = taxon.get("rank")
                candidates.append(
                    TaxonCandidate(
                        taxon_id=tax_id,
                        scientific_name=sci_name.strip(),
                        common_name=common.strip()
                        if isinstance(common, str) and common.strip()
                        else None,
                        rank=rank.strip() if isinstance(rank, str) and rank.strip() else None,
                        source="ncbi_datasets",
                        attempts=resp.attempts,
                    )
                )
        return tuple(candidates)

    def _discover_assemblies_datasets(
        self,
        taxon_id: int,
        *,
        limit: int,
    ) -> tuple[AssemblySummary, ...]:
        url = f"{NCBI_DATASETS_V2}/genome/taxon/{taxon_id}/dataset_report?page_size={limit}"
        resp = self._transport.get(
            url,
            surface="ncbi_taxon_assemblies",
            headers=self._datasets_headers(),
            accept_statuses=(404,),
        )
        if resp.status_code == 404:
            return ()
        payload = _parse_json(resp.body, "ncbi_assemblies_invalid_json")
        return _parse_datasets_assemblies(
            payload,
            source="ncbi_datasets",
            attempts=resp.attempts,
        )[:limit]

    def _describe_assembly_datasets(self, accession: str) -> AssemblySummary | None:
        url = f"{NCBI_DATASETS_V2}/genome/accession/{quote(accession, safe='')}/dataset_report"
        resp = self._transport.get(
            url,
            surface="ncbi_datasets",
            headers=self._datasets_headers(),
            accept_statuses=(404,),
        )
        if resp.status_code == 404:
            return None
        payload = _parse_json(resp.body, "ncbi_assembly_invalid_json")
        for item in _parse_datasets_assemblies(
            payload,
            source="ncbi_datasets",
            attempts=resp.attempts,
        ):
            if item.accession == accession:
                return item
        return None

    def _resolve_ftp_directory(
        self,
        accession: str,
    ) -> tuple[str, ReferenceSourceKind, ReferenceSourceKind | None, int]:
        def _primary() -> tuple[str, ReferenceSourceKind, ReferenceSourceKind | None, int]:
            url = f"{NCBI_DATASETS_V2}/genome/accession/{quote(accession, safe='')}/links"
            resp = self._transport.get(
                url,
                surface="ncbi_datasets",
                headers=self._datasets_headers(),
            )
            return extract_ftp_directory(resp.body), "ncbi_datasets", None, resp.attempts

        def _fallback(
            prior: int,
        ) -> tuple[str, ReferenceSourceKind, ReferenceSourceKind | None, int]:
            summary = self._describe_assembly_eutils(accession, prior_attempts=prior)
            if summary is None or summary.ftp_path is None:
                raise ProviderError(
                    "semantic",
                    "eutils_ftp_directory_missing",
                    {"accession": accession},
                )
            return (
                summary.ftp_path,
                summary.source,
                summary.fallback_from,
                summary.attempts,
            )

        return self._run_with_outage_fallback(_primary, _fallback)

    def _resolve_taxon_eutils(
        self,
        query: str,
        *,
        prior_attempts: int = 0,
    ) -> tuple[TaxonCandidate, ...]:
        term = f"{query}[uid]" if query.isdigit() else query
        retmax = str(PUBLIC_SOURCE_LIMITS.ncbi_taxon_search_retmax)
        search = self._transport.get(
            self._eutils_url("esearch", {"db": "taxonomy", "term": term, "retmax": retmax}),
            surface="ncbi_eutils",
        )
        ids = _esearch_ids(_parse_json(search.body, "eutils_esearch_invalid_json"))
        if not ids:
            return ()
        summary = self._transport.get(
            self._eutils_url("esummary", {"db": "taxonomy", "id": ",".join(ids)}),
            surface="ncbi_eutils",
        )
        total_attempts = prior_attempts + search.attempts + summary.attempts
        result = _esummary_result(_parse_json(summary.body, "eutils_esummary_invalid_json"))
        candidates: list[TaxonCandidate] = []
        for uid in ids:
            entry = result.get(uid)
            if not isinstance(entry, dict):
                continue
            sci = str(entry.get("scientificname") or "").strip()
            if not sci or not uid.isdigit():
                continue
            common = str(entry.get("commonname") or "").strip() or None
            rank = str(entry.get("rank") or "").strip() or None
            candidates.append(
                TaxonCandidate(
                    taxon_id=int(uid),
                    scientific_name=sci,
                    common_name=common,
                    rank=rank,
                    source="ncbi_eutils_fallback",
                    fallback_from="ncbi_datasets",
                    attempts=total_attempts,
                )
            )
        return tuple(candidates)

    def _discover_assemblies_eutils(
        self,
        taxon_id: int,
        *,
        limit: int,
        prior_attempts: int = 0,
    ) -> tuple[AssemblySummary, ...]:
        return self._eutils_assembly_query(
            f"txid{taxon_id}[Organism]",
            limit=limit,
            prior_attempts=prior_attempts,
        )

    def _describe_assembly_eutils(
        self,
        accession: str,
        *,
        prior_attempts: int = 0,
    ) -> AssemblySummary | None:
        found = self._eutils_assembly_query(
            f"{accession}[Assembly Accession]",
            limit=PUBLIC_SOURCE_LIMITS.ncbi_default_assembly_limit,
            requested_accession=accession,
            prior_attempts=prior_attempts,
        )
        for item in found:
            if item.accession == accession:
                return item
        return None

    def _eutils_assembly_query(
        self,
        term: str,
        *,
        limit: int,
        requested_accession: str | None = None,
        prior_attempts: int = 0,
    ) -> tuple[AssemblySummary, ...]:
        search = self._transport.get(
            self._eutils_url("esearch", {"db": "assembly", "term": term, "retmax": str(limit)}),
            surface="ncbi_eutils",
        )
        ids = _esearch_ids(_parse_json(search.body, "eutils_esearch_invalid_json"))
        if not ids:
            return ()
        summary = self._transport.get(
            self._eutils_url("esummary", {"db": "assembly", "id": ",".join(ids)}),
            surface="ncbi_eutils",
        )
        total_attempts = prior_attempts + search.attempts + summary.attempts
        result = _esummary_result(_parse_json(summary.body, "eutils_esummary_invalid_json"))
        assemblies: list[AssemblySummary] = []
        for uid in ids:
            entry = result.get(uid)
            if not isinstance(entry, dict):
                continue
            acc = str(entry.get("assemblyaccession") or "").strip()
            raw_synonym = entry.get("synonym")
            synonym: dict[str, Any] = raw_synonym if isinstance(raw_synonym, dict) else {}
            syn_genbank = str(synonym.get("genbank") or "").strip()
            syn_refseq = str(synonym.get("refseq") or "").strip()
            matched_acc = acc
            if requested_accession is not None:
                if requested_accession == acc:
                    matched_acc = acc
                elif requested_accession in {syn_genbank, syn_refseq}:
                    matched_acc = requested_accession
                else:
                    continue
            name = str(entry.get("assemblyname") or "").strip()
            org = str(entry.get("organism") or entry.get("speciesname") or "").strip()
            tax_raw = str(entry.get("taxid") or entry.get("speciestaxid") or "").strip()
            if not (matched_acc and name and org and tax_raw.isdigit() and int(tax_raw) >= 1):
                continue
            if matched_acc.startswith("GCA_"):
                ftp_raw = str(entry.get("ftppath_genbank") or "").strip()
            elif matched_acc.startswith("GCF_"):
                ftp_raw = str(entry.get("ftppath_refseq") or "").strip()
            else:
                ftp_raw = str(
                    entry.get("ftppath_refseq") or entry.get("ftppath_genbank") or ""
                ).strip()
            ftp_https = (
                "https://" + ftp_raw.removeprefix("ftp://").rstrip("/")
                if ftp_raw.startswith("ftp://")
                else (ftp_raw.rstrip("/") or None)
            )
            assemblies.append(
                AssemblySummary(
                    accession=matched_acc,
                    assembly_name=name,
                    organism_name=org,
                    taxon_id=int(tax_raw),
                    assembly_level=str(entry.get("assemblystatus") or "").strip() or None,
                    refseq_category=str(entry.get("refseq_category") or "").strip() or None,
                    release_date=str(entry.get("seqreleasedate") or "").strip() or None,
                    ftp_path=ftp_https,
                    paired_accession=(
                        (syn_refseq if matched_acc.startswith("GCA_") else syn_genbank) or None
                    )
                    if matched_acc.startswith(("GCA_", "GCF_"))
                    else None,
                    source="ncbi_eutils_fallback",
                    fallback_from="ncbi_datasets",
                    attempts=total_attempts,
                )
            )
        return tuple(assemblies)


def _parse_json(body: bytes, error_detail: str) -> Any:
    try:
        return json.loads(body)
    except ValueError as exc:
        raise ProviderError("semantic", error_detail) from exc


def _esearch_ids(payload: Any) -> list[str]:
    result = payload.get("esearchresult", {}) if isinstance(payload, dict) else {}
    idlist = result.get("idlist", []) if isinstance(result, dict) else []
    return [str(uid) for uid in idlist if isinstance(uid, (str, int))]


def _esummary_result(payload: Any) -> dict[str, Any]:
    result = payload.get("result", {}) if isinstance(payload, dict) else {}
    return result if isinstance(result, dict) else {}


def _parse_datasets_assemblies(
    payload: Any,
    *,
    source: ReferenceSourceKind,
    attempts: int = 1,
) -> tuple[AssemblySummary, ...]:
    reports = payload.get("reports", []) if isinstance(payload, dict) else []
    items: list[AssemblySummary] = []
    for report in reports:
        if not isinstance(report, dict):
            continue
        acc = str(report.get("accession") or "").strip()
        info = (
            report.get("assembly_info", {}) if isinstance(report.get("assembly_info"), dict) else {}
        )
        org = report.get("organism", {}) if isinstance(report.get("organism"), dict) else {}
        asm_name = str(info.get("assembly_name") or "").strip()
        org_name = str(org.get("organism_name") or "").strip()
        tax_id = org.get("tax_id")
        if not (
            acc
            and asm_name
            and org_name
            and isinstance(tax_id, int)
            and not isinstance(tax_id, bool)
            and tax_id >= 1
        ):
            continue
        items.append(
            AssemblySummary(
                accession=acc,
                assembly_name=asm_name,
                organism_name=org_name,
                taxon_id=tax_id,
                assembly_level=str(info.get("assembly_level") or "").strip() or None,
                refseq_category=str(info.get("refseq_category") or "").strip() or None,
                release_date=str(info.get("release_date") or "").strip() or None,
                paired_accession=str(report.get("paired_accession") or "").strip() or None,
                source=source,
                attempts=attempts,
            )
        )
    return tuple(items)
