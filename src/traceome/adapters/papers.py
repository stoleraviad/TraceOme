"""Open-access scientific literature adapter (Europe PMC)."""

from __future__ import annotations

import json
from urllib.parse import urlencode

from traceome.adapters.http import HttpTransport
from traceome.adapters.identifiers import validated_pmcid
from traceome.adapters.policies import PUBLIC_SOURCE_LIMITS
from traceome.domain.contracts import sha256_bytes
from traceome.domain.faults import ProviderError
from traceome.domain.ports import PaperDocument, PaperSearchResult

EUROPE_PMC_REST = "https://www.ebi.ac.uk/europepmc/webservices/rest"


class PaperSourceAdapter:
    """Implements ``PaperSourcePort`` over Europe PMC REST."""

    def __init__(self, transport: HttpTransport) -> None:
        self._transport = transport

    def search_papers(
        self,
        query: str,
        *,
        page_size: int = 20,
    ) -> tuple[PaperSearchResult, ...]:
        """Search Europe PMC for matching scientific articles."""
        cleaned = query.strip()
        if not cleaned:
            raise ProviderError("rejected", "empty_paper_search_query")
        if page_size < 1 or page_size > PUBLIC_SOURCE_LIMITS.papers_max_page_size:
            raise ProviderError("rejected", "paper_search_page_size_out_of_range")

        params = urlencode(
            {
                "query": cleaned,
                "format": "json",
                "resultType": "core",
                "pageSize": str(page_size),
            }
        )
        response = self._transport.get(
            f"{EUROPE_PMC_REST}/search?{params}",
            surface="europe_pmc_search",
        )
        try:
            payload = json.loads(response.body)
        except ValueError as exc:
            raise ProviderError("semantic", "europe_pmc_search_invalid_json") from exc

        result_list = payload.get("resultList", {}) if isinstance(payload, dict) else {}
        rows = result_list.get("result", []) if isinstance(result_list, dict) else []
        results: list[PaperSearchResult] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            title = str(row.get("title") or "").strip()
            if not title:
                continue
            pub_year_raw = row.get("pubYear")
            pub_year = (
                int(pub_year_raw)
                if isinstance(pub_year_raw, str) and pub_year_raw.isdigit()
                else (
                    pub_year_raw
                    if isinstance(pub_year_raw, int) and not isinstance(pub_year_raw, bool)
                    else None
                )
            )
            if pub_year is not None and not (1800 <= pub_year <= 2200):
                pub_year = None
            results.append(
                PaperSearchResult(
                    title=title,
                    pmid=str(row["pmid"]).strip() if row.get("pmid") else None,
                    pmcid=str(row["pmcid"]).strip() if row.get("pmcid") else None,
                    doi=str(row["doi"]).strip() if row.get("doi") else None,
                    journal=(str(row.get("journalTitle") or "").strip() or None),
                    pub_year=pub_year,
                    is_open_access=str(row.get("isOpenAccess") or "").upper() == "Y",
                )
            )
        return tuple(results)

    def fetch_full_text(self, pmcid: str) -> PaperDocument | None:
        """Download full-text JATS XML for ``pmcid`` from Europe PMC."""
        canonical = validated_pmcid(pmcid)
        url = f"{EUROPE_PMC_REST}/{canonical}/fullTextXML"
        response = self._transport.get(
            url,
            surface="paper_document",
            headers={"Accept": "application/xml"},
            accept_statuses=(404,),
        )
        if response.status_code == 404:
            return None
        return _build_document(
            url, response.headers.get("content-type", "application/xml"), response.body
        )


def _build_document(locator: str, raw_content_type: str, body: bytes) -> PaperDocument:
    media_type = raw_content_type.split(";", 1)[0].strip() or "application/octet-stream"
    return PaperDocument(
        locator=locator,
        media_type=media_type,
        byte_count=len(body),
        sha256=sha256_bytes(body),
        content=body,
    )
