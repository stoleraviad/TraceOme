"""European Variation Archive (EBI EVA) variant placement and contig-alias client."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlencode

from traceome.adapters.http import HttpTransport
from traceome.adapters.identifiers import numeric_rsid
from traceome.adapters.policies import PUBLIC_SOURCE_LIMITS
from traceome.domain.faults import ProviderError
from traceome.domain.observations import same_allele
from traceome.domain.ports import VariantPlacement

EVA_IDENTIFIERS = "https://www.ebi.ac.uk/eva/webservices/identifiers/v1"
EVA_CONTIG_ALIAS = "https://www.ebi.ac.uk/eva/webservices/contig-alias/v1"


def parse_eva_clustered_variants(
    clustered_docs: Any,
    submitted_docs: Any = (),
    *,
    expected_variant_id: str | None = None,
) -> tuple[VariantPlacement, ...]:
    """Parse EBI EVA clustered + submitted variant JSON records into ``VariantPlacement``s."""
    if not isinstance(clustered_docs, list):
        raise ProviderError("semantic", "eva_clustered_payload_not_list")
    if not isinstance(submitted_docs, (list, tuple)):
        raise ProviderError("semantic", "eva_submitted_payload_not_list")

    submitted_by_key: dict[tuple[str, str, int], list[tuple[str, str]]] = {}
    for item in submitted_docs:
        data = item.get("data", item) if isinstance(item, dict) else None
        if not isinstance(data, dict):
            raise ProviderError("semantic", "eva_submitted_entry_malformed")
        linked = data.get("clusteredVariantAccession")
        if linked is not None and expected_variant_id and f"rs{linked}" != expected_variant_id:
            raise ProviderError("semantic", "eva_submitted_cluster_mismatch")
        asm = data.get("referenceSequenceAccession")
        contig = data.get("contig")
        start = data.get("start")
        ref = data.get("referenceAllele")
        alt = data.get("alternateAllele")
        if (
            isinstance(asm, str)
            and isinstance(contig, str)
            and isinstance(start, int)
            and not isinstance(start, bool)
            and start > 0
            and isinstance(ref, str)
            and isinstance(alt, str)
            and not same_allele(ref, alt)
        ):
            submitted_by_key.setdefault((asm, contig, start), []).append((ref, alt))
        else:
            raise ProviderError("semantic", "eva_submitted_entry_malformed")

    placements: list[VariantPlacement] = []
    for item in clustered_docs:
        if not isinstance(item, dict):
            raise ProviderError("semantic", "eva_clustered_entry_malformed")
        data = item.get("data", item)
        if not isinstance(data, dict):
            raise ProviderError("semantic", "eva_clustered_entry_malformed")
        accession = item.get("accession") or data.get("accession")
        asm = data.get("assemblyAccession")
        contig = data.get("contig")
        start = data.get("start")
        if (
            not isinstance(contig, str)
            or not contig
            or not isinstance(start, int)
            or isinstance(start, bool)
            or start < 1
        ):
            raise ProviderError("semantic", "eva_clustered_coordinates_invalid")
        if not str(accession).isascii() or not str(accession).isdecimal():
            raise ProviderError("semantic", "eva_clustered_identity_missing")
        variant_id = f"rs{accession}"
        if expected_variant_id and variant_id != expected_variant_id:
            raise ProviderError("semantic", "eva_clustered_identity_mismatch")
        asm_str = asm if isinstance(asm, str) and asm else None
        alleles: list[tuple[str | None, str | None]] = (
            [(r, a) for r, a in submitted_by_key.get((asm_str, contig, start), [])]
            if asm_str is not None
            else []
        ) or [(None, None)]
        for ref, alt in alleles:
            placements.append(
                VariantPlacement(
                    variant_id=variant_id,
                    assembly_accession=asm_str,
                    contig=contig,
                    position=start,
                    ref=ref,
                    alt=alt,
                    source="eva",
                )
            )
    return tuple(placements)


class EvaVariantClient:
    """EBI EVA REST client over the shared allowlisted ``HttpTransport``."""

    def __init__(self, transport: HttpTransport) -> None:
        self._transport = transport

    def fetch_eva_variant(
        self,
        assembly: str,
        variant_id: str,
    ) -> tuple[VariantPlacement, ...]:
        """Fetch clustered and submitted EVA variant placements for ``variant_id``."""
        numeric = numeric_rsid(variant_id)
        params = f"?{urlencode({'assembly': assembly})}" if assembly else ""
        clustered_resp = self._transport.get(
            f"{EVA_IDENTIFIERS}/clustered-variants/{numeric}{params}",
            surface="eva_variant",
            accept_statuses=(404,),
        )
        if clustered_resp.status_code == 404 or not clustered_resp.body.strip():
            return ()
        submitted_resp = self._transport.get(
            f"{EVA_IDENTIFIERS}/clustered-variants/{numeric}/submitted{params}",
            surface="eva_variant",
            accept_statuses=(404,),
        )
        try:
            clustered = json.loads(clustered_resp.body)
            submitted = (
                json.loads(submitted_resp.body)
                if submitted_resp.status_code == 200 and submitted_resp.body.strip()
                else []
            )
        except ValueError as exc:
            raise ProviderError("semantic", "eva_response_invalid_json") from exc
        return parse_eva_clustered_variants(
            clustered,
            submitted,
            expected_variant_id=f"rs{numeric}",
        )

    def fetch_eva_region(
        self,
        assembly: str,
        contig: str,
        position: int,
    ) -> tuple[VariantPlacement, ...]:
        """Query EVA clustered variants at ``contig:position`` on ``assembly``."""
        if position < 1:
            raise ProviderError("rejected", "eva_position_must_be_positive")
        query = urlencode({"assemblyId": assembly, "contig": contig, "start": position})
        response = self._transport.get(
            f"{EVA_IDENTIFIERS}/clustered-variants?{query}",
            surface="eva_variant",
            accept_statuses=(404,),
        )
        if response.status_code == 404 or not response.body.strip():
            return ()
        try:
            clustered = json.loads(response.body)
        except ValueError as exc:
            raise ProviderError("semantic", "eva_response_invalid_json") from exc
        return parse_eva_clustered_variants(clustered)

    def fetch_eva_contig_aliases(self, assembly: str) -> Mapping[str, str]:
        """Fetch GenBank/RefSeq-to-sequence-name contig aliases across all EVA pages."""
        aliases: dict[str, str] = {}
        encoded = quote(assembly.strip(), safe="")
        max_pages = PUBLIC_SOURCE_LIMITS.eva_max_contig_pages
        page_size = PUBLIC_SOURCE_LIMITS.eva_contig_page_size
        for page_index in range(max_pages):
            url = (
                f"{EVA_CONTIG_ALIAS}/assemblies/{encoded}/chromosomes"
                f"?size={page_size}&page={page_index}"
            )
            response = self._transport.get(
                url,
                surface="eva_contig_alias",
                accept_statuses=(404,),
            )
            if response.status_code == 404 or not response.body.strip():
                break
            try:
                payload = json.loads(response.body)
            except ValueError as exc:
                raise ProviderError("semantic", "eva_contig_alias_invalid_json") from exc
            embedded = payload.get("_embedded", {}) if isinstance(payload, dict) else {}
            entries = embedded.get("chromosomeEntities", []) if isinstance(embedded, dict) else []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                genbank = entry.get("genbankSequenceName")
                refseq = entry.get("refseq")
                ucsc = entry.get("ucscName")
                insdc = entry.get("insdcAccession")
                canonical = ucsc or genbank
                if isinstance(insdc, str) and isinstance(canonical, str) and canonical:
                    aliases[insdc] = canonical
                if isinstance(refseq, str) and isinstance(canonical, str) and canonical:
                    aliases[refseq] = canonical
            page_meta = payload.get("page", {}) if isinstance(payload, dict) else {}
            total_pages = page_meta.get("totalPages", 1) if isinstance(page_meta, dict) else 1
            if not isinstance(total_pages, int) or page_index + 1 >= total_pages:
                break
            if page_index + 1 >= max_pages:
                raise ProviderError(
                    "semantic",
                    "eva_contig_alias_truncated",
                    {"assembly": assembly, "total_pages": total_pages, "max_pages": max_pages},
                )
        return aliases
