"""NCBI Variation Services (dbSNP / SPDI / HGVS) + composite VariantSourcePort adapter."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from pydantic import JsonValue

from traceome.adapters.eva import EvaVariantClient
from traceome.adapters.http import HttpTransport
from traceome.adapters.identifiers import canonical_rsid, numeric_rsid
from traceome.adapters.policies import PUBLIC_SOURCE_LIMITS
from traceome.domain.faults import ProviderError
from traceome.domain.observations import same_allele
from traceome.domain.ports import VariantPlacement

NCBI_VARIATION_V0 = "https://api.ncbi.nlm.nih.gov/variation/v0"


def parse_refsnp_placements(
    document: Mapping[str, Any],
    *,
    variant_id: str,
) -> tuple[VariantPlacement, ...]:
    """Keep each nonreference SPDI in its original placement and allele order."""
    if str(document.get("refsnp_id")) != numeric_rsid(variant_id):
        raise ProviderError("semantic", "refsnp_identity_mismatch")
    if sum(key.endswith("_snapshot_data") for key in document) != 1:
        raise ProviderError("semantic", "refsnp_record_state_unknown")
    snapshot = document.get("primary_snapshot_data")
    if not isinstance(snapshot, Mapping):
        raise ProviderError(
            "semantic", "refsnp_primary_snapshot_missing", _record_state(document, variant_id)
        )
    raw_placements = snapshot.get("placements_with_allele")
    if not isinstance(raw_placements, list):
        raise ProviderError("semantic", "refsnp_placements_not_list")

    results: list[VariantPlacement] = []
    for item in raw_placements:
        if not isinstance(item, Mapping):
            raise ProviderError("semantic", "refsnp_placement_malformed")
        seq_id = item.get("seq_id")
        if not isinstance(seq_id, str) or not seq_id:
            raise ProviderError("semantic", "refsnp_seq_id_missing")
        annot = item.get("placement_annot", {})
        traits = annot.get("seq_id_traits_by_assembly", []) if isinstance(annot, Mapping) else []
        if (
            not isinstance(annot, Mapping)
            or not isinstance(traits, list)
            or any(
                not isinstance(t, Mapping)
                or not isinstance(t.get("assembly_accession"), str)
                or not t["assembly_accession"]
                for t in traits
            )
        ):
            raise ProviderError("semantic", "refsnp_assembly_malformed")
        assemblies: list[tuple[str | None, str | None]] = [
            (
                t["assembly_accession"],
                t["assembly_name"]
                if isinstance(t.get("assembly_name"), str) and t["assembly_name"]
                else None,
            )
            for t in traits
        ] or [(None, None)]
        raw_alleles = item.get("alleles")
        if not isinstance(raw_alleles, list) or not raw_alleles:
            raise ProviderError("semantic", "refsnp_alleles_not_list")
        for allele_index, allele in enumerate(raw_alleles):
            data = allele.get("allele") if isinstance(allele, Mapping) else None
            spdi_seq, pos, deleted, inserted = _spdi(
                data.get("spdi") if isinstance(data, Mapping) else None
            )
            if spdi_seq != seq_id:
                raise ProviderError("semantic", "refsnp_allele_sequence_mismatch")
            if same_allele(deleted, inserted):
                continue
            spdi_text = f"{spdi_seq}:{pos}:{deleted}:{inserted}"
            for asm_acc, asm_name in assemblies:
                results.append(
                    VariantPlacement(
                        variant_id=variant_id,
                        assembly_accession=asm_acc,
                        assembly_name=asm_name,
                        allele_index=allele_index,
                        contig=spdi_seq,
                        position=pos + 1,
                        ref=deleted,
                        alt=inserted,
                        spdi=spdi_text,
                        source="ncbi_dbsnp",
                    )
                )
    return tuple(results)


def _record_state(document: Mapping[str, Any], variant_id: str) -> dict[str, JsonValue]:
    """Only explicit retirement records can attest a merge or withdrawal."""
    merged = document.get("merged_snapshot_data")
    targets = merged.get("merged_into") if isinstance(merged, Mapping) else None
    if isinstance(targets, list) and targets:
        into: list[JsonValue] = [canonical_rsid(str(t)) for t in targets]
        return {"rsid": variant_id, "state": "merged", "merged_into": into}
    if isinstance(document.get("withdrawn_snapshot_data"), Mapping):
        return {"rsid": variant_id, "state": "withdrawn"}
    raise ProviderError("semantic", "refsnp_record_state_unknown")


class NcbiVariantClient:
    """NCBI Variation Services v0 client over the shared allowlisted ``HttpTransport``."""

    def __init__(self, transport: HttpTransport, *, ncbi_api_key: str | None = None) -> None:
        self._transport = transport
        self._api_key = ncbi_api_key

    def _headers(self) -> dict[str, str]:
        return {"api-key": self._api_key} if self._api_key else {}

    def fetch_refsnp(self, rsid: str) -> tuple[VariantPlacement, ...]:
        """Fetch and parse dbSNP RefSNP placements for ``rsid``."""
        numeric = numeric_rsid(rsid)
        resp = self._transport.get(
            f"{NCBI_VARIATION_V0}/refsnp/{numeric}",
            surface="ncbi_variation",
            headers=self._headers(),
            accept_statuses=(404, 410),
        )
        if resp.status_code in {404, 410}:
            return ()
        try:
            payload = json.loads(resp.body)
        except ValueError as exc:
            raise ProviderError("semantic", "refsnp_invalid_json") from exc
        if not isinstance(payload, Mapping):
            raise ProviderError("semantic", "refsnp_payload_not_object")
        return parse_refsnp_placements(payload, variant_id=f"rs{numeric}")

    def fetch_reference_span(self, accession: str, start: int, length: int) -> str:
        """Fetch 1-based reference nucleotide bases via NCBI Variation SPDI contextual."""
        if (
            not accession.strip()
            or start < 1
            or length < 1
            or length > PUBLIC_SOURCE_LIMITS.ncbi_max_span_length
        ):
            raise ProviderError("rejected", "invalid_reference_span_args")
        spdi_query = f"{accession.strip()}:{start - 1}:{length}:{'N' * length}"
        url = f"{NCBI_VARIATION_V0}/spdi/{quote(spdi_query, safe=':')}/contextual"
        resp = self._transport.get(
            url,
            surface="ncbi_variation",
            headers=self._headers(),
        )
        try:
            payload = json.loads(resp.body)
            data = payload["data"]
            deleted = data["deleted_sequence"]
            seq, position = data["seq_id"], data["position"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError("semantic", "ncbi_reference_span_invalid") from exc
        if seq != accession.strip() or type(position) is not int or position != start - 1:
            raise ProviderError("semantic", "ncbi_reference_span_location_mismatch")
        if not isinstance(deleted, str) or len(deleted) != length:
            raise ProviderError("semantic", "ncbi_reference_span_length_mismatch")
        return deleted

    def fetch_spdi_equivalents(self, spdi: str) -> tuple[str, ...]:
        """Fetch all equivalent contextual SPDI expressions from NCBI Variation Services."""
        cleaned = spdi.strip()
        if not cleaned:
            raise ProviderError("rejected", "empty_spdi_query")
        url = f"{NCBI_VARIATION_V0}/spdi/{quote(cleaned, safe=':')}/all_equivalent_contextual"
        resp = self._transport.get(
            url,
            surface="ncbi_variation",
            headers=self._headers(),
            accept_statuses=(404,),
        )
        if resp.status_code == 404:
            return ()
        return _extract_spdis(resp.body)

    def fetch_hgvs_contextuals(self, hgvs: str) -> tuple[str, ...]:
        """Resolve an HGVS expression to contextual SPDI strings via NCBI Variation Services."""
        cleaned = hgvs.strip()
        if not cleaned:
            raise ProviderError("rejected", "empty_hgvs_query")
        url = f"{NCBI_VARIATION_V0}/hgvs/{quote(cleaned, safe=':.')}/contextuals"
        resp = self._transport.get(
            url,
            surface="ncbi_variation",
            headers=self._headers(),
            accept_statuses=(404,),
        )
        if resp.status_code == 404:
            return ()
        return _extract_spdis(resp.body)


class CompositeVariantSourceAdapter:
    """Implements ``VariantSourcePort`` by composing NCBI Variation and EBI EVA clients."""

    def __init__(
        self,
        transport: HttpTransport,
        *,
        ncbi_api_key: str | None = None,
    ) -> None:
        self._ncbi = NcbiVariantClient(transport, ncbi_api_key=ncbi_api_key)
        self._eva = EvaVariantClient(transport)

    def fetch_refsnp(self, rsid: str) -> tuple[VariantPlacement, ...]:
        return self._ncbi.fetch_refsnp(rsid)

    def fetch_reference_span(self, accession: str, start: int, length: int) -> str:
        return self._ncbi.fetch_reference_span(accession, start, length)

    def fetch_spdi_equivalents(self, spdi: str) -> tuple[str, ...]:
        return self._ncbi.fetch_spdi_equivalents(spdi)

    def fetch_hgvs_contextuals(self, hgvs: str) -> tuple[str, ...]:
        return self._ncbi.fetch_hgvs_contextuals(hgvs)

    def fetch_eva_variant(
        self,
        assembly: str,
        variant_id: str,
    ) -> tuple[VariantPlacement, ...]:
        return self._eva.fetch_eva_variant(assembly, variant_id)

    def fetch_eva_region(
        self,
        assembly: str,
        contig: str,
        position: int,
    ) -> tuple[VariantPlacement, ...]:
        return self._eva.fetch_eva_region(assembly, contig, position)

    def fetch_eva_contig_aliases(self, assembly: str) -> Mapping[str, str]:
        return self._eva.fetch_eva_contig_aliases(assembly)


def _extract_spdis(body: bytes) -> tuple[str, ...]:
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise ProviderError("semantic", "ncbi_variation_invalid_json") from exc
    data = payload.get("data") if isinstance(payload, Mapping) else None
    raw = data.get("spdis") if isinstance(data, Mapping) else None
    if not isinstance(raw, list):
        raise ProviderError("semantic", "ncbi_variation_spdis_not_list")
    return tuple(
        f"{seq}:{pos}:{deleted}:{inserted}" for seq, pos, deleted, inserted in map(_spdi, raw)
    )


def _spdi(entry: object) -> tuple[str, int, str, str]:
    match entry:
        case {
            "seq_id": str(seq),
            "position": int(pos),
            "deleted_sequence": str(deleted),
            "inserted_sequence": str(inserted),
        } if seq and type(pos) is int and pos >= 0:
            return seq, pos, deleted, inserted
    raise ProviderError("semantic", "ncbi_variation_spdi_invalid")
