"""Unit tests for NCBI Variation, EBI EVA, and Europe PMC / PMC Open Data adapters."""

from __future__ import annotations

import httpx
import pytest

from traceome.adapters.http import HttpSurfacePolicy, HttpTransport
from traceome.adapters.ncbi import CompositeVariantSourceAdapter
from traceome.adapters.papers import PaperSourceAdapter
from traceome.domain.contracts import sha256_bytes
from traceome.domain.faults import FailurePolicy, ProviderError
from traceome.domain.ports import PaperSourcePort, VariantSourcePort


def _fast_transport(handler) -> HttpTransport:
    policy = HttpSurfacePolicy(
        failure_policy=FailurePolicy(retry_attempts=2, backoff_seconds=0.0, max_backoff_seconds=0.0)
    )
    return HttpTransport(
        transport=httpx.MockTransport(handler),
        default_policy=policy,
        surface_policies={},
        sleep=lambda _: None,
    )


def test_composite_variant_source_adapter_ncbi_eva_indels_and_pagination() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/variation/v0/refsnp/1234" in url:
            return httpx.Response(
                200,
                json={
                    "refsnp_id": "1234",
                    "primary_snapshot_data": {
                        "placements_with_allele": [
                            {
                                "seq_id": "NC_000001.11",
                                "placement_annot": {
                                    "seq_id_traits_by_assembly": [
                                        {
                                            "assembly_accession": "GCF_000001405.40",
                                            "assembly_name": "GRCh38.p14",
                                        }
                                    ]
                                },
                                "alleles": [
                                    {
                                        "allele": {
                                            "spdi": {
                                                "seq_id": "NC_000001.11",
                                                "position": 99,
                                                "deleted_sequence": "A",
                                                "inserted_sequence": "A",
                                            }
                                        }
                                    },
                                    {
                                        "allele": {
                                            "spdi": {
                                                "seq_id": "NC_000001.11",
                                                "position": 99,
                                                "deleted_sequence": "A",
                                                "inserted_sequence": "G",
                                            }
                                        }
                                    },
                                    {
                                        "allele": {
                                            "spdi": {
                                                "seq_id": "NC_000001.11",
                                                "position": 100,
                                                "deleted_sequence": "",
                                                "inserted_sequence": "TT",
                                            }
                                        }
                                    },
                                ],
                            }
                        ]
                    },
                },
            )
        if "/variation/v0/spdi/" in url and url.endswith("/contextual"):
            return httpx.Response(
                200,
                json={
                    "data": {"seq_id": "NC_000001.11", "position": 99, "deleted_sequence": "ACGTA"}
                },
            )
        if url.endswith(("/all_equivalent_contextual", "/contextuals")):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "spdis": [
                            {
                                "seq_id": "NC_000001.11",
                                "position": 99,
                                "deleted_sequence": "A",
                                "inserted_sequence": "G",
                            }
                        ]
                    }
                },
            )
        if "/clustered-variants/555" in url:
            assert dict(request.url.params) == {"assembly": "GCA_000001405.29"}
        if "/clustered-variants?" in url:
            assert dict(request.url.params) == {
                "assemblyId": "GCA_000001405.29",
                "contig": "CM000663.2",
                "start": "100",
            }
        if "/clustered-variants/555/submitted" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "data": {
                            "referenceSequenceAccession": "GCA_000001405.29",
                            "contig": "CM000663.2",
                            "start": 100,
                            "referenceAllele": "C",
                            "alternateAllele": "T",
                        }
                    }
                ],
            )
        if "/clustered-variants/555" in url or "/clustered-variants?" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "accession": 555,
                        "data": {
                            "assemblyAccession": "GCA_000001405.29",
                            "contig": "CM000663.2",
                            "start": 100,
                        },
                    }
                ],
            )
        if "/contig-alias/v1/assemblies/" in url and "page=0" in url:
            return httpx.Response(
                200,
                json={
                    "page": {"number": 0, "totalPages": 2},
                    "_embedded": {
                        "chromosomeEntities": [
                            {
                                "insdcAccession": "CM000663.2",
                                "refseq": "NC_000001.11",
                                "ucscName": "chr1",
                            }
                        ]
                    },
                },
            )
        if "/contig-alias/v1/assemblies/" in url and "page=1" in url:
            return httpx.Response(
                200,
                json={
                    "page": {"number": 1, "totalPages": 2},
                    "_embedded": {
                        "chromosomeEntities": [
                            {
                                "insdcAccession": "CM000664.2",
                                "refseq": "NC_000002.12",
                                "ucscName": "chr2",
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    with _fast_transport(handler) as transport:
        adapter = CompositeVariantSourceAdapter(transport)
        assert isinstance(adapter, VariantSourcePort)

        dbsnp = adapter.fetch_refsnp("rs1234")
        assert len(dbsnp) == 2
        assert dbsnp[0].position == 100 and dbsnp[0].spdi == "NC_000001.11:99:A:G"
        assert (
            dbsnp[1].ref == "" and dbsnp[1].alt == "TT" and dbsnp[1].spdi == "NC_000001.11:100::TT"
        )
        assert [(p.allele_index, p.assembly_name) for p in dbsnp] == [
            (1, "GRCh38.p14"),
            (2, "GRCh38.p14"),
        ]

        assert adapter.fetch_reference_span("NC_000001.11", 100, 5) == "ACGTA"
        assert adapter.fetch_spdi_equivalents("NC_000001.11:99:A:G") == ("NC_000001.11:99:A:G",)
        assert adapter.fetch_hgvs_contextuals("NC_000001.11:g.100A>G") == ("NC_000001.11:99:A:G",)

        eva = adapter.fetch_eva_variant("GCA_000001405.29", "rs555")
        assert len(eva) == 1 and eva[0].ref == "C" and eva[0].alt == "T" and eva[0].source == "eva"

        region = adapter.fetch_eva_region("GCA_000001405.29", "CM000663.2", 100)
        assert len(region) == 1 and region[0].ref is None and region[0].alt is None

        aliases = adapter.fetch_eva_contig_aliases("GCA_000001405.29")
        assert aliases["CM000663.2"] == "chr1"
        assert aliases["CM000664.2"] == "chr2"


def test_paper_source_adapter_search_and_full_text() -> None:
    xml_body = b"<article><body>SNV rs1234</body></article>"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/europepmc/webservices/rest/search" in url:
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {
                                "title": "Whole-genome SNV discovery",
                                "pmid": "11111",
                                "pmcid": "PMC12345",
                                "doi": "10.1000/test",
                                "journalTitle": "Genome Research",
                                "pubYear": "2025",
                                "isOpenAccess": "Y",
                            }
                        ]
                    }
                },
            )
        if url.endswith("/PMC12345/fullTextXML"):
            return httpx.Response(
                200, content=xml_body, headers={"Content-Type": "application/xml"}
            )
        return httpx.Response(404)

    with _fast_transport(handler) as transport:
        adapter = PaperSourceAdapter(transport)
        assert isinstance(adapter, PaperSourcePort)

        hits = adapter.search_papers("BRCA1")
        assert len(hits) == 1 and hits[0].pmcid == "PMC12345" and hits[0].is_open_access

        doc = adapter.fetch_full_text("pmc12345")
        assert doc is not None and doc.sha256 == sha256_bytes(xml_body)

        with pytest.raises(ProviderError) as bad_pmcid:
            adapter.fetch_full_text("not-a-pmcid")
        assert bad_pmcid.value.fault_class == "rejected"


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"refsnp_id": "123"},
        {"refsnp_id": "555", "primary_snapshot_data": {"placements_with_allele": []}},
        {
            "refsnp_id": "123",
            "primary_snapshot_data": {
                "placements_with_allele": [{"seq_id": "NC_000001.11", "alleles": [{}]}]
            },
        },
        {"refsnp_id": "123", "merged_snapshot_data": {"merged_into": ["abc"]}},
    ],
)
def test_incomplete_or_unrelated_refsnp_cannot_claim_retirement_or_a_unique_placement(
    document: object,
) -> None:
    with _fast_transport(lambda _: httpx.Response(200, json=document)) as transport:
        with pytest.raises(ProviderError) as error:
            CompositeVariantSourceAdapter(transport).fetch_refsnp("rs123")
        assert "state" not in error.value.evidence


@pytest.mark.parametrize(("sequence", "position"), [("NC_000017.11", 99), ("NC_000001.11", 7623)])
def test_reference_span_must_cover_the_requested_sequence_at_the_requested_offset(
    sequence: str, position: int
) -> None:
    data = {"seq_id": sequence, "position": position, "deleted_sequence": "A"}
    with (
        _fast_transport(lambda _: httpx.Response(200, json={"data": data})) as transport,
        pytest.raises(ProviderError),
    ):
        CompositeVariantSourceAdapter(transport).fetch_reference_span("NC_000001.11", 100, 1)


def test_eva_fallback_must_answer_the_requested_rsid() -> None:
    response = [
        {
            "accession": 777,
            "data": {"assemblyAccession": "GCF_000001405.40", "contig": "chr1", "start": 100},
        }
    ]
    with (
        _fast_transport(
            lambda request: httpx.Response(
                200, json=[] if "submitted" in str(request.url) else response
            )
        ) as transport,
        pytest.raises(ProviderError),
    ):
        CompositeVariantSourceAdapter(transport).fetch_eva_variant("GCF_000001405.40", "rs123")
