"""Unit tests for NCBI Datasets/E-utils fallback, assembly report parser, and Galaxy Datacache."""

from __future__ import annotations

import base64
import logging
from pathlib import Path

import httpx
import pytest

from traceome.adapters.galaxy import published_md5
from traceome.adapters.http import HttpSurfacePolicy, HttpTransport
from traceome.adapters.ncbi import (
    NcbiReferenceAdapter,
    parse_assembly_report,
    parse_md5checksums,
    record_by_accession,
)
from traceome.domain.assembly_names import matches_assembly_index
from traceome.domain.faults import FailurePolicy, ProviderError
from traceome.domain.ports import ReferenceSourcePort

_SAMPLE_REPORT = b"""# Assembly name: GRCh38.p14
# Sequence-Name\tSequence-Role\tAssigned-Molecule\tAssigned-Molecule-Location/Type\tGenBank-Accn\tRelationship\tRefSeq-Accn\tAssembly-Unit\tSequence-Length\tUCSC-style-name
1\tassembled-molecule\t1\tChromosome\tCM000663.2\t=\tNC_000001.11\tPrimary Assembly\t248956422\tchr1
MT\tassembled-molecule\tMT\tMitochondrion\tna\t<>\tNC_012920.1\tnon-nuclear\t16569\tchrM
UNPLACED_1\tunplaced-scaffold\tna\tna\tKI270302.1\t=\tNT_187361.1\tPrimary Assembly\tna\tna
"""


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


def test_parse_assembly_report_copies_rows_and_handles_na_length() -> None:
    rows = tuple(parse_assembly_report(_SAMPLE_REPORT))
    assert len(rows) == 3
    assert rows[0].sequence_name == "1" and rows[0].ucsc_name == "chr1"
    assert rows[1].genbank_accession is None
    assert rows[2].sequence_length is None  # S25: literal 'na' length stays None

    hit = record_by_accession(_SAMPLE_REPORT, "CM000663.2")
    assert hit is not None and hit.ucsc_name == "chr1"
    assert record_by_accession(_SAMPLE_REPORT, "NC_999999.1") is None

    md5_rows = parse_md5checksums(
        b"c30471567037b2b2389d43c908c653e1  ./.hidden_meta.txt\n",
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF_test",
    )
    assert md5_rows[0][0] == ".hidden_meta.txt"


@pytest.mark.parametrize(
    "bad_bytes",
    [b"\xff\xfe", b"bad\tcolumns\n", b"a\tb\tc\td\te\tf\tg\th\tNaN\tj\n"],
)
def test_parse_assembly_report_rejects_malformed_input(bad_bytes: bytes) -> None:
    with pytest.raises(ProviderError) as exc_info:
        tuple(parse_assembly_report(bad_bytes))
    assert exc_info.value.fault_class == "semantic"


def test_ncbi_reference_adapter_happy_path_and_non_dict_sci_name_guard() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/taxonomy/taxon/9606/" in url:
            return httpx.Response(
                200,
                json={
                    "reports": [
                        {
                            "taxonomy": {
                                "tax_id": 9606,
                                "organism_name": "Homo sapiens",
                                "current_scientific_name": "not-a-dict",
                                "curator_common_name": "human",
                                "rank": "SPECIES",
                            }
                        }
                    ]
                },
            )
        if "/genome/taxon/9606/dataset_report" in url:
            return httpx.Response(
                200,
                json={
                    "reports": [
                        {
                            "accession": "GCF_000001405.40",
                            "paired_accession": "GCA_000001405.29",
                            "assembly_info": {
                                "assembly_name": "GRCh38.p14",
                                "assembly_level": "Chromosome",
                                "refseq_category": "reference genome",
                            },
                            "organism": {"organism_name": "Homo sapiens", "tax_id": 9606},
                        }
                    ]
                },
            )
        if "/genome/accession/GCF_000001405.40/links" in url:
            return httpx.Response(
                200,
                json={
                    "assembly_links": [
                        {
                            "assembly_link_type": "FTP_LINK",
                            "resource_link": "ftp://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14",
                        }
                    ]
                },
            )
        if url.endswith("_assembly_report.txt"):
            return httpx.Response(200, content=_SAMPLE_REPORT)
        if url.endswith("md5checksums.txt"):
            body = (
                b"c30471567037b2b2389d43c908c653e1  ./GCF_000001405.40_GRCh38.p14_genomic.fna.gz\n"
            )
            return httpx.Response(200, content=body)
        return httpx.Response(404)

    with _fast_transport(handler) as transport:
        adapter = NcbiReferenceAdapter(transport)
        assert isinstance(adapter, ReferenceSourcePort)

        taxa = adapter.resolve_taxon("9606")
        assert len(taxa) == 1 and taxa[0].taxon_id == 9606 and taxa[0].source == "ncbi_datasets"

        assemblies = adapter.discover_assemblies(9606)
        assert len(assemblies) == 1 and assemblies[0].accession == "GCF_000001405.40"
        assert assemblies[0].paired_accession == "GCA_000001405.29"  # I3 paired GCA<->GCF

        seqs = adapter.fetch_assembly_sequences("GCF_000001405.40")
        assert len(seqs) == 3 and seqs[0].ucsc_name == "chr1"

        companions = adapter.describe_companions("GCF_000001405.40")
        assert len(companions) == 1 and companions[0].md5 == "c30471567037b2b2389d43c908c653e1"


def test_ncbi_eutils_fallback_preserves_exact_gca_vs_gcf_identity_and_hides_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression test for B6 (GCA must not turn into GCF) and B7 (api_key redaction)."""
    secret_key = "SECRET-NCBI-FALLBACK-KEY"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.url.host == "api.ncbi.nlm.nih.gov":
            return httpx.Response(503, text="NCBI Datasets unavailable")
        if "esearch.fcgi" in url and "db=assembly" in url:
            return httpx.Response(200, json={"esearchresult": {"idlist": ["100"]}})
        if "esummary.fcgi" in url and "db=assembly" in url:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "100": {
                            "assemblyaccession": "GCF_000001405.40",
                            "synonym": {
                                "genbank": "GCA_000001405.29",
                                "refseq": "GCF_000001405.40",
                            },
                            "assemblyname": "GRCh38.p14",
                            "organism": "Homo sapiens",
                            "taxid": "9606",
                            "ftppath_refseq": "ftp://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14",
                            "ftppath_genbank": "ftp://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/GCA_000001405.29_GRCh38.p14",
                        }
                    }
                },
            )
        if "GCA_000001405.29_GRCh38.p14_assembly_report.txt" in url:
            return httpx.Response(200, content=_SAMPLE_REPORT)
        return httpx.Response(404)

    with caplog.at_level(logging.INFO), _fast_transport(handler) as transport:
        adapter = NcbiReferenceAdapter(transport, ncbi_api_key=secret_key)
        gca = adapter.describe_assembly("GCA_000001405.29")
        assert gca is not None
        assert gca.accession == "GCA_000001405.29"
        assert gca.source == "ncbi_eutils_fallback"
        assert gca.ftp_path is not None and "/GCA/" in gca.ftp_path
        assert gca.paired_accession == "GCF_000001405.40"  # I3: paired from esummary synonym

        assert adapter.describe_assembly("GCA_000001405.15") is None

        seqs = adapter.fetch_assembly_sequences("GCA_000001405.29")
        assert len(seqs) == 3
        assert seqs[0].source == "ncbi_eutils_fallback"
        assert seqs[0].fallback_from == "ncbi_datasets"
        assert seqs[0].attempts >= 2

        no_fallback_adapter = NcbiReferenceAdapter(transport, outage_fallbacks={})
        with pytest.raises(ProviderError) as no_fb_err:
            no_fallback_adapter.resolve_taxon("Homo sapiens")
        assert no_fb_err.value.source_down is True

    assert secret_key not in caplog.text


def test_ncbi_reference_adapter_does_not_fallback_on_client_rejection() -> None:
    eutils_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal eutils_called
        if request.url.host == "eutils.ncbi.nlm.nih.gov":
            eutils_called = True
        return httpx.Response(400, json={"message": "bad request"})

    with _fast_transport(handler) as transport:
        adapter = NcbiReferenceAdapter(transport)
        with pytest.raises(ProviderError) as exc_info:
            adapter.resolve_taxon("bad???query")
    assert exc_info.value.fault_class == "rejected"
    assert eutils_called is False


def test_galaxy_md5_parsing() -> None:
    raw_md5 = bytes.fromhex("c30471567037b2b2389d43c908c653e1")
    b64_md5 = base64.b64encode(raw_md5).decode("ascii")

    assert published_md5({"x-amz-meta-md5chksum": b64_md5}) == raw_md5.hex()
    assert published_md5({"ETag": '"d41d8cd98f00b204e9800998ecf8427e"'}) == (
        "d41d8cd98f00b204e9800998ecf8427e"
    )
    assert published_md5({"ETag": '"d41d8cd98f00b204e9800998ecf8427e-4"'}) is None
    assert published_md5({"x-amz-meta-md5chksum": "!!!not-base64!!!"}) is None


def test_assembly_identity_requires_a_one_to_one_match() -> None:
    from traceome.domain.ports import AssemblyReportRecord

    row = AssemblyReportRecord(
        sequence_name="one",
        sequence_role="assembled-molecule",
        refseq_accession="NC_1.1",
        genbank_accession="CM1.1",
        sequence_length=5,
    )
    key = "GCF_000002985.6"
    data = b"NC_1.1\t5\n"
    assert matches_assembly_index(key, (row,), data)
    assert matches_assembly_index("GCA_000002985.6", (row,), b"CM1.1\t5\n")
    unversioned = row.validated_copy(
        update={"refseq_accession": "NC_1", "genbank_accession": "CM1"}
    )
    assert not matches_assembly_index(key, (unversioned,), b"NC_1\t5\n")
    assert not matches_assembly_index("GCA_000002985.6", (unversioned,), b"CM1\t5\n")
    assert not matches_assembly_index(key, (row,), b"NC_1.2\t5\n")
    assert not matches_assembly_index(key, (row,), data * 2)
    assert not matches_assembly_index(key, (row, row), data)
    assert not matches_assembly_index(
        key, (row, row.validated_copy(update={"sequence_length": None})), data
    )
    assert not matches_assembly_index(key, (row,), b"NC_1.1\t6\n")
    assert not matches_assembly_index(key, (), b"")
    with pytest.raises(ValueError):
        matches_assembly_index(key, (row,), data + b"broken row\n")


def test_recorded_brc_bundle_checks_all_files_and_versioned_contigs(tmp_path: Path) -> None:
    import dataclasses
    import json
    from typing import Any

    from traceome.adapters.fakes import InMemoryObjectStore, InMemoryReferenceSource
    from traceome.domain.ports import AssemblyReportRecord
    from traceome.interfaces.commands import SubmitReviewCommand
    from traceome.interfaces.demo import DemoCompute, build_demo_gvcf, default_scenario
    from traceome.interfaces.runtime import RuntimeContext, build_runtime
    from traceome.interfaces.service import RunService
    from traceome.settings import Settings
    from traceome.workflows.execution import WorkerRequest

    data = json.loads((Path(__file__).parents[1] / "fixtures/galaxy-brc-wbcel235.json").read_text())
    acc = "GCF_000002985.6"
    records = tuple(
        AssemblyReportRecord(
            sequence_name=f[0],
            sequence_role="assembled-molecule",
            refseq_accession=f[0],
            sequence_length=int(f[1]),
        )
        for row in data[acc + ".fa.fai"].splitlines()
        if (f := row.split())
    )

    def handle(request: httpx.Request) -> httpx.Response:
        name = request.url.path.split("/")[-1]
        if request.method == "HEAD":
            assert (
                "/sam_fasta_index/" if name.endswith((".fa", ".fai")) else "/bwa_mem_index/"
            ) in request.url.path
            return httpx.Response(200, headers={"Content-Length": data[name + ".head"].split()[1]})
        return httpx.Response(200, content=data[name].encode())

    with _fast_transport(handle) as transport:
        adapter = NcbiReferenceAdapter(transport)
        bundle = adapter.galaxy_manifest(acc, records)
        assert (
            not isinstance(bundle, str)
            and len(bundle.files) == 7
            and bundle.files[4].byte_count == 100286508
        )
        assert adapter.galaxy_manifest(acc, records[:-1]) == "contig_mismatch"
        assert adapter.galaxy_manifest("GCF_000002985.5", records) == "no_catalogue_match"

    scenario = default_scenario()
    refs = InMemoryReferenceSource(
        assemblies=[scenario.assembly],
        sequences={acc: records},
        companions={acc: [scenario.companion]},
        indexes=[bundle],
    )
    storage = InMemoryObjectStore()
    gvcf, tbi = build_demo_gvcf(tmp_path, scenario)
    compute = DemoCompute(storage=storage, gvcf_path=gvcf, tbi_path=tbi)

    def factory(settings: Settings, **kwargs: Any) -> RuntimeContext:
        return dataclasses.replace(
            build_runtime(settings, **kwargs), references=refs, storage=storage, compute=compute
        )

    service = RunService(
        Settings(_env_file=None, data_dir=tmp_path / "data"),  # type: ignore[call-arg]
        runtime_factory=factory,
    )
    view = service.start_run(service.demo_command(requested_by="test"))
    gate = view.pending_review
    assert (
        gate and "Galaxy prebuilt pull" in gate.reason and "all 7 versioned contigs" in gate.reason
    )
    refs = InMemoryReferenceSource(
        assemblies=[scenario.assembly],
        sequences={acc: records},
        companions={acc: [scenario.companion]},
    )
    gate = service.submit_review(
        SubmitReviewCommand(
            run_id=view.run_id,
            request_event_id=gate.request_event_id,
            action="amend",
            payload={"execution_choices": {"gpu_capacity": "on_demand"}},
            decided_by="test",
        )
    ).pending_review
    assert gate and "Galaxy prebuilt pull" in gate.reason
    service.submit_review(
        SubmitReviewCommand(
            run_id=view.run_id,
            request_event_id=gate.request_event_id,
            action="approve",
            decided_by="test",
        )
    )
    [request] = [
        WorkerRequest.model_validate_json(storage.read_small(entry.bucket, entry.key))
        for entry in storage.list_objects(view.bucket or "", "prepared-references/")
        if entry.key.endswith("/request.json")
    ]
    assert request.operation == "pull_reference"
    assert [(d.urls, d.expected_byte_count, d.expected_md5) for d in request.downloads] == [
        ((f.url,), f.byte_count, f.md5) for f in bundle.files
    ]
    assert request.downloads[1].expected_md5 is not None
