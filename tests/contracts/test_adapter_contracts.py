"""Shared Protocol contract conformance suite for ALL 6 Phase 3 ports (fakes + real adapters).

Running identical behavioral and refusal invariants against both in-memory fakes and
real/mocked adapters guarantees offline E2E and Phase 5 Demo Mode never drift from production.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pysam  # type: ignore[import-untyped]
import pytest
from botocore.exceptions import ClientError  # type: ignore[import-untyped]
from tests.support.fakes import (
    Faulty,
    InMemoryBioTools,
    InMemoryPaperSource,
    refsnp_alleles,
)

from traceome.adapters.biotools import PysamBioToolsAdapter
from traceome.adapters.fakes import (
    InMemoryComputeJobRunner,
    InMemoryObjectStore,
    InMemoryReferenceSource,
    InMemoryVariantSource,
)
from traceome.adapters.http import HttpSurfacePolicy, HttpTransport
from traceome.adapters.ncbi import CompositeVariantSourceAdapter, NcbiReferenceAdapter
from traceome.adapters.nebius import (
    NebiusCli,
    NebiusConfig,
    NebiusJobRunner,
    NebiusObjectStore,
    crc32c_base64,
    crc32c_composite_base64,
    crc32c_raw,
)
from traceome.adapters.papers import PaperSourceAdapter
from traceome.adapters.policies import S3Policy
from traceome.domain.contracts import sha256_bytes
from traceome.domain.faults import FailurePolicy, ProviderError
from traceome.domain.ports import (
    AssemblyReportRecord,
    BioToolsPort,
    ComputeJobPort,
    JobSpec,
    ObjectStorePort,
    PaperDocument,
    PaperSearchResult,
    PaperSourcePort,
    ReferenceSourcePort,
    TaxonCandidate,
    VariantPlacement,
    VariantSourcePort,
    VcfHeaderInfo,
    VcfRegionQuery,
)
from traceome.domain.reference import AssemblySummary


def _s3_err(code: str, status: int) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
        "s3_op",
    )


class _ContractS3Client:
    """In-memory boto3 S3 double with composite multipart CRC32C and lifecycle support."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.uploads: dict[str, dict[str, Any]] = {}

    def get_bucket_lifecycle_configuration(self, *, Bucket: str) -> dict[str, Any]:
        del Bucket
        return {"Rules": []}

    def put_bucket_lifecycle_configuration(
        self, *, Bucket: str, LifecycleConfiguration: dict[str, Any]
    ) -> dict[str, Any]:
        del Bucket, LifecycleConfiguration
        return {}

    def head_object(
        self, *, Bucket: str, Key: str, ChecksumMode: str = "ENABLED"
    ) -> dict[str, Any]:
        del ChecksumMode
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise _s3_err("404", 404)
        return {
            "ContentLength": len(obj["body"]),
            "ETag": f'"{obj["etag"]}"',
            "ChecksumCRC32C": obj["crc32c"],
            "Metadata": obj["metadata"],
        }

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
        ChecksumAlgorithm: str | None = None,
        ChecksumCRC32C: str | None = None,
        IfNoneMatch: str | None = None,
        Metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        del ContentType
        assert ChecksumAlgorithm == "CRC32C"
        crc = crc32c_base64(Body)
        assert ChecksumCRC32C == crc
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _s3_err("PreconditionFailed", 412)
        etag = hashlib.md5(Body).hexdigest()
        self.objects[(Bucket, Key)] = {
            "body": Body,
            "crc32c": crc,
            "etag": etag,
            "metadata": dict(Metadata or {}),
        }
        return {"ETag": f'"{etag}"', "ChecksumCRC32C": crc}

    def copy_object(
        self,
        *,
        Bucket: str,
        Key: str,
        CopySource: dict[str, str],
        CopySourceIfMatch: str | None = None,
        ChecksumAlgorithm: str | None = None,
        IfNoneMatch: str | None = None,
    ) -> dict[str, Any]:
        assert ChecksumAlgorithm == "CRC32C"
        src = self.objects.get((CopySource["Bucket"], CopySource["Key"]))
        if src and src.get("etag"):
            assert CopySourceIfMatch == f'"{src["etag"]}"'
        if src is None:
            raise _s3_err("NoSuchKey", 404)
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _s3_err("PreconditionFailed", 412)
        self.objects[(Bucket, Key)] = dict(src)
        return {"CopyObjectResult": {"ETag": f'"{src["etag"]}"', "ChecksumCRC32C": src["crc32c"]}}

    def get_object(
        self,
        *,
        Bucket: str,
        Key: str,
        ChecksumMode: str | None = None,
        Range: str | None = None,
        IfMatch: str | None = None,
    ) -> dict[str, Any]:
        del ChecksumMode
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise _s3_err("NoSuchKey", 404)
        if IfMatch is not None:
            assert IfMatch == f'"{obj["etag"]}"'
        body: bytes = obj["body"]
        if Range is not None:
            start_s, end_s = Range.removeprefix("bytes=").split("-")
            start_i, end_i = int(start_s), int(end_s)
            if end_i >= len(body):
                raise _s3_err("InvalidRange", 416)
            body = body[start_i : end_i + 1]
        return {"Body": io.BytesIO(body), "ChecksumCRC32C": obj["crc32c"]}

    def create_multipart_upload(
        self, *, Bucket: str, Key: str, ChecksumAlgorithm: str, Metadata: dict[str, str]
    ) -> dict[str, Any]:
        assert ChecksumAlgorithm == "CRC32C"
        uid = f"u-{len(self.uploads) + 1}"
        self.uploads[uid] = {"parts": {}, "metadata": dict(Metadata)}
        return {"UploadId": uid}

    def upload_part(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        PartNumber: int,
        Body: bytes,
        ChecksumAlgorithm: str,
        ChecksumCRC32C: str,
    ) -> dict[str, Any]:
        del Bucket, Key
        assert ChecksumAlgorithm == "CRC32C" and ChecksumCRC32C == crc32c_base64(Body)
        self.uploads[UploadId]["parts"][PartNumber] = Body
        return {"ETag": f'"{hashlib.md5(Body).hexdigest()}"', "ChecksumCRC32C": ChecksumCRC32C}

    def complete_multipart_upload(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        MultipartUpload: dict[str, Any],
        IfNoneMatch: str | None = None,
    ) -> dict[str, Any]:
        del MultipartUpload
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _s3_err("PreconditionFailed", 412)
        up = self.uploads[UploadId]
        parts = [up["parts"][n] for n in sorted(up["parts"])]
        body = b"".join(parts)
        crc = crc32c_composite_base64([crc32c_raw(p) for p in parts])
        etag = f"{hashlib.md5(body).hexdigest()}-{len(parts)}"
        self.objects[(Bucket, Key)] = {
            "body": body,
            "crc32c": crc,
            "etag": etag,
            "metadata": up["metadata"],
        }
        return {"ETag": f'"{etag}"', "ChecksumCRC32C": crc}


def _make_nebius_store() -> NebiusObjectStore:
    s3 = _ContractS3Client()
    buckets: list[dict[str, Any]] = []

    def cli_exec(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        del timeout
        if argv[1:4] == ("storage", "bucket", "list"):
            return 0, json.dumps({"items": buckets}), ""
        if argv[1:4] == ("storage", "bucket", "create"):
            name = argv[argv.index("--name") + 1]
            b = {
                "metadata": {"id": f"bkt-{len(buckets) + 1}", "name": name, "parent_id": "proj-1"},
                "status": {"state": "ACTIVE", "region": "eu-north1"},
            }
            buckets.append(b)
            return 0, json.dumps(b), ""
        return 1, "", "unexpected"

    cfg = NebiusConfig(project_id="proj-1", region="eu-north1")
    return NebiusObjectStore(
        config=cfg,
        s3_client=s3,
        cli=NebiusCli(cfg, executor=cli_exec),
        policy=S3Policy(
            multipart_threshold=20,
            part_size=12,
        ),
        sleep=lambda _: None,
    )


def _make_nebius_job_runner() -> NebiusJobRunner:
    jobs: dict[str, dict[str, Any]] = {}

    def cli_exec(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        del timeout
        if argv[1:3] == ("iam", "whoami"):
            return 0, json.dumps({"service_account": {"id": "sa-contract"}}), ""
        if argv[1:4] == ("ai", "job", "list"):
            return 0, json.dumps({"items": list(jobs.values())}), ""
        if argv[1:4] == ("ai", "job", "create"):
            name = argv[argv.index("--name") + 1]
            labels_str = argv[argv.index("--labels") + 1]
            labels = dict(item.split("=", 1) for item in labels_str.split(","))
            job_id = f"job-{len(jobs) + 1}"
            jobs[job_id] = {
                "metadata": {"id": job_id, "name": name, "labels": labels},
                "status": {"state": "RUNNING"},
            }
            return 0, json.dumps({"id": "op-1", "resource_id": job_id}), ""
        if argv[1:4] == ("ai", "job", "get"):
            job_id = argv[argv.index("--id") + 1]
            if job_id not in jobs:
                return 1, "", "not found"
            return 0, json.dumps(jobs[job_id]), ""
        if argv[1:4] == ("ai", "job", "logs"):
            return 0, "line 1\nline 2\n", ""
        return 1, "", "unexpected"

    return NebiusJobRunner(NebiusCli(NebiusConfig(project_id="proj-1"), executor=cli_exec))


def _fast_http(handler) -> HttpTransport:
    return HttpTransport(
        transport=httpx.MockTransport(handler),
        default_policy=HttpSurfacePolicy(
            failure_policy=FailurePolicy(
                retry_attempts=1, backoff_seconds=0.0, max_backoff_seconds=0.0
            )
        ),
        surface_policies={},
        sleep=lambda _: None,
    )


def _make_reference_sources() -> list[tuple[str, ReferenceSourcePort]]:
    fake = InMemoryReferenceSource(
        taxa={
            "9606": [TaxonCandidate(taxon_id=9606, scientific_name="Homo sapiens", source="fake")]
        },
        assemblies=[
            AssemblySummary(
                accession="GCF_000001405.40",
                assembly_name="GRCh38.p14",
                organism_name="Homo sapiens",
                taxon_id=9606,
                source="fake",
            )
        ],
        sequences={
            "GCF_000001405.40": [
                AssemblyReportRecord(
                    sequence_name="1",
                    sequence_role="assembled-molecule",
                    refseq_accession="NC_000001.11",
                    ucsc_name="chr1",
                    sequence_length=248956422,
                )
            ]
        },
    )

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/taxonomy/taxon/9606/" in url:
            return httpx.Response(
                200,
                json={"reports": [{"taxonomy": {"tax_id": 9606, "organism_name": "Homo sapiens"}}]},
            )
        if (
            "/genome/taxon/9606/" in url
            or "/genome/accession/GCF_000001405.40/dataset_report" in url
        ):
            return httpx.Response(
                200,
                json={
                    "reports": [
                        {
                            "accession": "GCF_000001405.40",
                            "assembly_info": {"assembly_name": "GRCh38.p14"},
                            "organism": {"organism_name": "Homo sapiens", "tax_id": 9606},
                        }
                    ]
                },
            )
        if "/links" in url:
            return httpx.Response(
                200,
                json={
                    "assembly_links": [
                        {
                            "assembly_link_type": "FTP_LINK",
                            "resource_link": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF_000001405.40",
                        }
                    ]
                },
            )
        if url.endswith("_assembly_report.txt"):
            return httpx.Response(
                200,
                content=b"1\tassembled-molecule\t1\tChromosome\tCM000663.2\t=\tNC_000001.11\tPrimary\t248956422\tchr1\n",
            )
        return httpx.Response(404)

    real = NcbiReferenceAdapter(_fast_http(handler))
    return [("InMemoryReferenceSource", fake), ("NcbiReferenceAdapter", real)]


def _make_variant_sources() -> list[tuple[str, VariantSourcePort]]:
    fake = InMemoryVariantSource(
        refsnp={
            "rs1234": [
                VariantPlacement(
                    variant_id="rs1234",
                    assembly_accession="GCF_000001405.40",
                    contig="NC_000001.11",
                    position=100,
                    ref="A",
                    alt="G",
                    spdi="NC_000001.11:99:A:G",
                    source="fake",
                )
            ],
            "rs4321": refsnp_alleles(
                "rs4321",
                assembly="GCF_000001405.40",
                contig="NC_000001.11",
                position=200,
                ref="C",
                alts=("T", "G"),
            ),
        },
        reference_spans={("NC_000001.11", 100, 3): "ACG"},
        merged={"rs5678": "rs1234"},
        withdrawn=("rs999",),
    )

    def _spdi(pos: int, deleted: str, inserted: str) -> dict[str, object]:
        return {
            "allele": {
                "spdi": {
                    "seq_id": "NC_000001.11",
                    "position": pos,
                    "deleted_sequence": deleted,
                    "inserted_sequence": inserted,
                }
            }
        }

    record_states: dict[str, dict[str, object]] = {
        # dbSNP RefSNP JSON carries exactly one *_snapshot_data key per record state.
        "/refsnp/5678": {"refsnp_id": "5678", "merged_snapshot_data": {"merged_into": ["1234"]}},
        "/refsnp/999": {"refsnp_id": "999", "withdrawn_snapshot_data": {}},
        "/refsnp/4321": {
            "refsnp_id": "4321",
            "primary_snapshot_data": {
                "placements_with_allele": [
                    {
                        "seq_id": "NC_000001.11",
                        "placement_annot": {
                            "seq_id_traits_by_assembly": [
                                {"assembly_accession": "GCF_000001405.40"}
                            ]
                        },
                        "alleles": [
                            _spdi(199, "C", "C"),
                            _spdi(199, "C", "T"),
                            _spdi(199, "C", "G"),
                        ],
                    }
                ]
            },
        },
    }

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        for suffix, document in record_states.items():
            if url.endswith(suffix):
                return httpx.Response(200, json=document)
        if "/refsnp/1234" in url:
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
                                        {"assembly_accession": "GCF_000001405.40"}
                                    ]
                                },
                                "alleles": [
                                    {
                                        "allele": {
                                            "spdi": {
                                                "seq_id": "NC_000001.11",
                                                "position": 99,
                                                "deleted_sequence": "A",
                                                "inserted_sequence": "G",
                                            }
                                        }
                                    }
                                ],
                            }
                        ]
                    },
                },
            )
        if "/contextual" in url:
            return httpx.Response(
                200,
                json={
                    "data": {"seq_id": "NC_000001.11", "position": 99, "deleted_sequence": "ACG"}
                },
            )
        return httpx.Response(404)

    real = CompositeVariantSourceAdapter(_fast_http(handler))
    return [("InMemoryVariantSource", fake), ("CompositeVariantSourceAdapter", real)]


def _make_paper_sources() -> list[tuple[str, PaperSourcePort]]:
    body = b"<article>BRCA1</article>"
    fake = InMemoryPaperSource(
        search_results=[PaperSearchResult(title="BRCA1 variant study", pmcid="PMC12345")],
        full_texts={
            "PMC12345": PaperDocument(
                locator="fake://PMC12345",
                media_type="application/xml",
                byte_count=len(body),
                sha256=sha256_bytes(body),
                content=body,
            )
        },
    )

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/search" in url:
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [{"title": "BRCA1 variant study", "pmcid": "PMC12345"}]
                    }
                },
            )
        if url.endswith("/PMC12345/fullTextXML"):
            return httpx.Response(200, content=body, headers={"Content-Type": "application/xml"})
        return httpx.Response(404)

    real = PaperSourceAdapter(_fast_http(handler))
    return [("InMemoryPaperSource", fake), ("PaperSourceAdapter", real)]


@pytest.mark.parametrize(
    "factory",
    [InMemoryObjectStore, _make_nebius_store],
    ids=["InMemoryObjectStore", "NebiusObjectStore"],
)
def test_object_store_port_contract(factory, tmp_path: Path) -> None:
    store = factory()
    assert isinstance(store, ObjectStorePort)

    b1 = store.ensure_bucket("run-bucket")
    assert b1.resource_count == 1 and b1.reused is False
    b2 = store.ensure_bucket("run-bucket")
    assert b2.resource_count == 1 and b2.reused is True
    assert store.head("run-bucket", "missing.txt") is None

    data = b"ACGT0123456789"
    p1 = store.put_bytes("run-bucket", "sample/data.bin", data)
    assert p1.reused is False and p1.byte_count == len(data) and p1.crc32c == crc32c_base64(data)
    assert store.put_bytes("run-bucket", "sample/data.bin", data).reused is True

    with pytest.raises(ProviderError) as conflict:
        store.put_bytes("run-bucket", "sample/data.bin", b"DIFFERENT")
    assert conflict.value.fault_class == "rejected"

    copied = store.copy_object("run-bucket", "sample/data.bin", "run-bucket", "copy/data.bin")
    assert copied.byte_count == len(data) and copied.reused is False
    assert store.read_small("run-bucket", "copy/data.bin") == data

    big = tmp_path / "big.bin"
    big_bytes = b"0123456789abcdefghij12345"
    big.write_bytes(big_bytes)
    up1 = store.put_file(
        "run-bucket", "uploads/big.bin", str(big), expected_byte_count=len(big_bytes)
    )
    assert up1.reused is False and up1.byte_count == len(big_bytes)
    up2 = store.put_file("run-bucket", "uploads/big.bin", str(big))
    assert up2.reused is True

    downloaded = tmp_path / "downloaded.bin"
    got = store.get_file(
        "run-bucket",
        "uploads/big.bin",
        str(downloaded),
        expected_byte_count=len(big_bytes),
        expected_crc32c=crc32c_base64(big_bytes),
    )
    assert downloaded.read_bytes() == big_bytes
    assert got.full_crc32c == crc32c_base64(big_bytes)

    bad_shape = tmp_path / "bad_shape.bin"
    with pytest.raises(ProviderError, match="object_crc32c_mismatch"):
        store.get_file(
            "run-bucket",
            "sample/data.bin",
            str(bad_shape),
            expected_byte_count=len(data),
            expected_crc32c="AAAAAA==-2",
        )
    assert not bad_shape.exists()

    symlink = tmp_path / "sym.bin"
    symlink.symlink_to(big)
    with pytest.raises(ProviderError) as sym_err:
        store.put_file("run-bucket", "uploads/sym.bin", str(symlink))
    assert sym_err.value.fault_class == "rejected"


@pytest.mark.parametrize(
    "factory",
    [InMemoryComputeJobRunner, _make_nebius_job_runner],
    ids=["InMemoryComputeJobRunner", "NebiusJobRunner"],
)
def test_compute_job_port_contract(factory) -> None:
    runner = factory()
    assert isinstance(runner, ComputeJobPort)

    spec = JobSpec(
        name="contract-job-1",
        image="cr.nebius.cloud/worker@sha256:abc",
        disk_size="250Gi",
        gpu="h100:1",
    )
    first = runner.submit(spec)
    assert first.resource_count == 1 and first.reused is False
    second = runner.submit(spec)
    assert second.job_id == first.job_id and second.reused is True

    with pytest.raises(ProviderError) as mismatch:
        runner.submit(spec.model_copy(update={"image": "cr.nebius.cloud/worker@sha256:other"}))
    assert mismatch.value.fault_class == "rejected"
    assert mismatch.value.detail == "job_spec_mismatch"

    obs = runner.observe(first.job_id, log_tail_lines=10)
    assert obs.job_id == first.job_id and obs.name == "contract-job-1"


@pytest.mark.parametrize(
    ("name", "source"), _make_reference_sources(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_reference_source_port_contract(name: str, source: ReferenceSourcePort) -> None:
    del name
    assert isinstance(source, ReferenceSourcePort)
    assert len(source.resolve_taxon("9606")) == 1
    assert len(source.discover_assemblies(9606)) == 1
    asm = source.describe_assembly("GCF_000001405.40")
    assert asm is not None and asm.accession == "GCF_000001405.40"
    assert len(source.fetch_assembly_sequences("GCF_000001405.40")) == 1

    with pytest.raises(ProviderError) as bad_acc:
        source.describe_assembly("not-an-accession")
    assert bad_acc.value.fault_class == "rejected"


@pytest.mark.parametrize(
    ("name", "source"), _make_variant_sources(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_variant_source_port_contract(name: str, source: VariantSourcePort) -> None:
    del name
    assert isinstance(source, VariantSourcePort)
    assert len(source.fetch_refsnp("rs1234")) == 1
    assert len(source.fetch_refsnp("1234")) == 1
    assert source.fetch_reference_span("NC_000001.11", 100, 3) == "ACG"

    with pytest.raises(ProviderError) as bad_rs:
        source.fetch_refsnp("not-an-rsid")
    assert bad_rs.value.fault_class == "rejected"

    # Realistic record states (#20 S9-C): an unknown id is empty; merged and withdrawn records
    # have no primary snapshot, reported as a semantic fault whose evidence names the state and
    # every merge target (#22 dbsnp_current follows them); a multi-ALT record yields one
    # placement per ALT at one position.
    assert source.fetch_refsnp("rs7") == ()
    for retired, state in (
        ("rs5678", {"rsid": "rs5678", "state": "merged", "merged_into": ["rs1234"]}),
        ("rs999", {"rsid": "rs999", "state": "withdrawn"}),
    ):
        with pytest.raises(ProviderError) as gone:
            source.fetch_refsnp(retired)
        assert (gone.value.fault_class, gone.value.detail) == (
            "semantic",
            "refsnp_primary_snapshot_missing",
        )
        assert gone.value.evidence == state
    multi = source.fetch_refsnp("rs4321")
    assert [(p.position, p.ref, p.alt, p.allele_index, p.spdi) for p in multi] == [
        (200, "C", "T", 1, "NC_000001.11:199:C:T"),
        (200, "C", "G", 2, "NC_000001.11:199:C:G"),
    ]


@pytest.mark.parametrize(
    ("name", "source"), _make_paper_sources(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_paper_source_port_contract(name: str, source: PaperSourcePort) -> None:
    del name
    assert isinstance(source, PaperSourcePort)
    assert len(source.search_papers("BRCA1")) == 1
    doc = source.fetch_full_text("pmc12345")
    assert doc is not None and doc.byte_count > 0
    assert source.fetch_full_text("PMC99999999") is None

    with pytest.raises(ProviderError) as bad_pmc:
        source.fetch_full_text("invalid-id")
    assert bad_pmc.value.fault_class == "rejected"

    with pytest.raises(ProviderError) as bad_page:
        source.search_papers("BRCA1", page_size=0)
    assert bad_page.value.fault_class == "rejected"


def test_biotools_port_contract(tmp_path: Path) -> None:
    vcf_text = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=1000>\n"
        '##INFO=<ID=END,Number=1,Type=Integer,Description="Stop">\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tHG001\n"
        "chr1\t100\t.\tA\tG\t99\tPASS\t.\tGT\t0/1\n"
    )
    plain = tmp_path / "c.vcf"
    gz = tmp_path / "c.vcf.gz"
    plain.write_text(vcf_text, encoding="utf-8")
    pysam.tabix_compress(str(plain), str(gz), force=True)
    pysam.tabix_index(str(gz), preset="vcf", force=True)

    fake: BioToolsPort = InMemoryBioTools(
        headers={
            str(gz): VcfHeaderInfo(samples=("HG001",), contigs=("chr1",), raw_header=vcf_text)
        },
        region_outputs={str(gz): b"chr1\t100\tA\tG\n"},
    )
    real: BioToolsPort = PysamBioToolsAdapter()

    for tools in (fake, real):
        assert isinstance(tools, BioToolsPort)
        hdr = tools.read_vcf_header(str(gz))
        assert hdr.samples == ("HG001",) and hdr.contigs == ("chr1",)
        res = tools.query_vcf_regions(
            str(gz),
            [VcfRegionQuery(contig="chr1", start=100, end=100)],
            format_spec="%CHROM\t%POS\t%REF\t%ALT\n",
        )
        assert res.stdout.strip() == b"chr1\t100\tA\tG"

        with pytest.raises(ProviderError) as empty_args:
            tools.run_bcftools(())
        assert empty_args.value.fault_class == "rejected"

        with pytest.raises(ProviderError) as bad_env:
            tools.run_bcftools(("view",), s3_env={"LD_PRELOAD": "/tmp/x.so"})
        assert bad_env.value.fault_class == "rejected"


def test_faulty_scripts_provider_errors_by_method_and_call_index() -> None:
    inner = InMemoryVariantSource(
        refsnp={
            "rs1": refsnp_alleles(
                "rs1", assembly="GCF_000001405.40", contig="chr1", position=10, ref="A", alts=("G",)
            )
        }
    )
    timeout = ProviderError("transient", "ncbi_timeout", source_down=True)
    faulty = Faulty(inner, {("fetch_refsnp", 1): timeout})
    source: VariantSourcePort = faulty.port
    assert isinstance(source, VariantSourcePort)

    assert len(source.fetch_refsnp("rs1")) == 1
    with pytest.raises(ProviderError) as err:
        source.fetch_refsnp("rs1")
    assert err.value is timeout
    assert len(source.fetch_refsnp("rs1")) == 1
    assert source.fetch_eva_contig_aliases("GCF_000001405.40") == {}
    assert faulty.calls == [
        ("fetch_refsnp", 0),
        ("fetch_refsnp", 1),
        ("fetch_refsnp", 2),
        ("fetch_eva_contig_aliases", 0),
    ]
    assert faulty.unfired == ()
    assert Faulty(inner, {("fetch_refsnp", 5): timeout}).unfired == (("fetch_refsnp", 5),)
    with pytest.raises(ValueError, match="unknown method"):
        Faulty(inner, {("fetch_refsnps", 0): timeout})
