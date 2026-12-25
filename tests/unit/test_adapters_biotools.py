"""Unit and live-tool tests for PysamBioToolsAdapter (real C bcftools/samtools/htslib)."""

from __future__ import annotations

from pathlib import Path

import pysam  # type: ignore[import-untyped]
import pytest

from traceome.adapters.biotools import PysamBioToolsAdapter, parse_vcf_header_text
from traceome.domain.contracts import sha256_bytes
from traceome.domain.faults import ProviderError
from traceome.domain.ports import VcfRegionQuery

_MINI_GVCF = """##fileformat=VCFv4.2
##contig=<ID=chr1,length=248956422>
##contig=<ID=chr2,length=242193529>
##INFO=<ID=END,Number=1,Type=Integer,Description="Stop position of the interval">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read Depth">
##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tHG001
chr1\t90\t.\tA\t<NON_REF>\t.\t.\tEND=105\tGT:DP:GQ\t0/0:32:99
chr1\t200\trs1234\tC\tT\t99\tPASS\t.\tGT:DP:GQ\t0/1:45:99
chr2\t500\t.\tG\tA\t80\tPASS\t.\tGT:DP:GQ\t1/1:28:90
"""


def _write_indexed_gvcf(tmp_path: Path) -> tuple[Path, Path]:
    plain = tmp_path / "sample.g.vcf"
    gz = tmp_path / "sample.g.vcf.gz"
    plain.write_text(_MINI_GVCF, encoding="utf-8")
    pysam.tabix_compress(str(plain), str(gz), force=True)
    pysam.tabix_index(str(gz), preset="vcf", force=True)
    return gz, Path(f"{gz}.tbi")


def test_pysam_biotools_reads_header_and_queries_gvcf_end_blocks_with_narrow_format(
    tmp_path: Path,
) -> None:
    """Regression test for B1: narrow format_spec without INFO/FORMAT must keep gVCF END blocks."""
    gvcf_gz, tbi = _write_indexed_gvcf(tmp_path)
    adapter = PysamBioToolsAdapter()

    header = adapter.read_vcf_header(str(gvcf_gz), index_path=str(tbi))
    assert header.samples == ("HG001",)
    assert header.contigs == ("chr1", "chr2")

    regions = [
        VcfRegionQuery(contig="chr1", start=100, end=100),  # inside END=105 block
        VcfRegionQuery(contig="chr1", start=200, end=200),  # regular SNV without INFO/END
    ]
    # Default format
    default_res = adapter.query_vcf_regions(str(gvcf_gz), regions, index_path=str(tbi))
    default_lines = default_res.stdout.decode("utf-8").strip().splitlines()
    assert len(default_lines) == 2
    assert default_lines[0].startswith("chr1\t90\tA\t<NON_REF>\t0/0\t32\t99")
    assert default_lines[1].startswith("chr1\t200\tC\tT\t0/1\t45\t99")

    # Narrow format omitting INFO/FORMAT (reproduced B1 false negative prior to fix)
    narrow_res = adapter.query_vcf_regions(
        str(gvcf_gz),
        regions,
        format_spec="%CHROM\t%POS\t%REF\t%ALT\n",
        index_path=str(tbi),
    )
    narrow_lines = narrow_res.stdout.decode("utf-8").strip().splitlines()
    assert narrow_lines == ["chr1\t90\tA\t<NON_REF>", "chr1\t200\tC\tT"]


def test_pysam_biotools_attached_short_output_flag_writes_file(tmp_path: Path) -> None:
    """Regression test for S5: -o<file> attached short form must write to the named file."""
    gvcf_gz, _ = _write_indexed_gvcf(tmp_path)
    out_vcf = tmp_path / "attached_out.vcf"
    adapter = PysamBioToolsAdapter()

    res = adapter.run_bcftools(("view", "-Ov", f"-o{out_vcf}", str(gvcf_gz)))
    assert res.return_code == 0
    assert out_vcf.is_file()
    assert "rs1234" in out_vcf.read_text(encoding="utf-8")


def test_pysam_biotools_strips_parent_secrets_from_child_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Regression test for S6: parent NEBIUS/TRACEOME/AWS secrets must not leak to child tools."""
    monkeypatch.setenv("NEBIUS_API_KEY", "secret-nebius-key")
    monkeypatch.setenv("TRACEOME_S3_SECRET_ACCESS_KEY", "secret-s3-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "stray-parent-aws-secret")

    # Verify via a tiny probe script in a temp bin dir
    probe_script = tmp_path / "traceome-bcftools"
    probe_script.write_text(
        "#!/usr/bin/env python3\nimport os, sys\nfor k in sorted(os.environ): print(k)\n",
        encoding="utf-8",
    )
    probe_script.chmod(0o755)

    adapter = PysamBioToolsAdapter(bin_directory=tmp_path)
    res = adapter.run_bcftools(("view",), s3_env={"HTS_S3_HOST": "storage.eu-north1.nebius.cloud"})
    child_keys = set(res.stdout.decode("utf-8").splitlines())
    assert "HTS_S3_HOST" in child_keys
    assert "NEBIUS_API_KEY" not in child_keys
    assert "TRACEOME_S3_SECRET_ACCESS_KEY" not in child_keys
    assert "AWS_SECRET_ACCESS_KEY" not in child_keys


def test_pysam_biotools_rejects_disallowed_s3_env_keys_and_empty_regions(tmp_path: Path) -> None:
    gvcf_gz, _ = _write_indexed_gvcf(tmp_path)
    adapter = PysamBioToolsAdapter()

    with pytest.raises(ProviderError) as env_exc:
        adapter.run_bcftools(("view", "-h", str(gvcf_gz)), s3_env={"LD_PRELOAD": "/tmp/evil.so"})
    assert env_exc.value.fault_class == "rejected"

    with pytest.raises(ProviderError) as reg_exc:
        adapter.query_vcf_regions(str(gvcf_gz), [])
    assert reg_exc.value.fault_class == "rejected"


def test_parse_vcf_header_text_handles_multiple_samples() -> None:
    info = parse_vcf_header_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=1000>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
    )
    assert info.contigs == ("chrX",)
    assert info.samples == ("S1", "S2")


def test_pysam_biotools_rejects_leading_dash_uri_and_strips_home() -> None:
    """Regression test for Round 3 hardening: block getopt injection and ambient ~/.aws."""
    from traceome.adapters.biotools.adapter import _build_subprocess_env

    env = _build_subprocess_env(None)
    assert "HOME" not in env

    adapter = PysamBioToolsAdapter()
    with pytest.raises(ProviderError) as dash_err:
        adapter.read_vcf_header("--output=/tmp/should-not-write")
    assert dash_err.value.fault_class == "rejected"
    assert dash_err.value.detail == "vcf_uri_cannot_start_with_dash"


@pytest.mark.parametrize("keep_in_run_folder", [True, False])
def test_each_biotool_call_runs_in_its_own_folder_never_the_callers_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_in_run_folder: bool
) -> None:
    """htslib caches remote indices by basename in the working directory."""
    gvcf_gz, _ = _write_indexed_gvcf(tmp_path)
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    run_folder = tmp_path / "run" / "biotools"
    adapter = PysamBioToolsAdapter(work_dir=run_folder if keep_in_run_folder else None)

    for _ in range(2):  # a relative output lands wherever the tool's cwd is
        assert adapter.run_bcftools(("view", "-o", "saved.vcf", str(gvcf_gz))).return_code == 0

    assert list(caller.iterdir()) == []
    saved = list(run_folder.glob("*/saved.vcf")) if keep_in_run_folder else []
    assert len(saved) == (2 if keep_in_run_folder else 0)  # one fresh folder per call


def test_a_placed_index_resolves_from_a_relative_run_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """htslib resolves the ##idx## path from each subprocess working directory."""
    gvcf_gz, tbi = _write_indexed_gvcf(tmp_path)
    data = tbi.read_bytes()
    tbi.unlink()  # only the placed copy can serve the query
    monkeypatch.chdir(tmp_path)
    adapter = PysamBioToolsAdapter(work_dir=Path("run") / "biotools")

    placed = adapter.place_index("sample.g.vcf.gz.tbi", data)
    cached = adapter.cached_index("sample.g.vcf.gz.tbi", sha256_bytes(data))

    assert cached == placed and Path(placed).is_absolute()
    region = (VcfRegionQuery(contig="chr1", start=200, end=200),)
    result = adapter.query_vcf_regions(str(gvcf_gz), region, index_path=placed)
    assert result.stdout.decode("utf-8").startswith("chr1\t200\tC\tT\t0/1")
