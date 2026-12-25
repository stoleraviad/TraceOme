"""Compress and tabix-index a plain VCF/gVCF using pysam's bundled htslib."""

from __future__ import annotations

from pathlib import Path


def compress_and_index_vcf(raw_vcf: Path, gz_output: Path) -> Path:
    """BGZF-compress ``raw_vcf`` to ``gz_output`` and build its ``.tbi`` index."""
    import pysam  # type: ignore[import-untyped]

    pysam.tabix_compress(str(raw_vcf), str(gz_output))
    pysam.tabix_index(str(gz_output), preset="vcf")
    return Path(f"{gz_output}.tbi")
