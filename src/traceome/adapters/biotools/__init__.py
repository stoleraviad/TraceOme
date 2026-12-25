"""Local bioinformatics tool adapters backed by pysam's bundled htslib/bcftools/samtools."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from traceome.adapters.biotools.adapter import PysamBioToolsAdapter, parse_vcf_header_text

__all__ = ["PysamBioToolsAdapter", "parse_vcf_header_text"]


def __getattr__(name: str) -> object:
    if name in __all__:
        from traceome.adapters.biotools import adapter

        return getattr(adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
