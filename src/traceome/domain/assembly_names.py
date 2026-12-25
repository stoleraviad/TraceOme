"""Match assembly names and contigs to the recorded reference."""

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from traceome.domain.ports import AssemblyReportRecord

NORMALIZER_VERSION: Final = "1"

ACCESSION_RE: Final = re.compile(r"^GC[AF]_[0-9]{9}\.[0-9]+$")
"""An NCBI assembly accession (GenBank ``GCA_`` or RefSeq ``GCF_``), versioned."""

ASSEMBLY_NAME_ALIASES: Final[Mapping[str, str]] = {
    "hg19": "grch37",
    "hg38": "grch38",
    "b37": "grch37",
    "hs37d5": "grch37",
}
"""UCSC / common aliases of assembly names, as comparable keys."""


def is_accession(text: str) -> bool:
    return ACCESSION_RE.fullmatch(text.strip()) is not None


_ASSEMBLY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,63}$")


def assembly_name_problem(text: str) -> str | None:
    """Why ``text`` is neither an NCBI accession nor an assembly name (``None`` when it is one)."""
    cleaned = " ".join(text.split())
    if is_accession(cleaned):
        return None
    if re.match(r"^GC[AF]_", cleaned, re.IGNORECASE):
        return f"{cleaned!r} is not a versioned NCBI accession (GCA_/GCF_ + 9 digits + .version)"
    if _ASSEMBLY_NAME_RE.fullmatch(cleaned) is None:
        return f"{cleaned!r} is neither an NCBI accession nor an assembly name (e.g. GRCh38, hg19)"
    return None


def _match_raw_contig(contig: str, header_contigs: frozenset[str]) -> str | None:
    if contig in header_contigs:
        return contig
    if contig == "chrM" and "MT" in header_contigs:
        return "MT"
    if contig == "MT" and "chrM" in header_contigs:
        return "chrM"
    alt = contig.removeprefix("chr") if contig.startswith("chr") else f"chr{contig}"
    if alt in header_contigs:
        return alt
    return None


def match_contig(
    contig: str,
    header_contigs: frozenset[str],
    aliases: Mapping[str, str],
) -> str | None:
    if not header_contigs:
        return contig
    direct = _match_raw_contig(contig, header_contigs)
    if direct is not None:
        return direct
    alias_val = aliases.get(contig)
    if alias_val is not None:
        via_alias = _match_raw_contig(alias_val, header_contigs)
        if via_alias is not None:
            return via_alias
    # External constraint: EVA returns {RefSeq: seq_name} (e.g. {"NC_003283.11": "V"}).
    for alias_key, mapped_name in sorted(aliases.items()):
        if _match_raw_contig(contig, frozenset({mapped_name})) is not None:
            via_key = _match_raw_contig(alias_key, header_contigs)
            if via_key is not None:
                return via_key
    return None


_PATCH_SUFFIX_RE = re.compile(r"\.p[0-9]+$", re.IGNORECASE)


def assembly_key(name: str) -> str:
    """Comparable assembly-name key: patch suffix dropped, UCSC alias mapped (``hg38`` → grch38)."""
    key = _PATCH_SUFFIX_RE.sub("", name.strip()).casefold()
    return ASSEMBLY_NAME_ALIASES.get(key, key)


_PAPER_BUILD = re.compile(
    r"\b(?:GC[AF]_[0-9]{9}\.[0-9]+|GRC[a-z][0-9]+(?:\.p[0-9]+)?|hg[0-9]+|"
    r"hs37d5|b37|(?:T2T-)?CHM13(?:v[0-9.]+[0-9])?|WBcel[0-9]+)\b",
    re.IGNORECASE,
)


def paper_builds(text: str) -> frozenset[str]:
    """Recognizable build names can disprove a proposed association, never supply one."""
    return frozenset(assembly_key(m.group()) for m in _PAPER_BUILD.finditer(text))


def matches_assembly_index(
    accession: str, records: tuple["AssemblyReportRecord", ...], data: bytes
) -> bool:
    """Require a unique versioned name and the same length for every sequence on both sides."""
    if not is_accession(accession) or not records:
        return False
    namespace = r"[A-Z]{2}_[A-Z]*" if accession.startswith("GCF_") else r"[A-Z]+"
    sequence = re.compile(namespace + r"[0-9]+\.[1-9][0-9]*")
    expected: dict[str, int] = {}
    for record in records:
        name = record.refseq_accession if accession.startswith("GCF_") else record.genbank_accession
        if (
            not name
            or not sequence.fullmatch(name)
            or record.sequence_length is None
            or name in expected
        ):
            return False
        expected[name] = record.sequence_length

    for line in data.splitlines():
        fields = line.split()
        if len(fields) < 2 or not fields[1].isdigit() or int(fields[1]) < 1:
            raise ValueError("Invalid FASTA index row")
        if expected.pop(fields[0].decode("utf-8"), None) != int(fields[1]):
            return False
    return not expected
