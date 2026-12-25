"""Pure streaming parser for NCBI 10-column ``*_assembly_report.txt`` files (ADR 0049).

Copies NCBI's exact sequence names, accessions, and lengths without filtering or
ranking; only NCBI's literal ``na`` sentinel maps to ``None``.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator

from traceome.domain.faults import ProviderError
from traceome.domain.ports import AssemblyReportRecord

ASSEMBLY_REPORT_COLUMNS = (
    "Sequence-Name",
    "Sequence-Role",
    "Assigned-Molecule",
    "Assigned-Molecule-Location/Type",
    "GenBank-Accn",
    "Relationship",
    "RefSeq-Accn",
    "Assembly-Unit",
    "Sequence-Length",
    "UCSC-style-name",
)


def _optional_name(value: str) -> str | None:
    return None if value in {"", "na"} else value


def parse_assembly_report(body: bytes) -> Iterator[AssemblyReportRecord]:
    """Yield one ``AssemblyReportRecord`` per non-comment line of an NCBI assembly report."""
    for raw in io.BytesIO(body):
        try:
            line = raw.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError as exc:
            raise ProviderError("semantic", "assembly_report_not_utf8") from exc
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != len(ASSEMBLY_REPORT_COLUMNS):
            raise ProviderError("semantic", "assembly_report_row_malformed")
        raw_len = fields[8].strip()
        if raw_len in {"", "na"}:
            length: int | None = None
        elif raw_len.isdigit() and int(raw_len) >= 1:
            length = int(raw_len)
        else:
            raise ProviderError("semantic", "assembly_report_length_invalid")
        yield AssemblyReportRecord(
            sequence_name=fields[0],
            sequence_role=fields[1],
            assigned_molecule=_optional_name(fields[2]),
            genbank_accession=_optional_name(fields[4]),
            refseq_accession=_optional_name(fields[6]),
            ucsc_name=_optional_name(fields[9]),
            sequence_length=length,
        )


def record_by_accession(body: bytes, accession: str) -> AssemblyReportRecord | None:
    """Return the first record whose GenBank or RefSeq accession equals ``accession``."""
    for record in parse_assembly_report(body):
        if accession in {record.genbank_accession, record.refseq_accession}:
            return record
    return None


def extract_ftp_directory(links_body: bytes) -> str:
    """Extract the single ``FTP_LINK`` HTTPS directory URL from an NCBI Datasets ``links`` body."""
    try:
        document = json.loads(links_body)
        links = document.get("assembly_links", [])
        directories = [
            link["resource_link"]
            for link in links
            if isinstance(link, dict) and link.get("assembly_link_type") == "FTP_LINK"
        ]
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        raise ProviderError("semantic", "ncbi_links_payload_invalid") from exc
    if len(directories) != 1 or not isinstance(directories[0], str) or not directories[0]:
        raise ProviderError("semantic", "ncbi_links_ftp_directory_missing")
    directory = directories[0].rstrip("/")
    if directory.startswith("ftp://"):
        directory = "https://" + directory.removeprefix("ftp://")
    return directory


def assembly_report_url(ftp_directory: str) -> str:
    """Build the ``*_assembly_report.txt`` URL inside ``ftp_directory``."""
    base = ftp_directory.rstrip("/")
    if base.startswith("ftp://"):
        base = "https://" + base.removeprefix("ftp://")
    folder = base.rsplit("/", 1)[-1]
    return f"{base}/{folder}_assembly_report.txt"


def parse_md5checksums(body: bytes, ftp_directory: str) -> tuple[tuple[str, str, str], ...]:
    """Parse ``md5checksums.txt`` lines into ``(filename, https_url, md5_hex)`` tuples."""
    base = ftp_directory.rstrip("/")
    if base.startswith("ftp://"):
        base = "https://" + base.removeprefix("ftp://")
    results: list[tuple[str, str, str]] = []
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProviderError("semantic", "ncbi_md5checksums_not_utf8") from exc
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        md5_hex, raw_rel = parts[0].lower(), parts[1]
        rel_path = raw_rel.removeprefix("./").removeprefix("/")
        if len(md5_hex) != 32 or not all(c in "0123456789abcdef" for c in md5_hex):
            continue
        if not rel_path or ".." in rel_path.split("/"):
            continue
        filename = rel_path.rsplit("/", 1)[-1]
        results.append((filename, f"{base}/{rel_path}", md5_hex))
    return tuple(results)
