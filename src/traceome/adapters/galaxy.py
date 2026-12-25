"""Verify prebuilt reference indexes from Galaxy Datacache."""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from collections.abc import Mapping

from traceome.adapters.http import HttpTransport
from traceome.domain.assembly_names import matches_assembly_index
from traceome.domain.contracts import sha256_bytes
from traceome.domain.faults import ProviderError
from traceome.domain.index_source import (
    GALAXY_SUFFIXES,
    GalaxyFile,
    GalaxyMiss,
    PrebuiltGalaxyManifest,
)
from traceome.domain.ports import AssemblyReportRecord

DATACACHE_HOST = "datacache.galaxyproject.org"
BRC = f"http://{DATACACHE_HOST}/brc"


def published_md5(headers: Mapping[str, str]) -> str | None:
    """Extract hex MD5 from ``x-amz-meta-md5chksum`` (base64) or a single-part ETag."""
    lower = {k.lower(): v for k, v in headers.items()}
    stated = lower.get("x-amz-meta-md5chksum")
    if stated:
        try:
            digest = base64.b64decode(stated, validate=True)
        except (binascii.Error, ValueError):
            return None
        return digest.hex() if len(digest) == 16 else None
    etag = (lower.get("etag") or "").strip('"').lower()
    if len(etag) == 32 and all(c in "0123456789abcdef" for c in etag):
        return etag
    return None


class GalaxyDatacacheAdapter:
    """Verify the catalogue, assembly index and file metadata for one reference."""

    def __init__(self, transport: HttpTransport) -> None:
        self._transport = transport

    def galaxy_manifest(
        self, accession: str, records: tuple[AssemblyReportRecord, ...]
    ) -> PrebuiltGalaxyManifest | GalaxyMiss:
        fasta = self._brc_path("fasta_indexes", accession)
        bwa = self._brc_path("bwa_mem_index", accession)
        if not fasta or not bwa:
            return "no_catalogue_match"
        fai = self.get_file(fasta + ".fai")
        try:
            if not matches_assembly_index(accession, records, fai):
                return "contig_mismatch"
        except ValueError as exc:
            raise ProviderError("semantic", "galaxy_fai_invalid") from exc
        files: list[GalaxyFile] = []
        for suffix in GALAXY_SUFFIXES:
            url = (fasta if suffix in ("", ".fai") else bwa) + suffix
            response = self._transport.head(
                url, surface="galaxy_prebuilt_index", accept_statuses=(404,)
            )
            if response.status_code == 404:
                return "missing_file"
            length = response.headers.get("content-length", "")
            if not length.isdigit() or int(length) < 1:
                raise ProviderError("semantic", "galaxy_content_length_missing")
            if suffix == ".fai" and int(length) != len(fai):
                raise ProviderError("semantic", "galaxy_fai_size_changed")
            md5 = published_md5(response.headers)
            if suffix == ".fai":
                observed_md5 = hashlib.md5(fai, usedforsecurity=False).hexdigest()
                if md5 and md5 != observed_md5:
                    raise ProviderError("semantic", "galaxy_fai_checksum_changed")
                md5 = observed_md5
            files.append(GalaxyFile(url=url, byte_count=int(length), md5=md5))
        return PrebuiltGalaxyManifest(
            accession=accession,
            fai_sha256=sha256_bytes(fai),
            files=tuple(files),
            rationale=f"Galaxy BRC matches all {len(records)} versioned contigs and lengths. All {len(files)} files are available.",
        )

    def _brc_path(self, table: str, accession: str) -> str | None:
        try:
            rows = self.get_file(f"{BRC}/config/{table}.loc").decode().splitlines()
        except UnicodeDecodeError as exc:
            raise ProviderError("semantic", "galaxy_catalogue_invalid") from exc
        paths = {
            fields[3]
            for row in rows
            if len(fields := row.split("\t")) >= 4 and fields[:2] == [accession, accession]
        }
        if len(paths) != 1:
            return None
        path = paths.pop().removeprefix("/cvmfs/brc.galaxyproject.org/")
        directory = "sam_fasta_index" if table == "fasta_indexes" else "bwa_mem_index"
        name = re.escape(accession)
        if not re.fullmatch(rf"data/genomes/{name}/{directory}/v[0-9]+/{name}/{name}\.fa", path):
            return None
        return f"{BRC}/{path}"

    def get_file(self, url: str) -> bytes:
        """Download a bounded metadata/index file from Galaxy Datacache."""
        response = self._transport.get(url, surface="galaxy_prebuilt_index")
        return response.body
