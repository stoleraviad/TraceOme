"""Normalize public identifiers before real and offline lookups."""

import re

from traceome.domain.assembly_names import ACCESSION_RE
from traceome.domain.faults import ProviderError

_RSID_RE = re.compile(r"^(?:rs)?([0-9]+)$", re.IGNORECASE)
_PMCID_RE = re.compile(r"^PMC[0-9]+$")


def validated_accession(accession: str) -> str:
    cleaned = accession.strip()
    if ACCESSION_RE.fullmatch(cleaned) is None:
        raise ProviderError("rejected", "invalid_assembly_accession", {"accession": accession})
    return cleaned


def numeric_rsid(variant_id: str) -> str:
    match = _RSID_RE.fullmatch(variant_id.strip())
    if match is None:
        raise ProviderError("rejected", "invalid_rsid_format", {"variant_id": variant_id})
    return match.group(1)


def canonical_rsid(variant_id: str) -> str:
    return f"rs{numeric_rsid(variant_id)}"


def validated_pmcid(pmcid: str) -> str:
    cleaned = pmcid.strip().upper()
    if _PMCID_RE.fullmatch(cleaned) is None:
        raise ProviderError("rejected", "invalid_pmcid_format", {"pmcid": pmcid})
    return cleaned
