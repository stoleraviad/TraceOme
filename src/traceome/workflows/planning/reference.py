"""Reference selection shared by a recorded planner decision and an operator choice."""

import re
import uuid
from dataclasses import dataclass
from typing import Self
from urllib.parse import urlparse

from traceome.domain.contracts import JsonTuple, StrictFrozenContract
from traceome.domain.events import JourneyEvent
from traceome.domain.execution import ReferenceSelection
from traceome.domain.faults import ProviderError
from traceome.domain.ports import (
    ArtifactReader,
    ArtifactStore,
    AssemblyReportRecord,
    CompanionFile,
    JourneyStore,
    ReferenceSourcePort,
)
from traceome.domain.proposal import ReferenceSelectedFact
from traceome.domain.reference import AssemblySummary, PendingReference, ReferenceChoice
from traceome.workflows.milestones import REFERENCE_SELECTED_EVENT

_FASTA_SUFFIXES = (".fna.gz", ".fna", ".fa.gz", ".fa", ".fasta.gz", ".fasta")
_NON_GENOME_URL_SEGMENTS = (
    "/assembly_structure/",
    "/assembled_chromosomes/",
    "/unplaced_scaffolds/",
    "/unlocalized_scaffolds/",
    "/alt_loci/",
)
_NON_GENOME_NAME_TOKENS = (
    "_cds_from_genomic",
    "_rna_from_genomic",
    "_rna.fna",
    "_pseudo_without_product",
)
_SINGLE_CHROM_FASTA_RE = re.compile(r"^chr[0-9a-z_]+\.(?:fna|fa|fasta)(?:\.gz)?$")


def _is_whole_genome_fasta_companion(companion: CompanionFile) -> bool:
    """Return True only when ``companion`` is a top-level whole-genome FASTA file."""
    parsed_path = urlparse(companion.url).path.lower()
    url_basename = parsed_path.rsplit("/", 1)[-1] if "/" in parsed_path else parsed_path
    filename = companion.filename.strip().lower()
    names = [n for n in (filename, url_basename) if n]
    if not names or not any(n.endswith(_FASTA_SUFFIXES) for n in names):
        return False
    if any(seg in parsed_path for seg in _NON_GENOME_URL_SEGMENTS):
        return False
    for name in names:
        if any(tok in name for tok in _NON_GENOME_NAME_TOKENS):
            return False
        if _SINGLE_CHROM_FASTA_RE.match(name):
            return False
    return True


def _companion_sort_key(companion: CompanionFile) -> int:
    return 0 if "_genomic.fna" in companion.filename.lower() else 1


class ReferenceMetadata(StrictFrozenContract):
    assembly: AssemblySummary
    sequences: JsonTuple[AssemblyReportRecord]
    companion: CompanionFile

    @classmethod
    def from_record(
        cls, event: JourneyEvent, selection: ReferenceSelection, artifacts: ArtifactReader
    ) -> Self:
        """Read the exact metadata that supports the original reference choice."""
        if len(event.artifact_references) != 1:
            raise ValueError("The selected reference has no unique metadata record")
        ref = event.artifact_references[0]
        raw = artifacts.get_bytes(ref)
        if (
            ref.source_event_id != event.event_id
            or ref.journey_id != event.journey_id
            or not ref.matches_bytes(raw)
        ):
            raise ValueError("Invalid reference metadata artifact")
        metadata = cls.model_validate_json(raw)
        if metadata.selection(selection.rationale) != selection:
            raise ValueError("The recorded metadata belongs to another reference")
        return metadata

    def selection(self, rationale: str) -> ReferenceSelection:
        return self.assembly.selection(
            reference_bases=sum(record.sequence_length or 0 for record in self.sequences),
            fasta_url=self.companion.url,
            md5=self.companion.md5,
            rationale=rationale,
        )


def fetch_reference_selection(
    choice: ReferenceChoice, references: ReferenceSourcePort, observed_asm: AssemblySummary | None
) -> tuple[ReferenceSelection, ReferenceMetadata] | str:
    """Fetch only the selected record and keep its evidence with the result."""
    if observed_asm is None or observed_asm.accession != choice.accession:
        return f"Accession {choice.accession!r} was not observed from NCBI tools."
    records = references.fetch_assembly_sequences(choice.accession)
    if not any(r.sequence_length for r in records):
        return (
            f"NCBI reports no sequence lengths for {choice.accession!r}; paid disk cannot be sized."
        )
    files = references.describe_companions(choice.accession)
    companion = min(
        (item for item in files if _is_whole_genome_fasta_companion(item)),
        key=lambda item: (_companion_sort_key(item), item.filename, item.url),
        default=None,
    )
    if companion is None:
        return f"NCBI reports no whole-genome FASTA for {choice.accession!r}."
    metadata = ReferenceMetadata(assembly=observed_asm, sequences=records, companion=companion)
    return metadata.selection(choice.rationale), metadata


@dataclass(frozen=True, slots=True)
class RecordedReference:
    """Keep the selected assembly, its evidence and its Journey identity together."""

    event: JourneyEvent
    fact: ReferenceSelectedFact
    metadata: ReferenceMetadata

    @classmethod
    def read(cls, event: JourneyEvent, artifacts: ArtifactReader) -> Self:
        fact = ReferenceSelectedFact.model_validate(event.payload)
        return cls(event, fact, ReferenceMetadata.from_record(event, fact.selection(), artifacts))

    @classmethod
    def record(
        cls,
        pending: PendingReference,
        *,
        references: ReferenceSourcePort,
        artifacts: ArtifactStore,
        journey: JourneyStore,
        rejected: tuple[str, ...],
        supersedes_event_id: str | None,
        stale_reason: str | None,
    ) -> Self:
        chosen = fetch_reference_selection(pending.choice, references, pending.observed)
        if isinstance(chosen, str):
            raise ProviderError("semantic", chosen)
        resolved, evidence = chosen
        fact = ReferenceSelectedFact.model_validate(
            {
                **resolved.model_dump(),
                "question_parts": pending.question_parts,
                "rejected_accessions": rejected,
                "supersedes_event_id": supersedes_event_id,
                "inputs_digest": pending.inputs_digest,
                "stale_reason": stale_reason,
            }
        )
        uid = str(uuid.uuid4())
        metadata = artifacts.put_bytes(
            evidence.model_dump_json().encode(),
            media_type="application/json",
            journey_id=journey.journey_id,
            source_event_id=uid,
        )
        event = journey.append(
            REFERENCE_SELECTED_EVENT,
            fact.model_dump(mode="json"),
            parent_ids=(pending.run_event_id,),
            event_id=uid,
            artifact_references=(metadata,),
        )
        return cls(event, fact, evidence)
