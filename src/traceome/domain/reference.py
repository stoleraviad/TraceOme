"""Reference facts needed to resume a planner after a metadata failure."""

from pydantic import Field, StrictInt

from traceome.domain.contracts import (
    InputsDigest,
    LlmOutputContract,
    OneLine,
    StrictFrozenContract,
    Uuid,
)
from traceome.domain.execution import ReferenceSelection
from traceome.domain.provenance import NoteText
from traceome.domain.request_scope import QuestionParts
from traceome.domain.vocab import ReferenceSourceKind


class AssemblySummary(StrictFrozenContract):
    """Summary metadata for one reference genome assembly."""

    accession: OneLine
    assembly_name: OneLine
    organism_name: OneLine
    taxon_id: StrictInt = Field(ge=1)
    assembly_level: OneLine | None = None
    refseq_category: OneLine | None = None
    release_date: OneLine | None = None
    ftp_path: OneLine | None = None
    paired_accession: OneLine | None = None
    """The paired GenBank/RefSeq accession (``GCA_`` ↔ ``GCF_``) when NCBI reports one (I3)."""
    source: ReferenceSourceKind = "ncbi_datasets"
    fallback_from: ReferenceSourceKind | None = None
    attempts: StrictInt = Field(default=1, ge=1)

    def selection(
        self, *, reference_bases: int, fasta_url: str | None, md5: str | None, rationale: str
    ) -> ReferenceSelection:
        """Combine the observed assembly with its measured size and companion, before routing."""
        return ReferenceSelection(
            accession=self.accession,
            assembly_name=self.assembly_name,
            paired_accession=self.paired_accession
            if self.paired_accession != self.accession
            else None,
            organism_name=self.organism_name,
            taxon_id=self.taxon_id,
            reference_bases=reference_bases,
            companion_fasta_url=fasta_url,
            companion_md5=md5,
            source=self.source,
            fallback_from=self.fallback_from,
            attempts=self.attempts,
            rationale=rationale,
        )


class ReferenceChoice(LlmOutputContract):
    """An exact observed assembly accession and the agent's reason for selecting it."""

    accession: OneLine = Field(
        description="Exact versioned NCBI accession from discover_assemblies or describe_assembly."
    )
    rationale: NoteText = Field(
        description="Explain the assembly choice using the observed evidence."
    )


class PendingReference(StrictFrozenContract):
    """The validated planner output held by an NCBI metadata fault until retry or amendment."""

    choice: ReferenceChoice
    question_parts: QuestionParts = ()
    observed: AssemblySummary
    run_event_id: Uuid
    inputs_digest: InputsDigest
