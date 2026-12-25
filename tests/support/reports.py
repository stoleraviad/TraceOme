"""Minimal findings and sections for handoff tests."""

from tests.support.execution import execution_summary

from traceome.domain.contracts import canonical_json_digest, sha256_bytes
from traceome.domain.events import ArtifactReference, EventPointer
from traceome.domain.observations import InvestigationFindings
from traceome.domain.provenance import AgentNote
from traceome.domain.publication import PublicationPath, ReportBoundary, ReportEvent
from traceome.domain.report import ReportSections, ReportThresholds, RunMetadata

_RUN = "11111111-1111-4111-8111-111111111111"


def artifact_ref(journey_id: str = _RUN, source_event_id: str = _RUN) -> ArtifactReference:
    data = b"{}"
    return ArtifactReference(
        artifact_id=f"sha256:{sha256_bytes(data)}",
        byte_count=len(data),
        journey_id=journey_id,
        media_type="application/json",
        source_event_id=source_event_id,
    )


def summary_note(text: str = "Observed the targets.") -> AgentNote:
    """The investigation agent's summary, as its tagged note (ADR 0007)."""
    return AgentNote(role="investigation_agent", text=text, run_event_id=_RUN)


def minimal_findings(summary: str = "Observed the targets.") -> InvestigationFindings:
    return InvestigationFindings(table_artifact_ref=artifact_ref(), summary=summary_note(summary))


def minimal_sections(
    *, run_id: str = _RUN, target_list_id: str = _RUN, reference_genome: str = "GRCh38.p14"
) -> ReportSections:
    return ReportSections(
        execution_provenance=execution_summary(),
        run_metadata=RunMetadata(
            run_id=run_id,
            sample_id="NA12878",
            research_question="Inspect the recorded items.",
            reference_genome=reference_genome,
            assembly_label=reference_genome,
            target_list_id=target_list_id,
            investigation_basis_digest="a" * 64,
        ),
        thresholds=ReportThresholds(
            minimum_depth=10,
            minimum_genotype_quality=20,
            default_minimum_depth=10,
            default_minimum_genotype_quality=20,
            amended=False,
        ),
        table_artifact_ref=artifact_ref(),
        entries_digest=canonical_json_digest([]),
        entry_count=0,
        journey_log_count=0,
        journey_log_digest=canonical_json_digest([]),
    )


def facts_only_publication() -> PublicationPath:
    def event(seq: int, kind: str) -> ReportEvent:
        return ReportEvent(
            seq=seq,
            occurred_at="2026-01-01T00:00:00.000000Z",
            event=EventPointer(
                source_event_id=f"00000000-0000-4000-8000-{seq:012d}",
                event_type=kind,
                content_digest=canonical_json_digest({"seq": seq, "event_type": kind}),
            ),
        )

    return PublicationPath(
        boundary=ReportBoundary(
            appendix=event(1, "RunRequested"), frozen=event(2, "ReportBasisFrozen")
        ),
        choice=event(3, "ExplanatorySynthesisSkipped"),
        review=event(4, "ReviewRequested"),
        approval=event(5, "ReviewDecisionRecorded"),
        approved_by="Reviewer",
        note=None,
        facts=event(6, "GroundedReportPublished"),
        explanation=None,
        explanation_skipped="facts_only_requested",
    )
