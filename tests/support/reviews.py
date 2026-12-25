"""Complete examples of the seven researcher decisions, including the reviewed evidence."""

from pydantic import JsonValue
from tests.support.execution import execution_parameters, selected_reference
from tests.support.reports import artifact_ref, facts_only_publication

from traceome.domain.contracts import canonical_json_digest

RUN = "11111111-1111-4111-8111-111111111111"
BASIS = "a" * 64


def gate1_subject(
    *, label: str = "rs4149056", reuse: bool = False, display: str = "$1.50"
) -> dict[str, JsonValue]:
    ref = selected_reference()
    return {
        "review_checkpoint": None,
        "plan_id": RUN,
        "scope": {
            "question": "Review the target.",
            "request_event_id": RUN,
            "named": [label],
            "unmatched": [],
            "additional": [],
            "last_selection_event_id": None,
            "readings": [],
            "cautions": [],
        },
        "reference_genome": ref.accession,
        "assembly_name": ref.assembly_name,
        "reference_source": ref.source,
        "fallback_from": None,
        "companion_fasta_url": None,
        "index_source": ref.index_source.model_dump(mode="json"),
        "parameters": execution_parameters().model_dump(mode="json"),
        "projected_work": "1x GPU fq2bam",
        "reuses_stage2_outputs": reuse,
        "reuse_source": None,
        "declined_reuse_source": None,
        "index_routes": ["build"],
        "cost_estimate": {
            "display": display,
            "total_usd_cents": 150,
            "note": "Estimate only.",
            "reuses_stage2_outputs": reuse,
        },
        "target_count": 1,
        "target_labels": [label],
        "targets": [{"label": label, "source": "researcher_hint", "hint_origin": "run_request"}],
        "proposal_revision": 1,
        "replanned": None,
    }


def gate2_subject(basis_digest: str = BASIS, *, ambiguous: bool = False) -> dict[str, JsonValue]:
    target = "t-amb" if ambiguous else "T-0001"
    status = "ambiguous_finding" if ambiguous else "conflicted"
    label = "rs4149056" if ambiguous else target
    return {
        "basis_digest": basis_digest,
        "table_event_id": RUN,
        "findings": [],
        "investigation_summary": None,
        "items": [
            {
                "target_id": target,
                "claim_id": BASIS,
                "label": label,
                "status": status,
                "verdict": "verified" if ambiguous else "conflicted",
            }
        ],
        "consultations": [],
        "earlier_questions": 0,
        "review_checkpoint": None,
        "checkpoint_event_id": None,
        "initiators": ["policy"],
        "policy_reasons": ["Review findings."],
        "flagged_count": 0,
        "flagged_targets": [],
        "historical_draft_event_id": None,
        "allele_anomaly_targets": [],
        "ambiguous_finding_targets": [target] if ambiguous else [],
        "ambiguous_finding_rows": [
            {
                "target_id": target,
                "label": label,
                "contig": "chr12",
                "position": 21178615,
                "expected_ref": "A",
                "record_alts": ["C", "G"],
                "observed_ref": "A",
                "observed_alt": "C",
                "genotype": "0/1",
                "depth": 42,
                "genotype_quality": 99,
            }
        ]
        if ambiguous
        else [],
        "no_coverage_targets": [],
        "gate2_trigger_targets": [target],
        "unverified_groups": []
        if ambiguous
        else [
            {
                "verdict": "conflicted",
                "differences": [],
                "targets": [
                    {
                        "target_id": target,
                        "label": label,
                        "stated_assembly": None,
                        "note": "allele mismatch",
                    }
                ],
            }
        ],
        "table_summary": {
            "total_targets": 1,
            "reference_genome": "GRCh38.p14",
            "status_counts": {status: 1},
            "contigs": [],
            "thresholds": {"minimum_depth": 10, "minimum_genotype_quality": 20},
            "depth_range": None,
            "gq_range": None,
        },
        "agent_rerun": True,
    }


def gate3_subject(
    basis_digest: str = BASIS, *, report_id: str = RUN, synthesis: JsonValue = None
) -> dict[str, JsonValue]:
    artifact = artifact_ref().model_dump(mode="json")
    return {
        "report_id": report_id,
        "basis_digest": basis_digest,
        "reference_genome": "GRCh38.p14",
        "items": [],
        "preferences": {
            "previous_report_id": None,
            "investigation_changed": False,
            "include_synthesis": synthesis is not None,
            "synthesis_decision_event_id": None,
            "synthesis_decided_by": None,
            "synthesis_reason": None,
            "items": [],
        },
        "boundary": facts_only_publication().boundary.model_dump(mode="json"),
        "findings": [],
        "entry_count": 0,
        "excluded_count": 0,
        "thresholds_amended": False,
        "explanatory_synthesis": synthesis,
        "synthesis_digest": canonical_json_digest(synthesis) if synthesis is not None else None,
        "synthesis_skipped_reason": "facts_only_requested" if synthesis is None else None,
        "grounded_report_markdown_artifact": {**artifact, "media_type": "text/markdown"},
        "entries_artifact": artifact,
        "journey_log_artifact": artifact,
    }


def agent_subject() -> dict[str, JsonValue]:
    return {
        "role": "paper_reader",
        "run_event_id": RUN,
        "cause": "question",
        "continue_count": 2,
        "journey_digest": [],
        "omitted_digest_lines": 0,
        "usage": {"requests": 1, "tool_calls": 1, "input_tokens": 2, "output_tokens": 3},
        "question": {
            "found_so_far": "One clue.",
            "conflict": "Two possibilities.",
            "question": "Which one?",
        },
    }


def fault_subject() -> dict[str, JsonValue]:
    return {"step": "lookup", "fault_class": "worker_failed", "detail": "Unavailable."}


def amendment_subject() -> dict[str, JsonValue]:
    return {
        "step": "amendment_validation",
        "fault_class": "rejected",
        "gate": "Gate 1",
        "detail": "Missing targets.",
        "field_errors": [
            {"field": "targets", "message": "must not be empty", "error_type": "too_short"}
        ],
    }


def execution_subject() -> dict[str, JsonValue]:
    return {
        "operation": "prepare_reference",
        "job_name": "prep",
        "job_id": "job1",
        "status": "running",
        "log_tail": "",
    }
