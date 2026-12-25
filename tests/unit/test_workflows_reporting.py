"""Unit and offline E2E tests for Stage 4 (``workflows.reporting``) — Slice 4E."""

import asyncio
import dataclasses
import json
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import JsonValue
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.support.execution import (
    approve_proposal,
    execution_summary,
)
from tests.support.investigation import record_grouping
from tests.support.reviews import fault_subject

from traceome.domain.contracts import (
    ArtifactIdentity,
    ArtifactProof,
    canonical_json,
)
from traceome.domain.events import ArtifactReference, EventPointer
from traceome.domain.evidence import (
    CHECK_BATCH_RAN_EVENT,
    CLAIM_RECORDED_EVENT,
    CheckAnswer,
    CheckBatch,
    Claim,
    RunPlacement,
)
from traceome.domain.grounding import Cited
from traceome.domain.handoffs import (
    InvestigationOutcome,
    RunAssembly,
    RunRequest,
    StageCompleted,
    StagePausedForReview,
    StageStopped,
    TargetSite,
    VerifiedExecutionOutputs,
)
from traceome.domain.observations import (
    FindingSection,
    FlaggedTarget,
    GvcfObservationTablePayload,
    InvestigationFindings,
    InvestigationTable,
    ObservedTargetRow,
    RecordSpan,
    UnreportedTarget,
    summarize_table,
)
from traceome.domain.provenance import AgentNote
from traceome.domain.publication import FindingFilters, ReportEntryQuery
from traceome.domain.report import (
    POINTER_FIELDS,
    ExplanatorySynthesis,
    ReportSections,
    report_basis_digest,
)
from traceome.domain.review import ReviewDecision, ReviewRequest
from traceome.domain.vocab import DifferenceCode
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.workflows.evidence import claim_for
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.milestones import (
    EXECUTION_OUTPUTS_VERIFIED_EVENT,
    EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
    GROUNDED_REPORT_PUBLISHED_EVENT,
    RUN_REQUESTED_EVENT,
    MilestoneEventValidator,
    project_milestones,
)
from traceome.workflows.policies import REPORTING_POLICY
from traceome.workflows.reporting import ReportingDeps, run_reporting
from traceome.workflows.reporting.basis import (
    ReportConservationError,
    freeze_report_basis,
)
from traceome.workflows.reporting.markdown import render_grounded_report_markdown
from traceome.workflows.reporting.reader import (
    REPORT_BASIS_FROZEN_EVENT,
    SYNTHESIS_DRAFTED_EVENT,
    SYNTHESIS_SKIPPED_EVENT,
    read_reviewed_report,
)

UTC_STR = "2026-12-01T12:00:00.000000Z"


def _seed_stage1_to_3(
    tmp_path: Path,
    *,
    num_entries: int = 3,
    tamper_pointer: bool = False,
    statuses: dict[int, str] | None = None,
    flagged: dict[int, str] | None = None,
    paper_rows: tuple[int, ...] = (),
    paper_detail: str = "",
    translation_notes: dict[int, str] | None = None,
    record_alts: dict[int, list[str]] | None = None,
    dropped: tuple[str, ...] = (),
    gate2_added: tuple[str, ...] = (),
    codes: dict[int, tuple[DifferenceCode, ...]] | None = None,
    unapproved: tuple[int, ...] = (),
    findings_update: dict[str, object] | None = None,
    interior_ref_blocks: tuple[int, ...] = (),
    measurements: dict[int, tuple[int | None, int | None]] | None = None,
    table_edit: Callable[[InvestigationTable], InvestigationTable] | None = None,
) -> tuple[LocalFileStore, InvestigationOutcome]:
    store = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
    run_id = store.journey_id
    src_ev = str(uuid4())
    fq_path = tmp_path / "fq_R1.fastq"
    fq_path.write_bytes(b"@r1\nACGT\n+\nIIII\n")
    fq = inspect_fastq_input(str(fq_path))
    req = RunRequest(
        run_id=run_id,
        sample_id="NA12878",
        fastq_inputs=(fq,),
        research_question="Inspect target panel on GRCh38",
        requested_by="researcher@lab.org",
        requested_at=UTC_STR,
    )
    store.append(
        RUN_REQUESTED_EVENT,
        req.model_dump(mode="json"),
        event_id=src_ev,
    )
    engine = ReviewEngine(store)

    def paper_line(i: int) -> str:
        assembly = "GRCh37" if i in (translation_notes or {}) else "GCF_000001405.40"
        return f"We genotyped rs{100 + i} at chr1:{1000 + i} G>A in all cases on {assembly}.{paper_detail}"

    paper_ev = None
    source = "\n".join(paper_line(i) for i in paper_rows)
    if paper_rows:
        eid = str(uuid4())
        raw = store.put_bytes(
            f"<article>{source}</article>".encode(),
            media_type="application/xml",
            journey_id=run_id,
            source_event_id=eid,
        )
        text = store.put_bytes(
            source.encode(),
            media_type="text/plain",
            journey_id=run_id,
            source_event_id=eid,
        )
        paper_ev = store.append(
            "PaperTextExtracted",
            {
                "paper_index": 0,
                "pmcid": "PMC123",
                "locator": "fake://PMC123",
                "media_type": "application/xml",
                "page_count": 1,
                "char_count": len(source),
            },
            event_id=eid,
            artifact_references=(raw, text),
            parent_ids=(src_ev,),
        )

    def _cite(i: int) -> tuple[Cited, ...]:
        if paper_ev is None or i not in paper_rows:
            return ()
        line = paper_line(i)
        offset = source.index(line)
        return (
            Cited(
                value=f"rs{100 + i}",
                source_event_id=paper_ev.event_id,
                start_offset=offset,
                end_offset=offset + len(line),
                line=line,
            ),
        )

    sites = [
        TargetSite(
            label=f"rs{100 + i}",
            source="paper_discovered" if _cite(i) else "user_request",
            stated_assembly="GRCh37" if i in (translation_notes or {}) else "GCF_000001405.40",
            contig="chr1",
            position=1000 + i,
            ref="G" if i in paper_rows else None,
            alt="A" if i in paper_rows else None,
            citations=_cite(i),
        )
        for i in range(num_entries)
    ]
    drop_sites = tuple(
        TargetSite(label=label, source="user_request", stated_assembly="GCF_000001405.40")
        for label in dropped
    )
    plan, tlist = approve_proposal(store, (*sites, *drop_sites))
    receipt = plan.approval_receipt
    plan_id, plan_digest = plan.plan_id, plan.plan_digest

    ident = ArtifactIdentity(byte_count=512, crc32c="4waSgw==")
    gvcf_proof = ArtifactProof(
        identity=ident,
        location="s3://bucket/sample.g.vcf.gz",
        producer="parabricks-worker",
        expected_identity=ident,
    )
    outputs = VerifiedExecutionOutputs(
        execution_summary=execution_summary(),
        run_id=run_id,
        plan_id=plan_id,
        plan_digest=plan_digest,
        reference_genome="GCF_000001405.40",
        run_assembly=RunAssembly(accession="GCF_000001405.40", assembly_name="GRCh38.p14"),
        outputs=(gvcf_proof,),
    )
    store.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, outputs.model_dump(mode="json"))

    claims = [Claim.of(site) for site in sites]
    claims_ev = store.append(
        CLAIM_RECORDED_EVENT, {"claims": [c.model_dump(mode="json") for c in claims]}
    )
    keys = [
        (statuses or {}).get(i, "variant_present" if i % 2 == 0 else "reference_confirmed")
        for i in range(num_entries)
    ]
    keys = ["ambiguous_finding" if i in (record_alts or {}) else k for i, k in enumerate(keys)]

    def _answer(i: int, method: str) -> CheckAnswer:
        alternatives = tuple((record_alts or {}).get(i, ()))
        placed = RunPlacement(
            contig="chr1",
            position=1000 + i,
            ref="G",
            alt=None if alternatives else "A",
            record_alts=alternatives,
        )
        cid = claims[i].claim_id
        if method == "researcher_approved" and i in unapproved:
            return CheckAnswer(claim_id=cid, outcome="not_applicable")
        if method == "researcher_approved":
            return CheckAnswer(
                claim_id=cid, outcome="pass", evidence_event_id=receipt.decision_event_id
            )
        unverified = keys[i] in ("stated", "conflicted", "unresolvable")
        if method == "ref_on_run_fasta" and unverified:
            return CheckAnswer(claim_id=cid, outcome="not_applicable")
        if keys[i] == "conflicted":
            return CheckAnswer(
                claim_id=cid,
                outcome="conflict",
                differences=("rsid_differs",),
                note=f"rs{100 + i} record states T, the claim states A",
            )
        if keys[i] == "unresolvable":
            return CheckAnswer(
                claim_id=cid,
                outcome="unresolvable",
                differences=(codes or {}).get(i, ("assembly_differs",)),
                note="stated on hg19, which is not the run assembly",
            )
        if keys[i] == "stated":
            return CheckAnswer(claim_id=cid, outcome="not_applicable")
        moved = ("assembly_differs",) if i in (translation_notes or {}) else ()
        return CheckAnswer(claim_id=cid, outcome="pass", differences=moved, placement=placed)

    for method in ("researcher_approved", "assembly_on_run", "ref_on_run_fasta"):
        batch = CheckBatch(
            method=method,  # type: ignore[arg-type]
            call_id=str(uuid4()),
            answers=tuple(_answer(i, method) for i in range(num_entries)),
        )
        store.append(CHECK_BATCH_RAN_EVENT, batch.model_dump(mode="json"), event_id=batch.call_id)
    assert claims_ev is not None

    gate2_drop = str(uuid4())
    if drop_sites or gate2_added:
        # This fixture changes the selection before the first table exists.
        gate2 = ReviewRequest(
            kind="fault",
            request_id=str(uuid4()),
            stage="investigation",
            reason="Review targets before retrying.",
            basis_digest=plan_digest,
            legal_actions=("approve", "amend", "abort"),
            action_destinations={"approve": "stage", "amend": "stage", "abort": "stop"},
            consequences={"approve": "Proceed.", "amend": "Re-run.", "abort": "Stop."},
            amendable_fields=("drop_targets", "target_hints"),
            subject=fault_subject(),
        )
        gate2_ev = engine.request_review(gate2)
        drop_receipt, _ = engine.record_decision(
            gate2_ev.event_id,
            ReviewDecision(
                request_id=gate2.request_id,
                basis_digest=plan_digest,
                action="amend",
                decided_by="researcher@lab.org",
                amendments={
                    **({"drop_targets": list(dropped)} if dropped else {}),
                    **({"target_hints": list(gate2_added)} if gate2_added else {}),
                },
            ),
        )
        gate2_drop = drop_receipt.decision_event_id
    if gate2_added:
        added = [
            Claim.of(TargetSite(label=lbl, source="user_request", stated_assembly="GRCh38"))
            for lbl in gate2_added
        ]
        store.append(CLAIM_RECORDED_EVENT, {"claims": [c.model_dump(mode="json") for c in added]})
        approval = CheckBatch(
            method="researcher_approved",
            call_id=str(uuid4()),
            answers=tuple(
                CheckAnswer(claim_id=c.claim_id, outcome="pass", evidence_event_id=gate2_drop)
                for c in added
            ),
        )
        store.append(
            CHECK_BATCH_RAN_EVENT, approval.model_dump(mode="json"), event_id=approval.call_id
        )
    if drop_sites:
        gone = [Claim.of(site) for site in drop_sites]
        store.append(CLAIM_RECORDED_EVENT, {"claims": [c.model_dump(mode="json") for c in gone]})
        removal = CheckBatch(
            method="researcher_approved",
            call_id=str(uuid4()),
            answers=tuple(
                CheckAnswer(
                    claim_id=c.claim_id,
                    outcome="not_applicable",
                    evidence_event_id=gate2_drop,
                    removed="dropped_at_gate2",
                )
                for c in gone
            ),
        )
        store.append(
            CHECK_BATCH_RAN_EVENT, removal.model_dump(mode="json"), event_id=removal.call_id
        )

    rows = []
    for i, key in enumerate(keys):
        verified = key not in ("stated", "conflicted", "unresolvable")
        is_int_block = verified and i in interior_ref_blocks
        default_gq = {"low_confidence": 10, "no_coverage": 0}.get(key, 90)
        depth, quality = (measurements or {}).get(i, (30 + i, default_gq))
        variant = key in {"variant_present", "ambiguous_finding"} or (
            key != "reference_confirmed" and not is_int_block and i % 2 == 0
        )
        rows.append(
            ObservedTargetRow(
                target_id=f"T-{i + 1:04d}",
                label=f"rs{100 + i}",
                contig="chr1",
                position=1000 + i,
                expected_ref="G" if verified else sites[i].ref,
                expected_alt=("A" if verified and i not in (record_alts or {}) else None),
                differences=_answer(i, "assembly_on_run").differences,
                record_alts=tuple((record_alts or {}).get(i, ())),
                claim_id=claims[i].claim_id,
                verdict="verified" if verified else key,  # type: ignore[arg-type]
                status=key if verified else None,  # type: ignore[arg-type]
                record_kind=(
                    "reference_block" if is_int_block else ("exact_record" if verified else "none")
                ),
                allele_concordance=(
                    "ambiguous"
                    if i in (record_alts or {})
                    else "exact_match"
                    if variant and verified
                    else "not_applicable"
                ),
                observed_ref=None if is_int_block else ("G" if verified else None),
                observed_alt=(
                    "<NON_REF>"
                    if is_int_block
                    else (("A" if variant else "<NON_REF>") if verified else None)
                ),
                genotype=("0/1" if variant else "0/0") if verified else None,
                depth=depth if verified else None,
                genotype_quality=quality if verified else None,
                block_end=1050 if is_int_block else None,
                record_span=RecordSpan(start=999, end=1050, ref="G") if is_int_block else None,
                truncated_flanking_count=int(verified),
                citations=_cite(i),
                stated_assembly=sites[i].stated_assembly,
                translation_note=(translation_notes or {}).get(i),
            )
        )
    table = InvestigationTable(
        support_rule="record-v2",
        run_id=run_id,
        target_list_id=tlist.target_list_id,
        reference_genome="GCF_000001405.40",
        vcf_uri="s3://bucket/sample.g.vcf.gz",
        minimum_depth=5,
        minimum_genotype_quality=15,
        window_flank_bases=0,
        rows=tuple(rows),
    )
    reviewed_table = table
    if table_edit is not None:
        table = table_edit(table)
    table_ev_id = str(uuid4())
    table_ref = store.put_bytes(
        canonical_json(table.model_dump(mode="json")).encode("utf-8"),
        media_type="application/json",
        journey_id=store.journey_id,
        source_event_id=table_ev_id,
    )
    table_ev = store.append(
        "GvcfObservationTableBuilt",
        GvcfObservationTablePayload(
            vcf_uri=table.vcf_uri,
            source=plan_digest,
            total_targets=len(table.rows),
            reference_genome=table.reference_genome,
            target_list_id=table.target_list_id,
            summary=summarize_table(table),
            base_table_event_id=None,
            retry_decision_ids=(),
            observed_targets=len(table.rows),
            reused_rows=0,
            reclassified_rows=0,
        ).model_dump(mode="json"),
        artifact_references=(table_ref,),
        event_id=table_ev_id,
    )

    by_key: dict[str, list[str]] = {}
    for i, row in enumerate(rows):
        if i not in (flagged or {}):
            by_key.setdefault(row.key, []).append(row.target_id)
    agent_id = str(uuid4())
    findings = InvestigationFindings(
        table_artifact_ref=table_ref,
        summary=AgentNote(
            role="investigation_agent",
            text="Observed targets on GRCh38.",
            run_event_id=agent_id,
        ),
        sections=tuple(
            FindingSection(key=k, target_ids=tuple(ids))  # type: ignore[arg-type]
            for k, ids in sorted(by_key.items())
        ),
        flagged_for_review=tuple(
            FlaggedTarget(
                target_id=f"T-{i + 1:04d}",
                note=AgentNote(role="investigation_agent", text=reason, run_event_id=agent_id),
            )
            for i, reason in sorted((flagged or {}).items())
        ),
        unreported=tuple(
            UnreportedTarget(
                label=site.label,
                claim_id=Claim.of(site).claim_id,
                reason="dropped_at_gate2",
                decision_event_id=gate2_drop,
            )
            for site in drop_sites
        ),
    )
    if findings_update:
        findings = findings.model_copy(update=findings_update)
    outcome = record_grouping(store, reviewed_table, table_ev, findings)
    if tamper_pointer:
        ptr = EventPointer(
            source_event_id=str(uuid4()),
            event_type="GvcfObservationTableBuilt",
            content_digest="0" * 64,
        )
        outcome = outcome.validated_copy(
            update={"evidence_pointers": (ptr, *outcome.evidence_pointers[1:])}
        )
    return store, outcome


@pytest.mark.parametrize(
    ("status", "depth", "quality"),
    [("variant_present", None, 0), ("reference_confirmed", 40, 80), ("low_confidence", 90, 90)],
)
def test_impossible_observations_are_refused_before_report_review(
    tmp_path: Path, status: str, depth: int | None, quality: int
) -> None:
    def wrong(table: InvestigationTable) -> InvestigationTable:
        row = table.rows[0].validated_copy(
            update={"status": status, "depth": depth, "genotype_quality": quality}
        )
        return table.validated_copy(update={"rows": (row,)})

    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=1, table_edit=wrong)
    from traceome.workflows.evidence import ObservationSourceError, read_observations

    with pytest.raises(ObservationSourceError, match="status"):
        read_observations(outcome.findings.table_artifact_ref, store, store.events())
    stopped = asyncio.run(
        run_reporting(outcome, store, ReportingDeps(artifacts=store, include_synthesis=False))
    )
    assert isinstance(stopped, StageStopped)


def test_reporting_deps_has_zero_external_network_ports() -> None:
    """Q8 architectural guardrail: Stage 4 ReportingDeps holds zero cloud or bio ports."""
    field_names = {f.name for f in dataclasses.fields(ReportingDeps)}
    assert field_names == {
        "artifacts",
        "model",
        "include_synthesis",
        "policy",
        "investigation_defaults",
    }


def test_report_records_the_baseline_used_for_this_investigation(tmp_path: Path) -> None:
    from traceome.workflows.policies import InvestigationPolicy

    store, outcome = _seed_stage1_to_3(tmp_path)
    deps = ReportingDeps(
        artifacts=store,
        include_synthesis=False,
        investigation_defaults=InvestigationPolicy(minimum_depth=5, minimum_genotype_quality=15),
    )
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert paused.review_request.subject["thresholds_amended"] is False


@pytest.mark.parametrize("damage", ["digest", pytest.param("missing", marks=pytest.mark.tail)])
def test_invalid_frozen_basis_stops_on_restart(tmp_path: Path, damage: str) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path)
    events = store.events()
    prepared = freeze_report_basis(
        outcome, project_milestones(events), InvestigationHistory.read(events, store)
    )
    payload = prepared.basis.model_dump(mode="json")
    if damage == "digest":
        payload["basis_digest"] = "f" * 64
    else:
        del payload["sections"]
    frozen = store.append(REPORT_BASIS_FROZEN_EVENT, payload, parent_ids=(events[-1].event_id,))

    result = asyncio.run(run_reporting(outcome, store, ReportingDeps(artifacts=store)))
    assert isinstance(result, StageStopped)
    assert result.fault.step == "verify_draft"
    assert result.fault.fault_class == "invariant"
    assert store.head() == frozen


def test_freeze_reads_one_table_snapshot_and_approval_verifies_it_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path)
    deps = ReportingDeps(artifacts=store, include_synthesis=False)
    get_bytes = store.get_bytes
    table = outcome.findings.table_artifact_ref
    reads: list[ArtifactReference] = []

    def read(reference: ArtifactReference) -> bytes:
        if reference == table:
            reads.append(reference)
        return get_bytes(reference)

    monkeypatch.setattr(store, "get_bytes", read)
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert reads == [table]
    (pending,) = project_milestones(store.events()).reviews.pending_for_stage("reporting")
    ReviewEngine(store).record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="approve",
            decided_by="Demo reviewer",
        ),
    )
    completed = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(completed, StageCompleted)
    assert reads == [table, table]
    assert completed.handoff.grounded_report.basis_digest == pending.request.basis_digest


@pytest.mark.parametrize("file_number", [1, 2, 3])
def test_freeze_refuses_a_misdirected_artifact_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_number: int
) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path)
    put = store.put_bytes
    count = 0

    def misdirect(
        content: bytes, *, media_type: str, journey_id: str, source_event_id: str
    ) -> ArtifactReference:
        nonlocal count
        count += 1
        return put(
            content + b" " if count == file_number else content,
            media_type=media_type,
            journey_id=journey_id,
            source_event_id=source_event_id,
        )

    monkeypatch.setattr(store, "put_bytes", misdirect)
    stage = asyncio.run(
        run_reporting(outcome, store, ReportingDeps(artifacts=store, include_synthesis=False))
    )
    assert isinstance(stage, StageStopped)
    assert stage.fault.fault_class == "invariant"
    assert not any(e.event_type == REPORT_BASIS_FROZEN_EVENT for e in store.events())


def test_freeze_report_basis_deterministic_and_fails_closed_on_unresolved_pointer(
    tmp_path: Path,
) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=2, tamper_pointer=False)
    milestones = project_milestones(store.events())
    p1 = freeze_report_basis(outcome, milestones, InvestigationHistory.read(store.events(), store))
    p2 = freeze_report_basis(outcome, milestones, InvestigationHistory.read(store.events(), store))
    assert p1 == p2
    assert p1.basis.investigation_basis_digest == outcome.basis_digest
    assert p1.basis.sections.thresholds.amended is True
    md = render_grounded_report_markdown(p1.basis, entries=p1.all_entries)
    assert "T-0001" in md and "T-0002" in md
    assert "G>A" in md and "exact_match" in md
    assert "Amended Thresholds Notice" in md
    assert "DP >= 5, GQ >= 15" in md

    bad_store, bad_outcome = _seed_stage1_to_3(tmp_path / "tampered", tamper_pointer=True)
    res = asyncio.run(
        run_reporting(
            bad_outcome,
            bad_store,
            ReportingDeps(artifacts=bad_store, include_synthesis=False),
        )
    )
    assert isinstance(res, StageStopped)
    assert res.fault.fault_class == "invariant"
    assert res.fault.invariant_id == "ADR-0005"


@pytest.mark.parametrize(
    "tamper", ["missing", "wrong_parent", "boolean_count", "zero_for_false", "changed_basis"]
)
def test_clean_outcome_requires_its_exact_gate2_skip(tmp_path: Path, tamper: str) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=1)
    events = list(store.events())
    (skip,) = (e for e in events if e.event_type == "Gate2NotRequired")
    if tamper == "missing":
        events.remove(skip)
    elif tamper == "wrong_parent":
        events[events.index(skip)] = skip.validated_copy(update={"parent_ids": ()})
    else:
        data = dict(skip.payload)
        if tamper == "boolean_count":
            data["total_targets"] = True
        elif tamper == "zero_for_false":
            data["require_gate2"] = 0
        else:
            data["basis_digest"] = "0" * 64
        events[events.index(skip)] = skip.validated_copy(update={"payload": data})
    with pytest.raises(ValueError, match="Investigation approval or evidence"):
        freeze_report_basis(
            outcome, project_milestones(events), InvestigationHistory.read(events, store)
        )


def _packet(messages: list[ModelMessage]) -> dict[str, list[dict[str, JsonValue]]]:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                content = getattr(part, "content", None)
                if isinstance(content, str) and content.startswith(
                    "Select highlights from this report packet"
                ):
                    return json.loads(content.split(":\n", 1)[1])
    raise AssertionError("explainer packet not found")


def _explanation(packet: dict[str, list[dict[str, JsonValue]]]) -> dict[str, JsonValue]:
    choices = [*packet["exceptions"][:2], *packet["findings"][:3]]
    return {"highlights": [entry["reference"] for entry in choices]}


def test_writer_selects_frozen_values_and_retries_a_cross_item_reference(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=4, statuses={1: "low_confidence"})
    choices = iter(
        [["GQ 6–99."], ["{T-0001.observation}"], ["{all.depth.range}", "{T-0002.observation}"]]
    )
    attempts: list[list[str]] = []

    def write(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        assert _packet(messages)["exceptions"][0]["reference"] == "{T-0002.observation}"
        attempts.append(next(choices))
        return ModelResponse(parts=[ToolCallPart("final_result", {"highlights": attempts[-1]})])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(write))
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert len(attempts) == 3
    total, note = paused.review_request.agent_notes
    assert total.text == "DP 30–33 for all items"
    assert note.text.startswith("T-0002 · Low confidence")
    assert "DP 31 (>= 5)" in note.text and "GQ 10 (< 15)" in note.text
    assert [v.path for v in note.references] == ["T-0002.observation"]
    pending = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    ReviewEngine(store).record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    completed = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(completed, StageCompleted)
    published = completed.handoff.explanatory_synthesis
    assert published is not None
    assert published.narrative == f"• {total.text}\n• {note.text}"
    assert published.references == total.references + note.references


def test_writer_cannot_deny_a_record_in_an_exception_note(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path, num_entries=2, statuses={1: "no_coverage"}, interior_ref_blocks=(1,)
    )
    attempts: list[str] = []

    def write(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        (row,) = _packet(messages)["exceptions"]
        assert row["record_kind"] == "reference_block"
        choices = ["No covering record.", "{finding.record_missing}", str(row["reference"])]
        attempts.append(choices[len(attempts)])
        return ModelResponse(parts=[ToolCallPart("final_result", {"highlights": [attempts[-1]]})])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(write))
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert len(attempts) == 3
    synthesis = ExplanatorySynthesis.model_validate(
        paused.review_request.subject["explanatory_synthesis"]
    )
    assert "No covering record" not in synthesis.narrative
    assert "No usable call" in synthesis.narrative
    assert "no_coverage" not in synthesis.narrative
    assert (
        "A reference block covers this position. No callable support was recorded."
        in synthesis.narrative
    )
    assert [ref.path for ref in synthesis.references] == ["T-0002.observation"]
    assert len(paused.review_request.agent_notes) == 1


def test_same_writer_template_follows_the_approved_selection_only(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=3, flagged={2: "Check this item."})

    def explain(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        args = {"highlights": ["{all.depth.range}", "{all.count}", "{flagged.count}"]}
        return ModelResponse(parts=[ToolCallPart("final_result", args)])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(explain))
    first = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(first, StagePausedForReview)
    pending = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    ReviewEngine(store).record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={"excluded_target_ids": ["T-0003"]},
        ),
    )
    second = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(second, StagePausedForReview)
    assert [n.text for n in first.review_request.agent_notes] == [
        "DP 30–32 for all items",
        "Included items · 3",
        "Items flagged for review · 1",
    ]
    assert [n.text for n in second.review_request.agent_notes] == [
        "DP 30–31 for all items",
        "Included items · 2",
        "Items flagged for review · 0",
    ]
    assert first.review_request.basis_digest != second.review_request.basis_digest


def test_writer_ranges_distinguish_recorded_zero_from_an_unmeasured_row(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path,
        statuses={0: "no_coverage", 2: "unresolvable"},
        measurements={0: (0, 0)},
        interior_ref_blocks=(0,),
    )
    expected = ["DP 0–31 (2 of 3 rows)", "GQ 0–90 (2 of 3 rows)"]

    def explain(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        paths = ["{all.depth.range}", "{all.genotype_quality.range}"]
        totals = _packet(messages)["totals"]
        for path, text in zip(paths, expected, strict=True):
            assert {"reference": path, "statement": text} in totals
        return ModelResponse(parts=[ToolCallPart("final_result", {"highlights": paths})])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(explain))
    draft = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(draft, StagePausedForReview)
    assert [n.text for n in draft.review_request.agent_notes] == expected
    events = store.events()
    checked = read_reviewed_report(
        project_milestones(events), InvestigationHistory.read(events, store)
    )
    assert checked.request_event_id == events[-1].event_id


def test_report_counts_use_rows_beyond_the_writer_window(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path, num_entries=26, statuses=dict.fromkeys(range(26), "low_confidence")
    )

    def explain(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        packet = _packet(messages)
        assert len(packet["exceptions"]) == 25
        args = {"highlights": ["{all.count}", "{all.depth.range}"]}
        return ModelResponse(parts=[ToolCallPart("final_result", args)])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(explain))
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    draft = ExplanatorySynthesis.model_validate(
        paused.review_request.subject["explanatory_synthesis"]
    )
    assert draft.coverage and draft.coverage.summary.omitted_count == 1
    assert draft.narrative.splitlines() == ["• Included items · 26", "• DP 30–55 for all items"]


def test_writer_sees_all_groups_and_retries_interpretations_and_unsupplied_items(
    tmp_path: Path,
) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path,
        num_entries=12,
        statuses={
            3: "no_coverage",
            7: "low_confidence",
            9: "unresolvable",
            10: "unresolvable",
            11: "unresolvable",
        },
        codes={11: ("merge_cycle",)},
    )
    turns: list[int] = []

    def explainer_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        packet = _packet(messages)
        facts = {g["section"]: g["facts"] for g in packet["groups"]}
        assert facts["unresolvable: assembly_differs"] == "2 rows"
        assert facts["unresolvable: merge_cycle"] == "1 row"
        turns.append(len(packet["groups"]))
        if len(turns) == 1:
            args = {"highlights": ["{T-0001.observation}"]}
        elif len(turns) == 2:
            args = {"highlights": ["Classified as likely_pathogenic VUS."]}
        else:
            refs = [
                g["reference"]
                for g in packet["groups"]
                if str(g["section"]).startswith(("variant_present", "unresolvable"))
            ]
            args = {"highlights": [*refs, "{T-0004.observation}", "{T-0008.observation}"]}
        return ModelResponse(parts=[ToolCallPart("final_result", args, tool_call_id=str(turns))])

    deps = ReportingDeps(
        artifacts=store, model=FunctionModel(explainer_model), include_synthesis=True
    )
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert turns == [6, 6, 6]
    synthesis = paused.review_request.subject["explanatory_synthesis"]
    assert isinstance(synthesis, dict)
    narrative = str(synthesis["narrative"])
    assert "Variant present · 5 rows · file GT 0/1 ×5 · DP 30–38 · GQ 90" in narrative
    assert "Unresolvable: assembly differs · 2 rows" in narrative
    assert "Unresolvable: merge cycle · 1 row" in narrative
    assert "T-0004 · No usable call" in narrative
    assert "T-0008 · Low confidence" in narrative
    assert "T-0001" not in narrative and "likely_pathogenic" not in narrative
    notes = paused.review_request.agent_notes
    assert {n.role for n in notes} == {"report_explainer"}
    assert len({n.run_event_id for n in notes}) == 1
    assert len(notes) == 5
    assert all(n.text == n.references[0].value for n in notes)
    assert "An exact record covers this position. No callable support was recorded." in narrative

    engine = ReviewEngine(store)
    pending = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    engine.record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    completed = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(completed, StageCompleted)
    assert completed.handoff.explanatory_synthesis is not None
    assert (
        completed.handoff.explanatory_synthesis.disclaimer == REPORTING_POLICY.mandatory_disclaimer
    )
    event_types = [ev.event_type for ev in store.events()]
    for expected in (
        REPORT_BASIS_FROZEN_EVENT,
        SYNTHESIS_DRAFTED_EVENT,
        GROUNDED_REPORT_PUBLISHED_EVENT,
        EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT,
    ):
        assert expected in event_types


@pytest.mark.parametrize(
    "text",
    ["This row is homozygous alternate 1/1.", "The whole profile agrees.", "No markers exist."],
)
def test_writer_cannot_add_prose_or_change_the_frozen_table(tmp_path: Path, text: str) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=4, statuses={3: "low_confidence"})
    frozen = freeze_report_basis(
        outcome,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )

    def model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        args = {
            "highlights": ["{T-0004.observation}"],
            "exceptions": [{"target_id": "T-0004", "note": text}],
        }
        return ModelResponse(parts=[ToolCallPart("final_result", args, tool_call_id="m")])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(model))
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert paused.review_request.subject["explanatory_synthesis"] is None
    assert not paused.review_request.agent_notes
    basis_ev = [ev for ev in store.events() if ev.event_type == REPORT_BASIS_FROZEN_EVENT][-1]
    sections = basis_ev.payload["sections"]
    assert isinstance(sections, dict)
    assert sections["entries"] == [e.model_dump(mode="json") for e in frozen.all_entries]


def test_reporting_gate3_amend_excludes_ambiguous_fact_and_facts_only_fallback_no_leak(
    tmp_path: Path,
) -> None:
    """A failed writer leaves the checked comparison and exclusion in the approved facts."""
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=2)

    def good_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart("final_result", _explanation(_packet(messages)), tool_call_id="g")]
        )

    paused1 = asyncio.run(
        run_reporting(
            outcome,
            store,
            ReportingDeps(artifacts=store, model=FunctionModel(good_model), include_synthesis=True),
        )
    )
    assert isinstance(paused1, StagePausedForReview)
    assert paused1.review_request.subject["explanatory_synthesis"] is not None
    basis_before = paused1.review_request.basis_digest

    engine = ReviewEngine(store)
    pending1 = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    engine.record_decision(
        pending1.request_event_id,
        ReviewDecision(
            request_id=pending1.request.request_id,
            basis_digest=pending1.request.basis_digest,
            action="amend",
            decided_by="researcher@lab.org",
            amendments={
                "excluded_target_ids": ["T-0002"],
                "comparison": {
                    "question": "Which included targets have the highest depth?",
                    "target_ids": "all",
                    "left": {"test": "highest_depth"},
                    "operation": "only",
                },
            },
            reason="Drop ambiguous site T-0002 from published table",
        ),
    )

    def always_clinical_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        args = {"highlights": ["Diagnosed clinically."]}
        return ModelResponse(parts=[ToolCallPart("final_result", args, tool_call_id="bad")])

    paused2 = asyncio.run(
        run_reporting(
            outcome,
            store,
            ReportingDeps(
                artifacts=store,
                model=FunctionModel(always_clinical_model),
                include_synthesis=True,
            ),
        )
    )
    assert isinstance(paused2, StagePausedForReview)
    assert paused2.review_request.basis_digest != basis_before
    assert paused2.review_request.subject["entry_count"] == 1
    assert paused2.review_request.subject["excluded_count"] == 1
    assert paused2.review_request.subject["explanatory_synthesis"] is None
    assert paused2.review_request.subject["synthesis_skipped_reason"] is not None
    assert any(ev.event_type == SYNTHESIS_SKIPPED_EVENT for ev in store.events())

    pending2 = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    engine.record_decision(
        pending2.request_event_id,
        ReviewDecision(
            request_id=pending2.request.request_id,
            basis_digest=pending2.request.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    completed = asyncio.run(
        run_reporting(
            outcome,
            store,
            ReportingDeps(artifacts=store, include_synthesis=False),
        )
    )
    assert isinstance(completed, StageCompleted)
    assert completed.handoff.explanatory_synthesis is None
    assert not any(ev.event_type == EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT for ev in store.events())
    facts = completed.handoff.grounded_report
    assert project_milestones(store.events()).published_report == facts
    addition = ExplanatorySynthesis(
        report_id=facts.report_id,
        basis_digest=facts.basis_digest,
        narrative="This was never approved.",
        disclaimer="Test explanation.",
    )
    with pytest.raises(ValueError, match="did not approve this explanation"):
        store.append(EXPLANATORY_SYNTHESIS_PUBLISHED_EVENT, addition.model_dump(mode="json"))
    published = completed.handoff.grounded_report.sections
    assert published.entry_count == 1
    comparison = published.comparison
    assert comparison and comparison.result and comparison.result.matches == ("T-0001",)
    assert comparison.result.possible_counts == (1,) and comparison.result.verdict is None
    events = store.events()
    reopened = read_reviewed_report(
        project_milestones(events), InvestigationHistory.read(events, store)
    )
    assert reopened.prepared.basis.sections.comparison == comparison
    assert [ex.target_id for ex in published.excluded_targets] == ["T-0002"]


def test_gate3_typed_amendment_derives_fields_and_routes_invalid_values_to_validation(
    tmp_path: Path,
) -> None:
    from traceome.workflows.amendments import Gate3Amendment
    from traceome.workflows.reporting.stage import REPORTING_AMENDABLE_FIELDS

    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=2)
    deps = ReportingDeps(artifacts=store, include_synthesis=False)
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert paused.review_request.amendable_fields == tuple(Gate3Amendment.model_fields)
    assert REPORTING_AMENDABLE_FIELDS == (
        "excluded_target_ids",
        "restore_target_ids",
        "include_synthesis",
        "comparison",
    )

    engine = ReviewEngine(store)

    def amend(amendments: dict[str, JsonValue], reason: str | None = None) -> None:
        pending = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
        engine.record_decision(
            pending.request_event_id,
            ReviewDecision(
                request_id=pending.request.request_id,
                basis_digest=pending.request.basis_digest,
                action="amend",
                decided_by="researcher@lab.org",
                amendments=amendments,
                reason=reason,
            ),
        )

    amend({"excluded_target_ids": [7], "include_synthesis": "no"})
    invalid = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(invalid, StagePausedForReview)
    req = invalid.review_request
    assert req.subject["step"] == "amendment_validation"
    assert req.legal_actions == ("amend", "abort")
    assert req.amendable_fields == REPORTING_AMENDABLE_FIELDS
    assert {e["field"] for e in req.subject["field_errors"]} == {  # type: ignore[union-attr,index]
        "excluded_target_ids.0",
        "include_synthesis",
    }
    assert not any(ev.event_type == "ReportBasisFrozen" for ev in store.events()[-2:])

    amend({"excluded_target_ids": ["T-9999"]})
    unknown = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(unknown, StagePausedForReview)
    assert "unknown selector(s) T-9999; the review showed: T-0001, T-0002" in (
        unknown.review_request.reason
    )

    amend({"excluded_target_ids": "T-0002"}, reason="Ambiguous site.")
    rebuilt = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(rebuilt, StagePausedForReview)
    assert rebuilt.review_request.subject["excluded_count"] == 1
    assert rebuilt.review_request.subject["entry_count"] == 1


def test_i4_one_fixed_neutral_claim_per_status_copied_verbatim_with_guardrail_backstop(
    tmp_path: Path,
) -> None:
    from traceome.domain.provenance import find_clinical_verdict_violation
    from traceome.domain.vocab import ROW_KEYS
    from traceome.workflows.evidence import CLAIM_SENTENCES

    assert set(CLAIM_SENTENCES) == ROW_KEYS
    assert all(find_clinical_verdict_violation(text) is None for text in CLAIM_SENTENCES.values())
    assert claim_for("ambiguous_finding") == CLAIM_SENTENCES["ambiguous_finding"]
    assert "no reads" not in claim_for("no_coverage").lower()

    store, outcome = _seed_stage1_to_3(
        tmp_path, num_entries=4, statuses={2: "no_coverage", 3: "conflicted"}
    )
    prepared = freeze_report_basis(
        outcome,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )
    for entry in prepared.all_entries:
        assert entry.claim == CLAIM_SENTENCES[entry.status]
    md = render_grounded_report_markdown(prepared.basis, entries=prepared.all_entries)
    for status in ("variant_present", "reference_confirmed", "no_coverage", "conflicted"):
        assert CLAIM_SENTENCES[status] in md


def test_rp1_key_decision_flow_and_full_log_appendix_link_event_ids_with_pointers_only(
    tmp_path: Path,
) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=2)
    deps = ReportingDeps(artifacts=store, include_synthesis=False)
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    frozen = [ev for ev in store.events() if ev.event_type == REPORT_BASIS_FROZEN_EVENT][-1]
    sections = frozen.payload["sections"]
    assert isinstance(sections, dict)
    flow = sections["key_decision_flow"]
    assert isinstance(flow, list)
    titles = [str(line["title"]) for line in flow if isinstance(line, dict)]
    assert titles[0] == "You asked: Inspect target panel on GRCh38"
    assert (
        any(title.startswith("Gate 1: Approve plan") for title in titles)
        and "You chose approve at Gate 1" in titles
    )
    event_ids = {ev.event_id for ev in store.events()}
    assert all(isinstance(x, dict) and x["event_id"] in event_ids for x in flow)

    md_ref = frozen.artifact_references[-1]
    md = store.get_bytes(md_ref).decode("utf-8")
    assert "## Key Decision Flow" in md
    assert "Inspect target panel on GRCh38" in md
    assert "A missing or unusable call leaves the sample result unknown." in md
    assert f"The appendix ends at event {sections['journey_log_count']}" in md
    assert (
        md.index("## Question and observations")
        < md.index("## Supporting evidence")
        < md.index("## Key Decision Flow")
    )
    run_ev = next(ev for ev in store.events() if ev.event_type == RUN_REQUESTED_EVENT)
    assert (
        f"1. [request] You asked: Inspect target panel on GRCh38 — Sample NA12878 (`{run_ev.event_id}`)"
        in md
    )
    assert "## Appendix: Full Journey Log" in md
    for ev in store.events()[: len(store.events()) - 2]:
        if ev.event_type != REPORT_BASIS_FROZEN_EVENT:
            assert f"`{ev.event_id}`" in md
    assert "researcher@lab.org" not in md
    log_ref = frozen.artifact_references[1]
    log = json.loads(store.get_bytes(log_ref))
    assert len(log) == sections["journey_log_count"]
    assert paused.review_request.subject["journey_log_artifact"] == log_ref.model_dump(mode="json")


@pytest.mark.parametrize(
    "tamper",
    [
        "missing_text",
        "changed_length",
        "changed_words",
        "wrong_source",
        "mixed_sources",
        "bad_bytes",
    ],
)
def test_a_paper_label_alone_cannot_substantiate_a_report_quote(
    tmp_path: Path, tamper: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=2, paper_rows=(0, 1))
    events = list(store.events())
    event = next(e for e in events if e.event_type == "PaperTextExtracted")
    raw, text = event.artifact_references
    data = dict(event.payload)
    refs = (raw, text)
    if tamper == "missing_text":
        refs = (raw,)
    elif tamper == "changed_length":
        data["char_count"] = 2
    elif tamper == "wrong_source":
        refs = (raw, text.validated_copy(update={"source_event_id": str(uuid4())}))
    elif tamper == "mixed_sources":
        data["inspection"] = events[0].event_id
    else:
        get_bytes = store.get_bytes
        changed = get_bytes(text).replace(b"rs101", b"rs111")
        if tamper == "bad_bytes":
            monkeypatch.setattr(
                store, "get_bytes", lambda ref: changed if ref == text else get_bytes(ref)
            )
        else:
            replacement = store.put_bytes(
                changed,
                media_type=text.media_type,
                journey_id=event.journey_id,
                source_event_id=event.event_id,
            )
            refs = (raw, replacement)
    events[events.index(event)] = event.validated_copy(
        update={"payload": data, "artifact_references": refs}
    )
    with pytest.raises(ValueError, match=r"paper|citation|quote"):
        freeze_report_basis(
            outcome, project_milestones(events), InvestigationHistory.read(events, store)
        )


def test_fresh_freeze_refuses_a_real_paper_excerpt_with_ambiguous_assembly(tmp_path: Path) -> None:
    _, outcome = _seed_stage1_to_3(
        tmp_path, paper_rows=(0,), paper_detail=" Other coordinates on GRCh37."
    )
    fresh = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
    events = fresh.events()
    with pytest.raises(ValueError, match="Cannot verify a paper quote") as refusal:
        freeze_report_basis(
            outcome, project_milestones(events), InvestigationHistory.read(events, fresh)
        )
    assert "Several builds" in str(refusal.value.__cause__)


def test_find_source_lines_and_measurements_in_the_reviewed_selection(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path,
        paper_rows=(0, 1),
        statuses={0: "no_coverage", 1: "no_coverage"},
        interior_ref_blocks=(0, 1),
        measurements={0: (0, 0), 1: (5, 0)},
    )
    draft = asyncio.run(
        run_reporting(outcome, store, ReportingDeps(artifacts=store, include_synthesis=False))
    )
    assert isinstance(draft, StagePausedForReview)
    events = store.events()
    report = read_reviewed_report(
        project_milestones(events), InvestigationHistory.read(events, store)
    )

    def find(text: str, filters: FindingFilters | None = None) -> list[str]:
        query = ReportEntryQuery(
            anchor_id=report.request_event_id, search=text, filters=filters or FindingFilters()
        )
        return [r.target_id for r in report.entry_page(query, mode="demo").entries]

    assert find("GENOTYPED  rs101") == ["T-0002"]
    assert find("0/0") == ["T-0001", "T-0002"]
    assert find("in all cases", FindingFilters(depth="below_limit")) == ["T-0001"]
    assert find("", FindingFilters(quality="below_limit", depth="meets_limit")) == ["T-0002"]
    assert find("", FindingFilters(quality="not_recorded")) == []


def test_rp2_rows_carry_asserted_by_and_translation_note_and_papers_quote_verbatim(
    tmp_path: Path,
) -> None:
    note = "stated on GRCh37 (chr1:900) → translated to GCF_000001405.40 (chr1:1001) via rs101"
    store, outcome = _seed_stage1_to_3(
        tmp_path, num_entries=3, paper_rows=(0, 1), translation_notes={1: note}
    )
    prepared = freeze_report_basis(
        outcome,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )
    by_id = {e.target_id: e for e in prepared.all_entries}
    assert by_id["T-0001"].asserted_by == ("P1",)
    assert by_id["T-0002"].asserted_by == ("P1",)
    assert by_id["T-0003"].asserted_by == ("researcher",)
    assert by_id["T-0002"].translation_note == note
    assert by_id["T-0002"].stated_assembly == "GRCh37"
    (paper,) = prepared.basis.sections.papers
    assert (paper.paper, paper.label) == ("P1", "PMC123")
    source = next(e for e in store.events() if e.event_type == "PaperTextExtracted")
    assert EventPointer.at(source) in prepared.basis.evidence_pointers
    (citation,) = by_id["T-0001"].citations
    assert citation.line == "We genotyped rs100 at chr1:1000 G>A in all cases on GCF_000001405.40."
    assert citation.source_event_id == source.event_id
    assert not by_id["T-0003"].citations
    md = render_grounded_report_markdown(prepared.basis, entries=prepared.all_entries)
    assert "## Papers" in md
    assert "```\nWe genotyped rs100 at chr1:1000 G>A in all cases on GCF_000001405.40.\n```" in md
    assert "> — `rs101` — cited for T-0002" in md
    assert "File GT | DP | GQ" in md
    assert "| P1 | We genotyped rs100 at chr1:1000 G>A in all cases on GCF_000001405.40. |" in md
    assert f"- T-0002: {note}" in md
    assert "| T-0003 | rs102 | researcher |" in md


def test_report_rows_render_green_red_and_flagged_blocks_read_off_their_cards(
    tmp_path: Path,
) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path,
        num_entries=7,
        flagged={4: "Agent could not group this row."},
        record_alts={4: ["A", "C"]},
        statuses={5: "unresolvable", 6: "unresolvable"},
        codes={6: ("merge_cycle",)},
    )
    # This later check lies outside the prefix used to freeze the report.
    first = (
        InvestigationHistory.read(store.events(), store)
        .table(outcome.findings.table_artifact_ref.source_event_id)
        .rows[0]
    )
    later = CheckBatch(
        method="dbsnp_current",
        call_id=str(uuid4()),
        answers=(
            CheckAnswer(
                claim_id=first.claim_id, outcome="conflict", differences=("rsid_withdrawn",)
            ),
        ),
    )
    store.append(CHECK_BATCH_RAN_EVENT, later.model_dump(mode="json"), event_id=later.call_id)
    prepared = freeze_report_basis(
        outcome,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )
    groups = prepared.basis.sections.groups
    assert [(g.block, g.name, g.target_ids) for g in groups] == [
        ("verified", "variant_present", ("T-0001", "T-0003")),
        ("verified", "reference_confirmed", ("T-0002", "T-0004")),
        ("not_verified", "unresolvable: assembly_differs", ("T-0006",)),
        ("not_verified", "unresolvable: merge_cycle", ("T-0007",)),
        ("flagged", "flagged_for_review", ("T-0005",)),
    ]
    by_id = {e.target_id: e for e in prepared.all_entries}
    gate1 = project_milestones(store.events()).approved_plan
    assert gate1 is not None
    assert {e.approved_by for e in by_id.values()} == {(gate1.approval_receipt.decision_event_id,)}
    red = by_id["T-0006"]
    assert (red.verdict, red.differences, red.status) == (
        "unresolvable",
        ("assembly_differs",),
        "unresolvable",
    )
    assert red.check_notes == ("stated on hg19, which is not the run assembly",)
    md = render_grounded_report_markdown(prepared.basis, entries=prepared.all_entries)
    heads = [line for line in md.splitlines() if line.startswith(("## V", "## N", "## F", "### "))]
    assert heads == [
        "### Recorded comparisons",
        "### Investigation findings",
        "## Verified target identities and sample observations",
        "### Variant present (2)",
        "### Reference confirmed (2)",
        "## Not verified (no sample conclusion)",
        "### Unresolvable: assembly differs (1)",
        "### Unresolvable: merge cycle (1)",
        "## Flagged for researcher review",
        "### Flagged for review (1)",
    ]
    assert f"_{claim_for('unresolvable')} 1 row._" in md
    assert "- T-0006: stated on hg19, which is not the run assembly" in md
    assert "Agent could not group this row." not in md
    assert "Agent note (" not in md
    assert "See the investigation for the reasons" in md
    assert (by_id["T-0005"].status, by_id["T-0005"].record_alts) == (
        "ambiguous_finding",
        ("A", "C"),
    )
    assert "| G>A,C (record) | G>A |" in md


_FOREIGN = "f" * 64
_RS777 = Claim.of(
    TargetSite(label="rs777", source="user_request", stated_assembly="GRCh38")
).claim_id


_NOTE = {"role": "investigation_agent", "text": "Check it.", "run_event_id": str(uuid4())}


@pytest.mark.parametrize(
    ("seed", "update", "problem"),
    [
        ({}, {"flagged_for_review": ()}, "table rows the findings never place: T-0002"),
        (
            {},
            {"flagged_for_review": ({"target_id": "T-0009", "note": _NOTE},)},
            "findings name rows the table does not have: T-0009",
        ),
        (
            {},
            {"flagged_for_review": ({"target_id": "T-0001", "note": _NOTE},)},
            "rows the findings place twice: T-0001",
        ),
        (
            {"dropped": ("rs555",)},
            {"unreported": ()},
            "neither a row nor an unreported record: rs555",
        ),
        ({"unapproved": (1,)}, {}, "rows no gate approved: rs101"),
        (
            {"gate2_added": ("rs777",)},
            {},
            "neither a row nor an unreported record: rs777",
        ),
        # The decision removed rs555 and added rs777. Its ID alone cannot prove removal.
        (
            {"dropped": ("rs555",), "gate2_added": ("rs777",)},
            lambda f: {
                "unreported": (
                    *f.unreported,
                    f.unreported[0].model_copy(update={"label": "rs777", "claim_id": _RS777}),
                )
            },
            "unreported items without a matching Gate 2 removal decision: rs777",
        ),
        (
            {},
            {
                "unreported": (
                    {
                        "label": "rs999",
                        "claim_id": _FOREIGN,
                        "reason": "dropped_at_gate2",
                        "decision_event_id": str(uuid4()),
                    },
                )
            },
            "unreported items without a matching Gate 2 removal decision: rs999",
        ),
    ],
)
def test_report_conservation_stops_instead_of_publishing(
    tmp_path: Path,
    seed: dict[str, object],
    update: dict[str, object] | Callable[[InvestigationFindings], dict[str, object]],
    problem: str,
) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path,
        num_entries=2,
        flagged={1: "Check this row."},
        **seed,  # type: ignore[arg-type]
    )
    changes = update(outcome.findings) if callable(update) else update
    findings = InvestigationFindings.model_validate(
        {**outcome.findings.model_dump(mode="json"), **changes}
    )
    bad = outcome.model_copy(update={"findings": findings})
    res = asyncio.run(
        run_reporting(bad, store, ReportingDeps(artifacts=store, include_synthesis=False))
    )
    assert isinstance(res, StageStopped)
    assert res.fault.invariant_id == "ADR-0005"
    assert problem in res.fault.detail, res.fault.detail
    assert not any(ev.event_type == REPORT_BASIS_FROZEN_EVENT for ev in store.events())


def test_gate2_removed_targets_are_accounted_not_reported(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=1, dropped=("rs999",))
    prepared = freeze_report_basis(
        outcome,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )
    (dropped,) = prepared.basis.sections.unreported
    assert (dropped.label, dropped.reason) == ("rs999", "dropped_at_gate2")
    md = render_grounded_report_markdown(prepared.basis, entries=prepared.all_entries)
    assert f"- rs999: dropped by the researcher at Gate 2 (`{dropped.decision_event_id}`)" in md


def test_report_digest_covers_every_published_section(tmp_path: Path) -> None:
    """What the researcher approves at Gate 3 (the digest) must change when the page changes."""
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=2)
    milestones = project_milestones(store.events())
    base = freeze_report_basis(
        outcome, milestones, InvestigationHistory.read(store.events(), store)
    )
    assert outcome.findings.summary is not None
    reworded = outcome.model_copy(
        update={
            "findings": outcome.findings.model_copy(
                update={
                    "summary": outcome.findings.summary.model_copy(
                        update={"text": "A different summary."}
                    )
                }
            )
        }
    )
    with pytest.raises(ReportConservationError, match="Investigation"):
        freeze_report_basis(reworded, milestones, InvestigationHistory.read(store.events(), store))
    assert "investigation_summary" not in base.basis.sections.model_dump()
    basis = base.basis
    for name in ReportSections.model_fields:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a sentinel of the wrong type, never validated
            changed = basis.sections.model_copy(update={name: "changed"})
            digest = report_basis_digest(changed, basis.evidence_pointers, basis.citations)
        assert (digest == basis.basis_digest) == (name in POINTER_FIELDS), name


@pytest.mark.parametrize(
    ("expected_ref", "ref", "alts", "genotype", "expected_alt", "facts"),
    [
        ("G", "G", "*,A,<NON_REF>", "1|2", "A", "GT 1|2 = *|A · expected ALT A is in the file GT"),
        (
            "C",
            "C",
            "*,T,<NON_REF>",
            "1|0",
            "T",
            "GT 1|0 = *|C · expected ALT T is NOT in the file GT",
        ),
        ("A", "A", "G,C", "0/2", "G", "GT 0/2 = A/C · expected ALT G is NOT in the file GT"),
        ("g", "G", "*,A", "1|2", "a", "expected ALT a is in the file GT"),
        ("A", "A", "G", "0/.", "G", None),
        ("G", "GA", "G,TA", "0/2", "T", None),
        ("T", "T", "<NON_REF>", "0/0", "C", None),
    ],
    ids=[
        "T-0044",
        "T-0049",
        "different_alt",
        "lower_case",
        "half_no_call",
        "other_anchor",
        "no_coverage",
    ],
)
def test_exception_facts_say_whether_the_expected_alt_is_called(
    expected_ref: str, ref: str, alts: str, genotype: str, expected_alt: str, facts: str | None
) -> None:
    """The spanning deletion in G>*,A does not exclude a call for A in 1|2."""
    status = "no_coverage" if genotype == "0/0" else "different_allele_or_anomaly"
    from traceome.domain.report import ReportEntryFact, ReportThresholds
    from traceome.workflows.reporting.basis import exception_facts

    entry = ReportEntryFact(
        record_kind="exact_record",
        target_id="T-0044",
        label="III:300",
        claim_id="a" * 64,
        section=status,
        status=status,
        verdict="verified",
        allele_concordance="spanning_deletion",
        expected_ref=expected_ref,
        expected_alt=expected_alt,
        observed_ref=ref,
        observed_alt=alts,
        genotype=genotype,
        depth=30,
        genotype_quality=0 if status == "no_coverage" else 60,
        claim="Anomaly.",
        asserted_by=("researcher",),
    )
    thresholds = ReportThresholds(
        minimum_depth=10,
        minimum_genotype_quality=20,
        default_minimum_depth=10,
        default_minimum_genotype_quality=20,
        amended=False,
    )
    line = exception_facts(entry, thresholds)
    assert facts in line if facts is not None else "expected ALT" not in line


def test_exception_facts_and_explainer_packet_carry_self_contained_thresholds() -> None:
    from traceome.domain.report import ReportEntryFact, ReportGroup, ReportThresholds
    from traceome.workflows.reporting.agents import format_explainer_user_prompt
    from traceome.workflows.reporting.basis import exception_facts
    from traceome.workflows.reporting.models import ReportExplanationOutput
    from traceome.workflows.reporting.packet import build_explainer_packet

    default_th = ReportThresholds(
        minimum_depth=10,
        minimum_genotype_quality=20,
        default_minimum_depth=10,
        default_minimum_genotype_quality=20,
        amended=False,
    )
    amended_th = ReportThresholds(
        minimum_depth=5,
        minimum_genotype_quality=30,
        default_minimum_depth=10,
        default_minimum_genotype_quality=20,
        amended=True,
    )
    cid = "a" * 64
    e_gq_only = ReportEntryFact(
        record_kind="exact_record",
        observed_ref="A",
        observed_alt="G",
        target_id="T-0025",
        label="I:100",
        claim_id=cid,
        section="low_confidence",
        status="low_confidence",
        verdict="verified",
        allele_concordance="exact_match",
        genotype="0/0",
        depth=11,
        genotype_quality=16,
        claim="Low confidence.",
        asserted_by=("researcher",),
    )
    e_dp_only = ReportEntryFact(
        record_kind="exact_record",
        observed_ref="A",
        observed_alt="G",
        target_id="T-0013",
        label="II:200",
        claim_id=cid,
        section="low_confidence",
        status="low_confidence",
        verdict="verified",
        differences=("rsid_merged",),
        allele_concordance="exact_match",
        genotype="0/0",
        depth=9,
        genotype_quality=22,
        claim="Low confidence.",
        asserted_by=("researcher",),
    )
    e_ambig = ReportEntryFact(
        record_kind="exact_record",
        target_id="T-0044",
        label="III:300",
        claim_id=cid,
        section="ambiguous_finding",
        status="ambiguous_finding",
        verdict="verified",
        allele_concordance="different_alt",
        observed_ref="A",
        observed_alt="G",
        genotype="0/1",
        depth=24,
        genotype_quality=99,
        claim="Ambiguous.",
        asserted_by=("researcher",),
    )
    e_conflicted = ReportEntryFact(
        record_kind="none",
        target_id="T-0050",
        label="rs999",
        claim_id=cid,
        section="conflicted",
        status="conflicted",
        verdict="conflicted",
        differences=("ref_mismatch",),
        allele_concordance="not_applicable",
        claim="Conflicted.",
        asserted_by=("P1",),
    )

    assert (
        exception_facts(e_gq_only, default_th)
        == "Low confidence · File GT 0/0 · DP 11 (>= 10) · GQ 16 (< 20)"
    )
    assert (
        exception_facts(e_dp_only, default_th)
        == "Low confidence · differences rsid_merged · File GT 0/0 · DP 9 (< 10) · GQ 22 (>= 20)"
    )
    assert (
        exception_facts(e_dp_only, amended_th)
        == "Low confidence · differences rsid_merged · File GT 0/0 · DP 9 (>= 5) · GQ 22 (< 30)"
    )
    assert "concordance different_alt · observed A>G" in exception_facts(e_ambig, default_th)
    assert (
        exception_facts(e_conflicted, default_th)
        == "Conflicted · verdict=conflicted · differences ref_mismatch"
    )

    entries = (e_gq_only, e_dp_only)
    groups = (
        ReportGroup(
            block="verified",
            section="low_confidence",
            caption="Low confidence.",
            target_ids=("T-0025", "T-0013"),
        ),
    )
    packet = build_explainer_packet(entries, groups, thresholds=default_th)
    payload = packet.payload(REPORTING_POLICY)
    wire = format_explainer_user_prompt(packet).split(":\n", 1)[1]
    assert wire == canonical_json(payload)
    assert payload["thresholds"] == {
        "minimum_depth": 10,
        "minimum_genotype_quality": 20,
        "amended": False,
    }
    exc_payload = payload["exceptions"]
    assert isinstance(exc_payload, list) and len(exc_payload) == 2
    gq_item, dp_item = exc_payload
    assert isinstance(gq_item, dict) and isinstance(dp_item, dict)
    assert gq_item["fact_line"] == "Low confidence · File GT 0/0 · DP 11 (>= 10) · GQ 16 (< 20)"
    assert dp_item["fact_line"] == (
        "Low confidence · differences rsid_merged · File GT 0/0 · DP 9 (< 10) · GQ 22 (>= 20)"
    )

    selected = packet.resolve(
        ReportExplanationOutput(highlights=("{T-0013.observation}", "{T-0025.observation}"))
    )
    assert [ref.path for ref in selected] == ["T-0013.observation", "T-0025.observation"]
    assert "DP 9 (< 10)" in selected[0].value and "GQ 22 (>= 20)" in selected[0].value
    assert "DP 11 (>= 10)" in selected[1].value and "GQ 16 (< 20)" in selected[1].value
    with pytest.raises(ValueError, match="supplied"):
        packet.resolve(ReportExplanationOutput(highlights=("{T-0013.depth}",)))


def test_run_reporting_wires_amended_thresholds_into_explainer_packet_and_synthesis(
    tmp_path: Path,
) -> None:
    from typing import Any

    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=2, statuses={1: "low_confidence"})
    seen_packets: list[dict[str, Any]] = []

    def model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        packet = _packet(messages)
        seen_packets.append(packet)
        return ModelResponse(
            parts=[ToolCallPart("final_result", _explanation(packet), tool_call_id="m")]
        )

    deps = ReportingDeps(artifacts=store, model=FunctionModel(model), include_synthesis=True)
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert len(seen_packets) == 1
    assert seen_packets[0]["thresholds"] == {
        "minimum_depth": 5,
        "minimum_genotype_quality": 15,
        "amended": True,
    }
    exc = seen_packets[0]["exceptions"]
    assert isinstance(exc, list) and len(exc) == 1
    assert "DP 31 (>= 5)" in str(exc[0]["fact_line"])  # type: ignore[index]
    assert "GQ 10 (< 15)" in str(exc[0]["fact_line"])  # type: ignore[index]
    synthesis = paused.review_request.subject["explanatory_synthesis"]
    assert isinstance(synthesis, dict)
    narrative = str(synthesis["narrative"])
    assert "DP 31 (>= 5) · GQ 10 (< 15)" in narrative


def test_report_markdown_renders_non_ref_for_interior_reference_block_without_observed_ref(
    tmp_path: Path,
) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path,
        num_entries=2,
        statuses={1: "reference_confirmed"},
        interior_ref_blocks=(1,),
    )
    prepared = freeze_report_basis(
        outcome,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )
    entry = next(e for e in prepared.all_entries if e.target_id == "T-0002")
    assert entry.observed_ref is None and entry.observed_alt == "<NON_REF>"
    md = render_grounded_report_markdown(prepared.basis, entries=prepared.all_entries)
    assert "| G>A | ` <NON_REF> ` | 0/0 | 31 | 90 |" in md


@pytest.mark.parametrize("conflict", [0, 25, None])
def test_explainer_reports_complete_counts_and_checks_the_bounded_detail_window(
    tmp_path: Path, conflict: int | None
) -> None:
    count = 26 if conflict is not None else 30
    statuses = {i: "conflicted" if i == conflict else "unresolvable" for i in range(count)}
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=count, statuses=statuses)
    packets: list[Mapping[str, object]] = []

    def explainer(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        packet = _packet(messages)
        packets.append(packet)
        return ModelResponse(
            parts=[ToolCallPart("final_result", _explanation(packet), tool_call_id="sample")]
        )

    deps = ReportingDeps(artifacts=store, model=FunctionModel(explainer))
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    assert len(packets) == 1
    packet = packets[0]
    detailed = packet["exceptions"]
    assert isinstance(detailed, list) and len(detailed) == 25
    ids = [x["target_id"] for x in detailed if isinstance(x, dict)]
    if conflict is not None:
        assert f"T-{conflict + 1:04d}" in ids
    assert packet["omitted_exceptions"] == count - 25
    synthesis = ExplanatorySynthesis.model_validate(
        paused.review_request.subject["explanatory_synthesis"]
    )
    coverage = synthesis.coverage
    assert coverage and coverage.detail_target_ids == tuple(ids)
    assert coverage.summary.model_dump(mode="json") == packet["coverage"]
    assert coverage.summary.row_count == count
    assert coverage.summary.exception_count == count
    assert coverage.summary.omitted_count == count - 25
    by_status = {x.status: x for x in coverage.summary.statuses}
    if conflict is not None:
        assert by_status["conflicted"].row_count == by_status["conflicted"].detailed == 1
        assert "finding.conflicted" in {ref.path for ref in synthesis.references}
    assert by_status["unresolvable"].detailed == 25 - int(conflict is not None)
    assert len(paused.review_request.agent_notes) == len(synthesis.references)
    assert all(
        ref.path.startswith("finding.") or ref.path.split(".")[0] in ids
        for ref in synthesis.references
    )
    assert all(n.run_event_id == coverage.run_event_id for n in paused.review_request.agent_notes)

    pending = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    ReviewEngine(store).record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action="approve",
            decided_by="Reviewer",
        ),
    )
    published = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(published, StageCompleted)
    assert published.handoff.explanatory_synthesis == synthesis
    assert len(packets) == 1 and published.handoff.grounded_report.sections.entry_count == count

    events = list(store.events())
    state = project_milestones(events)
    assert (
        read_reviewed_report(
            state, InvestigationHistory.read(events, store)
        ).prepared.basis.entry_count
        == count
    )
    idx = next(
        i
        for i, e in enumerate(events)
        if e.event_type == "AgentRunFinished"
        and e.payload.get("run_event_id") == coverage.run_event_id
    )
    finish = events[idx]
    altered = finish.model_dump(mode="json")["payload"]
    altered["accepted"]["output"]["highlights"] = ["{all.count}"]
    events[idx] = finish.validated_copy(update={"payload": altered})
    with pytest.raises(ValueError, match="cannot be traced"):
        read_reviewed_report(state, InvestigationHistory.read(events, store))


@pytest.mark.parametrize(
    "invalid",
    [
        "The detailed exceptions include 25 unresolved rows and 1 conflict.",
        "The details include ２５ unresolved items.",
        "The examples cover some unresolved and conflicting items.",
        "{T-0025.observation}",
    ],
)
def test_partial_writer_cannot_use_prose_or_an_unsupplied_row(tmp_path: Path, invalid: str) -> None:
    statuses = {i: "conflicted" if i == 25 else "unresolvable" for i in range(26)}
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=26, statuses=statuses)
    attempts: list[str] = []

    def explain(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        packet = _packet(messages)
        assert not any(item["target_id"] == "T-0025" for item in packet["exceptions"])
        attempts.append("{all.count}" if attempts else invalid)
        return ModelResponse(parts=[ToolCallPart("final_result", {"highlights": [attempts[-1]]})])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(explain))
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    draft = ExplanatorySynthesis.model_validate(
        paused.review_request.subject["explanatory_synthesis"]
    )
    assert draft.coverage and draft.coverage.summary.omitted_count == 1
    assert attempts == [invalid, "{all.count}"]
    assert draft.narrative == "• Included items · 26"
    assert len(paused.review_request.agent_notes) == 1
    coverage = {r.status: (r.detailed, r.exceptions) for r in draft.coverage.summary.statuses}
    assert coverage == {"unresolvable": (24, 25), "conflicted": (1, 1)}


@pytest.mark.parametrize(
    "field",
    [
        "run_id",
        "target_list_id",
        "reference_genome",
        "vcf_uri",
        "label",
        "position",
        "expected_alt",
        "citations",
        "record_alts",
        "stated_assembly",
        "differences",
        "gene",
    ],
)
def test_refuse_well_formed_observations_for_the_wrong_subject(tmp_path: Path, field: str) -> None:
    def mismatch(table: InvestigationTable) -> InvestigationTable:
        if field in {"run_id", "target_list_id"}:
            return table.validated_copy(update={field: str(uuid4())})
        if field in {"reference_genome", "vcf_uri"}:
            return table.validated_copy(update={field: getattr(table, field) + "-other"})
        first, second, *rest = table.rows
        wrong = {
            "expected_alt": "T",
            "record_alts": ("A", "C"),
            "stated_assembly": "Other build",
            "differences": ("assembly_differs",),
            "gene": "EXAMPLE",
        }.get(field, getattr(second, field))
        assert wrong != getattr(first, field)
        changed = first.validated_copy(update={field: wrong})
        return table.validated_copy(update={"rows": (changed, second, *rest)})

    store, outcome = _seed_stage1_to_3(tmp_path, paper_rows=(1,), table_edit=mismatch)
    result = asyncio.run(
        run_reporting(outcome, store, ReportingDeps(artifacts=store, include_synthesis=False))
    )
    assert isinstance(result, StageStopped)
    assert result.fault.fault_class == "invariant"
    assert not any(e.event_type == REPORT_BASIS_FROZEN_EVENT for e in store.events())


@pytest.mark.parametrize(
    "change",
    ["depth", "review_event_id", "citations", "group", "threshold", "outcome", "comparison"],
)
def test_report_reader_checks_a_consistent_bundle_against_its_source(
    tmp_path: Path, change: str
) -> None:
    from traceome.workflows.reporting.basis import (
        ReportConservationError,
        read_frozen_report,
        serialize_entries_json,
    )
    from traceome.workflows.reporting.reader import read_draft

    store, outcome = _seed_stage1_to_3(tmp_path, paper_rows=(0, 1))
    stage = asyncio.run(
        run_reporting(outcome, store, ReportingDeps(artifacts=store, include_synthesis=False))
    )
    assert isinstance(stage, StagePausedForReview)
    events = list(store.events())
    at = next(i for i, e in enumerate(events) if e.event_type == REPORT_BASIS_FROZEN_EVENT)
    frozen = events[at]
    prepared = read_frozen_report(frozen, store)
    basis = prepared.basis
    sections = basis.sections
    refs = list(frozen.artifact_references)
    if change in {"depth", "review_event_id", "citations"}:
        first, *rest = prepared.all_entries
        if change == "citations":
            assert first.citations and rest[0].citations and first.citations != rest[0].citations
            changed = first.validated_copy(update={"citations": rest[0].citations})
        else:
            changed = first.validated_copy(
                update={change: 888 if change == "depth" else str(uuid4())}
            )
        entries = (changed, *rest)
        refs[0] = store.put_bytes(
            serialize_entries_json(entries),
            media_type="application/json",
            journey_id=store.journey_id,
            source_event_id=frozen.event_id,
        )
        sections = sections.validated_copy(
            update={
                "entries": entries,
                "entries_artifact_ref": refs[0],
                "entries_digest": refs[0].artifact_id.split(":")[1],
            }
        )
    elif change == "comparison":
        from traceome.domain.provenance import FactReference

        invented = FactReference(path="comparison.all.source_groups", value="Unsupported field")
        sections = sections.validated_copy(update={"comparisons": (invented,)})
    elif change == "group":
        reordered = tuple(reversed(sections.groups))
        assert reordered != sections.groups
        sections = sections.validated_copy(update={"groups": reordered})
    elif change == "threshold":
        changed_limits = sections.thresholds.validated_copy(
            update={"minimum_depth": 888, "amended": True}
        )
        sections = sections.validated_copy(update={"thresholds": changed_limits})
    basis = basis.validated_copy(
        update={
            "sections": sections,
            "basis_digest": report_basis_digest(sections, basis.evidence_pointers, basis.citations),
            "investigation_digest": "0" * 64 if change == "outcome" else basis.investigation_digest,
        }
    )
    events[at] = frozen.validated_copy(
        update={"payload": basis.model_dump(mode="json"), "artifact_references": tuple(refs)}
    )
    assert read_frozen_report(events[at], store).basis == basis
    with pytest.raises(ReportConservationError):
        read_draft(events[at], InvestigationHistory.read(events, store))


@pytest.mark.parametrize("selection", [0, 1, 2, 3])
def test_optional_highlights_do_not_change_evidence_or_replace_investigation(
    tmp_path: Path, selection: int
) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path,
        num_entries=5,
        statuses={1: "no_coverage", 2: "low_confidence", 4: "low_confidence"},
        interior_ref_blocks=(1,),
    )
    reference = "{finding.reference_block_without_call}"

    def write(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        packet = _packet(messages)
        assert any(f["reference"] == reference for f in packet["findings"])
        assert "investigator_note" not in packet
        contrast = "{comparison.no_coverage.details}"
        assert any(c["reference"] == contrast for c in packet["comparisons"])
        args = {"highlights": [reference, "{T-0005.observation}", contrast][:selection]}
        return ModelResponse(parts=[ToolCallPart("final_result", args)])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(write))
    paused = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(paused, StagePausedForReview)
    review = paused.review_request
    assert len(review.agent_notes) == selection
    synthesis = ExplanatorySynthesis.model_validate(review.subject["explanatory_synthesis"])
    assert synthesis.coverage and synthesis.coverage.detail_target_ids == (
        "T-0002",
        "T-0003",
        "T-0005",
    )
    assert [r.path for r in synthesis.references] == [
        "finding.reference_block_without_call",
        "T-0005.observation",
        "comparison.no_coverage.details",
    ][:selection]
    assert ("A reference block" in synthesis.narrative) == (selection > 0)
    assert ("T-0005" in synthesis.narrative) == (selection >= 2)
    assert ("1 of 1 target (T-0002)" in synthesis.narrative) == (selection == 3)
    assert ("No highlights selected." in synthesis.narrative) == (selection == 0)
    pending = project_milestones(store.events()).reviews.pending_for_stage("reporting")[0]
    ReviewEngine(store).record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=review.request_id,
            basis_digest=review.basis_digest,
            action="approve",
            decided_by="researcher@lab.org",
        ),
    )
    completed = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(completed, StageCompleted)
    assert completed.handoff.explanatory_synthesis == synthesis
    assert completed.handoff.grounded_report.sections.findings == outcome.findings.results


def test_grounded_report_carries_results_and_withholds_whole_summary_after_exclusion(
    tmp_path: Path,
) -> None:
    from traceome.domain.report import ExcludedTargetRecord

    store, outcome = _seed_stage1_to_3(
        tmp_path,
        num_entries=4,
        statuses={1: "no_coverage", 2: "no_coverage"},
        interior_ref_blocks=(1, 2),
    )
    state = project_milestones(store.events())
    full = freeze_report_basis(
        outcome, state, InvestigationHistory.read(store.events(), store), synthesis_requested=False
    )
    md = render_grounded_report_markdown(full.basis, entries=full.all_entries)
    assert full.basis.sections.findings == outcome.findings.results
    assert outcome.findings.summary and outcome.findings.summary.text not in md
    assert "A reference block covers this position" in md
    answer, evidence = md.split("## Supporting evidence")
    assert "T-0002" not in answer and "finding.reference_block_without_call" in answer
    assert "`finding.reference_block_without_call` · T-0002, T-0003" in evidence
    partial = freeze_report_basis(
        outcome,
        state,
        InvestigationHistory.read(store.events(), store),
        synthesis_requested=False,
        excluded_targets=(ExcludedTargetRecord(target_id="T-0002", reason="Review separately."),),
    )
    sections = partial.basis.sections
    finding = next(f for f in sections.findings if f.key == "reference_block_without_call")
    assert finding.target_ids == ("T-0003",)
    assert "investigation_summary" not in sections.model_dump()
    report = render_grounded_report_markdown(partial.basis, entries=partial.all_entries)
    assert outcome.findings.summary.text not in report
    assert "`finding.reference_block_without_call` · T-0003" in report
    assert "2 of 2 targets" in full.basis.sections.comparisons[0].value
    reduced = sections.comparisons[0]
    assert reduced.path == "comparison.no_coverage.details"
    assert "1 of 1 target (T-0003)" in reduced.value and "T-0002" not in reduced.value
    assert reduced.value in report and full.basis.sections.comparisons[0].value not in report


def test_detail_budget_includes_a_rare_finding_and_does_not_control_totals(tmp_path: Path) -> None:
    from traceome.workflows.reporting.packet import build_explainer_packet

    store, outcome = _seed_stage1_to_3(
        tmp_path,
        num_entries=31,
        statuses=dict.fromkeys(range(31), "no_coverage"),
        interior_ref_blocks=(30,),
    )
    prepared = freeze_report_basis(
        outcome,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )
    sections = prepared.basis.sections
    for entries in (prepared.all_entries, tuple(reversed(prepared.all_entries))):
        packet = build_explainer_packet(
            entries,
            sections.groups,
            thresholds=sections.thresholds,
            findings=sections.findings,
        )
        assert len(packet.exceptions) == 25
        assert "T-0031" in packet.detail_target_ids
        assert packet.coverage.exception_count == 31
        payload = packet.payload(REPORTING_POLICY)
        shown = payload["findings"]
        assert isinstance(shown, list)
        details = {f["reference"]: f["detail_target_ids"] for f in shown if isinstance(f, dict)}
        assert details["{finding.reference_block_without_call}"] == ["T-0031"]
        exact = details["{finding.exact_record_without_call}"]
        assert isinstance(exact, list)
        assert set(exact) == set(packet.detail_target_ids) - {"T-0031"}
        from traceome.workflows.reporting.models import ReportExplanationOutput

        choices = ReportExplanationOutput(
            highlights=(
                "{finding.exact_record_without_call}",
                "{finding.reference_block_without_call}",
            )
        )
        direct, block = packet.resolve(choices)
        assert direct.value.startswith("30 items")
        assert block.value.startswith("1 item ")
        for invalid in ("{T-0001.reference_block_without_call}", "{finding.record_missing}"):
            with pytest.raises(ValueError, match="reference supplied"):
                packet.resolve(ReportExplanationOutput(highlights=(invalid,)))


@pytest.mark.parametrize("mode", ["report-graph-v1", "report-graph-v2", "unknown"])
def test_reopened_packet_rejects_other_evidence_modes(
    tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import Any

    from traceome.agents.outcomes import AgentCheckpoint
    from traceome.domain.review import ReviewProjection
    from traceome.workflows.agent_loop import work_checkpoint

    def old_checkpoint(
        reviews: ReviewProjection, sources: Mapping[str, str], **kwargs: Any
    ) -> AgentCheckpoint:
        assert "evidence_mode" not in sources
        return work_checkpoint(reviews, {**sources, "evidence_mode": mode}, **kwargs)

    monkeypatch.setattr("traceome.workflows.reporting.stage.work_checkpoint", old_checkpoint)
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=2, statuses={1: "low_confidence"})

    def write(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("final_result", _explanation(_packet(messages)))])

    deps = ReportingDeps(artifacts=store, model=FunctionModel(write))
    pending = asyncio.run(run_reporting(outcome, store, deps))
    assert isinstance(pending, StagePausedForReview)
    events = list(store.events())
    state = project_milestones(events)
    with pytest.raises(ValueError, match="Unsupported report evidence mode"):
        read_reviewed_report(state, InvestigationHistory.read(events, store))


def test_saved_comparison_reaches_the_writer_in_the_packet(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(tmp_path, num_entries=4)
    first = asyncio.run(
        run_reporting(outcome, store, ReportingDeps(artifacts=store, include_synthesis=False))
    )
    assert isinstance(first, StagePausedForReview)
    (review,) = project_milestones(store.events()).reviews.pending_for_stage("reporting")
    ReviewEngine(store).record_decision(
        review.request_event_id,
        ReviewDecision(
            request_id=review.request.request_id,
            basis_digest=review.request.basis_digest,
            action="amend",
            decided_by="Reviewer",
            amendments={
                "include_synthesis": True,
                "comparison": {
                    "question": "Which targets include the requested ALT?",
                    "target_ids": ["T-0004", "T-0002"],
                    "left": {"test": "calls_alt"},
                    "operation": "only",
                    "assertion": {"measure": "membership", "target_id": "T-0002", "expected": True},
                },
            },
        ),
    )
    selected = "{comparison.selection.result}"

    def write(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        choices = _packet(messages)["comparisons"]
        assert choices[0]["reference"] == selected
        assert "T-0002" in str(choices[0]["statement"])
        return ModelResponse(parts=[ToolCallPart("final_result", {"highlights": [selected]})])

    reviewed = asyncio.run(
        run_reporting(
            outcome,
            store,
            ReportingDeps(
                artifacts=store,
                model=FunctionModel(write),
            ),
        )
    )
    assert isinstance(reviewed, StagePausedForReview)
    events = list(store.events())
    draft = read_reviewed_report(
        project_milestones(events), InvestigationHistory.read(events, store)
    )
    prepared = draft.prepared
    comparison = prepared.basis.sections.comparison
    assert comparison and comparison.result
    highlight = reviewed.review_request.agent_notes[0]
    assert highlight.references[0].path == selected[1:-1]
    assert comparison.result.verdict
    assert "T-0002" in highlight.text and comparison.result.verdict in highlight.text


def test_freeze_rejects_a_column_from_another_sample_in_a_multisample_file(tmp_path: Path) -> None:
    store, outcome = _seed_stage1_to_3(
        tmp_path,
        table_edit=lambda table: table.validated_copy(
            update={"sample_names": ("NA12878", "other"), "selected_sample": "other"}
        ),
    )
    events = store.events()
    with pytest.raises(ReportConservationError, match="sample"):
        freeze_report_basis(
            outcome, project_milestones(events), InvestigationHistory.read(events, store)
        )


def test_scientific_text_is_literal_in_rendered_report_and_paper_citations(tmp_path: Path) -> None:
    from html import unescape

    from markdown_it import MarkdownIt

    detail = " [Controls](DP=0) <NON_REF> ``G|A`` and DP < 20. ![allele](image.png)"
    store, outcome = _seed_stage1_to_3(tmp_path, paper_rows=(0,), paper_detail=detail)
    prepared = freeze_report_basis(
        outcome,
        project_milestones(store.events()),
        InvestigationHistory.read(store.events(), store),
    )
    md = render_grounded_report_markdown(prepared.basis, entries=prepared.all_entries)
    rendered = MarkdownIt().enable("table").render(md)
    assert "<a href=" not in rendered and "<img " not in rendered
    quote = prepared.basis.sections.papers[0].quotes[0]
    assert quote.quote.endswith(detail)
    assert unescape(rendered).count(quote.quote) >= 2
