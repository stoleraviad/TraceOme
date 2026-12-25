"""NiceGUI, HTTP and SSE through the web application."""

from __future__ import annotations

import asyncio
import re
import socket
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from nicegui import ui
from nicegui.testing import User, user_simulation
from pydantic import JsonValue
from tests.support.execution import execution_summary
from tests.support.reports import facts_only_publication
from tests.support.reviews import agent_subject, gate1_subject, gate2_subject, gate3_subject

from traceome.agents.outcomes import DigestLine
from traceome.domain.activity import FeedItem
from traceome.domain.events import ArtifactReference
from traceome.domain.evidence import EvidenceIndex
from traceome.domain.faults import Fault
from traceome.domain.observations import ObservedTargetRow
from traceome.domain.ports import JobObservation
from traceome.domain.provenance import AgentNote
from traceome.domain.report import (
    AnsweredReview,
    ExplanatorySynthesis,
    JourneyLogLine,
    PartialEvidence,
    ReportEntryFact,
    ReportGroup,
    ReportSections,
    ReportThresholds,
    RunMetadata,
    RunPathStage,
    StoppedExecutionSummary,
    StoppedPlanSummary,
    StoppedReportSections,
    StoppedRunMetadata,
    StopReason,
    VerdictCount,
)
from traceome.domain.vocab import FeedLevel
from traceome.interfaces.api import create_app
from traceome.interfaces.api.models import ReviewDecisionBody, StartDemoRunBody
from traceome.interfaces.cli import build_parser
from traceome.interfaces.commands import (
    ACTUALS_NOTE,
    PendingReviewView,
    PublishedReportView,
    ReportView,
    RunActuals,
    RunStatusView,
    StoppedReportView,
    SubmitReviewCommand,
)
from traceome.interfaces.service import RunService
from traceome.interfaces.web.app import register_pages
from traceome.interfaces.web.client import (
    ApiError,
    ControlPlaneClient,
    FeedSseEvent,
    HeartbeatSseEvent,
    StatusSseEvent,
    parse_sse_frame,
)
from traceome.interfaces.web.view_models import (
    RUN_PATH_STYLES,
    build_gate1_amendment,
    build_gate2_amendment,
    build_gate3_amendment,
    feed_lineage_label,
    filter_feed_items,
    format_entry_alleles,
    format_heartbeat,
    format_locus_metrics,
    format_usd_cents,
    merge_feed_item,
    parse_agent_pause_subject,
    parse_gate1_subject,
    parse_gate2_subject,
    parse_gate3_subject,
    run_path_style,
)
from traceome.settings import Settings
from traceome.workflows.milestones import RunMilestones
from traceome.workflows.read_models.closing import build_run_path


@pytest.fixture
async def user(caplog: pytest.LogCaptureFixture) -> AsyncIterator[User]:
    """NiceGUI ``User`` fixture that preserves ``sys.modules['traceome*']`` across reset."""
    saved_modules = {
        k: v for k, v in sys.modules.items() if k == "traceome" or k.startswith("traceome.")
    }
    try:
        async with user_simulation(main_file=None) as sim_user:
            yield sim_user
            logs = [r for r in caplog.get_records("call") if r.levelname == "ERROR"]
            if logs:
                pytest.fail(
                    f"Unexpected ERROR logs: {[r.getMessage() for r in logs]}", pytrace=False
                )
    finally:
        # NiceGUI's nicegui_reset_globals() pops every parent of a @ui.page module from sys.modules;
        # restore the live traceome package tree so subsequent tests never see a fresh module shell.
        for name, mod in saved_modules.items():
            sys.modules.setdefault(name, mod)


_UID1 = "00000000-0000-4000-8000-000000000001"
_UID2 = "00000000-0000-4000-8000-000000000002"
_UID3 = "00000000-0000-4000-8000-000000000003"
_DIGEST = "a" * 64
_PATH = build_run_path(RunMilestones(), EvidenceIndex())


def test_run_path_style_shows_a_paused_stage_as_active_while_the_run_advances() -> None:
    paused = RunPathStage(stage="planning", label="Planning", status="paused", decision_count=0)
    assert run_path_style(paused, active=False) == RUN_PATH_STYLES["paused"]
    assert run_path_style(paused, active=True) == RUN_PATH_STYLES["active"]
    assert [(n.stage, n.status) for n in _PATH] == [
        ("planning", "active"),
        ("execution", "not_executed"),
        ("investigation", "not_executed"),
        ("reporting", "not_executed"),
    ]


def test_feed_filter_merge_and_lineage_label() -> None:
    i1 = FeedItem(
        seq=1,
        event_id=_UID1,
        event_type="ReferenceSelected",
        occurred_at="2026-12-05T00:00:00Z",
        phase="planning",
        level="step",
        title="Reference selected",
        superseded_by_event_id=_UID2,
    )
    i2 = FeedItem(
        seq=2,
        event_id=_UID2,
        event_type="ReferenceSelected",
        occurred_at="2026-12-05T00:01:00Z",
        phase="planning",
        level="key",
        title="Reference re-selected",
        supersedes_event_id=_UID1,
        stale_reason="researcher_amended_reference",
    )
    buf: list[FeedItem] = []
    assert merge_feed_item(buf, i2) is True
    assert merge_feed_item(buf, i1) is True
    assert merge_feed_item(buf, i1) is False
    i1_updated = i1.model_copy(update={"needs_you": False, "title": "Reference selected (updated)"})
    assert merge_feed_item(buf, i1_updated) is True
    assert buf[0].title == "Reference selected (updated)"
    assert [x.seq for x in buf] == [1, 2]
    assert [x.seq for x in filter_feed_items(buf, {"key"})] == [2]
    assert "replaced by 00000000" in (feed_lineage_label(i1) or "")
    lineage2 = feed_lineage_label(i2) or ""
    assert "stale: researcher_amended_reference" in lineage2
    assert "replaces 00000000" in lineage2


def test_feed_search_finds_the_original_receipt_and_folded_details() -> None:
    decision = FeedItem(
        seq=9,
        event_id=_UID1,
        event_type="ReviewDecisionRecorded",
        occurred_at="2026-12-05T00:00:00Z",
        phase="investigation",
        level="key",
        title="You amended the selection",
        review_kind="gate2",
        details=("Long list " * 36 + "Café",),
    )
    next_step = FeedItem(
        seq=90,
        event_id=_UID2,
        event_type="InvestigationDraftBuilt",
        occurred_at="2026-12-05T00:00:01Z",
        phase="investigation",
        level="step",
        title="The revised selection",
        details=(f"This quotes {_UID1} but carries its own event ID.",),
        supersedes_event_id=_UID1,
    )
    items = (decision, next_step)
    levels: set[FeedLevel] = {"key", "step"}
    for query in ("#9", _UID1, "  café  ", "gate2", "reviewdecision"):
        assert filter_feed_items(items, levels, query=query) == (decision,)
    assert filter_feed_items(items, levels, query="selection") == items
    assert filter_feed_items(items, levels, query="selection", reviews_only=True) == (decision,)
    assert filter_feed_items(items, {"step"}, query=_UID1) == ()
    assert filter_feed_items(items, levels, query="#1") == ()
    assert filter_feed_items(items, levels, query="  ") == items


def test_missing_metrics_and_measured_zeros_remain_distinct() -> None:
    row = ObservedTargetRow(
        target_id="T-1",
        label="one",
        claim_id=_DIGEST,
        contig="A",
        position=9,
        record_kind="exact_record",
        observed_ref="G",
        observed_alt="A",
        verdict="verified",
        status="no_coverage",
        depth=0,
    )
    for gt in (None, "./.", "0/."):
        metrics = format_locus_metrics(row.validated_copy(update={"genotype": gt}))
        assert f"File GT {gt or '—'} · DP 0 · GQ — · No genotype conclusion" in metrics
    stated = ObservedTargetRow(
        target_id="T-1",
        label="one",
        claim_id=_DIGEST,
        record_kind="none",
        verdict="unresolvable",
        status=None,
        stated_assembly="Other",
    )
    assert format_locus_metrics(stated) == "No sample metrics recorded"
    text = format_locus_metrics(stated.validated_copy(update={"contig": "A", "position": 9}))
    assert "Stated A:9 (Other) · unverified for this run" in text
    for status, dp, gq, expected in [
        ("no_coverage", 0, 0, "A:9 · File GT 0/0 · DP 0 · GQ 0 · No genotype conclusion"),
        ("low_confidence", 3, 5, "A:9 · File GT 0/0 · DP 3 · GQ 5 · No genotype conclusion"),
        ("reference_confirmed", 21, 46, "A:9 · File GT 0/0 · DP 21 · GQ 46"),
    ]:
        measured = row.validated_copy(
            update={"status": status, "genotype": "0/0", "depth": dp, "genotype_quality": gq}
        )
        assert format_locus_metrics(measured) == expected


def test_format_heartbeat_and_ambiguous_record_alleles() -> None:
    obs = JobObservation(
        job_id="job-42",
        name="parabricks-fq2bam",
        status="running",
        detail="processing chr1",
    )
    assert format_heartbeat(obs) == "parabricks-fq2bam (job-42) · running · processing chr1"
    assert format_usd_cents(None) == "—"
    assert format_usd_cents(1234) == "$12.34"

    entry = ReportEntryFact(
        record_kind="exact_record",
        target_id="t1",
        label="rs4149056",
        claim_id=_DIGEST,
        section="ambiguous_finding",
        status="ambiguous_finding",
        verdict="verified",
        expected_ref="A",
        record_alts=("C", "G"),
        observed_ref="A",
        observed_alt="C",
        claim="Ambiguous finding.",
        asserted_by=("researcher",),
    )
    formatted = format_entry_alleles(entry)
    assert "A>C,G (record)" in formatted
    assert "observed A>C" in formatted


def test_report_keeps_target_alleles_separate_from_the_file() -> None:
    entry = ReportEntryFact(
        target_id="T-0001",
        label="rs91",
        claim_id=_DIGEST,
        section="low_confidence",
        status="low_confidence",
        verdict="verified",
        expected_alt="T",
        record_kind="exact_record",
        observed_ref="C",
        observed_alt="T",
        genotype="0/1",
        depth=2,
        genotype_quality=6,
        claim="Low confidence.",
        asserted_by=("researcher",),
    )
    assert format_entry_alleles(entry) == "expected ?>T · observed C>T"
    record = entry.validated_copy(update={"expected_alt": None, "record_alts": ("T", "A")})
    assert format_entry_alleles(record) == "expected ?>T,A (record) · observed C>T"
    ref_only = entry.validated_copy(update={"expected_ref": "C", "expected_alt": None})
    assert format_entry_alleles(ref_only) == "expected C>? · observed C>T"
    block = entry.validated_copy(
        update={
            "record_kind": "reference_block",
            "expected_ref": "C",
            "observed_ref": None,
            "observed_alt": "<NON_REF>",
            "genotype": "0/0",
        }
    )
    assert format_entry_alleles(block) == "expected C>T · observed <NON_REF>"


def test_typed_amendment_builders() -> None:
    g1 = build_gate1_amendment(
        reference_genome="GCF_000001405.40",
        targets_text="rs4149056\nchr1:12345 A>G\n",
        h100_disk_gib=300,
        gpu_timeout_seconds=7200,
        gpu_capacity="on_demand",
        drop_papers=True,
    )
    assert g1 == {
        "reference_genome": "GCF_000001405.40",
        "targets": ["rs4149056", "chr1:12345 A>G"],
        "execution_choices": {
            "h100_disk_gib": 300,
            "gpu_timeout_seconds": 7200,
            "gpu_capacity": "on_demand",
        },
        "paper_artifacts": [],
    }

    g2 = build_gate2_amendment(
        drop_all_unresolved=True,
        retry_targets=["t1"],
        drop_targets=["t2"],
        replace_targets={"t3": "rs123"},
        add_hints_text="chr2:100 C>T",
        minimum_depth=15,
        minimum_genotype_quality=25,
    )
    assert g2 == {
        "drop_all_unresolved": True,
        "retry_targets": ["t1"],
        "drop_targets": ["t2"],
        "replace_targets": {"t3": "rs123"},
        "target_hints": ["chr2:100 C>T"],
        "minimum_depth": 15,
        "minimum_genotype_quality": 25,
    }

    assert build_gate3_amendment(
        excluded_target_ids_text="t3", restore_target_ids_text="T2\nT1"
    ) == {"excluded_target_ids": ["t3"], "restore_target_ids": ["T2", "T1"]}
    with pytest.raises(ValueError, match="either exclude or restore"):
        build_gate3_amendment(excluded_target_ids_text="T1", restore_target_ids_text="t1")
    g3 = build_gate3_amendment(excluded_target_ids_text="t1, t2", include_synthesis=False)
    assert g3 == {"excluded_target_ids": ["t1", "t2"], "include_synthesis": False}


def test_subject_parsers_and_sse_frame_parser() -> None:
    g1_rev = PendingReviewView(
        request_event_id=_UID1,
        request_id=_UID2,
        kind="gate1",
        stage="planning",
        reason="Approve plan",
        legal_actions=("approve",),
        consequences={"approve": "Go"},
        subject={**gate1_subject(reuse=True), "plan_id": _UID3},
        agent_notes=(
            AgentNote(role="reference_planner", text="Selected GRCh38", run_event_id=_UID1),
        ),
    )
    g1_parsed = parse_gate1_subject(g1_rev)
    assert g1_parsed.projected_work == "1x GPU fq2bam"
    assert g1_parsed.reuses_stage2_outputs is True
    assert g1_parsed.cost_display == "$1.50"

    g2_rev = g1_rev.validated_copy(
        update={
            "kind": "gate2",
            "stage": "investigation",
            "subject": {
                **gate2_subject(ambiguous=True),
                "items": [
                    {
                        "target_id": "t1",
                        "label": "rs1",
                        "claim_id": "1" * 64,
                        "verdict": "verified",
                        "status": "variant_present",
                    },
                    {
                        "target_id": "t-amb",
                        "label": "rs4149056",
                        "claim_id": "a" * 64,
                        "verdict": "verified",
                        "status": "ambiguous_finding",
                    },
                    {
                        "target_id": "t3",
                        "label": "rs999",
                        "claim_id": "3" * 64,
                        "verdict": "unresolvable",
                        "status": "unresolvable",
                    },
                ],
                "initiators": ["agent", "policy"],
                "flagged_count": 1,
                "flagged_targets": ["t1"],
                "unverified_groups": [
                    {
                        "verdict": "unresolvable",
                        "differences": ["assembly_differs"],
                        "targets": [
                            {
                                "target_id": "t3",
                                "label": "rs999",
                                "note": "no match",
                                "stated_assembly": None,
                            }
                        ],
                    }
                ],
                "table_summary": {
                    "status_counts": {
                        "variant_present": 1,
                        "ambiguous_finding": 1,
                        "unresolvable": 1,
                    },
                    "total_targets": 3,
                    "reference_genome": "GRCh38.p14",
                    "contigs": [],
                    "depth_range": None,
                    "gq_range": None,
                    "thresholds": {"minimum_depth": 10, "minimum_genotype_quality": 20},
                },
            },
        }
    )
    g2_parsed = parse_gate2_subject(g2_rev)
    assert len(g2_parsed.unverified_groups) == 1
    assert g2_parsed.unverified_groups[0].differences == ("assembly_differs",)
    assert g2_parsed.all_target_ids == ("t1", "t-amb", "t3")

    g3_rev = g1_rev.validated_copy(
        update={
            "kind": "gate3",
            "stage": "reporting",
            "subject": {
                **gate3_subject(
                    _DIGEST,
                    report_id=_UID3,
                    synthesis=ExplanatorySynthesis(
                        report_id=_UID3,
                        basis_digest=_DIGEST,
                        narrative="Summary prose",
                        disclaimer="Not facts",
                    ).model_dump(mode="json"),
                ),
                "items": [
                    {**i.model_dump(mode="json"), "evidence_digest": _DIGEST}
                    for i in g2_parsed.items
                ],
                "entry_count": 3,
            },
        }
    )
    g3_parsed = parse_gate3_subject(g3_rev)
    assert g3_parsed.entry_count == 3
    assert g3_parsed.has_synthesis is True

    real_digest = DigestLine(
        request_number=3,
        tool_name="read_paper_window",
        args="start=0,chars=6000",
        status="succeeded",
        note="found 2 rsIDs",
        times=2,
    )
    agent_rev = g1_rev.validated_copy(
        update={
            "kind": "agent_work",
            "subject": {
                **agent_subject(),
                "role": "paper_reader",
                "cause": "question",
                "continue_count": 2,
                "journey_digest": [real_digest.model_dump(mode="json")],
                "question": {
                    "found_so_far": "2 rsIDs",
                    "conflict": "two assemblies mentioned",
                    "question": "Which assembly?",
                },
            },
        }
    )
    ap = parse_agent_pause_subject(agent_rev)
    assert ap.continue_count == 2
    assert ap.question is not None
    assert ap.question.found_so_far == "2 rsIDs"
    assert ap.question.question == "Which assembly?"
    assert ap.question.conflict == "two assemblies mentioned"
    assert (
        "#3 read_paper_window(start=0,chars=6000) -> succeeded (x2) — found 2 rsIDs"
        in ap.journey_digest[0].format_line()
    )

    hb_obs = JobObservation(job_id="j1", name="fq2bam", status="running")
    assert isinstance(parse_sse_frame("heartbeat", hb_obs.model_dump_json()), HeartbeatSseEvent)
    assert parse_sse_frame("unknown", "{}") is None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@asynccontextmanager
async def _running_api(
    tmp_path: Path, *, user: User | None = None, executor: Any = None
) -> AsyncIterator[str]:
    settings = Settings(data_dir=tmp_path)
    app = create_app(settings, executor=executor, poll_interval=0.05)
    port = _free_port()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    base_url = f"http://127.0.0.1:{port}"
    try:
        while not server.started:
            await asyncio.sleep(0.02)
        yield base_url
    finally:
        # Close active NiceGUI page/SSE client before stopping Uvicorn so graceful ASGI
        # lifespan shutdown (runner.shutdown()) completes cleanly without hitting timeout (#39).
        if user is not None and user.client is not None:
            user.client.delete()
            await asyncio.sleep(0.05)
        server.should_exit = True
        await task


@pytest.mark.parametrize("operation", ["get", "resume", "review", "stream"])
async def test_status_for_another_run_never_replaces_the_researcher_selection(
    operation: str,
) -> None:
    from traceome.interfaces.api.models import RunStatusEvent

    status = RunStatusView(
        run_id=_UID2,
        run_path=_PATH,
        mode="demo",
        bucket="demo-bucket",
        state="ready",
        milestones=RunMilestones(),
    )
    payload = status.model_dump_json()
    if operation == "stream":
        data = RunStatusEvent(status=status, active=False).model_dump_json()
        payload = f"event: status\ndata: {data}\n\n"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=payload))
    async with aclosing(ControlPlaneClient(transport=transport)) as client:
        with pytest.raises(ApiError, match="run_changed"):
            if operation == "get":
                await client.get_run(_UID1)
            elif operation == "resume":
                await client.resume_run(_UID1)
            elif operation == "review":
                await client.submit_review(
                    _UID1, ReviewDecisionBody(request_event_id=_UID3, action="approve")
                )
            else:
                async for _ in client.stream_events(_UID1):
                    pytest.fail("A status from another run reached the controls")


@pytest.mark.parametrize("missing", [0, 1, 2])
async def test_a_failed_question_shows_only_known_usage(user: User, missing: int) -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={
                "error": "runtime_unavailable",
                "detail": "Private provider message",
                "reader_usage": {
                    "requests": 2,
                    "unmeasured_requests": missing,
                    "input_tokens": 10 * (2 - missing),
                    "output_tokens": 5 * (2 - missing),
                },
            },
        )

    register_pages(lambda: ControlPlaneClient(transport=httpx.MockTransport(refused)))
    response = await user.http_client.post(
        f"/workspace/{_UID1}/explore",
        json={"revision": "a" * 64, "question": "Private query"},
        headers={"X-TraceOme-Explore": "1"},
    )
    assert response.status_code == 503
    note = response.json()["detail"]
    assert "Private" not in note and "2 model responses" in note
    assert ("lower bound" in note) == (missing < 2)
    assert ("input tokens" in note) == (missing < 2)
    if missing:
        assert f"Usage not reported · {missing}" in note


def test_stream_only_retries_transient_failures() -> None:
    for status in (400, 401, 403, 404, 409, 422):
        assert not ApiError(status, "refused", "Stop").retry_stream
    assert not ApiError(502, "invalid_response", "Stop").retry_stream
    for status in (408, 429, 500, 502, 503):
        assert ApiError(status, "control_plane_unavailable", "Retry").retry_stream


@pytest.mark.parametrize("request_kind", ["status", "review", "stream"])
async def test_control_plane_failures_do_not_expose_transport_details(request_kind: str) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private host", request=request)

    async with aclosing(ControlPlaneClient(transport=httpx.MockTransport(fail))) as client:
        with pytest.raises(ApiError) as error:
            if request_kind == "status":
                await client.get_run(_UID1)
            elif request_kind == "review":
                await client.submit_review(
                    _UID1, ReviewDecisionBody(request_event_id=_UID2, action="approve")
                )
            else:
                await anext(client.stream_events(_UID1))
        assert error.value.status_code == 502
        assert error.value.code == "control_plane_unavailable"
        assert "private host" not in str(error.value)


@pytest.mark.parametrize("status", [200, 502])
async def test_control_plane_rejects_unrecognized_messages_without_echoing_them(
    status: int,
) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(status, text="private proxy message"))
    async with aclosing(ControlPlaneClient(transport=transport)) as client:
        with pytest.raises(ApiError) as error:
            await client.get_run(_UID1)
        assert error.value.status_code == 502
        assert "private" not in str(error.value)


@pytest.mark.asyncio
async def test_api_paper_upload_and_demo_run_over_client(tmp_path: Path) -> None:
    async with _running_api(tmp_path) as base_url:
        client = ControlPlaneClient(base_url)
        try:
            up1, up2 = await asyncio.gather(
                client.upload_paper(
                    "../../my paper.txt", b"Variant rs4149056 on chr12.", "text/plain"
                ),
                client.upload_paper(
                    "../../my paper.txt", b"Variant rs4149056 on chr12.", "text/plain"
                ),
            )
            assert (tmp_path / "uploads" / "papers" / up1.upload_id).exists()
            assert up1.upload_id == up2.upload_id
            assert ".." not in up1.filename
            assert "/" not in up1.upload_id
            assert up1.filename.endswith(".txt")

            with pytest.raises(ApiError) as bad_ext:
                await client.upload_paper("bad.exe", b"nope")
            assert bad_ext.value.status_code == 400
            assert bad_ext.value.code == "paper_refused"

            with pytest.raises(ApiError) as empty_err:
                await client.upload_paper("empty.pdf", b"")
            assert empty_err.value.status_code == 400

            started = await client.start_demo_run(StartDemoRunBody(requested_by="dr-test"))
            assert started.mode == "demo"

            seen_feed = False
            paused_status: RunStatusView | None = None
            async for ev in client.stream_events(started.run_id, levels=("key", "step")):
                if isinstance(ev, FeedSseEvent):
                    seen_feed = True
                elif (
                    isinstance(ev, StatusSseEvent)
                    and ev.event.status
                    and ev.event.status.state == "paused"
                    and not ev.event.active
                ):
                    paused_status = ev.event.status
                    break
            assert seen_feed is True
            assert paused_status is not None
            assert paused_status.pending_review is not None
            assert paused_status.pending_review.kind == "gate1"

            bad_rev = await client.submit_review(
                started.run_id,
                ReviewDecisionBody(
                    request_event_id=paused_status.pending_review.request_event_id,
                    action="amend",
                    payload={"execution_choices": {"h100_disk_gib": 10}},
                ),
            )
            val_status: RunStatusView | None = None
            async for ev in client.stream_events(started.run_id, levels=("key",)):
                if (
                    isinstance(ev, StatusSseEvent)
                    and ev.event.status
                    and ev.event.status.state == "paused"
                    and not ev.event.active
                    and ev.event.status.pending_review is not None
                    and ev.event.status.pending_review.kind == "amendment_validation"
                ):
                    val_status = ev.event.status
                    break
            assert val_status is not None
            assert val_status.pending_review is not None

            _ = bad_rev
            await client.submit_review(
                started.run_id,
                ReviewDecisionBody(
                    request_event_id=val_status.pending_review.request_event_id,
                    action="amend",
                    payload=build_gate1_amendment(h100_disk_gib=300),
                ),
            )
            corrected_gate1: RunStatusView | None = None
            async for ev in client.stream_events(started.run_id, levels=("key",)):
                if (
                    isinstance(ev, StatusSseEvent)
                    and ev.event.status
                    and ev.event.status.state == "paused"
                    and not ev.event.active
                    and ev.event.status.pending_review is not None
                    and ev.event.status.pending_review.kind == "gate1"
                ):
                    corrected_gate1 = ev.event.status
                    break
            assert corrected_gate1 is not None
            assert corrected_gate1.pending_review is not None
            params = corrected_gate1.pending_review.subject.get("parameters")
            assert isinstance(params, dict) and params.get("h100_disk_gib") == 300

            gate1_feed_seq: int | None = None
            async for ev in client.stream_events(started.run_id, levels=("key",)):
                if isinstance(ev, FeedSseEvent) and ev.item.needs_you:
                    gate1_feed_seq = ev.item.seq
                elif isinstance(ev, StatusSseEvent):
                    break
            assert gate1_feed_seq is not None

            await client.submit_review(
                started.run_id,
                ReviewDecisionBody(
                    request_event_id=corrected_gate1.pending_review.request_event_id,
                    action="approve",
                ),
            )
            reconciled_cleared = False
            async for ev in client.stream_events(
                started.run_id, levels=("key",), after_seq=gate1_feed_seq
            ):
                if isinstance(ev, FeedSseEvent) and ev.item.seq == gate1_feed_seq:
                    assert ev.item.needs_you is False
                    reconciled_cleared = True
                    break
            assert reconciled_cleared is True
        finally:
            await client.aclose()


def test_api_models_import_is_lazy_without_control_plane() -> None:
    """A3: importing traceome.interfaces.api.models never initializes FastAPI/service/runtime/demo."""
    code = (
        "import sys; import traceome.interfaces.api.models; "
        "forbidden = {'fastapi', 'traceome.interfaces.api.app', 'traceome.interfaces.service', "
        "'traceome.interfaces.runtime', 'traceome.interfaces.demo'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'eagerly imported: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_cli_web_subcommand_parses() -> None:
    parser = build_parser()
    args = parser.parse_args(["web", "--api-url", "http://127.0.0.1:9000", "--port", "8090"])
    assert args.command == "web"
    assert args.api_url == "http://127.0.0.1:9000"
    assert args.port == 8090


async def _wait_for_text(user: User, text: str, *, timeout: float = 15.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            await user.should_see(text)
            return
        except AssertionError:
            if asyncio.get_running_loop().time() >= deadline:
                raise
            await asyncio.sleep(0.1)


async def _wait_for_not_see(
    user: User, *, text: str = "", marker: str = "", timeout: float = 15.0
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            await user.should_not_see(content=text, marker=marker, retries=1)
            return
        except AssertionError:
            if asyncio.get_running_loop().time() >= deadline:
                raise
            await asyncio.sleep(0.1)


async def _wait_for_enabled_button(user: User, marker: str, *, timeout: float = 15.0) -> None:
    """Wait until a review/action button is rendered and enabled (SSE active=False)."""
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        buttons = list(user.find(kind=ui.button, marker=marker).elements)
        if buttons and all(btn.enabled for btn in buttons):
            return
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"Button {marker!r} did not become enabled within {timeout}s")
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_report_decisions_focus_the_omitted_items(user: User, tmp_path: Path) -> None:
    def amended_report() -> PublishedReportView:
        service = RunService(Settings(data_dir=tmp_path))
        try:
            hints = service.demo_command().target_hints[:4]
            state = service.start_run(
                service.demo_command(target_hints=hints, review_checkpoint="Review the list.")
            )
            edits: list[dict[str, JsonValue]] = [
                {},
                {"drop_targets": ["T-0001"]},
                {},
                {"excluded_target_ids": ["T-0002"]},
                {
                    "comparison": {
                        "question": "Which included targets call their requested ALT?",
                        "target_ids": "all",
                        "left": {"test": "calls_alt"},
                        "operation": "only",
                    }
                },
                {},
            ]
            for payload in edits:
                assert state.pending_review
                state = service.submit_review(
                    SubmitReviewCommand(
                        run_id=state.run_id,
                        request_event_id=state.pending_review.request_event_id,
                        decided_by="Reviewer",
                        action="amend" if payload else "approve",
                        payload=payload,
                        reason="Check the revised selection.",
                    )
                )
            report = service.get_report(state.run_id)
            assert report.kind == "published" and report.sections.entry_count == 2
            return report
        finally:
            service.close()

    report = await asyncio.to_thread(amended_report)
    async with _running_api(tmp_path, user=user) as base_url:
        register_pages(lambda: ControlPlaneClient(base_url))
        doc = await user.http_client.get(f"/reports/{report.run_id}", follow_redirects=True)
        path = f"/?run={report.run_id}&anchor={report.report_id}&omitted=true"
        assert path.replace("&", "&amp;") in doc.text
        desk = f"/workspace/{report.run_id}"
        home = await user.http_client.get("/")
        assert home.status_code == 200 and desk in home.text
        page = await user.http_client.get(desk)
        assert page.status_code == 200 and "hx-boost" in page.text
        for view in (page, doc):
            assert "T-0001 · Comparison · Does not match" in view.text
            assert "T-0003 · Comparison · Unresolved" in view.text
        assert page.headers["cache-control"] == "no-store"
        assert 'hx-history="false"' in page.text and "Under construction" not in page.text
        explore = f"{desk}/explore"
        assert f'href="{explore}"' in page.text
        tab = await user.http_client.get(explore)
        assert (
            tab.status_code == 200 and "Published findings" in tab.text and "Read-only" in tab.text
        )
        assert tab.headers["cache-control"] == "no-store"
        assert "script-src 'self'" in tab.headers["content-security-policy"]
        assert (await user.http_client.get(f"{explore}?at=1")).status_code == 400
        async with aclosing(ControlPlaneClient(base_url)) as plane:
            snapshot = await plane.get_exploration(report.run_id)
        assert snapshot.row_count == 2 and snapshot.revision in tab.text
        body = {"revision": snapshot.revision, "question": "Which targets were excluded?"}
        assert (await user.http_client.post(explore, json=body)).status_code == 403
        headers = {"X-TraceOme-Explore": "1"}
        foreign = await user.http_client.post(
            explore, json=body, headers={**headers, "Sec-Fetch-Site": "cross-site"}
        )
        assert foreign.status_code == 403
        invalid = await user.http_client.post(
            explore, json={**body, "question": "x" * 601}, headers=headers
        )
        assert invalid.status_code == 422
        response = await user.http_client.post(explore, json=body, headers=headers)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        answer = response.json()
        assert answer["run_id"] == report.run_id and answer["revision"] == snapshot.revision
        assert "T-0002" in str(answer["cards"]) and report.sections.unreported[0].label in str(
            answer["cards"]
        )
        assert page.text.count('class="jstage"') == 4
        assert page.text.count('class="finding"') == 2
        assert "1 removed" in page.text and "1 excluded" in page.text
        for phase in ("planning", "execution", "investigation", "reporting"):
            stage = await user.http_client.get(
                f"{desk}?stage={phase}", headers={"HX-Request": "true"}
            )
            assert stage.status_code == 200 and f'data-stage="{phase}"' in stage.text
            assert "<!doctype" not in stage.text and 'id="desk"' in stage.text
            if phase == "investigation":
                assert "Selection changes <span>2 items" in stage.text
                assert "Renumbered 3" in stage.text and "Approved 4" in stage.text
                assert stage.text.count('class="finding"') == 2
        shifts = await user.http_client.get(f"{desk}?stage=investigation&tab=renumbered")
        assert shifts.status_code == 200 and shifts.text.count('class="finding"') == 3
        assert "Row 2 → 1" in shifts.text
        first = await user.http_client.get(f"{desk}?at=1")
        assert first.status_code == 200 and 'data-stage="planning"' in first.text
        assert 'class="finding"' not in first.text and "Publish this" not in first.text
        assert "/controls?" not in first.text and explore not in first.text
        assert (await user.http_client.get(f"{desk}?stage=reporting&at=1")).status_code == 409
        assert (await user.http_client.get(f"{desk}?at=3&at=4")).status_code == 400
        assert (await user.http_client.get(f"{desk}?event={_UID2}")).status_code == 404
        stale = f"{desk}?anchor={_UID2}&stage=investigation"
        assert (await user.http_client.get(stale)).status_code == 409
        watch = await user.http_client.get(
            stale, headers={"HX-Request": "true", "X-Journey-Version": 'W/"older"'}
        )
        assert watch.status_code == 204 and watch.headers["HX-Trigger"] == "journey:changed"
        assert watch.content == b""
        async with aclosing(ControlPlaneClient(base_url)) as client:
            history = await client.get_item_trace(report.run_id, anchor_id=report.report_id)
            journey = await client.get_journey(report.run_id)
        assert journey is not None
        first_gate = next(i for i in journey.view.feed.items if i.review_kind == "gate2")
        historical = await user.http_client.get(f"{desk}?at={first_gate.seq}&play=1")
        assert historical.status_code == 200 and 'data-stage="investigation"' in historical.text
        assert 'id="replay-tick"' not in historical.text
        assert 'data-seq="' + str(first_gate.seq + 1) + '"' not in historical.text
        assert "Review and decide" not in historical.text and "/controls?" not in historical.text
        await user.open(
            f"/controls?run={report.run_id}&workspace=true&review={first_gate.event_id}"
        )
        await _wait_for_text(user, "This review has already changed.")
        await user.should_not_see(marker="btn-action-approve")
        removed = report.sections.unreported[0]
        why = await user.http_client.get(
            f"{desk}?stage=investigation&anchor={report.report_id}&item={removed.claim_id}"
        )
        assert why.status_code == 200 and removed.label.replace(">", "&gt;") in why.text
        assert "Removed" in why.text and "Check the revised selection." in why.text
        transport = httpx.MockTransport(
            lambda _: httpx.Response(200, text=history.model_dump_json())
        )
        async with aclosing(ControlPlaneClient(base_url, transport=transport)) as replay:
            with pytest.raises(ApiError, match="trace_changed"):
                await replay.get_item_trace(report.run_id, anchor_id=_UID2)
            with pytest.raises(ApiError, match="trace_changed"):
                await replay.get_item_trace(
                    report.run_id,
                    anchor_id=report.report_id,
                    claim_id=report.sections.unreported[0].claim_id,
                )
        await user.open(path)
        await _wait_for_text(user, "Removed and excluded items · 2")
        (picker,) = user.find(kind=ui.select, marker="trace-item").elements
        assert isinstance(picker, ui.select) and isinstance(picker.options, dict)
        assert set(picker.options.values()) == {
            f"Removed · {report.sections.unreported[0].label}",
            f"Excluded · {report.sections.excluded_targets[0].label}",
        }
        for key, label in picker.options.items():
            picker.set_value(key)
            await _wait_for_text(
                user,
                "Removed · last table shown"
                if label.startswith("Removed")
                else "Excluded from this report",
            )
        user.find(marker="trace-close").click()
        await user.open(path.replace(report.report_id, _UID2))
        await _wait_for_text(user, "This item link belongs to an earlier review")
        await user.should_not_see(marker="trace-close")


async def test_small_screen_leaves_run_controls_uncovered(user: User, tmp_path: Path) -> None:
    user.javascript_rules[re.compile(".*__IS_DRAWER_OPEN__")] = lambda _: False
    async with _running_api(tmp_path, user=user) as base_url:
        register_pages(lambda: ControlPlaneClient(base_url))
        await user.open("/controls")
        await _wait_for_text(user, "Welcome to TraceOme")
        (runs,) = user.find(kind=ui.left_drawer).elements
        (feed,) = user.find(kind=ui.right_drawer).elements
        async with asyncio.timeout(3):
            while runs.value is None or feed.value is None:
                await asyncio.sleep(0.01)
        assert runs.value is False and feed.value is False
        user.find(kind=ui.button, content="Feed").click()
        assert feed.value is True and runs.value is False


@pytest.mark.asyncio
async def test_nicegui_demo_run_full_flow_to_published_report(user: User, tmp_path: Path) -> None:
    """Launch a demo run in the NiceGUI workspace, walk Gate 1 -> Gate 2/3 -> published Report."""
    async with _running_api(tmp_path, user=user) as base_url:
        register_pages(lambda: ControlPlaneClient(base_url))

        await user.open("/controls?workspace=true")
        await _wait_for_text(user, "Launch Demo Run")
        await user.should_not_see("Welcome to TraceOme")
        await user.open("/controls")
        await _wait_for_text(user, "TraceOme")
        await _wait_for_text(user, "Launch Demo Run")
        await _wait_for_text(user, "live run celegans-e2e-m19b")
        assert all(
            button.text or button.props.get("aria-label")
            for button in user.find(kind=ui.button).elements
        )

        user.find(marker="btn-launch-demo").click()

        await _wait_for_text(user, "Gate 1 · Execution Plan Review")
        await _wait_for_text(user, "Agent Notes (model prose — not code facts)")
        await _wait_for_text(user, "needs you")
        await user.should_see(marker="gate1-gpu-rates")
        await _wait_for_text(user, "Spot GPU $0.79/h · pulled 2026-12-07T09:00:00Z")
        await _wait_for_text(user, "On-demand GPU $4.50/h")
        await _wait_for_text(user, "Spot rates are uncapped")

        await _wait_for_enabled_button(user, "btn-action-approve")
        user.find(marker="btn-action-approve").click()

        await _wait_for_text(user, "Gate 2 · Investigation Review")
        await _wait_for_enabled_button(user, "btn-action-approve")
        await user.should_see(marker="investigation-findings")
        user.find(marker="trace-open").click()
        await _wait_for_text(user, "Item history")
        await _wait_for_text(user, "Recorded checks")
        await _wait_for_text(user, "Inclusion and review")
        await user.should_see(marker="trace-selection")
        await user.should_see(marker="trace-origin")
        await _wait_for_text(user, "Selected at Gate 1")
        (gate_link,) = user.find(marker="trace-permalink-gate2").elements
        review_url = str(gate_link.props["href"])
        assert "?run=" in review_url and "&anchor=" in review_url and "&claim=" in review_url
        user.find(marker="trace-close").click()
        user.find(marker="btn-action-approve").click()

        await _wait_for_text(user, "Gate 3 · Report Publication Review")
        await _wait_for_text(user, "Frozen Draft Report")
        # The draft loads asynchronously after Gate 3 opens.
        await _wait_for_enabled_button(user, "btn-action-approve")
        await user.should_see(marker="gate3-draft-report")
        await user.should_see(marker="investigation-findings")
        await user.should_see(marker="trace-open")
        (draft_link,) = user.find(marker="browse-report-entries").elements
        draft_path = str(draft_link.props["href"])
        draft = await user.http_client.get(draft_path)
        assert draft.status_code == 200 and "Review draft" in draft.text
        assert "Investigation findings · full report" in draft.text
        assert "Grouped 49 observed rows" not in draft.text
        assert "The Journey keeps the investigator" in draft.text
        assert draft.headers["cache-control"] == "no-store"
        with user.scope(marker="gate3-draft-report"):
            await _wait_for_not_see(user, text="Loading frozen draft report…")
            await _wait_for_text(user, "TraceOme Grounded Report")
        user.find(marker="btn-action-approve").click()

        await _wait_for_text(user, "Grounded Report")
        await _wait_for_text(user, "Key Decision Flow")
        await _wait_for_text(user, "Run Actuals")
        await _wait_for_text(user, "Artifacts")
        await _wait_for_text(user, "No usable call")
        with user.scope(marker="report-group-low_confidence"):
            await _wait_for_text(
                user,
                "expected G>C · observed G>C,<NON_REF> · NC_003281.10:2170262 · "
                "File GT 1/1 · DP 2 · GQ 6 · No genotype conclusion",
            )
        await _wait_for_not_see(user, text="Agent note (investigation_agent):")
        (browser_link,) = user.find(marker="browse-report-entries").elements
        report_path = str(browser_link.props["href"])
        assert "basis_digest=" in report_path
        assert (await user.http_client.get(draft_path)).status_code == 409
        latest = await user.http_client.get(report_path.split("?")[0], follow_redirects=False)
        assert latest.status_code == 307 and latest.headers["location"] == report_path
        page = await user.http_client.get(report_path + "&outcome=no_coverage&group_by=target")
        assert page.status_code == 200 and "6 of 49" in page.text
        assert "Position only" in page.text and "Demo" in page.text
        assert page.text.count('class="finding"') == 6
        assert "Why this item?" in page.text and "Raw GT field" in page.text
        assert "Source text" in page.text and "File GT" in page.text
        assert "No paper line" in page.text and "No usable call" in page.text
        assert "Genotype quality" in page.text and "DP ≥ 10" in page.text
        assert (await user.http_client.get(report_path + "&search=old-query")).status_code == 400
        escaped = await user.http_client.post(report_path, data={"search": "<example>"})
        assert "&lt;example&gt;" in escaped.text and "<example>" not in escaped.text
        assert "No findings match" in escaped.text
        assert (await user.http_client.get(report_path + "&target=wrong")).status_code == 400
        assert (await user.http_client.get(report_path + "&limit=1&limit=2")).status_code == 400
        user.find(marker="trace-open").click()
        await user.should_see(marker="trace-permalink-published", retries=150)
        await _wait_for_text(user, "Publication approved")
        await _wait_for_text(user, "Original question")
        (report_link,) = user.find(marker="trace-permalink-published").elements
        published_url = str(report_link.props["href"])
        assert published_url != review_url
        user.find(marker="trace-close").click()

        await user.open(published_url)
        await user.should_see(marker="trace-permalink-published", retries=150)
        await _wait_for_text(user, "Item history")
        await _wait_for_text(user, "Publication approved")
        await user.should_not_see(marker="trace-item")
        (reopened,) = user.find(marker="trace-permalink-published").elements
        assert reopened.props["href"] == published_url
        await user.open(review_url)
        await _wait_for_text(user, "This item link belongs to an earlier review")
        await user.should_not_see(marker="trace-close")
        await user.open(published_url.split("&anchor=")[0] + "&claim=" + "a" * 64)
        await _wait_for_text(user, "This item link is incomplete")
        await user.should_not_see(marker="trace-close")

        await user.open("/controls")
        await _wait_for_text(user, "Launch Demo Run")
        user.find(marker="demo-reuse").click()
        user.find(marker="btn-launch-demo").click()
        await _wait_for_text(user, "Gate 1 · Execution Plan Review")
        await user.should_see(marker="gate1-reuse-source")
        await user.should_see(marker="gate1-reuse-receipt")
        await _wait_for_text(user, "Stage 2 path: Reuse earlier run")
        await _wait_for_enabled_toggle(user, "gate1-stage2-toggle")
        assert not _toggle(user, "gate1-gpu-toggle").enabled

        _toggle(user, "gate1-stage2-toggle").value = "full"
        await _wait_for_text(user, "Stage 2 path: Reuse prepared S3 reference")
        await _wait_for_enabled_toggle(user, "gate1-gpu-toggle")
        assert _toggle(user, "gate1-stage2-toggle").value == "full"
        _toggle(user, "gate1-gpu-toggle").value = "on_demand"
        await _wait_for_text(user, "Parabricks (on_demand)")

        await _wait_for_enabled_toggle(user, "gate1-stage2-toggle")
        _toggle(user, "gate1-stage2-toggle").value = "reuse"
        await _wait_for_text(user, "Stage 2 path: Reuse earlier run")
        assert _toggle(user, "gate1-stage2-toggle").value == "reuse"
        assert not _toggle(user, "gate1-gpu-toggle").enabled


def _toggle(user: User, marker: str) -> ui.toggle:
    (toggle,) = user.find(kind=ui.toggle, marker=marker).elements
    return toggle


async def _wait_for_enabled_toggle(user: User, marker: str, *, timeout: float = 15.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            if _toggle(user, marker).enabled:
                return
        except (AssertionError, ValueError):
            pass  # the Gate 1 card is re-rendering
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"Toggle {marker!r} did not become enabled within {timeout}s")
        await asyncio.sleep(0.05)


class _FakeControlPlaneClient(ControlPlaneClient):
    """Deterministic in-memory client for testing SSE heartbeats, agent_work Q&A, and 409 run_busy."""

    def __init__(self, status: RunStatusView, *, busy_on_submit: bool = False) -> None:
        self._status = status
        self._busy_on_submit = busy_on_submit
        self.active = False
        self.submitted: list[ReviewDecisionBody] = []
        self.submit_attempts: int = 0

    async def aclose(self) -> None:
        return None

    async def get_options(self) -> Any:
        from traceome.interfaces.commands import RunOptions

        return RunOptions(
            version="0.1.0",
            env="test",
            data_dir="/tmp",
            default_model_name="test-model",
            requested_by="dr-researcher",
            live_ready=False,
        )

    async def list_runs(self) -> list[Any]:
        from traceome.interfaces.commands import RunSummary

        return [
            RunSummary(
                run_id=self._status.run_id,
                sample_id="S-TEST",
                research_question="Check rs4149056",
                mode="demo",
                state=self._status.state,
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
                active=False,
            )
        ]

    async def get_run(self, run_id: str) -> tuple[RunStatusView, bool]:
        return self._status, self.active

    async def submit_review(self, run_id: str, body: ReviewDecisionBody) -> RunStatusView:
        self.submit_attempts += 1
        if self._busy_on_submit:
            raise ApiError(409, "run_busy", "run is already advancing")
        self.submitted.append(body)
        return self._status

    async def stream_events(
        self,
        run_id: str,
        *,
        levels: Any = ("key", "step", "quiet"),
        after_seq: int = 0,
    ) -> AsyncIterator[Any]:
        from traceome.interfaces.api.models import RunStatusEvent

        yield FeedSseEvent(
            item=FeedItem(
                seq=1,
                event_id=_UID1,
                event_type="ReferenceSelected",
                occurred_at="2026-12-05T00:00:00Z",
                phase="planning",
                level="step",
                title="Reference selected",
                stale_reason="researcher_amended_reference",
                supersedes_event_id=_UID2,
            )
        )
        yield HeartbeatSseEvent(
            observation=JobObservation(
                job_id="pb-99",
                name="parabricks-fq2bam",
                status="running",
                detail="aligning reads",
            )
        )
        yield StatusSseEvent(event=RunStatusEvent(status=self._status, active=False))


async def test_failed_report_read_ends_loading_and_offers_an_explicit_retry(user: User) -> None:
    status = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="completed",
        milestones=RunMilestones(),
    )
    attempts: list[str] = []

    class DelayedReport(_FakeControlPlaneClient):
        async def get_report(self, run_id: str) -> ReportView:
            attempts.append(run_id)
            raise ApiError(503, "report_incomplete", f"Retry {len(attempts)}")

    register_pages(lambda: DelayedReport(status))
    await user.open(f"/controls?run={_UID1}")
    await _wait_for_text(user, "Report load failed")
    await user.should_not_see("Loading the published report")
    user.find(marker="retry-report").click()
    await _wait_for_text(user, "Retry 2")
    assert attempts == [_UID1, _UID1]


async def test_repeat_of_open_review_does_not_hide_an_accepted_decision(user: User) -> None:
    from traceome.interfaces.api.models import RunStatusEvent

    before = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="paused",
        pending_review=PendingReviewView(
            request_event_id=_UID2,
            request_id=_UID3,
            kind="gate1",
            stage="planning",
            reason="Ready",
            legal_actions=("approve", "abort"),
            consequences={"approve": "Go", "abort": "Stop"},
            subject=gate1_subject(),
        ),
        milestones=RunMilestones(),
    )
    sent, repeated = asyncio.Event(), asyncio.Event()

    class Reconnected(_FakeControlPlaneClient):
        async def submit_review(self, run_id: str, body: ReviewDecisionBody) -> RunStatusView:
            self.submitted.append(body)
            sent.set()
            await repeated.wait()
            return before.model_copy(update={"state": "ready", "pending_review": None})

        async def stream_events(
            self, run_id: str, *, levels: Any = ("key", "step", "quiet"), after_seq: int = 0
        ) -> AsyncIterator[Any]:
            await sent.wait()
            yield StatusSseEvent(event=RunStatusEvent(status=before, active=False))
            repeated.set()
            await asyncio.Event().wait()

    client = Reconnected(before)
    register_pages(lambda: client)
    await user.open(f"/controls?run={_UID1}")
    await _wait_for_enabled_button(user, "btn-action-approve")
    user.find(marker="btn-action-approve").click()
    await asyncio.wait_for(repeated.wait(), 2)
    await _wait_for_text(user, "Run advancing in background", timeout=2)
    await user.should_not_see("Gate 1 · Execution Plan Review")
    assert len(client.submitted) == 1


async def test_controls_leave_loading_state_when_the_connection_breaks(user: User) -> None:
    def disconnected(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private host", request=request)

    class DisconnectedClient(_FakeControlPlaneClient):
        async def get_run(self, run_id: str) -> tuple[RunStatusView, bool]:
            transport = httpx.MockTransport(disconnected)
            async with aclosing(ControlPlaneClient(transport=transport)) as client:
                return await client.get_run(run_id)

    status = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="ready",
        milestones=RunMilestones(),
    )
    register_pages(lambda: DisconnectedClient(status))
    await user.open(f"/controls?run={_UID1}")
    await _wait_for_text(user, "Could not open run (control_plane_unavailable)")
    await user.should_not_see("Loading run…")
    await user.should_not_see("private host")


@pytest.mark.asyncio
async def test_journey_link_keeps_the_full_event_identity_on_refresh(user: User) -> None:
    status = RunStatusView(
        run_path=_PATH,
        run_id=_UID3,
        mode="demo",
        bucket="demo-bucket",
        state="ready",
        milestones=RunMilestones(),
    )
    fake = _FakeControlPlaneClient(status)
    register_pages(lambda: fake)
    await user.open(f"/controls?run={_UID3}&event={_UID1}")
    await _wait_for_text(user, "1 / 1 events")
    await _wait_for_text(user, "ReferenceSelected")
    search = next(iter(user.find(kind=ui.input, marker="journey-search").elements))
    assert isinstance(search, ui.input) and search.value == _UID1
    search.value = _UID2
    await _wait_for_text(user, "No matching events at the selected levels.")
    search.value = "#1"
    await _wait_for_text(user, "1 / 1 events")
    assert not fake.submitted


@pytest.mark.asyncio
@pytest.mark.parametrize("still_active", [True, False])
async def test_nicegui_agent_pause_heartbeat_lineage_and_409_busy(
    user: User, still_active: bool
) -> None:
    """Verify SSE heartbeat bar, stale_reason lineage, agent_work Q&A chips, and 409 run_busy."""
    agent_review = PendingReviewView(
        request_event_id=_UID1,
        request_id=_UID2,
        kind="agent_work",
        stage="planning",
        reason="Agent paper_reader paused (question): clarify assembly",
        legal_actions=("continue", "abort"),
        consequences={"continue": "Send answer to agent", "abort": "Stop run"},
        subject={
            **agent_subject(),
            "role": "paper_reader",
            "cause": "question",
            "continue_count": 1,
            "journey_digest": [
                DigestLine(
                    request_number=1,
                    tool_name="read_window",
                    args="page=1",
                    status="succeeded",
                    note="page 1",
                ).model_dump(mode="json")
            ],
            "question": {
                "found_so_far": "Found 2 candidate builds in Methods",
                "conflict": "Abstract says GRCh37, Table 1 says GRCh38",
                "question": "Use GRCh38 or GRCh37?",
            },
        },
        agent_notes=(
            AgentNote(role="paper_reader", text="Paper cites both builds", run_event_id=_UID1),
        ),
    )
    status = RunStatusView(
        run_path=_PATH,
        run_id=_UID3,
        mode="demo",
        bucket="demo-bucket",
        state="paused",
        pending_review=agent_review,
        milestones=RunMilestones(),
    )
    fake = _FakeControlPlaneClient(status, busy_on_submit=True)
    register_pages(lambda: fake)

    await user.open(f"/controls?run={_UID3}")
    await _wait_for_text(user, "Agent Pause · Researcher Input Needed")
    await _wait_for_text(user, "Continue count: 1")
    await _wait_for_text(user, "Found so far: Found 2 candidate builds in Methods")
    await _wait_for_text(user, "Use GRCh38 or GRCh37?")
    await _wait_for_text(user, "Agent note (paper_reader): Paper cites both builds")
    await _wait_for_text(user, "stale: researcher_amended_reference")

    fake.active = still_active
    user.find(marker="review-reason-input").type("GRCh38")
    user.find(marker="btn-action-continue").click()
    await _wait_for_text(user, "409 run_busy")
    if still_active:
        await _wait_for_text(user, "decision buttons are locked")
        locked_buttons = list(user.find(kind=ui.button, marker="btn-action-continue").elements)
        assert locked_buttons and all(not btn.enabled for btn in locked_buttons)
        user.find(marker="btn-action-continue").click()
        await asyncio.sleep(0.05)
        fake.active = False
        await user.open(f"/controls?run={_UID3}")
        await _wait_for_text(user, "Agent Pause · Researcher Input Needed")
        user.find(marker="review-reason-input").type("GRCh38")
    else:
        await user.should_not_see("decision buttons are locked")
        await _wait_for_enabled_button(user, "btn-action-continue")
    assert fake.submit_attempts == 1
    assert fake.submitted == []
    fake._busy_on_submit = False
    user.find(marker="btn-action-continue").click()
    await asyncio.sleep(0.1)
    assert len(fake.submitted) == 1
    assert fake.submitted[0].action == "continue"
    assert fake.submitted[0].reason == "GRCh38"


@pytest.mark.asyncio
async def test_nicegui_report_shows_qualification_and_gate2_ambiguous_alleles(user: User) -> None:
    """A2 + B8: Gate 2 renders A>C,G (record) and Report renders differences, check_notes, Gate 2 decision, and Key Decision Flow."""
    ref_art = ArtifactReference(
        artifact_id=f"sha256:{_DIGEST}",
        journey_id=_UID3,
        source_event_id=_UID1,
        media_type="application/json",
        byte_count=100,
    )
    entry = ReportEntryFact(
        record_kind="none",
        target_id="t-conf",
        label="rs999",
        claim_id=_DIGEST,
        section="conflicted",
        status="conflicted",
        verdict="conflicted",
        differences=("assembly_differs", "ref_mismatch"),
        stated_assembly="GRCh37",
        note="Stated REF did not match GRCh38.",
        check_notes=("dbSNP check found REF=G on GRCh38",),
        claim="Claim conflicted with source of record.",
        asserted_by=("P1",),
        approved_by=(_UID1,),
        review_event_id=_UID2,
    )
    sections = ReportSections(
        execution_provenance=execution_summary(),
        run_metadata=RunMetadata(
            run_id=_UID3,
            sample_id="S-QUAL",
            research_question="Inspect the recorded items.",
            reference_genome="GCF_000001405.40",
            assembly_label="GRCh38.p14 (GCF_000001405.40)",
            target_list_id=_UID1,
            investigation_basis_digest=_DIGEST,
        ),
        thresholds=ReportThresholds(
            minimum_depth=10,
            minimum_genotype_quality=20,
            default_minimum_depth=10,
            default_minimum_genotype_quality=20,
            amended=False,
        ),
        table_artifact_ref=ref_art,
        entries_digest=_DIGEST,
        entry_count=1,
        entries=(entry,),
        groups=(
            ReportGroup(
                block="not_verified",
                section="conflicted",
                differences=("assembly_differs", "ref_mismatch"),
                caption="Conflicted rows.",
                target_ids=("t-conf",),
            ),
        ),
        key_decision_flow=(
            JourneyLogLine(
                seq=1,
                event_id=_UID1,
                event_type="RunRequested",
                phase="request",
                level="key",
                title="Researcher requested S-QUAL",
            ),
        ),
        journey_log_count=1,
        journey_log_digest=_DIGEST,
    )
    report_view = PublishedReportView(
        publication=facts_only_publication(),
        run_path=_PATH,
        run_id=_UID3,
        report_id=_UID2,
        basis_digest=_DIGEST,
        sections=sections,
        actuals=RunActuals(note=ACTUALS_NOTE),
    )
    completed_status = RunStatusView(
        run_path=_PATH,
        run_id=_UID3,
        mode="demo",
        bucket="demo-bucket",
        state="completed",
        milestones=RunMilestones(),
    )

    class _ReportClient(_FakeControlPlaneClient):
        async def get_report(self, run_id: str) -> ReportView:
            return report_view

    register_pages(lambda: _ReportClient(completed_status))
    await user.open(f"/controls?run={_UID3}")
    await _wait_for_text(user, "The appendix ends at event 1.")
    await _wait_for_text(user, "Publication finished at event 6.")
    await _wait_for_text(user, "Question and observations")
    await _wait_for_text(user, "Differences: assembly_differs, ref_mismatch")
    await _wait_for_text(user, "Stated assembly: GRCh37")
    await _wait_for_text(user, "Check note: dbSNP check found REF=G on GRCh38")
    user.find("Record details").click()
    await _wait_for_text(user, f"Gate 2 decision: {_UID2[:8]}")
    await _wait_for_text(user, "Key Decision Flow (1)")


@pytest.mark.asyncio
async def test_nicegui_stopped_run_shows_stop_reason_path_and_partial_evidence(user: User) -> None:
    fault = Fault(
        stage="coordinator",
        step="aborted",
        fault_class="rejected",
        original_class="rejected",
        route="stop",
        detail=f"run aborted by researcher me at review {_UID1}",
        invariant_id=None,
    )
    path = (
        RunPathStage(stage="planning", label="Planning", status="completed", decision_count=1),
        RunPathStage(stage="execution", label="Execution", status="completed", decision_count=0),
        RunPathStage(
            stage="investigation", label="Investigation", status="stopped", decision_count=1
        ),
        RunPathStage(stage="reporting", label="Reporting", status="not_executed", decision_count=0),
    )
    abort = AnsweredReview(
        stage="investigation",
        kind="gate2",
        action="abort",
        decided_by="me",
        reason="Wrong sample.",
        request_event_id=_UID1,
        decision_event_id=_UID2,
    )
    sections = StoppedReportSections(
        run_metadata=StoppedRunMetadata(
            run_id=_UID3,
            mode="demo",
            sample_id="S-STOP",
            research_question="Q?",
            requested_by="me",
            requested_at="2026-12-09T00:00:00Z",
        ),
        stop=StopReason(stage="investigation", fault=fault, abort=abort),
        answered_reviews=(abort,),
        plan=StoppedPlanSummary(
            reference_genome="GCF_000002985.6",
            run_assembly="GCF_000002985.6",
            pipeline_name="parabricks",
            gpu_capacity="preemptible",
            target_count=2,
            target_labels=("rs1", "rs2"),
        ),
        execution=StoppedExecutionSummary(
            execution_provenance=execution_summary(),
            reference_genome="GCF_000002985.6",
            output_count=3,
        ),
        evidence=PartialEvidence(
            claim_count=2,
            verdict_counts=(VerdictCount(verdict="verified", count=2),),
            notice="No observation table was recorded before the run stopped.",
        ),
    )
    stopped = StoppedReportView(
        run_id=_UID3,
        sections=sections,
        run_path=path,
        actuals=RunActuals(note=ACTUALS_NOTE, unconfirmed_job_names=("attempt-1",)),
    )
    status = RunStatusView(
        run_path=path,
        run_id=_UID3,
        mode="demo",
        bucket="demo-bucket",
        state="stopped",
        stop=fault,
        milestones=RunMilestones(),
    )

    class _StoppedClient(_FakeControlPlaneClient):
        async def get_report(self, run_id: str) -> ReportView:
            return stopped

    register_pages(lambda: _StoppedClient(status))
    await user.open(f"/controls?run={_UID3}")
    await _wait_for_text(user, "Run stopped in Investigation")
    await _wait_for_text(user, "Submission unconfirmed, charges unknown · attempt-1")
    await _wait_for_text(user, "Partial compute estimate")
    await _wait_for_text(user, "Aborted by me at Gate 2: Wrong sample.")
    await _wait_for_text(user, "Sample: S-STOP (demo run) · Q?")
    await _wait_for_text(user, "3 outputs verified on GCF_000002985.6")
    await _wait_for_text(user, "Partial evidence (Stage 3) — partial / unapproved · 2 claims")
    assert len(user.find(marker="run-path").elements) == 2
    user.find(marker="run-path-investigation-stopped")


@pytest.mark.asyncio
async def test_nicegui_gate2_ambiguous_alleles_and_out_of_order_run_switch(user: User) -> None:
    """A2 + B10: Gate 2 renders A>C,G (record); late get_run response for run A never overwrites run B."""
    from traceome.interfaces.commands import RunSummary

    gate2_review = PendingReviewView(
        request_event_id=_UID1,
        request_id=_UID2,
        kind="gate2",
        stage="investigation",
        reason="Gate 2 review for ambiguous finding",
        legal_actions=("approve", "amend", "abort"),
        consequences={"approve": "Proceed", "amend": "Amend", "abort": "Stop"},
        subject=gate2_subject(ambiguous=True),
    )
    status_a = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="paused",
        pending_review=gate2_review,
        milestones=RunMilestones(),
    )
    status_b = RunStatusView(
        run_path=_PATH,
        run_id=_UID2,
        mode="demo",
        bucket="demo-bucket",
        state="ready",
        milestones=RunMilestones(),
    )
    gate_a = asyncio.Event()

    class _RaceClient(_FakeControlPlaneClient):
        async def list_runs(self) -> list[Any]:
            return [
                RunSummary(
                    run_id=_UID1,
                    sample_id="RUN-A",
                    research_question="Slow run A",
                    mode="demo",
                    state="paused",
                    created_at="2026-12-05T00:00:00Z",
                    updated_at="2026-12-05T00:00:00Z",
                ),
                RunSummary(
                    run_id=_UID2,
                    sample_id="RUN-B",
                    research_question="Fast run B",
                    mode="demo",
                    state="ready",
                    created_at="2026-12-05T00:01:00Z",
                    updated_at="2026-12-05T00:01:00Z",
                ),
            ]

        async def get_run(self, run_id: str) -> tuple[RunStatusView, bool]:
            if run_id == _UID1:
                await gate_a.wait()
                return status_a, False
            return status_b, False

        async def stream_events(
            self, run_id: str, *, levels: Any = ("key", "step", "quiet"), after_seq: int = 0
        ) -> AsyncIterator[Any]:
            if False:
                yield None

    register_pages(lambda: _RaceClient(status_b))
    await user.open("/controls")
    await _wait_for_text(user, "RUN-A")
    # Delay the first response until the user has switched runs.
    user.find(marker=f"run-card-{_UID1}").click()
    await asyncio.sleep(0.05)
    user.find(marker=f"run-card-{_UID2}").click()
    await _wait_for_text(user, "Run is ready to advance")
    gate_a.set()
    await asyncio.sleep(0.15)
    await user.should_see("Run is ready to advance")
    await user.should_not_see("A>C,G (record)")

    user.find(marker=f"run-card-{_UID1}").click()
    await _wait_for_text(user, "A>C,G (record)")


async def test_workspace_returns_to_journey_if_status_replaces_the_review_before_submit_returns(
    user: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliver the next status and dispose of the review before its response arrives."""
    import gc

    from traceome.interfaces.api.models import RunStatusEvent

    status = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="paused",
        pending_review=PendingReviewView(
            request_event_id=_UID1,
            request_id=_UID2,
            kind="gate1",
            stage="planning",
            reason="Approve Gate 1",
            legal_actions=("approve", "abort"),
            consequences={"approve": "Go", "abort": "Stop"},
            subject=gate1_subject(),
        ),
        milestones=RunMilestones(),
    )
    ready = status.model_copy(update={"state": "ready", "pending_review": None})
    submitted = asyncio.Event()
    release = asyncio.Event()
    navigation: asyncio.Queue[str] = asyncio.Queue()

    class DelayedClient(_FakeControlPlaneClient):
        async def submit_review(self, run_id: str, body: ReviewDecisionBody) -> RunStatusView:
            submitted.set()
            await release.wait()
            return ready

        async def stream_events(
            self, run_id: str, *, levels: Any = ("key", "step", "quiet"), after_seq: int = 0
        ) -> AsyncIterator[Any]:
            await submitted.wait()
            yield StatusSseEvent(event=RunStatusEvent(status=ready, active=False))
            await release.wait()

    register_pages(lambda: DelayedClient(status))
    monkeypatch.setattr(user.navigate, "to", navigation.put_nowait)
    await user.open(f"/controls?run={_UID1}&workspace=true&review={_UID1}")
    await _wait_for_enabled_button(user, "btn-action-approve")
    user.find(marker="btn-action-approve").click()
    await _wait_for_text(user, "This review has already changed.")
    gc.collect()
    release.set()
    assert await asyncio.wait_for(navigation.get(), 3) == f"/workspace/{_UID1}"


@pytest.mark.asyncio
@pytest.mark.parametrize("late_edit", [False, True])
async def test_sse_wins_over_a_late_response_and_keeps_unsent_notes(
    user: User,
    late_edit: bool,
) -> None:
    from traceome.interfaces.api.models import RunStatusEvent
    from traceome.interfaces.commands import RunSummary

    gate1_rev = PendingReviewView(
        request_event_id=_UID1,
        request_id=_UID2,
        kind="gate1",
        stage="planning",
        reason="Approve Gate 1",
        legal_actions=("approve", "abort"),
        consequences={"approve": "Go", "abort": "Stop"},
        subject=gate1_subject(),
    )
    gate2_rev = PendingReviewView(
        request_event_id=_UID2,
        request_id=_UID3,
        kind="gate2",
        stage="investigation",
        reason="Approve Gate 2",
        legal_actions=("approve", "abort"),
        consequences={"approve": "Go", "abort": "Stop"},
        subject=gate2_subject(),
    )
    status_g1 = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="paused",
        pending_review=gate1_rev,
        milestones=RunMilestones(),
    )
    stale_ready = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="ready",
        milestones=RunMilestones(),
    )
    newer_g2 = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="paused",
        pending_review=gate2_rev,
        milestones=RunMilestones(),
    )
    post_release = asyncio.Event()
    sse_emit_g2 = asyncio.Event()
    posted: list[ReviewDecisionBody] = []
    submitting = asyncio.Event()
    block_b = asyncio.Event()
    resumed_ids: list[str] = []

    class _OrderClient(_FakeControlPlaneClient):
        async def list_runs(self) -> list[Any]:
            return [
                RunSummary(
                    run_id=_UID1,
                    sample_id="RUN-1",
                    research_question="Order test",
                    mode="demo",
                    state="paused",
                    created_at="2026-12-05T00:00:00Z",
                    updated_at="2026-12-05T00:00:00Z",
                ),
                RunSummary(
                    run_id=_UID2,
                    sample_id="RUN-2",
                    research_question="Slow run 2",
                    mode="demo",
                    state="ready",
                    created_at="2026-12-05T00:01:00Z",
                    updated_at="2026-12-05T00:01:00Z",
                ),
            ]

        async def get_run(self, run_id: str) -> tuple[RunStatusView, bool]:
            if run_id == _UID2:
                await block_b.wait()
                return stale_ready.model_copy(update={"run_id": _UID2}), False
            return status_g1, False

        async def resume_run(self, run_id: str) -> RunStatusView:
            resumed_ids.append(run_id)
            return stale_ready.model_copy(update={"run_id": run_id})

        async def submit_review(self, run_id: str, body: ReviewDecisionBody) -> RunStatusView:
            posted.append(body)
            submitting.set()
            await post_release.wait()
            return stale_ready

        async def stream_events(
            self, run_id: str, *, levels: Any = ("key", "step", "quiet"), after_seq: int = 0
        ) -> AsyncIterator[Any]:
            if run_id == _UID1:
                await sse_emit_g2.wait()
                yield StatusSseEvent(event=RunStatusEvent(status=newer_g2, active=False))
                await asyncio.sleep(5)

    register_pages(lambda: _OrderClient(status_g1))
    await user.open(f"/controls?run={_UID1}")
    await _wait_for_text(user, "Gate 1 · Execution Plan Review")

    user.find(marker="btn-action-approve").click()
    await asyncio.wait_for(submitting.wait(), 2)
    note = next(iter(user.find(kind=ui.textarea, marker="review-reason-input").elements))
    if late_edit:
        note.value = "Check the sample name"
    sse_emit_g2.set()
    await _wait_for_text(
        user, "The review has changed" if late_edit else "Gate 2 · Investigation Review"
    )
    post_release.set()
    await asyncio.sleep(0.15)
    if late_edit:
        assert not note.is_deleted and note.value == "Check the sample name"
        assert len(posted) == 1 and posted[0].reason is None
        user.find(marker="discard-amendment").click()
        await _wait_for_text(user, "Gate 2 · Investigation Review")
    await user.should_see("Gate 2 · Investigation Review")
    await user.should_not_see("Run advancing in background")

    user.find(marker=f"run-card-{_UID2}").click()
    await _wait_for_text(user, "Loading run…")
    await user.should_not_see("Gate 2 · Investigation Review")
    assert resumed_ids == []
    block_b.set()


@pytest.mark.asyncio
async def test_nicegui_gate3_draft_load_failure_and_resume_button_lock(user: User) -> None:
    from traceome.domain.contracts import ContentId

    content = b"Is DP < 20? <NON_REF> [Controls](DP=0) <b>raw</b>"
    gate3_review = PendingReviewView(
        request_event_id=_UID1,
        request_id=_UID2,
        kind="gate3",
        stage="reporting",
        reason="Review frozen draft report before publishing.",
        legal_actions=("approve", "amend", "abort"),
        consequences={"approve": "Publish report", "amend": "Revise report", "abort": "Stop run"},
        subject={
            **gate3_subject(_DIGEST, report_id=_UID3),
            "grounded_report_markdown_artifact": ArtifactReference(
                artifact_id=str(ContentId.of(content)),
                journey_id=_UID3,
                source_event_id=_UID1,
                media_type="text/markdown",
                byte_count=len(content),
            ).model_dump(mode="json"),
        },
    )
    gate3_status = RunStatusView(
        run_path=_PATH,
        run_id=_UID3,
        mode="demo",
        bucket="demo-bucket",
        state="paused",
        pending_review=gate3_review,
        milestones=RunMilestones(),
    )
    ready_status = RunStatusView(
        run_path=_PATH,
        run_id=_UID1,
        mode="demo",
        bucket="demo-bucket",
        state="ready",
        milestones=RunMilestones(),
    )

    release_review = asyncio.Event()

    class _FailArtifactAndBusyResumeClient(_FakeControlPlaneClient):
        def __init__(self) -> None:
            super().__init__(gate3_status)
            self.resume_calls = 0

        async def get_run(self, run_id: str) -> tuple[RunStatusView, bool]:
            if run_id == _UID1:
                return ready_status, True
            return gate3_status, True

        can_read = False

        async def get_artifact(self, run_id: str, reference: ArtifactReference) -> bytes:
            if not self.can_read:
                raise ApiError(500, "artifact_read_failed", "disk offline")
            assert reference.matches_bytes(content)
            return content

        async def resume_run(self, run_id: str) -> RunStatusView:
            self.resume_calls += 1
            return ready_status

        async def stream_events(
            self, run_id: str, *, levels: Any = ("key", "step", "quiet"), after_seq: int = 0
        ) -> AsyncIterator[Any]:
            from traceome.interfaces.api.models import RunStatusEvent

            if run_id == _UID3:
                await release_review.wait()
                yield StatusSseEvent(event=RunStatusEvent(status=gate3_status, active=False))

    fake = _FailArtifactAndBusyResumeClient()
    register_pages(lambda: fake)

    await user.open(f"/controls?run={_UID3}")
    await _wait_for_text(user, "Gate 3 · Report Publication Review")
    await _wait_for_text(user, "Could not load draft report artifact:")
    await _wait_for_text(user, "disk offline")
    await _wait_for_text(user, "decision buttons are locked")
    await user.should_not_see(marker="report-editor")
    notes = list(user.find(kind=ui.textarea, marker="review-reason-input").elements)
    assert notes and all(not note.enabled for note in notes)
    release_review.set()
    await _wait_for_enabled_button(user, "btn-action-abort")
    await _wait_for_text(user, "disk offline")
    await user.should_see(marker="report-editor")
    assert all(
        not b.enabled for b in user.find(kind=ui.button, marker="btn-action-approve").elements
    )
    fake.can_read = True
    user.find(marker="retry-draft").click()
    await _wait_for_enabled_button(user, "btn-action-approve")
    await user.should_see(content.decode())
    await user.should_not_see(kind=ui.markdown)
    assert all(
        note.enabled for note in user.find(kind=ui.textarea, marker="review-reason-input").elements
    )

    await user.open(f"/controls?run={_UID1}")
    await _wait_for_text(user, "Resume Run")
    resume_buttons = list(user.find(kind=ui.button, marker="btn-resume-run").elements)
    assert resume_buttons and all(not btn.enabled for btn in resume_buttons)
    user.find(marker="btn-resume-run").click()
    await asyncio.sleep(0.05)
    assert fake.resume_calls == 0


@pytest.mark.asyncio
async def test_nicegui_invalid_amendment_validation_editor_and_correction(
    user: User, tmp_path: Path
) -> None:
    async with _running_api(tmp_path, user=user) as base_url:
        register_pages(lambda: ControlPlaneClient(base_url))

        await user.open("/controls")
        await _wait_for_text(user, "Launch Demo Run")
        user.find(marker="btn-launch-demo").click()
        await _wait_for_text(user, "Gate 1 · Execution Plan Review")

        await _wait_for_enabled_button(user, "btn-action-amend")
        disk_inputs = list(user.find(kind=ui.number, marker="gate1-h100-disk-input").elements)
        assert disk_inputs
        disk_inputs[0].value = 10
        user.find(marker="btn-action-amend").click()

        await _wait_for_text(user, "Amendment Validation · Fix Required")
        await _wait_for_text(user, "Rejected Amendment Field Errors")
        await _wait_for_text(user, "execution_choices.h100_disk_gib")
        await _wait_for_text(user, "50")

        await _wait_for_enabled_button(user, "btn-action-amend")
        val_disk_inputs = list(user.find(kind=ui.number, marker="gate1-h100-disk-input").elements)
        assert val_disk_inputs
        val_disk_inputs[0].value = 300
        user.find(marker="btn-action-amend").click()

        await _wait_for_text(user, "Gate 1 · Execution Plan Review")
        await _wait_for_not_see(user, text="Amendment Validation · Fix Required")
        probe = ControlPlaneClient(base_url)
        try:
            runs = await probe.list_runs()
            assert len(runs) == 1
            st, _active = await probe.get_run(runs[0].run_id)
            assert st.pending_review is not None
            assert st.pending_review.kind == "gate1"
            assert parse_gate1_subject(st.pending_review).parameters.h100_disk_gib == 300
        finally:
            await probe.aclose()


@pytest.mark.asyncio
async def test_running_api_teardown_runs_executor_shutdown(tmp_path: Path) -> None:

    class _ShutdownSpy:
        def __init__(self) -> None:
            self.startup_calls = 0
            self.shutdown_calls = 0

        def is_active(self, run_id: str) -> bool:
            return False

        def latest_heartbeat(self, run_id: str) -> JobObservation | None:
            return None

        async def start_demo(self, cmd: Any) -> Any:
            raise NotImplementedError

        async def start_run(self, cmd: Any) -> Any:
            raise NotImplementedError

        async def resume_run(self, cmd: Any) -> Any:
            raise NotImplementedError

        async def submit_review(self, cmd: Any) -> Any:
            raise NotImplementedError

        async def startup(self) -> None:
            self.startup_calls += 1

        async def shutdown(self) -> None:
            self.shutdown_calls += 1

    spy = _ShutdownSpy()
    async with _running_api(tmp_path, executor=spy) as _base_url:
        assert spy.startup_calls == 1
        assert spy.shutdown_calls == 0
    assert spy.shutdown_calls == 1


@pytest.mark.asyncio
async def test_run_ui_action_routes_success_api_error_and_unexpected_error() -> None:
    from traceome.interfaces.web.controls.actions import run_ui_action

    errors: list[str] = []

    async def _ok() -> str:
        return "done"

    assert await run_ui_action(_ok, on_error=errors.append, error_prefix="Op failed") == "done"
    assert errors == []

    async def _api_err() -> str:
        raise ApiError(409, "run_busy", "already advancing")

    assert (
        await run_ui_action(
            _api_err,
            on_error=errors.append,
            error_prefix="Op failed",
            api_error_prefix="Op refused",
        )
        is None
    )
    assert errors == ["Op refused (run_busy): already advancing"]

    assert await run_ui_action(_api_err, on_error=errors.append, error_prefix="Op failed") is None
    assert errors[-1] == "Op failed: 409 run_busy: already advancing"

    async def _boom() -> str:
        raise RuntimeError("socket closed")

    assert await run_ui_action(_boom, on_error=errors.append, error_prefix="Op failed") is None
    assert errors[-1] == "Op failed: RuntimeError"
    assert "socket closed" not in errors[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("switch_run", [False, True])
async def test_delayed_inspector_survives_refresh_but_drops_a_switched_run(
    user: User, switch_run: bool
) -> None:
    """Remove the triggering card between API request and response exactly as an SSE refresh does."""
    from traceome.interfaces.web.controls.actions import Inspector

    loaded = asyncio.Event()
    finish = asyncio.Event()
    done = asyncio.Event()
    selected = "one"

    @ui.page("/inspector-race")
    def race() -> None:
        inspector = Inspector(lambda: selected == "one")
        with ui.card() as card:

            async def load() -> str:
                loaded.set()
                await finish.wait()
                return "First run result"

            def render(text: str) -> None:
                ui.label(text)

            async def show() -> None:
                await inspector.open(load, render, error="Loading history")
                done.set()

            ui.button("Read history", on_click=show).mark("read")

        def refresh() -> None:
            nonlocal selected
            card.delete()
            selected = "two" if switch_run else "one"
            finish.set()

        ui.button("Replace card", on_click=refresh).mark("replace")

    await user.open("/inspector-race")
    user.find(marker="read").click()
    await asyncio.wait_for(loaded.wait(), timeout=3)
    user.find(marker="replace").click()
    await asyncio.wait_for(done.wait(), timeout=3)
    if switch_run:
        await user.should_not_see("First run result")
    else:
        await user.should_see("First run result")


async def test_launch_button_serializes_clicks_and_keeps_its_intent_after_a_lost_ack(
    user: User, tmp_path: Path
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    keys = []

    class SlowClient(ControlPlaneClient):
        async def start_demo_run(self, body: StartDemoRunBody | None = None) -> RunStatusView:
            assert body and body.intent_id
            keys.append(body.intent_id)
            status = await super().start_demo_run(body)
            if len(keys) == 1:
                entered.set()
                await release.wait()
                raise TimeoutError
            return status

    async with _running_api(tmp_path, user=user) as url:
        register_pages(lambda: SlowClient(url))
        await user.open("/controls")
        await _wait_for_enabled_button(user, "btn-launch-demo")
        user.find(marker="btn-launch-demo").click()
        await asyncio.wait_for(entered.wait(), timeout=8)
        button = next(iter(user.find(kind=ui.button, marker="btn-launch-demo").elements))
        assert not button.enabled
        user.find(marker="btn-launch-demo").click()
        release.set()
        await _wait_for_text(user, "Demo launch failed")
        await _wait_for_enabled_button(user, "btn-launch-demo")
        user.find(marker="btn-launch-demo").click()
        await _wait_for_text(user, "Gate 1 · Execution Plan Review")
        assert len(keys) == 2 and keys[0] == keys[1]
        probe = ControlPlaneClient(url)
        try:
            assert len(await probe.list_runs()) == 1
        finally:
            await probe.aclose()


@pytest.mark.asyncio
async def test_planning_draft_guards_approval_and_quick_changes_until_discard(
    user: User, tmp_path: Path
) -> None:
    async with _running_api(tmp_path, user=user) as base_url:
        register_pages(lambda: ControlPlaneClient(base_url))
        await user.open("/controls")
        await _wait_for_text(user, "Launch Demo Run")
        user.find(marker="btn-launch-demo").click()
        await _wait_for_text(user, "Gate 1 · Execution Plan Review")
        await _wait_for_enabled_button(user, "btn-action-approve")
        async with aclosing(ControlPlaneClient(base_url)) as probe:
            (run,) = await probe.list_runs()
            before, _ = await probe.get_run(run.run_id)
            targets = next(iter(user.find(kind=ui.textarea, marker="gate1-targets").elements))
            targets.value = "V:2129317 C>T"
            user.find(marker="btn-action-approve").click()
            await _wait_for_text(user, "You have unsent changes")
            assert (await probe.get_run(run.run_id))[0].pending_review == before.pending_review
            _toggle(user, "gate1-gpu-toggle").value = "on_demand"
            await asyncio.sleep(0.15)
            assert targets.value == "V:2129317 C>T"
            assert _toggle(user, "gate1-gpu-toggle").value == "preemptible"
            assert (await probe.get_run(run.run_id))[0].pending_review == before.pending_review
            note = next(iter(user.find(kind=ui.textarea, marker="review-reason-input").elements))
            note.value = "Keep the edits until I discard them"
            user.find(marker="btn-action-abort").click()
            await asyncio.sleep(0.15)
            assert (await probe.get_run(run.run_id))[0].pending_review == before.pending_review
            assert not targets.is_deleted and note.value == "Keep the edits until I discard them"
            user.find(marker="discard-amendment").click()
            await _wait_for_enabled_button(user, "btn-action-approve")
            user.find(marker="btn-action-approve").click()
            await _wait_for_text(user, "Gate 2 · Investigation Review")


@pytest.mark.asyncio
@pytest.mark.parametrize("defect", ["missing_header", "id", "media", "size", "data", "run", "ok"])
async def test_artifact_bytes_must_match_the_reviewed_reference(defect: str) -> None:
    from traceome.domain.contracts import ContentId

    content = b"T-0007 DP 2"
    artifact_id = str(ContentId.of(content))
    ref = ArtifactReference(
        artifact_id=artifact_id,
        journey_id=_UID3,
        source_event_id=_UID1,
        byte_count=len(content) + int(defect == "size"),
        media_type="text/markdown",
    )
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        headers = {
            "Content-Type": "text/plain" if defect == "media" else "text/markdown; charset=utf-8"
        }
        if defect != "missing_header":
            headers["X-TraceOme-Artifact-Id"] = "other" if defect == "id" else artifact_id
        return httpx.Response(
            200, headers=headers, content=b"T-0007 DP 5" if defect == "data" else content
        )

    async with aclosing(ControlPlaneClient(transport=httpx.MockTransport(respond))) as client:
        if defect == "ok":
            assert await client.get_artifact(_UID3, ref) == content
        else:
            with pytest.raises(
                ApiError, match="run_changed" if defect == "run" else "invalid_response"
            ):
                await client.get_artifact(_UID2 if defect == "run" else _UID3, ref)
        assert requests == ([] if defect == "run" else [f"/runs/{_UID3}/artifacts/{artifact_id}"])


@pytest.mark.asyncio
async def test_fractional_limits_and_duplicate_replacements_never_reach_the_review(
    user: User, tmp_path: Path
) -> None:
    async with _running_api(tmp_path, user=user) as base_url:
        register_pages(lambda: ControlPlaneClient(base_url))
        await user.open("/controls")
        await _wait_for_text(user, "Launch Demo Run")
        user.find(marker="btn-launch-demo").click()
        await _wait_for_text(user, "Gate 1 · Execution Plan Review")
        await _wait_for_enabled_button(user, "btn-action-amend")
        disk = next(iter(user.find(kind=ui.number, marker="gate1-h100-disk-input").elements))
        disk.value = 350.8
        user.find(marker="btn-action-amend").click()
        await _wait_for_text(user, "whole number")
        assert disk.value == 350.8
        disk.value = None
        user.find(marker="btn-action-approve").click()
        await _wait_for_text(user, "Gate 2 · Investigation Review")
        await _wait_for_enabled_button(user, "btn-action-amend")
        async with aclosing(ControlPlaneClient(base_url)) as probe:
            (run,) = await probe.list_runs()
            before, _ = await probe.get_run(run.run_id)
            dp = next(iter(user.find(kind=ui.number, marker="minimum-depth").elements))
            gq = next(iter(user.find(kind=ui.number, marker="minimum-quality").elements))
            dp.value = 21.8
            gq.value = 20.1
            user.find(marker="btn-action-amend").click()
            await _wait_for_text(user, "whole number of 1 or more for DP")
            dp.value = 22
            user.find(marker="btn-action-amend").click()
            await _wait_for_text(user, "whole number of 1 or more for GQ")
            gq.value = 20
            replace = next(iter(user.find(kind=ui.textarea, marker="replacements").elements))
            replace.value = "T-0001=chr1:70\nt-0001=chr1:80"
            user.find(marker="btn-action-amend").click()
            await _wait_for_text(user, "one replacement per item")
            assert (await probe.get_run(run.run_id))[0].pending_review == before.pending_review
            replace.value = ""
            user.find(marker="btn-action-amend").click()
            for _ in range(80):
                newer, active = await probe.get_run(run.run_id)
                if (
                    not active
                    and newer.pending_review
                    and newer.pending_review != before.pending_review
                ):
                    break
                await asyncio.sleep(0.1)
            else:
                pytest.fail("Gate 2 amendment did not finish")
            assert newer.pending_review and newer.pending_review.kind == "gate2"
            assert newer.milestones.reviews.receipts[-1].decision.amendments == {
                "minimum_depth": 22,
                "minimum_genotype_quality": 20,
            }
            from traceome.domain.review_subjects import Gate2Subject

            assert (
                Gate2Subject.model_validate(newer.pending_review.subject).items[1].status
                == "low_confidence"
            )


async def test_late_stream_cannot_restore_an_answered_review(user: User, tmp_path: Path) -> None:
    from contextlib import closing

    from traceome.interfaces.api.models import RunStatusEvent

    with closing(RunService(Settings(data_dir=tmp_path))) as service:
        status = await asyncio.to_thread(
            service.start_run, service.demo_command(target_hints=("rs4149056",))
        )
        assert status.pending_review and status.pending_review.kind == "gate1"
        ready = await asyncio.to_thread(
            service.submit_review,
            SubmitReviewCommand(
                run_id=status.run_id,
                request_event_id=status.pending_review.request_event_id,
                action="approve",
            ),
            resume=False,
        )
    assert ready.state == "ready"
    stale, processed = asyncio.Event(), asyncio.Event()

    class LateClient(_FakeControlPlaneClient):
        async def submit_review(self, run_id: str, body: ReviewDecisionBody) -> RunStatusView:
            self.submitted.append(body)
            return ready

        async def stream_events(
            self, run_id: str, *, levels: Any = ("key", "step", "quiet"), after_seq: int = 0
        ) -> AsyncIterator[Any]:
            await stale.wait()
            yield StatusSseEvent(event=RunStatusEvent(status=status, active=False))
            processed.set()
            await asyncio.Event().wait()

    client = LateClient(status)
    register_pages(lambda: client)
    await user.open(f"/controls?run={status.run_id}")
    await _wait_for_enabled_button(user, "btn-action-approve")
    user.find(marker="btn-action-approve").click()
    await _wait_for_text(user, "Run advancing in background")
    stale.set()
    await asyncio.wait_for(processed.wait(), 3)
    assert len(client.submitted) == 1
    await user.should_not_see("Gate 1 · Execution Plan Review")
    await user.should_see("Run advancing in background")
