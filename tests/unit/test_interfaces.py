"""RunService and application wiring through the offline demo."""

import csv
import dataclasses
import json
import uuid
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import SecretStr, ValidationError
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests.support.agent_runs import finish_data, start_data, turn_data
from tests.support.fakes import Faulty

from traceome.adapters.biotools import PysamBioToolsAdapter
from traceome.adapters.fakes import InMemoryObjectStore
from traceome.adapters.ncbi import CompositeVariantSourceAdapter, NcbiReferenceAdapter
from traceome.adapters.nebius import NebiusJobRunner, NebiusObjectStore, NebiusSecretStash
from traceome.adapters.papers import PaperSourceAdapter
from traceome.agents.outcomes import AGENT_RUN_FINISHED_EVENT
from traceome.domain.agent import AgentUsageSummary
from traceome.domain.contracts import sha256_bytes
from traceome.domain.events import JourneyEvent
from traceome.domain.execution import EXECUTION_JOB_OBSERVED_EVENT, EXECUTION_JOB_SUBMITTED_EVENT
from traceome.domain.faults import Fault, ProviderError
from traceome.domain.vocab import JobFailureReason
from traceome.engine.store import LocalFileStore
from traceome.interfaces import demo
from traceome.interfaces.commands import (
    RUN_CONFIGURED_EVENT,
    PublishedReportView,
    RunConfiguration,
    StartRunCommand,
    StoppedReportView,
    SubmitReviewCommand,
)
from traceome.interfaces.demo import (
    DemoObjectStore,
    build_demo_fastqs,
    build_demo_gvcf,
    default_scenario,
    planning_model,
)
from traceome.interfaces.demo_record import (
    ScenarioRecordError,
    _reference_spans,
    gvcf_reader,
    record_scenario,
    write_scenario,
)
from traceome.interfaces.runtime import RuntimeConfigError, RuntimeContext, build_runtime
from traceome.interfaces.service import RunService, RunServiceError, resolve_bucket
from traceome.settings import Settings
from traceome.workflows.journey_feed import CLASSIFIED_EVENT_TYPES
from traceome.workflows.milestones import (
    EXECUTION_OUTPUTS_VERIFIED_EVENT,
    EXECUTION_PLAN_APPROVED_EVENT,
    EXECUTION_PROPOSAL_COMPILED_EVENT,
    RUN_STOPPED_EVENT,
    MilestoneEventValidator,
    RunMilestones,
    project_milestones,
)
from traceome.workflows.policies import INVESTIGATION_POLICY
from traceome.workflows.read_models.closing import render_stopped_report_markdown
from traceome.workflows.read_models.run_actuals import compute_run_actuals, job_actuals

RUN_ID = "7c14cb89-c6b0-4c2f-b97f-17ab241ddff7"
EVENT_ID = "faf6df90-0a85-481c-9b0c-d6ec3b5ebde6"
SECRETS = ("nebius-api-key-VALUE", "s3-secret-VALUE", "ncbi-key-VALUE")


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", **overrides)  # type: ignore[call-arg]


def _live_settings(tmp_path: Path) -> Settings:
    return _settings(
        tmp_path,
        nebius_api_key=SecretStr(SECRETS[0]),
        s3_access_key_id="AKID",
        s3_secret_access_key=SecretStr(SECRETS[1]),
        ncbi_api_key=SecretStr(SECRETS[2]),
        s3_access_key_id_secret_selector="mbsec-id",
        s3_secret_access_key_secret_selector="mbsec-secret",
        worker_image="cr.example/traceome/worker@sha256:" + "b" * 64,
        s3_bucket="lab-bucket",
    )


def _start(fastqs: tuple[str, ...], **fields: Any) -> StartRunCommand:
    return StartRunCommand(sample_id="S1", research_question="Q?", fastq_inputs=fastqs, **fields)


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (StartRunCommand, {"sample_id": "S", "research_question": "Q", "fastq_inputs": []}),
        pytest.param(
            StartRunCommand,
            {"sample_id": "S", "research_question": "Q", "fastq_inputs": ["a", "a"]},
            marks=pytest.mark.tail,
        ),
        pytest.param(
            StartRunCommand,
            {"sample_id": "S", "research_question": "Q", "fastq_inputs": ["a"], "mode": "x"},
            marks=pytest.mark.tail,
        ),
        pytest.param(
            StartRunCommand,
            {
                "sample_id": "S",
                "research_question": "Q",
                "fastq_inputs": ["a"],
                "target_hints": ["not a hint shape !!"],
            },
            marks=pytest.mark.tail,
        ),
        pytest.param(
            StartRunCommand,
            {"sample_id": "S", "research_question": "Q", "fastq_inputs": ["a"], "bucket": "../x"},
            marks=pytest.mark.tail,
        ),
        (
            SubmitReviewCommand,
            {"run_id": RUN_ID, "request_event_id": EVENT_ID, "action": "amend"},
        ),
        pytest.param(
            SubmitReviewCommand,
            {
                "run_id": RUN_ID,
                "request_event_id": EVENT_ID,
                "action": "approve",
                "payload": {"targets": ["rs1"]},
            },
            marks=pytest.mark.tail,
        ),
        pytest.param(
            SubmitReviewCommand,
            {"run_id": "nope", "request_event_id": EVENT_ID, "action": "approve"},
            marks=pytest.mark.tail,
        ),
    ],
)
def test_commands_refuse_malformed_json(model: Any, fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate_json(json.dumps(fields))


def test_start_command_round_trips_from_json() -> None:
    raw = {
        "sample_id": "SRR7145496",
        "research_question": "Investigate WBcel235 loci",
        "fastq_inputs": ["s3://b/r1.fq.gz", "s3://b/r2.fq.gz"],
        "target_hints": ["rs80357906"],
        "bucket_mode": "same_as_fastq",
    }
    cmd = StartRunCommand.model_validate_json(json.dumps(raw))
    assert cmd.mode == "live" and cmd.fastq_inputs == ("s3://b/r1.fq.gz", "s3://b/r2.fq.gz")
    assert StartRunCommand.model_validate_json(cmd.model_dump_json()) == cmd


@pytest.mark.parametrize(
    ("fastqs", "fields", "configured", "expected"),
    [
        (("s3://lab/a.fq", "s3://lab/b.fq"), {"bucket_mode": "same_as_fastq"}, None, "lab"),
        pytest.param(
            ("s3://lab/a.fq",),
            {"bucket_mode": "same_as_fastq", "bucket": "lab"},
            "x",
            "lab",
            marks=pytest.mark.tail,
        ),
        (("s3://lab/a.fq", "s3://other/b.fq"), {"bucket_mode": "same_as_fastq"}, None, None),
        pytest.param(
            ("/data/a.fq",), {"bucket_mode": "same_as_fastq"}, "x", None, marks=pytest.mark.tail
        ),
        pytest.param(
            ("s3://lab/a.fq",),
            {"bucket_mode": "same_as_fastq", "bucket": "other"},
            None,
            None,
            marks=pytest.mark.tail,
        ),
        (("/data/a.fq",), {"bucket": "explicit"}, "configured", "explicit"),
        pytest.param(("s3://lab/a.fq",), {}, "configured", "configured", marks=pytest.mark.tail),
        pytest.param(("/data/a.fq",), {}, None, None, marks=pytest.mark.tail),
        (("/data/a.fq",), {}, "../outside", None),
    ],
)
def test_bucket_resolution(
    fastqs: tuple[str, ...], fields: dict[str, Any], configured: str | None, expected: str | None
) -> None:
    cmd = _start(fastqs, **fields)
    if expected is None:
        with pytest.raises(RunServiceError) as exc:
            resolve_bucket(cmd, configured=configured)
        assert exc.value.code in {"bucket_unresolved", "bucket_conflict", "bucket_invalid"}
    else:
        assert resolve_bucket(cmd, configured=configured) == expected


def _approve_estimate(store: LocalFileStore, gpu_cents_per_hour: int, capacity: str) -> None:
    """Record a Gate 1 proposal whose estimate carries these rates, then its approval."""
    lines = [
        {
            "job": "cpu_reference_prep",
            "hardware": "amd:16",
            "estimated_minutes": 60,
            "usd_cents_per_hour": 53,
            "usd_cents": 53,
        },
        {
            "job": "gpu_parabricks",
            "hardware": "h100:1",
            "estimated_minutes": 60,
            "usd_cents_per_hour": gpu_cents_per_hour,
            "usd_cents": gpu_cents_per_hour,
            "capacity": capacity,
            "rate_source": "nebius test",
            "pulled_at": "2026-12-07T09:00:00Z",
        },
    ]
    estimate = {"lines": lines, "total_usd_cents": 0, "display": "~", "note": "n"}
    store.append(EXECUTION_PROPOSAL_COMPILED_EVENT, {"cost_estimate": estimate})
    store.append(EXECUTION_PLAN_APPROVED_EVENT, {"parameters": {}})


def _submit_job(
    store: LocalFileStore, job_id: str, operation: str, capacity: str = "on_demand"
) -> None:
    store.append(
        EXECUTION_JOB_SUBMITTED_EVENT,
        {
            "operation": operation,
            "job_id": job_id,
            "job_name": job_id,
            "status": "queued",
            "capacity": capacity,
            "disk_size": "100Gi",
            "timeout_seconds": None,
            "image": "worker:test",
            "reused": False,
            "secret_selectors": {},
        },
    )


def _observe_job(
    store: LocalFileStore,
    job_id: str,
    operation: str,
    status: str,
    *,
    reason: JobFailureReason | None = None,
    queue: float | None = None,
    duration: float | None = None,
) -> None:
    store.append(
        EXECUTION_JOB_OBSERVED_EVENT,
        {
            "operation": operation,
            "job_id": job_id,
            "job_name": job_id,
            "status": status,
            "failure_reason": reason,
            "worker_failure": None,
            "detail": None,
            "exit_code": None,
            "state_code": None,
            "created_at": "t0",
            "started_at": None,
            "finished_at": None,
            "queue_seconds": queue,
            "run_seconds": duration,
        },
    )


def test_run_actuals_price_the_last_observation_and_sum_every_agent_run(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "run")
    _approve_estimate(store, 450, "on_demand")
    for job_id, operation in (("j1", "consume_prepared_reference"), ("j2", "prepare_reference")):
        _submit_job(store, job_id, operation)
    _observe_job(store, "j3", "consume_prepared_reference", "failed", reason="provider_failed")
    _observe_job(store, "j1", "consume_prepared_reference", "running", queue=30.0)
    _observe_job(
        store, "j1", "consume_prepared_reference", "succeeded", queue=30.0, duration=3600.0
    )
    _observe_job(store, "j2", "prepare_reference", "failed", reason="provider_failed")
    for role, outcome, tokens in (
        ("reference_planner", "completed", (100, 10)),
        ("paper_reader", "paused_for_review", (50, 5)),
        ("reference_planner", "completed", (1, 1)),
    ):
        started = store.append("AgentRunStarted", start_data(role))
        turn = store.append(
            "ModelTurnRecorded",
            turn_data(role, started.event_id, tokens=tokens),
            parent_ids=(started.event_id,),
        )
        final = store.append(
            "ModelTurnRecorded",
            turn_data(role, started.event_id, request=2),
            parent_ids=(turn.event_id,),
        )
        store.append(
            AGENT_RUN_FINISHED_EVENT,
            finish_data(
                role,
                started.event_id,
                pause_reason="Review the evidence." if outcome == "paused_for_review" else None,
                usage=AgentUsageSummary(
                    requests=2, input_tokens=tokens[0], output_tokens=tokens[1]
                ),
            ),
            parent_ids=(final.event_id,),
        )

    actuals = compute_run_actuals(store.events(), milestones=RunMilestones())

    assert [(j.job_id, j.status, j.hardware, j.usd_cents) for j in actuals.jobs] == [
        ("j1", "succeeded", "h100:1", 450),
        ("j2", "failed", "amd:16", None),
        ("j3", "failed", "unknown", None),
    ]
    assert actuals.compute_usd_cents == 450
    assert actuals.unpriced_job_ids == ("j2", "j3")
    assert {t.role: (t.runs, t.requests, t.input_tokens) for t in actuals.tokens} == {
        "reference_planner": (2, 4, 101),
        "paper_reader": (1, 2, 50),
    }
    assert (actuals.input_tokens, actuals.output_tokens) == (151, 16)


def test_observations_cannot_silently_reprice_a_different_job(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "run")
    _approve_estimate(store, 450, "on_demand")
    _submit_job(store, "same-id", "consume_prepared_reference")
    _observe_job(store, "same-id", "prepare_reference", "succeeded", duration=3600.0)
    with pytest.raises(ValueError, match="observation differs"):
        job_actuals(store.events())


def test_a_repeated_acknowledgment_keeps_the_original_price_and_one_charge(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "run")
    _approve_estimate(store, 450, "on_demand")
    _submit_job(store, "same-id", "consume_prepared_reference")
    _observe_job(store, "same-id", "consume_prepared_reference", "succeeded", duration=3600.0)
    _approve_estimate(store, 79, "preemptible")
    _submit_job(store, "same-id", "consume_prepared_reference")
    (job,) = job_actuals(LocalFileStore(tmp_path / "run").events())
    assert job.status == "succeeded" and job.usd_cents == 450


def test_reopening_refuses_two_submissions_with_one_provider_id(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "run")
    _approve_estimate(store, 450, "on_demand")
    _submit_job(store, "same-id", "prepare_reference")
    _observe_job(store, "same-id", "prepare_reference", "succeeded", duration=3600.0)
    _submit_job(store, "same-id", "consume_prepared_reference")
    with pytest.raises(ValueError, match="job identity"):
        job_actuals(LocalFileStore(tmp_path / "run").events())


def test_job_actuals_price_each_attempt_at_the_rate_it_was_approved_under(
    tmp_path: Path,
) -> None:
    store = LocalFileStore(tmp_path / "run")

    def job(job_id: str, operation: str, failure: JobFailureReason | None = None) -> None:
        _submit_job(store, job_id, operation, "preemptible" if job_id == "spot" else "on_demand")
        _observe_job(
            store,
            job_id,
            operation,
            "failed" if failure else "succeeded",
            reason=failure,
            duration=3600.0,
        )

    _approve_estimate(store, 79, "preemptible")
    job("pull", "pull_reference")
    job("spot", "consume_prepared_reference", "preempted")
    _approve_estimate(store, 450, "on_demand")
    job("demand", "consume_prepared_reference")

    jobs = job_actuals(store.events())

    assert [(j.job_id, j.capacity, j.failure_reason, j.usd_cents) for j in jobs] == [
        ("pull", "on_demand", None, 53),
        ("spot", "preemptible", "preempted", 79),
        ("demand", "on_demand", None, 450),
    ]
    assert jobs[1].rate_source == "nebius test"


def test_live_runtime_wiring_without_contact(tmp_path: Path) -> None:
    settings = _live_settings(tmp_path)
    beats: list[object] = []
    ctx = build_runtime(settings, mode="live", bucket="lab-bucket", on_heartbeat=beats.append)
    store = LocalFileStore(tmp_path / "run")
    deps = ctx.stage_deps(store)

    assert isinstance(ctx.storage, NebiusObjectStore)
    assert isinstance(deps.execution.compute, NebiusJobRunner)
    assert isinstance(deps.execution.secrets, NebiusSecretStash)
    assert isinstance(deps.planning.references, NcbiReferenceAdapter)
    assert isinstance(deps.planning.papers, PaperSourceAdapter)
    assert isinstance(deps.investigation.variants, CompositeVariantSourceAdapter)
    assert type(deps.investigation.biotools) is PysamBioToolsAdapter
    assert deps.investigation.storage is ctx.storage
    assert not hasattr(deps.investigation, "references")
    # htslib reads a separate index with the ##idx## suffix.
    assert deps.investigation.s3_env is not None
    assert deps.investigation.s3_env["HTS_S3_HOST"] == "storage.eu-north1.nebius.cloud"
    assert deps.investigation.s3_env["AWS_SECRET_ACCESS_KEY"] == SECRETS[1]
    assert deps.execution.bucket == "lab-bucket"
    assert deps.execution.worker_image == settings.worker_image
    assert deps.execution.secret_env == settings.worker_secret_env()
    assert dict(deps.execution.env) == {
        "TRACEOME_NEBIUS_S3_ENDPOINT_URL": settings.nebius_s3_endpoint_url,
        "TRACEOME_NEBIUS_REGION": settings.nebius_region,
    }
    assert deps.execution.on_heartbeat == beats.append
    assert all(d.model is ctx.models.planning for d in (deps.planning, deps.reporting))
    ctx.close()


@pytest.mark.parametrize(
    ("drop", "match"),
    [("worker_image", "TRACEOME_WORKER_IMAGE"), ("nebius_api_key", "nebius_api_key_missing")],
)
def test_live_runtime_refuses_missing_prerequisites(tmp_path: Path, drop: str, match: str) -> None:
    settings = _live_settings(tmp_path).model_copy(update={drop: None})
    service = RunService(settings)
    with pytest.raises(RunServiceError, match=match) as exc:
        service.start_run(_start(("s3://lab/a.fq",)))
    assert exc.value.code == "runtime_unavailable"
    assert not service.runs_dir.exists()


def test_options_and_config_carry_no_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from traceome.interfaces.cli import main

    settings = _live_settings(tmp_path)
    monkeypatch.setattr("shutil.which", lambda exe: None)
    options = RunService(settings).list_options()
    assert options.setup.worker_image_set
    assert not options.live_ready and options.default_bucket == "lab-bucket"
    for name, value in settings.model_dump().items():
        if name.upper().endswith(("KEY", "TOKEN")) or isinstance(value, SecretStr):
            monkeypatch.setenv(f"TRACEOME_{name.upper()}", "x")
    monkeypatch.setenv("TRACEOME_NEBIUS_API_KEY", SECRETS[0])
    monkeypatch.setenv("TRACEOME_S3_SECRET_ACCESS_KEY", SECRETS[1])
    monkeypatch.setenv("TRACEOME_DATA_DIR", str(tmp_path / "data"))
    assert main(["config"]) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed)["requested_by"] == "researcher"
    for secret in SECRETS:
        assert secret not in printed and secret not in options.model_dump_json()


def test_cli_releases_the_service_on_success_and_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from traceome.interfaces.cli import main

    closed: list[RunService] = []
    close = RunService.close

    def count_close(service: RunService) -> None:
        closed.append(service)
        close(service)

    monkeypatch.setenv("TRACEOME_DATA_DIR", str(tmp_path / "cli"))
    monkeypatch.setattr(RunService, "close", count_close)
    assert main(["config"]) == 0
    assert main(["run", "status", str(uuid.uuid4())]) == 2
    assert len(set(closed)) == 2
    capsys.readouterr()


def test_run_configured_is_classified_in_the_feed() -> None:
    assert RUN_CONFIGURED_EVENT in CLASSIFIED_EVENT_TYPES


def test_demo_object_store_survives_a_new_process_and_refuses_escaping_keys(
    tmp_path: Path,
) -> None:
    first = DemoObjectStore(tmp_path / "objects")
    receipt = first.put_bytes("lab-bucket", "runs/r1/x.txt", b"hello")
    reopened = DemoObjectStore(tmp_path / "objects")
    assert reopened.head("lab-bucket", "runs/r1/x.txt") == receipt
    assert reopened.put_bytes("lab-bucket", "runs/r1/x.txt", b"hello").reused
    for key in ("../escape", "a//b", "./x"):
        with pytest.raises(Exception, match="object_key_invalid"):
            reopened.put_bytes("lab-bucket", key, b"x")
    for bucket in ("../elsewhere", str(tmp_path / "elsewhere"), "B"):
        with pytest.raises(Exception, match="bucket_name_invalid"):
            reopened.put_bytes(bucket, "x.txt", b"x")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["objects"]


def _demo_start(tmp_path: Path, **fields: Any) -> StartRunCommand:
    scenario = default_scenario()
    return StartRunCommand(
        sample_id=scenario.sample_id,
        research_question=scenario.research_question,
        fastq_inputs=tuple(str(p) for p in build_demo_fastqs(tmp_path / "inputs", scenario)),
        target_hints=scenario.target_hints,
        mode="demo",
        **fields,
    )


def _approve(settings: Settings, run_id: str, request_event_id: str) -> Any:
    return RunService(settings).submit_review(
        SubmitReviewCommand(
            run_id=run_id, request_event_id=request_event_id, action="approve", decided_by="me"
        )
    )


def test_demo_run_end_to_end_through_run_service(tmp_path: Path) -> None:
    """The shipped demo replays the recorded C. elegans run (m19b) through the real stages."""
    settings = _settings(tmp_path)
    view = RunService(settings).start_run(_demo_start(tmp_path))

    assert (view.state, view.mode, view.bucket) == ("paused", "demo", "traceome-demo")
    gate1 = view.pending_review
    assert gate1 is not None and gate1.kind == "gate1" and "approve" in gate1.legal_actions
    assert [n.role for n in gate1.agent_notes] == ["reference_planner"]
    with pytest.raises(RunServiceError) as early:
        RunService(settings).get_report(view.run_id)
    assert early.value.code == "report_not_published"

    view = _approve(settings, view.run_id, gate1.request_event_id)
    gate2 = view.pending_review
    assert view.state == "paused" and gate2 is not None and gate2.kind == "gate2"
    assert _approve(settings, view.run_id, gate1.request_event_id).pending_review == gate2
    with pytest.raises(RunServiceError) as conflict:
        RunService(settings).submit_review(
            SubmitReviewCommand(
                run_id=view.run_id, request_event_id=gate1.request_event_id, action="abort"
            ),
            resume=False,
        )
    assert conflict.value.code == "review_decision_conflict"

    view = _approve(settings, view.run_id, gate2.request_event_id)
    gate3 = view.pending_review
    assert gate3 is not None and gate3.kind == "gate3"
    view = _approve(settings, view.run_id, gate3.request_event_id)
    assert view.state == "completed" and view.pending_review is None and view.stop is None

    service = RunService(settings)
    assert (settings.resolved_data_dir() / "demo-objects" / "traceome-demo").is_dir()
    assert not (service.runs_dir / view.run_id / "demo-objects").exists()
    events = service.read_events(view.run_id)
    assert [e.event_type for e in events[:2]] == ["RunRequested", RUN_CONFIGURED_EVENT]
    report = service.get_report(view.run_id)
    assert isinstance(report, PublishedReportView)
    assert [(n.stage, n.status) for n in report.run_path] == [
        (stage, "completed") for stage in ("planning", "execution", "investigation", "reporting")
    ]
    assert "No usable call · 6" in report.run_path[-1].bullets
    assert all("no_coverage" not in line for node in report.run_path for line in node.bullets)
    from traceome.domain.observations import InvestigationTable
    from traceome.domain.review_subjects import Gate1Subject

    manifest = Path(__file__).parents[1] / "fixtures/celegans-m19b-observations.tsv"
    with manifest.open(encoding="utf8") as stream:
        expected = list(csv.DictReader(stream, delimiter="\t"))
    assert len(expected) == 49
    original = Gate1Subject.model_validate(gate1.subject).targets
    approvals = {r.request_event_id: r.decision_event_id for r in view.milestones.reviews.receipts}
    table = InvestigationTable.model_validate_json(
        service.read_artifact(view.run_id, report.sections.table_artifact_ref)
    )
    assert table.selected_sample == report.sections.run_metadata.file_sample == "sample"
    entries = tuple(
        item
        for offset in range(0, len(expected), 23)
        for item in service.get_report_entries(
            view.run_id, anchor_id=report.report_id, offset=offset, limit=23
        ).entries
    )
    for record, target, observation, entry in zip(
        expected, original, table.rows, entries, strict=True
    ):
        assert entry.approved_by == (approvals[gate1.request_event_id],)
        assert entry.review_event_id == approvals[gate2.request_event_id]
        assert target.label == record["label"]
        location, *allele = target.label.split()
        position = int(location.split(":")[1])
        for reading in (observation, entry):
            assert reading.target_id == record["target_id"] and reading.label == record["label"]
            assert reading.claim_id == target.claim_id
            assert (reading.contig, reading.position) == (record["contig"], position)
            if allele:
                assert f"{reading.expected_ref}>{reading.expected_alt}" == allele[0]
            assert reading.status == record["status"]
            assert (reading.genotype, reading.depth, reading.genotype_quality) == (
                record["GT"],
                int(record["DP"]),
                int(record["GQ"]),
            )
            assert (
                reading.site_filter == "."
                and reading.allele_depths is None
                and reading.min_dp is None
            )
            span = reading.source_span
            assert span and (span.start, span.end, span.ref) == (
                int(record["start"]),
                int(record["end"]),
                record["ref"],
            )
            assert reading.observed_alt == record["alt"]
            assert reading.observed_ref == (record["ref"] if span.start == position else None)
    groups = Counter[str]()
    for group in report.sections.groups:
        groups[group.section] += len(group.target_ids)
    assert report.sections.entry_count == 49 and groups == {
        "variant_present": 16,
        "reference_confirmed": 9,
        "low_confidence": 15,
        "no_coverage": 6,
        "different_allele_or_anomaly": 3,
    }
    assert report.explanatory_synthesis is not None
    assert report.sections.run_metadata.assembly_label == "WBcel235 (GCF_000002985.6)"
    assert all(
        ref.value in report.explanatory_synthesis.narrative
        for ref in report.explanatory_synthesis.references
    )
    assert "GRCh38" not in report.explanatory_synthesis.narrative
    assert report.markdown_artifact is not None
    markdown = service.read_artifact(view.run_id, report.markdown_artifact).decode()
    assert markdown.startswith(f"# TraceOme Grounded Report (`{report.report_id}`)")
    run8 = view.run_id.replace("-", "")[:8]
    assert any(
        run8 in c.location and c.location.endswith(".g.vcf.gz.tbi") for c in report.artifacts
    )
    actuals = report.actuals
    assert actuals.estimate is not None and actuals.estimate.label == "estimate"
    [gpu] = [j for j in actuals.jobs if j.operation == "consume_prepared_reference"]
    assert (gpu.hardware, gpu.queue_seconds, gpu.run_seconds) == ("h100:1", 160.0, 132.0)
    assert actuals.compute_usd_cents > 0 and actuals.input_tokens > 0
    assert report.transcripts == ()
    feed = service.get_feed(view.run_id)
    assert feed.items[0].title.startswith("You asked:")
    assert RUN_CONFIGURED_EVENT in {
        i.event_type for i in service.get_feed(view.run_id, include_quiet=True).items
    }


def test_demo_object_stores_sharing_a_root_keep_the_first_write(tmp_path: Path) -> None:
    first, second = (demo.DemoObjectStore(tmp_path / "objects") for _ in range(2))
    assert not first.put_bytes("traceome-demo", "stage2-reuse/k.json", b"A").reused
    with pytest.raises(ProviderError, match="object_content_conflict"):
        second.put_bytes("traceome-demo", "stage2-reuse/k.json", b"B")
    assert (tmp_path / "objects" / "traceome-demo" / "stage2-reuse" / "k.json").read_bytes() == b"A"
    assert second.read_small("traceome-demo", "stage2-reuse/k.json") == b"A"
    assert second.put_bytes("traceome-demo", "stage2-reuse/k.json", b"A").reused
    assert list((tmp_path / "objects" / "traceome-demo" / "stage2-reuse").iterdir()) == [
        tmp_path / "objects" / "traceome-demo" / "stage2-reuse" / "k.json"
    ]


def test_a_later_run_reuses_or_declines_an_earlier_runs_stage2_outputs(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first = RunService(settings).start_run(_demo_start(tmp_path))
    assert first.pending_review is not None
    assert "reuse_source" not in {k for k, v in first.pending_review.subject.items() if v}
    _approve(settings, first.run_id, first.pending_review.request_event_id)

    def events(run_id: str) -> tuple[Any, ...]:
        return RunService(settings).read_events(run_id)

    with pytest.raises(ValidationError, match="reuse_bucket requires reuse"):
        _demo_start(tmp_path, reuse_bucket="disabled")
    from unittest.mock import Mock

    untouched = Mock()

    def no_reuse(s: Settings, **kwargs: Any) -> RuntimeContext:
        return dataclasses.replace(build_runtime(s, **kwargs), storage=untouched)

    fresh = RunService(settings, runtime_factory=no_reuse).start_run(_demo_start(tmp_path))
    assert not untouched.mock_calls
    assert fresh.pending_review and fresh.pending_review.subject["reuse_source"] is None
    assert "reuse disabled" in fresh.pending_review.reason
    assert fresh.pending_review.subject["index_source"]["kind"] == "build"  # type: ignore[index]
    reuse = RunService(settings).start_run(
        _demo_start(tmp_path, reuse=True, bucket="other-bucket", reuse_bucket=demo.DEMO_BUCKET)
    )
    gate1 = reuse.pending_review
    assert gate1 is not None and gate1.kind == "gate1"
    assert gate1.subject["reuse_source"]["run_id"] == first.run_id  # type: ignore[index]
    assert "~$0.00" in gate1.subject["projected_work"]  # type: ignore[operator]
    assert first.run_id in gate1.consequences["approve"]
    assert gate1.subject["index_source"]["kind"] == "prepared"  # type: ignore[index]
    _approve(settings, reuse.run_id, gate1.request_event_id)
    reused = events(reuse.run_id)
    assert EXECUTION_JOB_SUBMITTED_EVENT not in {e.event_type for e in reused}
    [verified] = [e for e in reused if e.event_type == EXECUTION_OUTPUTS_VERIFIED_EVENT]
    assert verified.payload["execution_summary"]["reused_from_run_id"] == first.run_id
    lines = verified.payload["artifact_lines"]
    assert lines and all(
        line["action"] == "reused" and f"/runs/{first.run_id}/" in line["location"]
        for line in lines
    )
    feed = RunService(settings).get_feed(reuse.run_id).items
    assert any(i.title.startswith(f"Reused run {first.run_id}'s verified") for i in feed)

    declined = RunService(settings).start_run(_demo_start(tmp_path, reuse=True))
    assert declined.pending_review is not None
    full = RunService(settings).submit_review(
        SubmitReviewCommand(
            run_id=declined.run_id,
            request_event_id=declined.pending_review.request_event_id,
            action="amend",
            payload={"reuse_stage2_outputs": False},
            decided_by="me",
        )
    )
    gate1 = full.pending_review
    assert gate1 is not None and gate1.kind == "gate1"
    assert gate1.subject["reuse_source"] is None and not gate1.subject["reuses_stage2_outputs"]
    assert gate1.subject["index_routes"] == ["prepared", "build"]
    assert "Skipped Galaxy" not in gate1.reason and "no unique FASTA" in gate1.reason
    gate1 = (
        RunService(settings)
        .submit_review(
            SubmitReviewCommand(
                run_id=declined.run_id,
                request_event_id=gate1.request_event_id,
                action="amend",
                payload={"index_route": "build"},
                decided_by="me",
            )
        )
        .pending_review
    )
    assert (
        gate1
        and "CPU BWA index prep" in gate1.reason
        and "Estimated reference preparation $0.00" not in gate1.reason
    )
    _approve(settings, declined.run_id, gate1.request_event_id)
    assert EXECUTION_JOB_SUBMITTED_EVENT in {e.event_type for e in events(declined.run_id)}


@pytest.mark.parametrize(("resume", "backend"), [(True, "sqlite"), (False, "file")])
def test_an_aborted_run_is_recorded_and_stays_stopped(
    tmp_path: Path, resume: bool, backend: str
) -> None:
    settings = _settings(tmp_path, store_backend=backend)
    view = RunService(settings).start_run(_demo_start(tmp_path))
    assert view.pending_review is not None and view.stop is None
    gate1 = view.pending_review.request_event_id
    ended = RunService(settings).submit_review(
        SubmitReviewCommand(
            run_id=view.run_id, request_event_id=gate1, action="abort", reason="Wrong sample."
        ),
        resume=resume,
    )
    assert ended.state == "stopped" and ended.stop is not None and ended.stop.step == "aborted"

    service = RunService(settings)  # a new process sees the same ending, from the Journey
    assert service.get_status(view.run_id) == ended
    assert service.resume_run(view.run_id) == ended
    with pytest.raises(RunServiceError, match="run_ended"):
        service.submit_review(
            SubmitReviewCommand(run_id=view.run_id, request_event_id=gate1, action="abort")
        )
    events = service.read_events(view.run_id)
    assert [e.event_type for e in events].count(RUN_STOPPED_EVENT) == 1
    assert service.get_feed(view.run_id).items[-1].title == "Run stopped at coordinator/aborted"
    stopped = project_milestones(events)
    assert stopped.stopped_fault == ended.stop and stopped.stopped_event_id == events[-1].event_id
    for event_type, payload in (
        (RUN_STOPPED_EVENT, ended.stop.model_dump(mode="json")),
        ("ReviewRequested", next(e for e in events if e.event_id == gate1).payload),
    ):
        late = JourneyEvent(
            event_id=str(uuid.uuid4()),
            journey_id=view.run_id,
            event_type=event_type,
            occurred_at=events[-1].occurred_at,
            payload=payload,
        )
        with pytest.raises(ValueError, match="cannot follow RunStopped"):
            MilestoneEventValidator().validate_append(events, late)


def _conservation_stop(settings: Settings, run_id: str) -> None:
    """Hand-record the ``RunStopped`` a Stage 4 conservation fault produces (the demo cannot fail
    its freeze; Gate 3 is left pending, which the real stop never opens)."""
    store = LocalFileStore(
        settings.resolved_data_dir() / "runs" / run_id,
        journey_id=run_id,
        validators=[MilestoneEventValidator()],
    )
    fault = Fault(
        stage="reporting",
        step="freeze_basis",
        fault_class="invariant",
        original_class="invariant",
        route="stop",
        detail="report conservation failed — rows no gate approved: rs1",
        invariant_id="ADR-0005",
    )
    store.append(RUN_STOPPED_EVENT, fault.model_dump(mode="json"))


def _failing_submit(s: Settings, **kwargs: Any) -> RuntimeContext:
    ctx = build_runtime(s, **kwargs)
    refused = ProviderError("worker_failed", "submit refused")
    return dataclasses.replace(ctx, compute=Faulty(ctx.compute, {("submit", 0): refused}).port)


def _crashing_submit(s: Settings, **kwargs: Any) -> RuntimeContext:
    ctx = build_runtime(s, **kwargs)
    crash = RuntimeError("bug in our own code")
    return dataclasses.replace(ctx, compute=Faulty(ctx.compute, {("submit", 0): crash}).port)


@pytest.mark.parametrize(
    ("approvals", "stage", "statuses", "partial"),
    [
        (0, "planning", ("stopped", "not_executed", "not_executed", "not_executed"), None),
        (1, "execution", ("completed", "stopped", "not_executed", "not_executed"), None),
        (1, "crash", ("completed", "stopped", "not_executed", "not_executed"), None),
        (1, "investigation", ("completed", "completed", "stopped", "not_executed"), "rows"),
        (2, "reporting", ("completed", "completed", "completed", "stopped"), "rows"),
        (2, "reporting", ("completed",) * 3 + ("stopped",), "ADR-0005"),
    ],
    ids=[
        "gate1_abort",
        "stage2_fault_abort",
        "stage2_crash_abort",
        "gate2_abort",
        "gate3_abort",
        "conservation_stop",
    ],
)
def test_a_stopped_run_has_an_honest_closing_report(
    tmp_path: Path, approvals: int, stage: str, statuses: tuple[str, ...], partial: str | None
) -> None:
    settings = _settings(tmp_path, store_backend="file")
    view = RunService(settings).start_run(_demo_start(tmp_path))
    run_id = view.run_id
    factory = {"execution": _failing_submit, "crash": _crashing_submit}.get(stage, build_runtime)
    stage = "execution" if stage == "crash" else stage
    for _ in range(approvals):
        assert view.pending_review is not None
        view = RunService(settings, runtime_factory=factory).submit_review(
            SubmitReviewCommand(
                run_id=run_id,
                request_event_id=view.pending_review.request_event_id,
                action="approve",
                decided_by="me",
            )
        )
    assert view.pending_review is not None and view.pending_review.stage == stage
    assert view.state == "paused"
    assert ("RuntimeError: bug in our own code" in view.pending_review.reason) is (
        factory is _crashing_submit
    )
    if partial == "ADR-0005":
        _conservation_stop(settings, run_id)
    else:
        RunService(settings).submit_review(
            SubmitReviewCommand(
                run_id=run_id,
                request_event_id=view.pending_review.request_event_id,
                action="abort",
                reason="Not this sample.",
                decided_by="me",
            )
        )

    service = RunService(settings)
    status = service.get_status(run_id)
    report = service.get_report(run_id)
    assert isinstance(report, StoppedReportView) and status.state == "stopped"
    if stage == "execution":
        from io import StringIO

        from traceome.interfaces.cli import render_report_extras

        assert report.actuals.partial_compute
        (unconfirmed,) = report.actuals.unconfirmed_job_names
        assert unconfirmed.startswith("traceome-cpu-")
        text = StringIO()
        render_report_extras(report, text)
        assert "Partial compute estimate" in text.getvalue()
        assert f"Submission unconfirmed, charges unknown · {unconfirmed}" in text.getvalue()
    assert tuple(n.status for n in report.run_path) == statuses
    assert status.run_path == report.run_path
    sections = report.sections
    assert sections.stop.stage == stage and sections.stop.fault == status.stop
    assert (sections.stop.abort is not None) == (partial != "ADR-0005")
    if sections.stop.abort is not None:
        assert (sections.stop.abort.reason, sections.stop.abort.decided_by) == (
            "Not this sample.",
            "me",
        )
    reached = statuses.index("stopped")
    assert (sections.plan is not None) == (reached > 0)
    assert (sections.execution is not None) == (reached > 1)
    evidence = sections.evidence
    if partial is None:
        assert evidence is None
    else:
        assert evidence is not None and evidence.approval == "partial_unapproved"
        assert evidence.claim_count == sum(c.count for c in evidence.verdict_counts) > 0
        if partial == "rows":
            assert evidence.rows and evidence.notice is None
        else:
            assert not evidence.rows and evidence.notice and "ADR-0005" in evidence.notice
    assert sections.run_metadata.mode == "demo"
    page = render_stopped_report_markdown(sections, report.run_path)
    assert "(demo run)" in page
    assert ("> Invariant: ADR-0005" in page) == (partial == "ADR-0005")
    assert "Nothing below is an approved Grounded Report." in page
    assert ("PARTIAL / UNAPPROVED" in page) == (partial is not None)
    assert "Grounded Report (`" not in page and "basis_digest" not in page


def test_a_hard_stopped_run_never_runs_again(tmp_path: Path) -> None:
    """B7: resuming an ended run builds no runtime and calls no stage (no model, no write)."""
    settings = _settings(tmp_path)
    calls: list[int] = []

    def broken(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        calls.append(1)
        raise UserError("misconfigured model")

    def factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        return dataclasses.replace(
            ctx, models=dataclasses.replace(ctx.models, planning=FunctionModel(broken))
        )

    service = RunService(settings, runtime_factory=factory)
    view = service.start_run(_demo_start(tmp_path))
    assert view.state == "stopped" and view.stop is not None and calls
    before, called = service.read_events(view.run_id), len(calls)

    assert service.resume_run(view.run_id) == view
    assert service.read_events(view.run_id) == before and len(calls) == called


def _asking_planner() -> FunctionModel:
    """The demo planner, except that paper_reader asks the researcher once (S1-H)."""
    planner = planning_model_fn()

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "read_paper_window" not in {t.name for t in info.function_tools}:
            return planner(messages, info)
        if not any(
            getattr(p, "tool_name", None) == "read_paper_window" and p.part_kind == "tool-return"
            for m in messages
            for p in m.parts
        ):
            return ModelResponse(parts=[ToolCallPart("read_paper_window", {"paper_index": 0})])
        answered = any(
            getattr(p, "tool_name", None) == "ask_researcher" and p.part_kind == "tool-return"
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
        )
        if not answered:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "ask_researcher",
                        {
                            "found_so_far": "The paper names BRCA1 only.",
                            "conflict": "No variant is named.",
                            "question": "Which BRCA1 variant do you mean?",
                        },
                    )
                ]
            )
        out = {"targets": [], "stated_assembly": None, "rationale": "Nothing to extract."}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])

    return FunctionModel(_fn)


def planning_model_fn() -> Any:
    return planning_model(default_scenario()).function


def test_question_pause_transcript_is_kept_as_an_artifact_pointer(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    def factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        return dataclasses.replace(
            ctx, models=dataclasses.replace(ctx.models, planning=_asking_planner())
        )

    paper = tmp_path / "paper.txt"
    paper.write_text("BRCA1 is studied here.", encoding="utf-8")
    service = RunService(settings, runtime_factory=factory)
    view = service.start_run(_demo_start(tmp_path, paper_paths=(str(paper),)))

    pending = view.pending_review
    assert pending is not None and pending.kind == "agent_work"
    assert pending.subject["cause"] == "question"
    [pointer] = view.transcripts
    assert pointer.role == "paper_reader" and pointer.artifact.media_type == "application/json"
    transcript = json.loads(service.read_artifact(view.run_id, pointer.artifact))
    assert "Which BRCA1 variant do you mean?" in json.dumps(transcript)

    answered = service.submit_review(
        SubmitReviewCommand(
            run_id=view.run_id,
            request_event_id=pending.request_event_id,
            action="continue",
            reason="rs80357906.",
        )
    )
    assert answered.pending_review is not None and answered.pending_review.kind == "gate1"
    assert answered.transcripts == view.transcripts
    with pytest.raises(RunServiceError, match="run_not_found"):
        service.get_status(EVENT_ID)


def test_start_refuses_inputs_before_writing(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = RunService(settings)
    with pytest.raises(RunServiceError) as missing:
        service.start_run(_start((str(tmp_path / "absent.fq"),), mode="demo"))
    assert missing.value.code == "fastq_input_refused"
    with pytest.raises(RunServiceError) as paper:
        service.start_run(_demo_start(tmp_path, paper_paths=(str(tmp_path / "x.docx"),)))
    assert paper.value.code == "paper_refused"
    assert not service.runs_dir.exists()
    with pytest.raises(RuntimeConfigError):
        build_runtime(settings, mode="demo").coordinator(LocalFileStore(tmp_path / "r"))


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("file", marks=pytest.mark.tail)])
def test_input_alias_is_refused_before_a_run_even_if_the_names_differ(
    tmp_path: Path, backend: Literal["file", "sqlite"]
) -> None:
    reads = tmp_path / "reads"
    reads.mkdir()
    lane = reads / "first.fq"
    lane.write_bytes(b"@first\nACGT\n+\nIIII\n")
    link = reads / "second.fq"
    link.symlink_to(lane)
    settings = Settings(data_dir=tmp_path / "app", store_backend=backend)
    with closing(RunService(settings)) as service:
        for alias in (link, reads / ".." / "reads" / lane.name):
            command = _start((str(lane), str(alias)), mode="demo")
            with pytest.raises(RunServiceError, match=r"fastq_input_refused.*repeat"):
                service.start_run(command, advance=False)
        assert not service.list_runs()
        copy = reads / "separate.fq"
        copy.write_bytes(lane.read_bytes())
        started = service.start_run(_start((str(lane), str(copy)), mode="demo"), advance=False)
        request = started.milestones.run_request
        assert request and [f.location for f in request.fastq_inputs] == [str(lane), str(copy)]
        with pytest.raises(ValidationError, match="repeat"):
            request.validated_copy(update={"fastq_inputs": (request.fastq_inputs[0],) * 2})


def test_reuse_defaults_are_recorded_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(settings: Settings, **kwargs: Any) -> RuntimeContext:
        return build_runtime(
            settings, **{**kwargs, "mode": "demo", "scenario": demo.DEFAULT_SCENARIO}
        )

    monkeypatch.delenv("TRACEOME_DEFAULT_REUSE_BUCKET", raising=False)
    assert _settings(tmp_path).default_reuse_bucket == "bio-neb-evals"
    monkeypatch.setenv("TRACEOME_DEFAULT_REUSE_BUCKET", "lab-source")
    svc = RunService(_settings(tmp_path), runtime_factory=offline)
    assert svc.list_options().default_reuse_bucket == "lab-source"
    for mode, expected in (("live", "lab-source"), ("demo", "destination")):
        cmd = _demo_start(tmp_path, reuse=True, bucket="destination").validated_copy(
            update={"mode": mode}
        )
        view = svc.start_run(cmd, advance=False)
        config = next(
            e.payload for e in svc.read_events(view.run_id) if e.event_type == RUN_CONFIGURED_EVENT
        )
        assert config["reuse_bucket"] == expected and config["bucket"] == "destination"


def test_a_demo_run_records_and_resumes_its_scenario(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = RunService(settings)
    options = service.list_options()
    assert options.default_demo_scenario == "celegans-m19b"
    assert [o.name for o in options.demo_scenarios] == ["celegans-m19b"]

    seen: list[str | None] = []

    def factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        seen.append(kwargs["scenario"])
        return build_runtime(s, **kwargs)

    cmd = service.demo_command(scenario="celegans-m19b", requested_by="me")
    view = RunService(settings, runtime_factory=factory).start_run(cmd, advance=False)
    events = service.read_events(view.run_id)
    configured = next(e for e in events if e.event_type == RUN_CONFIGURED_EVENT)
    assert configured.payload["scenario"] == "celegans-m19b"
    RunService(settings, runtime_factory=factory).resume_run(view.run_id)
    assert seen == ["celegans-m19b", "celegans-m19b"]

    with pytest.raises(RunServiceError) as unknown:
        service.demo_command(scenario="no-such-run")
    assert unknown.value.code == "demo_scenario_unknown"
    with pytest.raises(ValidationError, match="a live run replays no demo scenario"):
        _start((str(tmp_path / "x.fq"),), scenario="celegans-m19b")
    with pytest.raises(ValidationError, match="a demo run names its scenario"):
        RunConfiguration(mode="demo", bucket=None, bucket_mode="configured_bucket")


def test_scenario_file_round_trips_through_its_contract(tmp_path: Path) -> None:
    shipped = demo.data_dir() / "celegans-m19b.json"
    scenario = demo.RecordedScenario.model_validate_json(shipped.read_bytes())
    path = write_scenario(scenario, tmp_path / shipped.name)
    assert path.read_bytes() == shipped.read_bytes()
    for mapping in (
        scenario.eva_aliases,
        scenario.reference_spans,
        scenario.job_timings,
        scenario.expected_status_counts,
    ):
        with pytest.raises(TypeError, match="read-only"):
            mapping.clear()


def test_recorded_reference_does_not_depend_on_display_text(tmp_path: Path) -> None:
    from traceome.domain.evidence import (
        CHECK_BATCH_RAN_EVENT,
        CheckAnswer,
        CheckBatch,
        ReferenceSpan,
    )

    store = LocalFileStore(tmp_path)
    span = ReferenceSpan(sequence="sample", position=7, length=1, bases="A")
    with pytest.raises(ValidationError, match="length"):
        span.validated_copy(update={"bases": "AT"})
    answer = CheckAnswer(
        claim_id="b" * 64, outcome="conflict", note="Unrelated words", reference_span=span
    )
    batch = CheckBatch(method="ref_on_run_fasta", call_id=str(uuid.uuid4()), answers=(answer,))
    original = store.append(CHECK_BATCH_RAN_EVENT, batch.model_dump(mode="json"))
    assert _reference_spans((original,)) == {"sample:7:1": "A"}
    with pytest.raises(ValidationError, match="reference check"):
        batch.validated_copy(update={"method": "assembly_on_run"})
    changed = answer.validated_copy(update={"note": "the run sequence has T"})

    def event_for(item: CheckAnswer) -> JourneyEvent:
        next_batch = batch.validated_copy(update={"answers": (item,), "call_id": str(uuid.uuid4())})
        return store.append(CHECK_BATCH_RAN_EVENT, next_batch.model_dump(mode="json"))

    assert _reference_spans((event_for(changed),)) == _reference_spans((original,))
    with pytest.raises(ScenarioRecordError, match="exact recorded span"):
        _reference_spans((event_for(changed.validated_copy(update={"reference_span": None})),))
    other = span.validated_copy(update={"bases": "T"})
    with pytest.raises(ScenarioRecordError, match="conflicting readings"):
        _reference_spans(
            (original, event_for(answer.validated_copy(update={"reference_span": other})))
        )


def test_record_new_journey_with_offline_dependencies(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    def offline(s: Settings, **kwargs: Any) -> RuntimeContext:
        assert kwargs["mode"] == "live"
        kwargs.update(mode="demo", scenario=demo.DEFAULT_SCENARIO)
        return build_runtime(s, **kwargs)

    service = RunService(settings, runtime_factory=offline)
    try:
        cmd = service.demo_command().validated_copy(
            update={"mode": "live", "scenario": None, "bucket": demo.DEMO_BUCKET}
        )
        view = service.start_run(cmd)
        for _ in range(4):
            pending = view.pending_review
            if pending is None:
                break
            assert pending.kind in ("gate1", "gate2", "gate3")
            view = service.submit_review(
                SubmitReviewCommand(
                    run_id=view.run_id, request_event_id=pending.request_event_id, action="approve"
                )
            )
        assert view.state == "completed"
        scenario = record_scenario(service.runs_dir / view.run_id, source="Offline test")
        assert isinstance(scenario, demo.RecordedScenario)
        path = write_scenario(scenario, tmp_path / "recorded.json")
        replay = demo.RecordedScenario.model_validate_json(path.read_bytes())
        assert replay == scenario
        assert replay.target_hints == cmd.target_hints
        assert replay.reference_spans and replay.expected_status_counts
        assert replay.taxon is None
        assert view.run_id not in path.read_text()
        gvcf, _ = build_demo_gvcf(tmp_path / "gvcf", default_scenario())
        from_file = record_scenario(
            service.runs_dir / view.run_id,
            source="Offline test",
            gvcf=gvcf_reader(str(gvcf), settings),
        )
        assert from_file == scenario
        changed = dataclasses.replace(
            default_scenario(),
            gvcf_records=tuple(
                line.replace("0/0:13:36", "0/0:0:0") for line in default_scenario().gvcf_records
            ),
        )
        assert changed.gvcf_records != default_scenario().gvcf_records
        different, index = build_demo_gvcf(tmp_path / "gvcf", changed)
        assert different != gvcf and index.is_file()
        with pytest.raises(ScenarioRecordError, match="does not reproduce"):
            record_scenario(
                service.runs_dir / view.run_id, gvcf=gvcf_reader(str(different), settings)
            )
        assert (
            from_file.to_demo_scenario("fresh").reference_spans
            == default_scenario().reference_spans
        )
    finally:
        service.close()


def test_demo_record_refuses_a_run_it_could_not_replay_faithfully(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    tight = dataclasses.replace(INVESTIGATION_POLICY, region_record_limit=1)

    def factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        return dataclasses.replace(build_runtime(s, **kwargs), investigation_policy=tight)

    view = RunService(settings, runtime_factory=factory).start_run(_demo_start(tmp_path))
    amended = False
    while (pending := view.pending_review) is not None:
        amend = pending.kind == "gate2" and not amended
        amended = amended or amend
        view = RunService(settings, runtime_factory=factory).submit_review(
            SubmitReviewCommand(
                run_id=view.run_id,
                request_event_id=pending.request_event_id,
                action="amend" if amend else "approve",
                payload={"minimum_depth": 12} if amend else {},
            )
        )
    assert view.state == "completed" and amended
    run_dir = RunService(settings).runs_dir / view.run_id
    with pytest.raises(ScenarioRecordError, match=r"region_record_limit.*--gvcf"):
        record_scenario(run_dir)
    gvcf, _ = build_demo_gvcf(tmp_path / "gvcf", default_scenario())
    with pytest.raises(ScenarioRecordError, match="rebuilt by a Gate 2 decision"):
        record_scenario(run_dir, gvcf=gvcf_reader(str(gvcf), settings))


_BIONEB_RUN = "bio-neb-545-eval-s5-20261108t174354z-c0b33430-a1"
_STAGED = datetime(2026, 10, 30, 9, 14, tzinfo=UTC)
"""When the eval inputs were staged: before the BioNeb run named above started."""
_BIONEB_OUT = f"{_BIONEB_RUN}/execution/{_BIONEB_RUN.removeprefix('bio-neb-')}"


def test_legacy_discovery_uses_original_manifest_without_adoption(tmp_path: Path) -> None:
    from traceome.adapters.fakes import InMemoryReferenceSource
    from traceome.domain.index_source import GALAXY_SUFFIXES, GalaxyFile, PrebuiltGalaxyManifest
    from traceome.interfaces.runtime import DEMO_OBJECTS_DIR

    settings = _settings(tmp_path)
    earlier = RunService(settings).start_run(_demo_start(tmp_path))
    assert earlier.pending_review
    _approve(settings, earlier.run_id, earlier.pending_review.request_event_id)
    storage = demo.DemoObjectStore(settings.resolved_data_dir() / DEMO_OBJECTS_DIR)
    fastqs = _seed_bioneb_run(storage, tmp_path)
    scenario = default_scenario()
    acc = scenario.assembly.accession
    bucket = demo.DEMO_BUCKET
    key = f"{_BIONEB_OUT}/manifest.json"
    manifest = json.loads(storage.read_small(bucket, key))
    manifest["parabricks_argv"] = [
        "pbrun",
        "germline",
        "--ref",
        "ref",
        "--in-fq",
        "a",
        "b",
        "--out-bam",
        "bam",
        "--out-variants",
        "out",
        "--read-group-sm",
        "BioSample",
        "--num-gpus",
        "1",
        "--gvcf",
        "--out-duplicate-metrics",
        "metrics",
        "--logfile",
        "log",
    ]
    files = []
    roles = ("genomic_fasta", "fasta_fai", "bwa_amb", "bwa_ann", "bwa_bwt", "bwa_pac", "bwa_sa")
    fai = storage.read_small(bucket, "reference-index/x/fasta_fai")
    for role, suffix in zip(roles, GALAXY_SUFFIXES, strict=True):
        url = f"http://datacache.galaxyproject.org/brc/{acc}.fa{suffix}"
        data = fai if role == "fasta_fai" else role.encode()
        obj = f"reference-index/x/{role}"
        storage.put_external(
            bucket,
            obj,
            data,
            source_digest=sha256_bytes(url.encode()),
            server_checksum="crc64nvme:AAAAAAAAAAA=",
        )
        if role != "fasta_fai":
            manifest["inputs"].append(
                {
                    "role": role,
                    "object_key": obj,
                    "byte_count": len(data),
                    "sha256": sha256_bytes(data),
                }
            )
        files.append(GalaxyFile(url=url, byte_count=len(data)))
    for item in manifest["inputs"]:
        item["local_target"] = {"read_1": "a", "read_2": "b"}.get(
            item["role"]
        ) or "ref" + GALAXY_SUFFIXES[roles.index(item["role"])]
    storage.put_external(
        bucket, key, json.dumps(manifest).encode(), server_checksum="crc64nvme:AAAAAAAAAAA="
    )
    bundle = PrebuiltGalaxyManifest(
        accession=acc,
        files=tuple(files),
        fai_sha256=sha256_bytes(fai),
        rationale="Verified bundle.",
    )
    refs = InMemoryReferenceSource(
        assemblies=[scenario.assembly],
        sequences={acc: scenario.sequences},
        companions={acc: [scenario.companion]},
        indexes=[bundle],
    )

    def factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        return dataclasses.replace(
            build_runtime(s, **kwargs),
            references=refs,
            storage=storage,
        )

    svc = RunService(_settings(tmp_path), runtime_factory=factory)
    cmd = _demo_start(tmp_path, reuse=True, reuse_bucket=bucket, bucket="new-results").model_copy(
        update={"fastq_inputs": fastqs}
    )
    incomplete_key = key.replace("20261108", "20261107")
    storage.put_external(
        bucket,
        incomplete_key,
        json.dumps(manifest).encode(),
        server_checksum="crc64nvme:AAAAAAAAAAA=",
    )
    before = set(storage._objects)
    view = svc.start_run(cmd)
    gate = view.pending_review
    assert (
        gate
        and gate.subject["index_routes"] == ["prepared", "galaxy", "build"]
        and "BioNeb" in gate.reason
        and "BioSample" in gate.reason
        and "germline" in gate.reason
    )
    svc.submit_review(
        SubmitReviewCommand(
            run_id=view.run_id,
            request_event_id=gate.request_event_id,
            action="approve",
            decided_by="me",
        )
    )
    events = svc.read_events(view.run_id)
    assert EXECUTION_OUTPUTS_VERIFIED_EVENT in {ev.event_type for ev in events}
    assert EXECUTION_JOB_SUBMITTED_EVENT not in {ev.event_type for ev in events}
    assert set(storage._objects) == before
    assert any("BioSample" in item.title for item in svc.get_feed(view.run_id).items)
    wrong = {
        **manifest,
        "parabricks_argv": [
            *manifest["parabricks_argv"][:3],
            "other",
            *manifest["parabricks_argv"][4:],
        ],
    }
    storage.put_external(
        bucket, key, json.dumps(wrong).encode(), server_checksum="crc64nvme:AAAAAAAAAAA="
    )
    refused = svc.start_run(cmd).pending_review
    assert refused and "different recipe or input paths" in refused.reason
    assert "verified Galaxy pull is also available" in refused.reason
    incomplete = {**manifest, "outputs": []}
    storage.put_external(
        bucket, key, json.dumps(incomplete).encode(), server_checksum="crc64nvme:AAAAAAAAAAA="
    )
    refused = svc.start_run(cmd).pending_review
    assert (
        refused
        and "Reuse prepared S3 reference" in refused.reason
        and "missing output" in refused.reason
    )
    storage.put_external(
        bucket, key, json.dumps(manifest).encode(), server_checksum="crc64nvme:AAAAAAAAAAA="
    )
    storage.put_external(
        bucket, "reference-index/x/bwa_sa", b"bad", server_checksum="crc64nvme:AAAAAAAAAAA="
    )
    mismatch = svc.start_run(cmd).pending_review
    assert (
        mismatch
        and mismatch.subject["reuse_source"] is None
        and "Reuse prepared S3 reference" in mismatch.reason
    )


def _seed_bioneb_run(
    store: InMemoryObjectStore, tmp_path: Path, *, contig_shift: int = 0
) -> tuple[str, ...]:
    """A finished BioNeb Execution as the eval bucket holds it: SHA-256 metadata and the store's
    own CRC64NVME/CRC32, no CRC32C. ``contig_shift`` lengthens its reference's first contig.
    Returns the FASTQ URIs."""
    scenario = default_scenario()
    gvcf, tbi = build_demo_gvcf(tmp_path / "bioneb", scenario)
    fai = "".join(
        f"{r.refseq_accession}\t{(r.sequence_length or 0) + (contig_shift if i == 0 else 0)}"
        "\t0\t50\t51\n"
        for i, r in enumerate(scenario.sequences)
    ).encode()
    objects: dict[str, tuple[str, bytes]] = {}

    def put(role: str, key: str, data: bytes) -> None:
        store.put_external(
            demo.DEMO_BUCKET, key, data, server_checksum="crc64nvme:AAAAAAAAAAA=",
            last_modified=_STAGED,
        )  # fmt: skip
        objects[role] = (key, data)

    for index, path in enumerate(build_demo_fastqs(tmp_path / "bioneb", scenario), start=1):
        put(f"read_{index}", f"inputs/s5/read_{index}.fastq.gz", path.read_bytes())
    put("fasta_fai", "reference-index/x/fasta_fai", fai)
    for role, name, data in (
        ("gVCF", "variants.g.vcf.gz", gvcf.read_bytes()),
        ("gvcf_index", "variants.g.vcf.gz.tbi", tbi.read_bytes()),
        ("duplicate_metrics", "duplicates.txt", b"dups"),
        ("wgs_metrics", "wgs-metrics.txt", b"wgs"),
        ("qc_metrics", "qc-metrics.tar", b"tar"),
        ("pbrun_log", "pbrun.log", b"log"),
        ("aligned_bam", "aligned.bam", b"bam"),
    ):
        put(role, f"{_BIONEB_OUT}/{name}", data)
    receipt = json.dumps(
        {"operation": "consume_prepared_reference", "tools": {"samtools": {"version": "x 1.13"}}}
    ).encode()
    put("worker_receipt", f"{_BIONEB_OUT}/worker-receipt.json", receipt)

    def entry(role: str) -> dict[str, Any]:
        key, data = objects[role]
        return {
            "role": role,
            "object_key": key,
            "byte_count": len(data),
            "sha256": sha256_bytes(data),
        }

    manifest = {
        "schema_version": "bio-neb.execution-success-manifest/1",
        "outputs": [entry("aligned_bam"), entry("gVCF")],
        "chain_outputs": [
            entry(r)
            for r in ("gvcf_index", "duplicate_metrics", "pbrun_log", "wgs_metrics", "qc_metrics")
        ],
        "inputs": [entry("read_1"), entry("read_2"), entry("fasta_fai")],
        "worker_receipt": entry("worker_receipt"),
        "worker_runtime_image": "cr.example/bio-neb-parabricks-worker@sha256:" + "e" * 64,
        "pbrun_version": "pbrun: 4.8.0-1",
    }
    put("manifest", f"{_BIONEB_OUT}/manifest.json", json.dumps(manifest).encode())
    return tuple(f"s3://{demo.DEMO_BUCKET}/inputs/s5/read_{i}.fastq.gz" for i in (1, 2))


def test_explicitly_unpriced_proposal_has_no_estimate(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "run")
    event = store.append(EXECUTION_PROPOSAL_COMPILED_EVENT, {"cost_estimate": None})
    actuals = compute_run_actuals(
        store.events(), milestones=RunMilestones(execution_proposal_event_id=event.event_id)
    )
    assert actuals.estimate is None
    assert actuals.jobs == ()


def test_malformed_proposal_cost_must_not_look_unpriced(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "run")
    store.append(EXECUTION_PROPOSAL_COMPILED_EVENT, {"cost_estimate": "not an estimate"})
    with pytest.raises(ValidationError):
        job_actuals(store.events())


def test_stop_after_table_before_investigation_draft_keeps_saved_observations(
    tmp_path: Path,
) -> None:
    from contextlib import closing

    calls = []

    def broken(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        calls.append("attempt")
        raise UserError("investigator unavailable")

    def factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        return dataclasses.replace(
            ctx, models=dataclasses.replace(ctx.models, investigation=FunctionModel(broken))
        )

    settings = _settings(tmp_path)
    with closing(RunService(settings, runtime_factory=factory)) as service:
        first = service.start_run(_demo_start(tmp_path))
        assert first.pending_review
        stopped = service.submit_review(
            SubmitReviewCommand(
                run_id=first.run_id,
                request_event_id=first.pending_review.request_event_id,
                action="approve",
                decided_by="me",
            )
        )
        assert stopped.state == "stopped" and calls
        events = service.read_events(stopped.run_id)
        kinds = [e.event_type for e in events]
        assert "GvcfObservationTableBuilt" in kinds and "InvestigationDraftBuilt" not in kinds
        before = len(calls)
        report = service.get_report(stopped.run_id)
        assert service.read_events(stopped.run_id) == events and len(calls) == before
        assert (
            isinstance(report, StoppedReportView) and report.sections.stop.stage == "investigation"
        )
        partial = report.sections.evidence
        assert partial and partial.rows and partial.table_artifact_ref
        assert partial.approval == "partial_unapproved" and partial.thresholds
        assert partial.file_sample and partial.comparison is None
        assert partial.notice and "before" in partial.notice
        page = render_stopped_report_markdown(report.sections, report.run_path)
        assert partial.file_sample in page and "Recorded minima" in page
        assert "PARTIAL / UNAPPROVED" in page and "File ALT" in page


def test_a_submitted_job_without_a_final_observation_is_unpriced(tmp_path: Path) -> None:
    store = LocalFileStore(tmp_path / "run")
    _approve_estimate(store, 450, "on_demand")
    _submit_job(store, "still-running", "consume_prepared_reference")
    actuals = compute_run_actuals(store.events(), milestones=RunMilestones())
    assert actuals.unpriced_job_ids == ("still-running",)
    assert len(actuals.jobs) == 1 and actuals.jobs[0].usd_cents is None


def test_live_advance_closes_owned_clients_on_the_serving_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from types import SimpleNamespace

    from traceome.interfaces import runtime

    closed: list[str] = []
    active: list[asyncio.AbstractEventLoop] = []

    def model(settings: Settings):
        async def close():
            assert not active or active.pop() is asyncio.get_running_loop()
            closed.append("model")

        return SimpleNamespace(client=SimpleNamespace(close=close))

    class Storage:
        def close(self) -> None:
            closed.append("storage")

    async def advance(*args: Any, **kwargs: Any) -> None:
        active.append(asyncio.get_running_loop())
        if len(closed) >= 6:
            raise asyncio.CancelledError

    monkeypatch.setattr(runtime, "build_nebius_model", model)
    monkeypatch.setattr(
        "traceome.adapters.nebius.storage.create_nebius_s3_client", lambda config: Storage()
    )
    close = runtime.HttpTransport.close

    def record(transport: Any) -> None:
        closed.append("http")
        close(transport)

    monkeypatch.setattr(runtime.HttpTransport, "close", record)
    monkeypatch.setattr(RuntimeContext, "coordinator", lambda *_: SimpleNamespace(advance=advance))
    settings = _live_settings(tmp_path)
    service = RunService(settings)
    try:
        cmd = service.demo_command().validated_copy(update={"mode": "live", "scenario": None})
        status = service.start_run(cmd, advance=False)
        assert sorted(closed) == ["http", "model", "storage"]
        service.resume_run(status.run_id)
        with pytest.raises(asyncio.CancelledError):
            service.resume_run(status.run_id)
        assert not active
        with pytest.raises(RunServiceError, match="fastq_input_refused"):
            service.start_run(
                cmd.validated_copy(update={"fastq_inputs": (str(tmp_path / "absent"),)})
            )
        assert sorted(closed) == ["http"] * 4 + ["model"] * 4 + ["storage"] * 4
    finally:
        service.close()


@pytest.mark.parametrize("publish", [True, False])
def test_partial_paper_read_is_visible_at_publication_and_stop(
    tmp_path: Path, publish: bool
) -> None:
    from contextlib import closing
    from io import StringIO

    from traceome.domain.review_subjects import Gate1Subject
    from traceome.interfaces.cli import render_review
    from traceome.workflows.read_models.closing import render_stopped_report_markdown

    settings = _settings(tmp_path)
    planner = planning_model_fn()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "read_paper_window" not in {t.name for t in info.function_tools}:
            return planner(messages, info)
        if not any(
            getattr(p, "tool_name", None) == "read_paper_window" and p.part_kind == "tool-return"
            for m in messages
            for p in m.parts
        ):
            return ModelResponse(parts=[ToolCallPart("read_paper_window", {"paper_index": 0})])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"targets": [], "rationale": "No variants in the first passage."},
                )
            ]
        )

    def factory(s: Settings, **kwargs: Any) -> RuntimeContext:
        ctx = build_runtime(s, **kwargs)
        return dataclasses.replace(
            ctx, models=dataclasses.replace(ctx.models, planning=FunctionModel(model))
        )

    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_text("No sites here.")
    second.write_text("Unseen detail rs1234")
    with closing(RunService(settings, runtime_factory=factory)) as writer:
        view = writer.start_run(_demo_start(tmp_path, paper_paths=(str(first), str(second))))
        assert view.pending_review and view.pending_review.kind == "gate1"
        a, b = Gate1Subject.model_validate(view.pending_review.subject).scope.paper_coverage
        assert not a.warning and b.read_chars == 0 and b.warning
        for gate in ("gate1", "gate2", "gate3"):
            assert view.pending_review and view.pending_review.kind == gate
            if gate == "gate3":
                preview = StringIO()
                render_review(view.pending_review, preview)
                assert b.warning in preview.getvalue()
            view = writer.submit_review(
                SubmitReviewCommand(
                    run_id=view.run_id,
                    request_event_id=view.pending_review.request_event_id,
                    decided_by="Reader",
                    action="abort" if gate == "gate3" and not publish else "approve",
                )
            )
    with closing(RunService(settings)) as fresh:
        report = fresh.get_report(view.run_id)
        assert report.sections.run_metadata.paper_coverage == (a, b)
        if report.kind == "published":
            assert publish and report.markdown_artifact
            page = fresh.read_artifact(view.run_id, report.markdown_artifact).decode()
        else:
            assert not publish
            page = render_stopped_report_markdown(report.sections, report.run_path)
        assert "Other targets may be missing" in page
        assert b.warning in fresh.get_exploration(view.run_id).initial.lines
