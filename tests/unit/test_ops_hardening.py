"""Authentication, uploads, telemetry and reaper boundaries."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from botocore.exceptions import ClientError
from pydantic import SecretStr, ValidationError

from traceome.adapters.nebius.cli import NebiusConfig
from traceome.adapters.nebius.jobs import SPEC_DIGEST_LABEL, NebiusJobRunner
from traceome.adapters.nebius.reaper import NebiusJobReaper, NebiusObjectReaper
from traceome.adapters.nebius.storage import NebiusObjectStore
from traceome.domain.faults import ProviderError
from traceome.domain.ports import JobSummary, ObjectSummary
from traceome.interfaces import cli
from traceome.interfaces.api import background_server, create_app
from traceome.interfaces.api.models import ReviewDecisionBody, StartDemoRunBody
from traceome.interfaces.api.runner import InProcessRunRunner
from traceome.interfaces.commands import RunSummary, StartRunCommand
from traceome.interfaces.listener import is_loopback_host
from traceome.interfaces.reaper import (
    PROTECTED_S3_PREFIXES,
    execute_reap,
    is_reapable_staged_key,
    plan_reap,
)
from traceome.interfaces.service import RunService
from traceome.interfaces.web.client import ApiError, ControlPlaneClient
from traceome.interfaces.web.view_models import should_show_setup_guide
from traceome.observability import configure_observability, reset_observability, traced_span
from traceome.settings import Settings


@contextmanager
def _running_api(settings: Settings) -> Iterator[str]:
    app = create_app(settings, executor=InProcessRunRunner(settings))
    with background_server(app) as base_url:
        yield base_url


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("0.0.0.0", False),
        ("::", False),
        ("10.0.0.5", False),
        ("vm.example.internal", False),
    ],
)
def test_is_loopback_host(host: str, expected: bool) -> None:
    assert is_loopback_host(host) is expected


def test_serve_refuses_non_loopback_without_api_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TRACEOME_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("TRACEOME_API_TOKEN", raising=False)
    rc = cli.main(["serve", "--host", "0.0.0.0", "--port", "8000"])
    assert rc == cli.EXIT_REFUSED
    assert "TRACEOME_API_TOKEN" in capsys.readouterr().err


def test_settings_loads_docker_secrets_dir_and_redacts_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "traceome_api_token").write_text("super-secret-vm-token\n", encoding="utf-8")
    monkeypatch.setenv("TRACEOME_SECRETS_DIR", str(secrets_dir))
    monkeypatch.delenv("TRACEOME_API_TOKEN", raising=False)

    settings = Settings(data_dir=tmp_path / "data")
    assert settings.api_token is not None
    assert settings.api_token.get_secret_value().strip() == "super-secret-vm-token"
    assert "super-secret-vm-token" not in repr(settings)

    options = RunService(settings).list_options()
    assert "super-secret-vm-token" not in options.model_dump_json()


@pytest.mark.asyncio
async def test_api_bearer_auth_and_health_exemption(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, api_token=SecretStr("tok-secret-123"))
    with _running_api(settings) as base_url:
        unauth = ControlPlaneClient(base_url)
        wrong = ControlPlaneClient(base_url, api_token="wrong-token")
        authed = ControlPlaneClient(base_url, api_token="tok-secret-123")
        try:
            health = await unauth.health()
            assert health.status == "ok"

            for meta_path in ("/docs", "/redoc", "/openapi.json"):
                resp = httpx.get(f"{base_url}{meta_path}", timeout=2.0)
                assert resp.status_code == 404

            for bad_client in (unauth, wrong):
                with pytest.raises(ApiError) as exc_info:
                    await bad_client.get_options()
                assert exc_info.value.status_code == 401
                assert exc_info.value.code == "unauthorized"

            opts = await authed.get_options()
            assert opts.default_demo_scenario
        finally:
            await unauth.aclose()
            await wrong.aclose()
            await authed.aclose()


@pytest.mark.asyncio
async def test_api_upload_id_confinement_accepts_uploaded_and_refuses_traversal(
    tmp_path: Path,
) -> None:
    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("do not disclose", encoding="utf-8")
    settings = Settings(data_dir=tmp_path / "data")

    with _running_api(settings) as base_url:
        client = ControlPlaneClient(base_url)
        try:
            uploaded = await client.upload_paper("study.txt", b"Variant rs4149056.", "text/plain")
            assert "/" not in uploaded.upload_id
            assert not hasattr(uploaded, "path")

            started = await client.start_demo_run(
                StartDemoRunBody(paper_paths=(uploaded.upload_id,), requested_by="dr-test")
            )
            assert started.mode == "demo"

            for bad_ref in (
                str(secret_file),
                "/etc/passwd",
                "../host_secret.txt",
                "0123456789abcdef-missing.txt",
            ):
                with pytest.raises(ApiError) as exc_info:
                    await client.start_demo_run(StartDemoRunBody(paper_paths=(bad_ref,)))
                assert exc_info.value.status_code == 400
                assert exc_info.value.code == "paper_refused"

            uploads_dir = settings.resolved_data_dir() / "uploads" / "papers"
            symlink_id = "0" * 64 + "-link.txt"
            (uploads_dir / symlink_id).symlink_to(secret_file)
            with pytest.raises(ApiError) as sym_err:
                await client.start_demo_run(StartDemoRunBody(paper_paths=(symlink_id,)))
            assert sym_err.value.status_code == 400
            assert sym_err.value.code == "paper_refused"
        finally:
            await client.aclose()


def test_per_run_secret_selectors_override_global_and_reject_demo(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="cloud secret selectors"):
        StartRunCommand(
            sample_id="s1",
            research_question="q",
            fastq_inputs=("a.fq.gz",),
            mode="demo",
            s3_access_key_id_secret_selector="sec-id",
        )

    captured_settings: list[Settings] = []

    def fake_runtime_factory(settings: Settings, **_kwargs: Any) -> Any:
        captured_settings.append(settings)
        raise RuntimeError("stop-after-capture")

    base_settings = Settings(
        data_dir=tmp_path,
        s3_bucket="my-bucket",
        s3_access_key_id_secret_selector="global-key-sel",
        s3_secret_access_key_secret_selector="global-sec-sel",
    )
    service = RunService(base_settings, runtime_factory=fake_runtime_factory)
    cmd = StartRunCommand(
        sample_id="s1",
        research_question="q",
        fastq_inputs=("s3://my-bucket/reads.fq.gz",),
        mode="live",
        s3_access_key_id_secret_selector="run-key-sel",
        s3_secret_access_key_secret_selector="run-sec-sel",
    )
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        service.start_run(cmd, advance=False)

    assert len(captured_settings) == 1
    assert captured_settings[0].worker_secret_env() == (
        ("TRACEOME_S3_ACCESS_KEY_ID", "run-key-sel"),
        ("TRACEOME_S3_SECRET_ACCESS_KEY", "run-sec-sel"),
    )


def test_setup_status_requires_worker_selectors_and_drives_guide_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cfg = tmp_path / "nebius-config.yaml"
    fake_cfg.write_text("profiles: {}\n", encoding="utf-8")
    monkeypatch.setenv("NEBIUS_CONFIG_PATH", str(fake_cfg))
    monkeypatch.setattr("shutil.which", lambda _exe: "/usr/local/bin/nebius")

    partial = Settings(
        data_dir=tmp_path,
        nebius_api_key=SecretStr("sk-secret-value"),
        s3_access_key_id="AKIA-TEST",
        s3_secret_access_key=SecretStr("s3-secret-value"),
        worker_image="cr.eu-north1.nebius.cloud/reg/worker:p6a",
        s3_access_key_id_secret_selector="sel-key",
        s3_secret_access_key_secret_selector=None,
    )
    partial_opts = RunService(partial).list_options()
    assert partial_opts.setup.worker_secret_selectors_set is False
    assert partial_opts.setup.live_ready is False
    assert partial_opts.live_ready is False
    with pytest.raises(ValidationError, match="live_ready"):
        partial_opts.validated_copy(update={"live_ready": True})
    assert should_show_setup_guide(partial_opts, ()) is True

    existing_run = RunSummary(
        run_id="00000000-0000-4000-8000-000000000001",
        mode="demo",
        state="completed",
        sample_id="s1",
        research_question="q",
        created_at="2026-12-08T00:00:00Z",
        updated_at="2026-12-08T00:00:00Z",
    )
    assert should_show_setup_guide(partial_opts, (existing_run,)) is False

    full = partial.model_copy(update={"s3_secret_access_key_secret_selector": "sel-sec"})
    full_opts = RunService(full).list_options()
    assert full_opts.setup.nebius_api_key_set is True
    assert full_opts.setup.s3_credentials_set is True
    assert full_opts.setup.worker_image_set is True
    assert full_opts.setup.worker_secret_selectors_set is True
    assert full_opts.setup.live_ready is True
    assert full_opts.live_ready is True
    assert type(full_opts).model_validate_json(full_opts.model_dump_json()) == full_opts
    assert should_show_setup_guide(full_opts, ()) is False
    dumped = full_opts.model_dump_json()
    assert "sk-secret-value" not in dumped
    assert "s3-secret-value" not in dumped


def test_cli_emits_single_root_span_with_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spans_path = tmp_path / "spans.jsonl"
    monkeypatch.setenv("TRACEOME_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRACEOME_OBSERVABILITY_BACKEND", "jsonl")
    monkeypatch.setenv("TRACEOME_OBSERVABILITY_JSONL_PATH", str(spans_path))
    try:
        rc = cli.main(["run", "start", "--mode", "demo", "--json"])
        assert rc == cli.EXIT_OK
    finally:
        reset_observability()

    records = [
        json.loads(line)
        for line in spans_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    spans = [r for r in records if r.get("kind") != "log"]
    roots = [r for r in spans if r.get("parent_span_id") is None]
    assert len(roots) == 1
    root = roots[0]
    assert root["name"] == "traceome.cli.run.start"
    run_id = root["attributes"].get("traceome.run_id")
    assert isinstance(run_id, str) and len(run_id) == 36
    trace_ids = {r["trace_id"] for r in records}
    assert trace_ids == {root["trace_id"]}
    child_names = {r["name"] for r in spans if r.get("parent_span_id") is not None}
    assert "traceome.stage.planning" in child_names


def test_s3_head_missing_probe_logs_ok_info_not_error(tmp_path: Path) -> None:
    spans_path = tmp_path / "s3-spans.jsonl"
    settings = Settings(
        data_dir=tmp_path,
        observability_backend="jsonl",
        observability_jsonl_path=spans_path,
    )
    configure_observability(settings)
    try:
        mock_s3 = MagicMock()
        mock_s3.head_object.side_effect = ClientError(
            {
                "Error": {"Code": "404", "Message": "Not Found"},
                "ResponseMetadata": {"HTTPStatusCode": 404},
            },
            "HeadObject",
        )
        store = NebiusObjectStore(config=NebiusConfig(), s3_client=mock_s3)
        assert store.head("my-bucket", "stage2-reuse/absent.json") is None

        mock_s3.head_object.side_effect = ClientError(
            {
                "Error": {"Code": "AccessDenied", "Message": "Denied"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "HeadObject",
        )
        with pytest.raises(ProviderError) as exc_info:
            store.head("my-bucket", "stage2-reuse/forbidden.json")
        assert exc_info.value.detail == "storage_access_refused"
    finally:
        reset_observability()

    records = [
        json.loads(line)
        for line in spans_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 2
    miss_span, err_span = records
    assert miss_span["status"] == "OK"
    assert miss_span["attributes"]["s3.outcome"] == "object_missing"
    assert miss_span["attributes"]["traceome.probe"] == "miss"
    assert err_span["status"] == "ERROR"
    assert err_span["attributes"]["s3.outcome"] == "storage_access_refused"


def test_observability_preserves_token_telemetry_attributes(tmp_path: Path) -> None:
    jsonl_spans = tmp_path / "direct.jsonl"
    configure_observability(
        Settings(
            data_dir=tmp_path,
            observability_backend="jsonl",
            observability_jsonl_path=jsonl_spans,
        )
    )
    try:
        with traced_span(
            "traceome.agent.run",
            max_tokens=8192,
            **{
                "gen_ai.usage.input_tokens": 1200,
                "gen_ai.usage.output_tokens": 340,
            },
        ) as span:
            span.set(dropped=None, extra_path=tmp_path)
    finally:
        reset_observability()

    direct_attrs = json.loads(jsonl_spans.read_text(encoding="utf-8").strip())["attributes"]
    assert direct_attrs["gen_ai.usage.input_tokens"] == 1200
    assert direct_attrs["gen_ai.usage.output_tokens"] == 340
    assert direct_attrs["max_tokens"] == 8192
    assert "dropped" not in direct_attrs
    assert "extra_path" not in direct_attrs

    otel_spans = tmp_path / "otel-mirror.jsonl"
    handle = configure_observability(
        Settings(
            data_dir=tmp_path,
            observability_backend="otlp",
            otlp_endpoint="http://127.0.0.1:1/v1/traces",
            observability_jsonl_path=otel_spans,
        )
    )
    try:
        with traced_span(
            "traceome.agent.run",
            max_tokens=16384,
            **{
                "gen_ai.usage.input_tokens": 2400,
                "gen_ai.usage.output_tokens": 512,
            },
        ):
            pass
    finally:
        handle.flush()
        reset_observability()

    otel_records = [
        json.loads(line)
        for line in otel_spans.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    otel_span = next(rec for rec in otel_records if rec["name"] == "traceome.agent.run")
    assert otel_span["attributes"]["gen_ai.usage.input_tokens"] == 2400
    assert otel_span["attributes"]["gen_ai.usage.output_tokens"] == 512
    assert otel_span["attributes"]["max_tokens"] == 16384


def test_pydantic_ai_instrumentation_omits_genomic_and_secret_content(tmp_path: Path) -> None:
    """Real Pydantic AI agent under OTel export emits coarse spans with zero prompt/genomic content (A2)."""
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    spans_path = tmp_path / "otel-agent-spans.jsonl"
    genomic_sentinel = "GENOMIC_SENTINEL_ATCG_rs4149056_PATIENT_42"
    secret_sentinel = "SECRET_SENTINEL_TOKEN_987654"

    handle = configure_observability(
        Settings(
            data_dir=tmp_path,
            observability_backend="otlp",
            otlp_endpoint="http://127.0.0.1:1/v1/traces",
            observability_jsonl_path=spans_path,
        )
    )
    try:

        def _respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart(f"Observed {genomic_sentinel} ({secret_sentinel})")]
            )

        agent = Agent(FunctionModel(_respond), system_prompt="Analyze variant.")
        with traced_span("traceome.agent.run", **{"traceome.run_id": "run-privacy-1"}):
            result = agent.run_sync(f"Inspect {genomic_sentinel} with {secret_sentinel}")
        assert genomic_sentinel in result.output
    finally:
        handle.flush()
        reset_observability()

    raw = spans_path.read_text(encoding="utf-8")
    assert raw.strip()
    assert genomic_sentinel not in raw
    assert secret_sentinel not in raw
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    names = {r["name"] for r in records}
    assert "traceome.agent.run" in names
    assert names == {"traceome.agent.run"}


class _FakeReapStorage:
    def __init__(self, objects: list[ObjectSummary]) -> None:
        self._objects = objects
        self.deleted: list[tuple[str, str]] = []

    def list_objects(self, bucket: str, prefix: str) -> tuple[ObjectSummary, ...]:
        return tuple(o for o in self._objects if o.bucket == bucket and o.key.startswith(prefix))

    def delete_object(self, bucket: str, key: str) -> None:
        self.deleted.append((bucket, key))


class _FakeReapCompute:
    def __init__(self, jobs: list[JobSummary]) -> None:
        self._jobs = jobs
        self.cancelled: list[str] = []

    def list_jobs(self) -> tuple[JobSummary, ...]:
        return tuple(self._jobs)

    def cancel_job(self, job_id: str) -> None:
        self.cancelled.append(job_id)


def test_reaper_protects_eval_prefixes_and_targets_only_stale_staged_and_labelled_jobs() -> None:
    now = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    old = now - timedelta(days=20)
    fresh = now - timedelta(days=2)
    old_job = now - timedelta(hours=36)
    fresh_job = now - timedelta(hours=2)

    objects = [
        ObjectSummary(
            bucket="bio-neb-evals",
            key="staged-inputs/run1/a.fq.gz",
            byte_count=10,
            last_modified=old,
        ),
        ObjectSummary(
            bucket="bio-neb-evals",
            key="staged-inputs/run2/b.fq.gz",
            byte_count=10,
            last_modified=fresh,
        ),
        ObjectSummary(
            bucket="bio-neb-evals",
            key="adopted/s5l5/receipt.json",
            byte_count=10,
            last_modified=old,
        ),
        ObjectSummary(
            bucket="bio-neb-evals", key="stage2-reuse/abc.json", byte_count=10, last_modified=old
        ),
        ObjectSummary(
            bucket="bio-neb-evals", key="inputs/sample.fq.gz", byte_count=10, last_modified=old
        ),
        ObjectSummary(
            bucket="bio-neb-evals",
            key="635-reuse-records/rec.json",
            byte_count=10,
            last_modified=old,
        ),
        ObjectSummary(
            bucket="bio-neb-evals",
            key="prepared-references/ref.fa",
            byte_count=10,
            last_modified=old,
        ),
        ObjectSummary(
            bucket="bio-neb-evals", key="runs/run1/out.g.vcf.gz", byte_count=10, last_modified=old
        ),
    ]
    jobs = [
        JobSummary(
            job_id="job-orphan",
            name="traceome-gpu-1",
            status="running",
            created_at=old_job,
            labels=((SPEC_DIGEST_LABEL, "0123456789abcdef"),),
        ),
        JobSummary(
            job_id="job-fresh",
            name="traceome-gpu-2",
            status="running",
            created_at=fresh_job,
            labels=((SPEC_DIGEST_LABEL, "0123456789abcdef"),),
        ),
        JobSummary(
            job_id="job-done",
            name="traceome-gpu-3",
            status="succeeded",
            created_at=old_job,
            labels=((SPEC_DIGEST_LABEL, "0123456789abcdef"),),
        ),
        JobSummary(
            job_id="job-foreign",
            name="other-team-job",
            status="running",
            created_at=old_job,
            labels=(("owner", "someone-else"),),
        ),
    ]

    plan = plan_reap(bucket="bio-neb-evals", objects=objects, jobs=jobs, now=now)
    assert [o.key for o in plan.stale_objects] == ["staged-inputs/run1/a.fq.gz"]
    assert plan.skipped_protected_objects == 6
    assert [j.job_id for j in plan.stale_jobs] == ["job-orphan"]
    assert plan.skipped_unlabelled_jobs == 1

    storage = _FakeReapStorage(objects)
    compute = _FakeReapCompute(jobs)
    dry = execute_reap(
        bucket="bio-neb-evals", storage=storage, compute=compute, apply=False, now=now
    )
    assert dry.applied is False
    assert storage.deleted == []
    assert compute.cancelled == []

    execute_reap(compute=compute, apply=True, now=now)
    assert not compute.cancelled
    applied = execute_reap(
        bucket="bio-neb-evals",
        storage=storage,
        compute=compute,
        apply=True,
        now=now,
        cancel_job_ids=("job-orphan",),
    )
    assert applied.applied is True
    assert applied.deleted_object_keys == ("staged-inputs/run1/a.fq.gz",)
    assert applied.cancelled_job_ids == ("job-orphan",)
    assert storage.deleted == [("bio-neb-evals", "staged-inputs/run1/a.fq.gz")]
    assert compute.cancelled == ["job-orphan"]


@pytest.mark.parametrize("prefix", PROTECTED_S3_PREFIXES)
def test_reaper_refuses_protected_prefixes(prefix: str) -> None:
    assert is_reapable_staged_key(f"{prefix}file.json") is False
    with pytest.raises(ValueError, match="protected prefix"):
        execute_reap(bucket="bio-neb-evals", staged_input_prefix=prefix)


def test_live_run_adapters_have_no_reaper_operations() -> None:
    from traceome.domain.ports import ObjectStorePort
    from traceome.interfaces.reaper import ComputeJobReapPort, StagedObjectReapPort

    storage = NebiusObjectStore(config=NebiusConfig(), s3_client=MagicMock())
    compute = NebiusJobRunner(MagicMock())
    assert isinstance(storage, ObjectStorePort)
    assert not isinstance(storage, StagedObjectReapPort)
    assert not isinstance(compute, ComputeJobReapPort)
    assert not any(hasattr(storage, name) for name in ("list_objects", "delete_object"))
    assert not any(hasattr(compute, name) for name in ("list_jobs", "cancel_job"))


def test_reaper_does_not_accept_an_object_from_another_bucket() -> None:
    now = datetime(2026, 12, 8, 12, tzinfo=UTC)
    foreign = ObjectSummary(
        bucket="other",
        key="staged-inputs/old",
        byte_count=1,
        last_modified=now - timedelta(days=21),
    )
    storage = MagicMock()
    storage.list_objects.return_value = (foreign,)
    report = execute_reap(bucket="wanted", storage=storage, now=now, apply=True)
    storage.delete_object.assert_not_called()
    assert not report.plan.stale_objects


@pytest.mark.parametrize("bad_token", [None, "", "token"])
def test_partial_reaper_listing_cannot_authorize_a_deletion(bad_token: str | None) -> None:
    s3 = MagicMock()
    s3.list_objects_v2.side_effect = [
        {
            "Contents": [
                {
                    "Key": "staged-inputs/old",
                    "Size": 100,
                    "LastModified": datetime(2025, 1, 1, tzinfo=UTC),
                }
            ],
            "IsTruncated": True,
            "NextContinuationToken": "token",
        },
        {"IsTruncated": True, "NextContinuationToken": bad_token},
        {"IsTruncated": False},
    ]
    store = NebiusObjectReaper(config=NebiusConfig(), s3_client=s3)
    with pytest.raises(ProviderError, match="invalid_continuation"):
        execute_reap(
            bucket="wanted", storage=store, now=datetime(2026, 11, 1, tzinfo=UTC), apply=True
        )
    s3.delete_object.assert_not_called()


@pytest.mark.parametrize(
    "pagination",
    [
        {"NextContinuationToken": "a"},
        pytest.param({"IsTruncated": False, "NextContinuationToken": "a"}, marks=pytest.mark.tail),
        pytest.param({"IsTruncated": None}, marks=pytest.mark.tail),
        pytest.param({"IsTruncated": 0}, marks=pytest.mark.tail),
        pytest.param({"IsTruncated": True, "NextContinuationToken": " a "}, marks=pytest.mark.tail),
    ],
)
def test_inconsistent_pagination_cannot_authorize_maintenance(
    pagination: dict[str, object],
) -> None:
    s3 = MagicMock()
    s3.list_objects_v2.side_effect = [
        {
            "Contents": [
                {
                    "Key": "staged-inputs/old",
                    "Size": 10,
                    "LastModified": datetime(2025, 1, 1, tzinfo=UTC),
                }
            ],
            **pagination,
        },
        {"IsTruncated": False},
    ]
    store = NebiusObjectReaper(config=NebiusConfig(), s3_client=s3)
    with pytest.raises(ProviderError, match="invalid_continuation"):
        execute_reap(
            bucket="bucket", storage=store, now=datetime(2026, 11, 1, tzinfo=UTC), apply=True
        )
    s3.delete_object.assert_not_called()


def test_maintenance_requires_the_exact_digest_label_from_the_job_writer() -> None:
    cli = MagicMock()
    cli.config = NebiusConfig(project_id="project")
    digest = "abcd1234abcd1234"
    malformed = [None, False, 0, {}, [], "unrelated", " " + digest, "x" * 16, "f" * 15]
    labels = [{SPEC_DIGEST_LABEL: value} for value in malformed]
    labels.append({" " + SPEC_DIGEST_LABEL: digest})
    cli.read_json.return_value = {
        "items": [
            {
                "metadata": {
                    "id": f"job-{idx}",
                    "name": "old",
                    "created_at": "2025-01-01T00:00:00Z",
                    "labels": label,
                },
                "status": {"state": "RUNNING"},
            }
            for idx, label in enumerate(labels)
        ]
    }
    report = execute_reap(
        compute=NebiusJobReaper(cli), now=datetime(2026, 11, 1, tzinfo=UTC), apply=True
    )
    assert report.cancelled_job_ids == ()
    assert report.plan.skipped_unlabelled_jobs == len(labels)
    cli.read_json.assert_called_once()
    cli.mutate_json.assert_not_called()


def test_incomplete_job_list_blocks_the_entire_cleanup() -> None:
    cli = MagicMock()
    cli.config = NebiusConfig(project_id="project")
    cli.read_json.return_value = {"items": [], "next_page_token": "more"}
    store = MagicMock()
    store.list_objects.return_value = (
        ObjectSummary(
            bucket="bucket",
            key="staged-inputs/stale",
            byte_count=1,
            last_modified=datetime(2025, 1, 1, tzinfo=UTC),
        ),
    )
    with pytest.raises(ProviderError, match="invalid_continuation"):
        execute_reap(
            bucket="bucket",
            storage=store,
            compute=NebiusJobReaper(cli),
            now=datetime(2026, 11, 1, tzinfo=UTC),
            apply=True,
        )
    store.delete_object.assert_not_called()


def test_nebius_adapters_list_and_cancel_reap_methods() -> None:
    mock_s3 = MagicMock()
    t0 = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    mock_s3.list_objects_v2.side_effect = [
        {
            "Contents": [{"Key": "staged-inputs/a.fq.gz", "Size": 100, "LastModified": t0}],
            "IsTruncated": True,
            "NextContinuationToken": "tok-2",
        },
        {
            "Contents": [{"Key": "staged-inputs/b.fq.gz", "Size": 200, "LastModified": t0}],
            "IsTruncated": False,
        },
    ]
    store = NebiusObjectReaper(config=NebiusConfig(), s3_client=mock_s3)
    listed = store.list_objects("my-bucket", "staged-inputs/")
    assert not hasattr(store, "put_bytes")
    assert [o.key for o in listed] == ["staged-inputs/a.fq.gz", "staged-inputs/b.fq.gz"]
    store.delete_object("my-bucket", "staged-inputs/a.fq.gz")
    mock_s3.delete_object.assert_called_once_with(Bucket="my-bucket", Key="staged-inputs/a.fq.gz")

    mock_cli = MagicMock()
    mock_cli.config = NebiusConfig(project_id="proj-1")
    mock_cli.read_json.return_value = {
        "items": [
            {
                "metadata": {
                    "id": "job-1",
                    "name": "traceome-1",
                    "created_at": "2026-11-01T00:00:00Z",
                    "labels": {SPEC_DIGEST_LABEL: "abcd1234abcd1234"},
                },
                "status": {"state": "RUNNING"},
            }
        ]
    }
    mock_cli.mutate_json.return_value = {}
    runner = NebiusJobReaper(mock_cli)
    assert not hasattr(runner, "submit")
    jobs = runner.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].job_id == "job-1" and jobs[0].status == "running"
    runner.cancel_job("job-1")
    mock_cli.mutate_json.assert_called_once_with(("ai", "job", "cancel", "--id", "job-1"))


def test_launch_devlab_script_requires_auth_secret_and_propagates_flags(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "launch-devlab.sh"
    log_file = tmp_path / "nebius-args.txt"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_nebius = fake_bin / "nebius"
    fake_nebius.write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "{log_file}"\n',
        encoding="utf-8",
    )
    fake_nebius.chmod(0o755)

    base_env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "TRACEOME_APP_IMAGE": "cr.eu-north1.nebius.cloud/reg/traceome-app:test",
    }
    base_env.pop("DEVLAB_AUTH_SECRET", None)

    refused = subprocess.run(
        ["bash", str(script), "--apply"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0
    assert "DEVLAB_AUTH_SECRET" in refused.stderr
    assert not log_file.exists()

    authed_env = {**base_env, "DEVLAB_AUTH_SECRET": "traceome-web-auth"}
    dry = subprocess.run(
        ["bash", str(script)],
        env=authed_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY-RUN" in dry.stdout
    dry_args = log_file.read_text(encoding="utf-8").splitlines()
    assert "--auth-token-secret" in dry_args
    assert "traceome-web-auth" in dry_args
    assert "--primary-route-port" in dry_args
    assert "8080" in dry_args
    assert "--dry-run" in dry_args
    assert any("--trusted-ingress private-bridge" in arg for arg in dry_args)

    subprocess.run(
        ["bash", str(script), "--apply"],
        env=authed_env,
        capture_output=True,
        text=True,
        check=True,
    )
    apply_args = log_file.read_text(encoding="utf-8").splitlines()
    assert "--auth-token-secret" in apply_args
    assert "--dry-run" not in apply_args


def _wait_http_ok(
    url: str, proc: subprocess.Popen[str], *, timeout: float = 25.0
) -> httpx.Response:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            pytest.fail(f"process exited early ({proc.returncode}) for {url}:\n{out}\n{err}")
        try:
            resp = httpx.get(url, timeout=1.0)
            if resp.status_code == 200:
                return resp
        except httpx.HTTPError:
            time.sleep(0.15)
    pytest.fail(f"timed out waiting for {url}")


def _stop_proc(proc: subprocess.Popen[str]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


@pytest.mark.asyncio
async def test_two_process_serve_and_web_zero_key_demo_end_to_end_and_api_traces(
    tmp_path: Path,
) -> None:
    """Real two-process `traceome serve` (default SQLite+DBOS) + `traceome web` zero-key demo (A1)."""
    api_port = _free_port()
    web_port = _free_port()
    spans_path = tmp_path / "api-spans.jsonl"
    api_env = {
        **os.environ,
        "TRACEOME_DATA_DIR": str(tmp_path / "data"),
        "TRACEOME_OBSERVABILITY_BACKEND": "jsonl",
        "TRACEOME_OBSERVABILITY_JSONL_PATH": str(spans_path),
    }
    api_env.pop("TRACEOME_API_TOKEN", None)
    api_env.pop("TRACEOME_EXECUTOR_BACKEND", None)  # default: dbos

    api_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "traceome.interfaces.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(api_port),
        ],
        env=api_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    api_url = f"http://127.0.0.1:{api_port}"
    web_url = f"http://127.0.0.1:{web_port}"
    web_proc: subprocess.Popen[str] | None = None
    try:
        _wait_http_ok(f"{api_url}/health", api_proc)

        web_env = {**os.environ}
        web_env.pop("TRACEOME_API_TOKEN", None)
        web_env.pop("PYTEST_CURRENT_TEST", None)
        web_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "traceome.interfaces.cli",
                "web",
                "--api-url",
                api_url,
                "--host",
                "127.0.0.1",
                "--port",
                str(web_port),
            ],
            env=web_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        web_resp = _wait_http_ok(f"{web_url}/", web_proc)
        assert "TraceOme" in web_resp.text
        assert "Control plane unreachable" not in web_resp.text

        client = ControlPlaneClient(api_url)
        try:
            status = await client.start_demo_run(StartDemoRunBody(requested_by="dr-two-proc"))
            run_id = status.run_id
            last_answered: str | None = None

            for _gate in range(6):
                for _ in range(150):
                    status, active = await client.get_run(run_id)
                    if not active and status.state in {"completed", "stopped"}:
                        break
                    if (
                        not active
                        and status.state == "paused"
                        and status.pending_review is not None
                        and status.pending_review.request_event_id != last_answered
                    ):
                        break
                    time.sleep(0.1)
                if status.state == "completed":
                    break
                assert status.state == "paused" and status.pending_review is not None
                legal = status.pending_review.legal_actions
                chosen = (
                    "approve"
                    if "approve" in legal
                    else ("continue" if "continue" in legal else legal[0])
                )
                last_answered = status.pending_review.request_event_id
                await client.submit_review(
                    run_id,
                    ReviewDecisionBody(
                        request_event_id=last_answered,
                        action=chosen,
                        decided_by="dr-two-proc",
                    ),
                )
            assert status.state == "completed"
            report = await client.get_report(run_id)
            assert report.run_id == run_id
        finally:
            await client.aclose()
    finally:
        if web_proc is not None:
            _stop_proc(web_proc)
        _stop_proc(api_proc)

    records = [
        json.loads(line)
        for line in spans_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    spans = [r for r in records if r.get("kind") != "log"]
    advance_roots = [
        r for r in spans if r["name"] == "traceome.run.advance" and r.get("parent_span_id") is None
    ]
    assert len(advance_roots) >= 1
    assert all(r["attributes"].get("traceome.run_id") == run_id for r in advance_roots)
    root_trace_ids = {r["trace_id"] for r in advance_roots}
    stage_spans = [r for r in spans if r["name"].startswith("traceome.stage.")]
    assert len(stage_spans) >= 4
    assert all(r["trace_id"] in root_trace_ids and r.get("parent_span_id") for r in stage_spans)


def test_explicit_job_selection_cannot_outlive_a_change_of_owner() -> None:
    now = datetime(2026, 11, 1, tzinfo=UTC)
    job = JobSummary(
        job_id="old",
        name="old",
        status="running",
        created_at=now - timedelta(hours=25),
        labels=((SPEC_DIGEST_LABEL, "0123456789abcdef"),),
    )
    changed = job.validated_copy(update={"labels": ((SPEC_DIGEST_LABEL, "abcdef0123456789"),)})
    compute = MagicMock()
    compute.list_jobs.side_effect = [(job,), (changed,)]
    with pytest.raises(ValueError, match="changed"):
        execute_reap(compute=compute, apply=True, now=now, cancel_job_ids=("old",))
    compute.cancel_job.assert_not_called()


@pytest.mark.asyncio
async def test_changed_upload_is_refused_on_all_launch_paths(tmp_path: Path) -> None:
    import asyncio

    from traceome.interfaces.commands import FollowUpCommand, SubmitReviewCommand

    settings = Settings(data_dir=tmp_path)
    service = RunService(settings)
    try:
        cmd = service.demo_command(target_hints=service.demo_command().target_hints[:2])
        parent = await asyncio.to_thread(service.start_run, cmd)
        for gate in ("gate1", "gate3"):
            assert parent.pending_review and parent.pending_review.kind == gate
            parent = await asyncio.to_thread(
                service.submit_review,
                SubmitReviewCommand(
                    run_id=parent.run_id,
                    request_event_id=parent.pending_review.request_event_id,
                    action="approve",
                ),
            )
        with _running_api(settings) as url:
            client = ControlPlaneClient(url)
            try:
                up = await client.upload_paper("ref.txt", b"chrI:12345", "text/plain")
                staged = tmp_path / "uploads" / "papers" / up.upload_id
                staged.unlink()
                staged.write_bytes(b"chrI:22345")
                options = await client.get_follow_up_options(parent.run_id)
                papers = (up.upload_id,)
                linked = FollowUpCommand(
                    through=options.through,
                    source=options.choices[0].source,
                    research_question="Verify the citation",
                    paper_paths=papers,
                )
                launches = (
                    lambda: client.start_run(cmd.validated_copy(update={"paper_paths": papers})),
                    lambda: client.start_demo_run(StartDemoRunBody(paper_paths=papers)),
                    lambda: client.start_follow_up(parent.run_id, linked),
                )
                for launch in launches:
                    with pytest.raises(ApiError) as exc:
                        await launch()
                    assert (exc.value.status_code, exc.value.code) == (400, "paper_refused")
                assert [r.run_id for r in await client.list_runs()] == [parent.run_id]
                staged.unlink()
                staged.write_bytes(b"chrI:12345")
                child = await client.start_follow_up(parent.run_id, linked)
                assert child.milestones.run_request
                (ref,) = child.milestones.run_request.paper_artifacts
                assert ref.artifact_id == f"sha256:{up.sha256}"
            finally:
                await client.aclose()
    finally:
        service.close()


@pytest.mark.parametrize("mode", [[], ["--demo"], ["--embedded-api"]])
def test_external_web_needs_trusted_ingress_even_with_control_plane_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: list[str],
) -> None:
    import traceome.interfaces.api as api
    from traceome.interfaces.web import app as web

    monkeypatch.setenv("TRACEOME_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRACEOME_API_TOKEN", "backend-only")
    monkeypatch.setattr(web, "run_web", lambda **kwargs: pytest.fail("public listener attempted"))
    monkeypatch.setattr(
        api, "background_server", lambda *args: pytest.fail("API startup attempted")
    )
    for ingress in ([], ["--trusted-ingress", "0.0.0.0/0"]):
        assert cli.main(["web", "--host", "0.0.0.0", *mode, *ingress]) == cli.EXIT_REFUSED
        assert "--trusted-ingress" in capsys.readouterr().err


def test_browser_trust_boundary_is_shared_by_pages_downloads_and_live_connections(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route, WebSocketRoute
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocket, WebSocketDisconnect

    from traceome.interfaces.listener import Listener, WebIngress

    async def ok(request: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    async def connected(ws: WebSocket) -> None:
        await ws.accept()
        await ws.close()

    routes = Starlette(
        routes=[
            Route("/{view:path}", ok, methods=["GET", "POST"]),
            WebSocketRoute("/_nicegui_ws/socket.io", connected),
        ]
    )
    policy = WebIngress.for_bind("0.0.0.0", "10.32.0.3/32")
    app = Listener(routes, web=policy)
    origin = {"Origin": "https://traceome.invalid"}
    caplog.set_level(logging.INFO, logger="traceome.access")
    for peer, allowed in (("10.32.0.3", True), ("10.32.0.4", False)):
        with TestClient(app, base_url="https://traceome.invalid", client=(peer, 1000)) as client:
            for path in ("/", "/controls", "/workspace/demo", "/reports/demo", "/download/demo"):
                reply = client.get(
                    path + "?q=private-marker", headers={"X-Forwarded-For": "10.32.0.3"}
                )
                assert reply.status_code == (200 if allowed else 403)
            assert client.post("/workspace/demo/explore", headers=origin).status_code == (
                200 if allowed else 403
            )
            assert (
                client.post(
                    "/controls", headers={"Origin": "https://different.invalid"}
                ).status_code
                == 403
            )
            for incoming in (origin, {"Origin": "https://different.invalid"}):
                if allowed and incoming == origin:
                    with client.websocket_connect(
                        "wss://traceome.invalid/_nicegui_ws/socket.io", headers=incoming
                    ):
                        pass
                else:
                    with (
                        pytest.raises(WebSocketDisconnect),
                        client.websocket_connect(
                            "wss://traceome.invalid/_nicegui_ws/socket.io", headers=incoming
                        ),
                    ):
                        pytest.fail("Untrusted WebSocket was accepted.")
    logged = [record.getMessage() for record in caplog.records if record.name == "traceome.access"]
    assert logged == ["GET /{view:path} 200"] * 5 + ["POST /{view:path} 200"]
    bridge = Listener(routes, web=WebIngress.for_bind("0.0.0.0", "private-bridge"))
    with TestClient(bridge, client=("172.18.0.1", 2000)) as docker:
        assert docker.get("/controls").status_code == 200
    local = Listener(routes, web=WebIngress.for_bind("127.0.0.1", None))
    with TestClient(local, base_url="http://localhost", client=("127.0.0.1", 2000)) as browser:
        assert browser.get("/controls").status_code == 200
        assert browser.get("/controls", headers={"Host": "different.invalid"}).status_code == 403
