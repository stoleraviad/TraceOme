"""Exercise Stage 2 and the worker with local storage and compute doubles."""

import ast
import gzip
import io
import json
import re
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import pytest
from pydantic import JsonValue, ValidationError
from tests.support.execution import approve_proposal, execution_parameters, selected_reference

from traceome.adapters.fakes import (
    InMemoryComputeJobRunner,
    InMemoryObjectStore,
    InMemorySecretStash,
)
from traceome.domain.contracts import canonical_json, canonical_json_digest
from traceome.domain.execution import (
    EXECUTION_JOB_OBSERVED_EVENT,
    EXECUTION_JOB_SUBMITTED_EVENT,
    ExecutionParameters,
    SourceDrift,
    Stage2ReusePointer,
    WorkerOperation,
    WorkerToolVersions,
)
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import (
    ApprovedExecutionPlan,
    FastqInput,
    RunRequest,
    StageCompleted,
    StagePausedForReview,
    StageStopped,
    TargetSite,
)
from traceome.domain.ports import JobObservation, JobSpec, ObjectReceipt
from traceome.domain.review import ReviewDecision, ReviewReceipt
from traceome.domain.vocab import JOB_FAILURE_LABELS, GpuCapacity, JobFailureReason, ReviewAction
from traceome.engine.review import ReviewEngine
from traceome.engine.store import LocalFileStore
from traceome.interfaces.worker import load_worker_request
from traceome.interfaces.worker import main as worker_main
from traceome.observability import configure_observability, reset_observability
from traceome.settings import Settings
from traceome.workflows.execution import (
    EXECUTION_FAULT_OPTIONS,
    OUTPUT_CONTRACT,
    WORKER_TOOL_VERSIONS,
    ExecutionDeps,
    VerifiedWorkerInput,
    WorkerDownloadSpec,
    WorkerFailed,
    WorkerObjectSpec,
    WorkerReceipt,
    WorkerRequest,
    execute_worker_request,
    find_reuse_pointer,
    run_execution,
)
from traceome.workflows.execution.job_failure import classify_job_failure
from traceome.workflows.execution.models import (
    WORKER_FAILURE_SCHEMA,
    WORKER_RECEIPT_SCHEMA,
    WORKER_REQUEST_SCHEMA,
    WorkerFailureReceipt,
)
from traceome.workflows.execution.verification import prepared_reference_prefix
from traceome.workflows.execution.worker import build_parabricks_commands
from traceome.workflows.execution_receipts import (
    EXECUTION_PREFLIGHT_VERIFIED_EVENT,
    FASTQ_INPUTS_STAGED_EVENT,
    PREPARED_REFERENCE_REUSED_EVENT,
    SOURCE_DRIFTED_EVENT,
)
from traceome.workflows.fault_review import open_crash_review
from traceome.workflows.inputs import inspect_fastq_input
from traceome.workflows.journey_feed import build_journey_feed
from traceome.workflows.milestones import (
    RUN_REQUESTED_EVENT,
    MilestoneEventValidator,
    project_milestones,
)
from traceome.workflows.policies import ExecutionEstimatorPolicy
from traceome.workflows.read_models.run_actuals import compute_run_actuals, job_actuals

UTC_STR = "2026-12-01T12:00:00.000000Z"
PINNED_IMAGE = f"cr.eu-north1.nebius.cloud/traceome/parabricks-worker@sha256:{'a' * 64}"
FAST_POLL_POLICY = ExecutionEstimatorPolicy(poll_interval_seconds=0.0, max_poll_checks=5)
BUCKET = "traceome-runs"
FASTA_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/ref_genomic.fna.gz"
SECRET_ENV = (
    ("TRACEOME_S3_ACCESS_KEY_ID", "mbsec-s3-key-id@mbver-1"),
    ("TRACEOME_S3_SECRET_ACCESS_KEY", "mbsec-s3-secret@mbver-1"),
)
REFERENCE_FILES = (
    ("ref.fna", "prepared_ref:fasta"),
    ("ref.fna.fai", "prepared_ref:fai"),
    ("ref.fna.amb", "prepared_ref:amb"),
    ("ref.fna.ann", "prepared_ref:ann"),
    ("ref.fna.bwt", "prepared_ref:bwt"),
    ("ref.fna.pac", "prepared_ref:pac"),
    ("ref.fna.sa", "prepared_ref:sa"),
)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _local_fastq(tmp_path: Path, name: str, data: bytes) -> FastqInput:
    path = tmp_path / "researcher" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return inspect_fastq_input(str(path))


def _setup_approved_plan(
    tmp_path: Path,
    *,
    fastqs: Sequence[FastqInput] | None = None,
    parameters: ExecutionParameters | None = None,
    reuse_source: Stage2ReusePointer | None = None,
) -> tuple[LocalFileStore, ApprovedExecutionPlan]:
    store = LocalFileStore(tmp_path / "run", validators=[MilestoneEventValidator()])
    run_id = store.journey_id
    fastq_inputs = (
        tuple(fastqs)
        if fastqs is not None
        else (
            _local_fastq(tmp_path, "sample_R1.fastq.gz", b"@r1\nACGT\n+\nIIII\n"),
            _local_fastq(tmp_path, "sample_R2.fastq.gz", b"@r1\nTGCA\n+\nIIII\n"),
        )
    )
    req = RunRequest(
        run_id=run_id,
        sample_id="NA12878",
        fastq_inputs=fastq_inputs,
        research_question="Find BRCA1 SNV",
        requested_by="researcher@lab.org",
        requested_at=UTC_STR,
    )
    store.append(RUN_REQUESTED_EVENT, req.model_dump(mode="json"))

    plan, _ = approve_proposal(
        store,
        (TargetSite(label="rs123", source="user_request", stated_assembly="GCF_000001405.40"),),
        parameters=parameters,
        reference=selected_reference(url=FASTA_URL),
        reuse_source=reuse_source,
    )
    return store, plan


class _RecordingStore(InMemoryObjectStore):
    """In-memory S3 that records every transfer into a shared ordered call log."""

    def __init__(self, calls: list[str]) -> None:
        super().__init__()
        self.calls = calls

    def put_file(
        self, bucket: str, key: str, path: str, **kwargs: int | str | None
    ) -> ObjectReceipt:
        self.calls.append(f"put_file:{key}")
        return super().put_file(bucket, key, path, **kwargs)  # type: ignore[arg-type]

    def copy_object(
        self,
        source_bucket: str,
        source_key: str,
        dest_bucket: str,
        dest_key: str,
        **kwargs: str | None,
    ) -> ObjectReceipt:
        self.calls.append(f"copy_object:{source_bucket}/{source_key}->{dest_key}")
        return super().copy_object(source_bucket, source_key, dest_bucket, dest_key, **kwargs)


class _SimulatedCloud(InMemoryComputeJobRunner):
    """Fake Serverless AI: jobs queue on submit and 'run' (writing worker receipts) on observe."""

    def __init__(self, storage: InMemoryObjectStore, calls: list[str]) -> None:
        super().__init__(default_status="queued")
        self._storage = storage
        self.calls = calls
        self.fail_next: set[str] = set()
        self.fail_drift: SourceDrift | None = None
        self.platform_fail_next: dict[str, tuple[str, str | None]] = {}
        """Operation -> the provider code and message its next job ends with."""
        self._requests: dict[str, WorkerRequest] = {}

    def submit(self, spec: JobSpec) -> JobObservation:
        obs = super().submit(spec)
        bucket, key = spec.args[0].removeprefix("s3://").split("/", 1)
        req = WorkerRequest.model_validate_json(self._storage.read_small(bucket, key))
        self._requests[obs.job_id] = req
        self.calls.append(f"submit:{req.operation}")
        if req.operation == "consume_prepared_reference":
            staging_key = f"staged-inputs/{req.run_id}/staging-receipt.json"
            assert self._storage.head(bucket, staging_key) is not None
            assert self._storage.head(bucket, f"{req.prepared_reference_prefix}/receipt.json")
        return obs

    def observe(self, job_id: str, *, log_tail_lines: int = 100) -> JobObservation:
        req = self._requests[job_id]
        self.calls.append(f"observe:{req.operation}")
        current = super().observe(job_id, log_tail_lines=log_tail_lines)
        if current.status == "queued":
            self._run(job_id, req)
        return super().observe(job_id, log_tail_lines=log_tail_lines)

    def _put(self, bucket: str, key: str, role: str, data: bytes) -> WorkerObjectSpec:
        meta = self._storage.put_bytes(bucket, key, data)
        return WorkerObjectSpec(
            role=role, bucket=bucket, key=key, byte_count=meta.byte_count, crc32c=meta.crc32c
        )

    def _run(self, job_id: str, req: WorkerRequest) -> None:
        started_at = "2026-12-01T12:01:30.123456789Z"
        log = self._put(req.bucket, f"{req.log_prefix}/01-step.log", "log:01-step", b"step ok\n")
        if (
            req.operation in self.platform_fail_next
        ):  # the platform ends the job; the worker writes nothing
            state_code, detail = self.platform_fail_next.pop(req.operation)
            self.set_job_status(
                job_id,
                "failed",
                state_code=state_code,
                detail=detail,
                failure_origin="provider",
                started_at=started_at,
            )
            return
        if req.operation in self.fail_next:
            self.fail_next.discard(req.operation)
            failure = WorkerFailureReceipt(
                operation=req.operation,
                run_id=req.run_id,
                plan_id=req.plan_id,
                reference_genome=req.reference_genome,
                step="source_drifted" if self.fail_drift is not None else "bwa_index",
                exit_code=137,
                stderr_tail="bwa: Killed (out of memory)",
                logs=(log,),
                image=PINNED_IMAGE,
                tool_versions=WORKER_TOOL_VERSIONS,
                source_drift=self.fail_drift,
            )
            self._storage.put_bytes(
                req.bucket,
                req.failure_receipt_key,
                canonical_json(failure.model_dump(mode="json")).encode("utf-8"),
            )
            self.set_job_status(job_id, "failed", exit_code=137, started_at=started_at)
            return
        if req.operation == "consume_prepared_reference":
            outputs = tuple(
                self._put(req.bucket, f"{req.output_prefix}/{name}", role, role.encode())
                for role, name in req.requested_files().items()
            )
            if req.collectmultiplemetrics:
                outputs += (
                    self._put(
                        req.bucket,
                        f"{req.output_prefix}/qc_metrics/test.txt",
                        "qc_metrics:test.txt",
                        b"QC",
                    ),
                )
        else:
            outputs = tuple(
                self._put(req.bucket, f"{req.output_prefix}/{name}", role, name.encode())
                for name, role in REFERENCE_FILES
            )
        from traceome.domain.contracts import crc32c_base64

        inputs = []
        for item in req.inputs:
            data, head = self._storage._objects[(item.bucket, item.key)]
            inputs.append(
                VerifiedWorkerInput(
                    key=item.key,
                    byte_count=len(data),
                    crc32c_full=crc32c_base64(data),
                    etag=head.etag,
                )
            )
        receipt = WorkerReceipt(
            operation=req.operation,
            request_digest=req.digest,
            inputs_verified=tuple(inputs),
            run_id=req.run_id,
            plan_id=req.plan_id,
            reference_genome=req.reference_genome,
            outputs=outputs,
            logs=(log,),
            image=PINNED_IMAGE,
            tool_versions=WORKER_TOOL_VERSIONS,
            worker_sha256="a" * 64,
            elapsed_seconds=90,
        )
        self._storage.put_bytes(
            req.bucket,
            req.receipt_key,
            canonical_json(receipt.model_dump(mode="json")).encode("utf-8"),
        )
        self.set_job_status(
            job_id,
            "succeeded",
            exit_code=0,
            finished_at="2026-12-01T12:03:00Z",
            started_at=started_at,
        )


def _deps(
    storage: InMemoryObjectStore,
    compute: InMemoryComputeJobRunner,
    *,
    stash: InMemorySecretStash | None = None,
    **overrides: object,
) -> ExecutionDeps:
    fields: dict[str, object] = {
        "compute": compute,
        "storage": storage,
        "secrets": stash
        if stash is not None
        else InMemorySecretStash({sel: "ACTIVE" for _, sel in SECRET_ENV}),
        "bucket": BUCKET,
        "worker_image": PINNED_IMAGE,
        "secret_env": SECRET_ENV,
        "policy": FAST_POLL_POLICY,
        "sleep": lambda _s: None,
    }
    fields.update(overrides)
    return ExecutionDeps(**fields)  # type: ignore[arg-type]


def _ref_prefix(plan: ApprovedExecutionPlan, **kwargs: object) -> str:
    base = prepared_reference_prefix(
        reference_genome=plan.reference_genome,
        source_url=FASTA_URL,
        companion_md5=None,
        worker_image=PINNED_IMAGE,
        **kwargs,  # type: ignore[arg-type]
    )
    return f"{base}/runs/{plan.run_id}/{plan.plan_digest[:12]}"


def _seed_prepared_ref(
    storage: InMemoryObjectStore,
    plan: ApprovedExecutionPlan,
    *,
    reference_genome: str | None = None,
    tool_versions: WorkerToolVersions = WORKER_TOOL_VERSIONS,
    sha_only: bool = False,
) -> str:
    """In SHA-only mode, include the store checksum and omit CRC32C."""
    storage.ensure_bucket(BUCKET)
    prefix = _ref_prefix(plan)
    outputs = []
    for name, role in REFERENCE_FILES:
        key = f"{prefix}/{name}"
        if sha_only:
            meta = storage.put_external(
                BUCKET, key, name.encode(), server_checksum="crc32:AAAAAA=="
            )
        else:
            meta = storage.put_bytes(BUCKET, key, name.encode())
        outputs.append(
            WorkerObjectSpec(
                role=role,
                bucket=BUCKET,
                key=meta.key,
                byte_count=meta.byte_count,
                crc32c=meta.crc32c,
                sha256=meta.sha256 if sha_only else None,
                server_checksum=meta.server_checksum,
            )
        )
    attempt = f"{prefix}/attempts/{plan.plan_digest[:12]}"
    request = WorkerRequest(
        operation="prepare_reference",
        run_id=plan.run_id,
        plan_id=plan.plan_id,
        reference_genome=plan.reference_genome,
        bucket=BUCKET,
        output_prefix=prefix,
        receipt_key=f"{prefix}/receipt.json",
        failure_receipt_key=f"{attempt}/failure.json",
        log_prefix=f"{attempt}/logs",
    )
    storage.put_bytes(BUCKET, f"{attempt}/request.json", request.model_dump_json().encode())
    receipt = WorkerReceipt(
        request_digest=request.digest,
        operation="prepare_reference",
        run_id=plan.run_id,
        plan_id=plan.plan_id,
        reference_genome=reference_genome or plan.reference_genome,
        outputs=tuple(outputs),
        image=PINNED_IMAGE,
        tool_versions=tool_versions,
        worker_sha256="a" * 64,
    )
    storage.put_bytes(
        BUCKET,
        f"{prefix}/receipt.json",
        canonical_json(receipt.model_dump(mode="json")).encode("utf-8"),
    )
    return prefix


def _decide(store: LocalFileStore, action: ReviewAction) -> ReviewReceipt:
    engine = ReviewEngine(store)
    pending = engine.project().pending_for_stage("execution")[0]
    receipt, _ = engine.record_decision(
        pending.request_event_id,
        ReviewDecision(
            request_id=pending.request.request_id,
            basis_digest=pending.request.basis_digest,
            action=action,
            decided_by="researcher@lab.org",
        ),
    )
    return receipt


def _events(store: LocalFileStore, event_type: str) -> list[dict[str, JsonValue]]:
    return [dict(ev.payload) for ev in store.events() if ev.event_type == event_type]


def test_stage2_execution_has_zero_llm_imports_and_no_local_cas_fastq_path() -> None:
    exec_dir = REPO_ROOT / "src/traceome/workflows/execution"
    for py_file in sorted(exec_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("pydantic_ai", "traceome.agents")), py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("pydantic_ai", "traceome.agents")), py_file
    stage_src = (exec_dir / "stage.py").read_text(encoding="utf-8")
    assert "run_dir" not in stage_src
    assert "get_bytes" not in stage_src
    assert "artifacts" not in {f.name for f in ExecutionDeps.__dataclass_fields__.values()}


def test_contact_free_preflight_refuses_unpinned_image_forged_approval_and_plain_s3_creds(
    tmp_path: Path,
) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    compute, storage = InMemoryComputeJobRunner(), InMemoryObjectStore()
    stash = InMemorySecretStash({sel: "ACTIVE" for _, sel in SECRET_ENV})

    out1 = run_execution(
        plan,
        store,
        _deps(storage, compute, stash=stash, worker_image="cr.example/parabricks-worker:latest"),
    )
    assert isinstance(out1, StageStopped) and "@sha256:" in out1.fault.detail

    forged_digest = canonical_json_digest({"forged": 1})
    forged_plan = plan.model_copy(
        update={
            "plan_digest": forged_digest,
            "approval_receipt": ReviewReceipt(
                request_event_id=str(uuid4()),
                decision_event_id=str(uuid4()),
                decision=ReviewDecision(
                    request_id=str(uuid4()),
                    basis_digest=forged_digest,
                    action="approve",
                    decided_by="forger@evil.org",
                ),
                destination="stage",
            ),
        }
    )
    out2 = run_execution(forged_plan, store, _deps(storage, compute, stash=stash))
    assert isinstance(out2, StageStopped) and "not recorded in this Journey" in out2.fault.detail

    altered = plan.validated_copy(update={"stage2_reuse_key": "c" * 64})
    refused = run_execution(altered, store, _deps(storage, compute, stash=stash))
    assert isinstance(refused, StageStopped) and "different plan" in refused.fault.detail

    out3 = run_execution(
        plan, store, _deps(storage, compute, stash=stash, secret_env=SECRET_ENV[1:])
    )
    assert isinstance(out3, StageStopped)
    assert out3.fault.invariant_id == "C5" and "TRACEOME_S3_ACCESS_KEY_ID" in out3.fault.detail
    out4 = run_execution(
        plan,
        store,
        _deps(storage, compute, stash=stash, env=(("TRACEOME_S3_ACCESS_KEY_ID", "AKIA"),)),
    )
    assert isinstance(out4, StageStopped) and "passed as plain env" in out4.fault.detail
    out5 = run_execution(
        plan, store, _deps(storage, compute, stash=stash, env=(("TRACEOME_WORKER_IMAGE", "x"),))
    )
    assert isinstance(out5, StageStopped) and "reserved" in out5.fault.detail

    assert compute.submitted_specs == {}
    assert stash.resolved == []
    assert storage.head(BUCKET, "anything") is None


@pytest.mark.parametrize("state", [None, "DISABLED"])
def test_secret_selector_preflight_blocks_any_paid_submit(
    tmp_path: Path, state: str | None
) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    calls: list[str] = []
    storage = _RecordingStore(calls)
    compute = _SimulatedCloud(storage, calls)
    stash = InMemorySecretStash({SECRET_ENV[0][1]: "ACTIVE"})
    if state is not None:
        stash.register(SECRET_ENV[1][1], state=state)

    out = run_execution(plan, store, _deps(storage, compute, stash=stash))
    assert isinstance(out, StagePausedForReview)
    assert "secret_selector_unresolved" in out.review_request.reason
    assert "TRACEOME_S3_SECRET_ACCESS_KEY" in str(out.review_request.subject["evidence"])
    assert stash.resolved == [sel for _, sel in SECRET_ENV]
    assert calls == [] and compute.submitted_specs == {}
    assert _events(store, EXECUTION_PREFLIGHT_VERIFIED_EVENT) == []


def test_overlapped_cpu_submit_and_direct_fastq_upload_then_h100(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    calls: list[str] = []
    storage = _RecordingStore(calls)
    compute = _SimulatedCloud(storage, calls)
    beats: list[JobObservation] = []

    out = run_execution(plan, store, _deps(storage, compute, on_heartbeat=beats.append))
    assert isinstance(out, StageCompleted)
    assert [(b.name.split("-")[1], b.status) for b in beats] == [
        ("cpu", "succeeded"),
        ("gpu", "succeeded"),
    ]

    stage_calls = [c for c in calls if not c.startswith("put_file:prepared")]
    assert stage_calls[0] == "submit:prepare_reference"
    fastq_puts = [i for i, c in enumerate(stage_calls) if c.startswith("put_file:staged-inputs/")]
    assert fastq_puts == [1, 2]
    assert stage_calls[3] == "observe:prepare_reference"
    assert stage_calls.index("submit:consume_prepared_reference") > 3

    for idx, fq in enumerate(plan.fastq_inputs):
        key = f"staged-inputs/{plan.run_id}/{idx:02d}-{fq.basename}"
        head = storage.head(BUCKET, key)
        assert head is not None and head.byte_count == fq.byte_count
    assert list((tmp_path / "run" / "artifacts" / "sha256").iterdir()) == []
    staged = _events(store, FASTQ_INPUTS_STAGED_EVENT)
    assert len(staged) == 1 and staged[0]["modes"] == ["uploaded", "uploaded"]
    objects = staged[0]["objects"]
    assert isinstance(objects, list) and all(
        isinstance(o, dict) and str(o["location"]).startswith("s3://") and o["crc32c"]
        for o in objects
    )

    for spec in compute.submitted_specs.values():
        assert spec.secret_env == SECRET_ENV
        assert ("TRACEOME_WORKER_IMAGE", PINNED_IMAGE) in spec.env
        assert all("S3" not in key for key, _ in spec.env)
    submitted = _events(store, EXECUTION_JOB_SUBMITTED_EVENT)
    assert all(ev["secret_selectors"] == dict(SECRET_ENV) for ev in submitted)
    preflight = _events(store, EXECUTION_PREFLIGHT_VERIFIED_EVENT)
    assert len(preflight) == 1
    assert [s["env"] for s in preflight[0]["secret_selectors"]] == [k for k, _ in SECRET_ENV]  # type: ignore[index, union-attr]

    observed = _events(store, EXECUTION_JOB_OBSERVED_EVENT)
    assert {str(ev["operation"]) for ev in observed} == {
        "prepare_reference",
        "consume_prepared_reference",
    }
    for ev in observed:
        assert ev["created_at"] == "2026-12-01T12:00:00Z"
        assert ev["started_at"] == "2026-12-01T12:01:30.123456789Z"
        assert ev["queue_seconds"] == 90.123 and ev["run_seconds"] == 89.877

    assert all(p.identity.crc32c and p.identity.sha256 is None for p in out.handoff.outputs)
    summary = out.handoff.execution_summary
    assert summary.tool_versions == WORKER_TOOL_VERSIONS
    assert summary.logs and summary.image == PINNED_IMAGE
    assert project_milestones(store.events()).verified_outputs == out.handoff


def test_cpu_failure_retry_skips_staged_upload_branch_and_records_failure_pointer(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    calls: list[str] = []
    storage = _RecordingStore(calls)
    compute = _SimulatedCloud(storage, calls)
    compute.fail_next = {"prepare_reference"}

    def _broken_observer(_obs: JobObservation) -> None:
        raise RuntimeError("SSE client went away")

    deps = _deps(storage, compute, on_heartbeat=_broken_observer)

    out1 = run_execution(plan, store, deps)
    assert "heartbeat observer failed" in caplog.text
    assert "SSE client went away" not in caplog.text
    assert isinstance(out1, StagePausedForReview)
    assert set(out1.review_request.legal_actions) == {"retry", "replan", "abort"}
    assert "step='bwa_index'" in out1.review_request.reason
    failure = out1.review_request.subject["worker_failure"]
    assert isinstance(failure, dict)
    assert str(failure["location"]).endswith("/failure.json") and failure["crc32c"]
    assert failure["exit_code"] == 137
    journey_text = "".join(canonical_json(ev.payload) for ev in store.events())
    assert "Killed (out of memory)" not in journey_text
    observed = _events(store, EXECUTION_JOB_OBSERVED_EVENT)
    assert observed[-1]["worker_failure"] == failure
    uploads_after_attempt_1 = [c for c in calls if c.startswith("put_file:staged-inputs/")]
    assert len(uploads_after_attempt_1) == 2

    _decide(store, "retry")
    out2 = run_execution(plan, store, deps)
    assert isinstance(out2, StageCompleted)
    assert [c for c in calls if c.startswith("put_file:staged-inputs/")] == uploads_after_attempt_1
    cpu_names = [n for n in compute.submitted_specs if n.startswith("traceome-cpu-")]
    assert len(cpu_names) == 2 and cpu_names[1].startswith(cpu_names[0] + "-")
    staged = _events(store, FASTQ_INPUTS_STAGED_EVENT)
    assert [ev["reused"] for ev in staged] == [False]

    jobs_before = len(compute.submitted_specs)
    out3 = run_execution(plan, store, deps)
    assert isinstance(out3, StageCompleted)
    assert len(compute.submitted_specs) == jobs_before


def test_cpu_retry_after_upload_uses_only_the_successful_attempt(tmp_path: Path) -> None:
    class LateFailure(_SimulatedCloud):
        attempts: list[WorkerRequest]

        def submit(self, spec: JobSpec) -> JobObservation:
            job = super().submit(spec)
            request = self._requests[job.job_id]
            self.attempts.append(request)
            if len(self.attempts) == 1:
                assert self.observe(job.job_id).status == "succeeded"
                self.set_job_status(job.job_id, "failed", exit_code=1, detail="failed after upload")
                return self.observe(job.job_id)
            return job

    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    cloud = LateFailure(storage, [])
    cloud.attempts = []
    deps = _deps(storage, cloud)
    first = run_execution(plan, store, deps)
    assert isinstance(first, StagePausedForReview)
    (failed,) = cloud.attempts
    receipt = storage.read_small(BUCKET, failed.receipt_key)
    _decide(store, "retry")
    reopened = LocalFileStore(tmp_path / "run")
    result = run_execution(plan, reopened, deps)
    assert isinstance(result, StageCompleted)
    _, retry, gpu = cloud.attempts
    assert retry.operation == failed.operation == "prepare_reference"
    assert retry.output_prefix != failed.output_prefix
    assert storage.read_small(BUCKET, failed.receipt_key) == receipt
    assert gpu.prepared_reference_prefix == retry.output_prefix
    assert [j.status for j in compute_run_actuals(reopened.events()).jobs] == [
        "failed",
        "succeeded",
        "succeeded",
    ]
    assert run_execution(plan, LocalFileStore(tmp_path / "run"), deps) == result
    assert len(cloud.submitted_specs) == 3


def test_gpu_retry_reuses_both_branch_receipts_without_cpu_job_or_upload(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    calls: list[str] = []
    storage = _RecordingStore(calls)
    compute = _SimulatedCloud(storage, calls)
    _seed_prepared_ref(storage, plan)
    compute.fail_next = {"consume_prepared_reference"}
    deps = _deps(storage, compute)

    assert isinstance(run_execution(plan, store, deps), StagePausedForReview)
    _decide(store, "retry")
    calls.clear()
    out = run_execution(plan, store, deps)
    assert isinstance(out, StageCompleted)
    assert [c for c in calls if c.startswith("submit:")] == ["submit:consume_prepared_reference"]
    assert not any(c.startswith(("put_file:", "copy_object:")) for c in calls)


IMAGE_PULL_DETAIL = (
    "Could not pull the image. Check that the image name and tag are correct and that the "
    "registry credentials allow access."
)
"""Nebius's own words for the two failed starts of ``human-hg005-30x-snp24``."""


@pytest.mark.parametrize(
    ("code", "detail", "origin", "worker", "expected"),
    [
        ("Preempted", None, "provider", None, "preempted"),
        ("PREEMPTED", "instance reclaimed", "provider", None, "preempted"),
        ("ContainerFailed", None, "container", "interrupted", "preempted"),
        ("StartFailed", IMAGE_PULL_DETAIL, "provider", None, "image_pull_failed"),
        ("StartFailed", "No capacity in the zone.", "provider", None, "start_failed"),
        ("StartFailed", None, "provider", None, "start_failed"),
        ("ContainerFailed", None, "container", None, "container_failed"),
        (None, None, None, "failed", "container_failed"),
        ("Evicted", "Node lost while pulling logs.", "provider", None, "provider_failed"),
        (None, None, "provider", None, "provider_failed"),
    ],
)
def test_job_failure_reason_table(
    code: str | None,
    detail: str | None,
    origin: Literal["container", "provider"] | None,
    worker: Literal["failed", "interrupted"] | None,
    expected: JobFailureReason,
) -> None:
    obs = JobObservation(
        job_id="j",
        name="n",
        status="failed",
        state_code=code,
        detail=detail,
        failure_origin=origin,
    )
    assert classify_job_failure(obs, worker, capacity="preemptible") == expected


@pytest.mark.parametrize(
    ("status", "code", "worker", "capacity", "expected"),
    [
        ("failed", "ContainerFailed", "interrupted", "on_demand", "stopped"),
        ("cancelled", None, None, "on_demand", "stopped"),
        ("cancelled", None, "interrupted", "preemptible", "stopped"),
        ("cancelled", "Preempted", None, "preemptible", "preempted"),
    ],
)
def test_a_job_stopped_from_outside_is_called_preempted_only_when_known(
    status: Literal["failed", "cancelled"],
    code: str | None,
    worker: Literal["interrupted"] | None,
    capacity: GpuCapacity,
    expected: JobFailureReason,
) -> None:
    obs = JobObservation(job_id="j", name="n", status=status, state_code=code)
    assert classify_job_failure(obs, worker, capacity=capacity) == expected


@pytest.mark.parametrize(
    ("code", "detail", "reason"),
    [
        pytest.param("Preempted", None, "preempted", id="preempted"),
        pytest.param("StartFailed", IMAGE_PULL_DETAIL, "image_pull_failed", id="image-pull"),
    ],
)
def test_spot_gpu_job_the_platform_ended_names_its_reason_and_retries_on_the_same_capacity(
    tmp_path: Path, code: str, detail: str | None, reason: JobFailureReason
) -> None:
    params = execution_parameters().validated_copy(update={"gpu_capacity": "preemptible"})
    store, plan = _setup_approved_plan(tmp_path, parameters=params)
    storage = _RecordingStore([])
    compute = _SimulatedCloud(storage, [])
    compute.platform_fail_next = {"consume_prepared_reference": (code, detail)}
    deps = _deps(storage, compute)

    spans_file = tmp_path / "spans.jsonl"
    configure_observability(
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            observability_backend="jsonl",
            observability_jsonl_path=spans_file,
        )
    )
    try:
        out = run_execution(plan, store, deps)
    finally:
        reset_observability()
    preempted = reason == "preempted"
    assert isinstance(out, StagePausedForReview)
    said = out.review_request.reason
    assert JOB_FAILURE_LABELS[reason] in said and f"provider code {code!r}" in said
    assert (detail or "") in said
    assert ("preempted" in said) is preempted
    assert out.review_request.subject["failure_reason"] == reason
    assert out.review_request.subject["interrupted"] is preempted
    observed = _events(store, EXECUTION_JOB_OBSERVED_EVENT)[-1]
    assert (observed["state_code"], observed["failure_reason"]) == (code, reason)
    assert observed["worker_failure"] is None
    assert job_actuals(store.events())[-1].failure_reason == reason
    feed = build_journey_feed(store.events())
    assert any(f"Failed: {JOB_FAILURE_LABELS[reason]}" in item.details for item in feed.items)

    records = [json.loads(line) for line in spans_file.read_text().splitlines()]
    cpu_span, gpu_span = (r for r in records if r["name"] == "traceome.execution.job")
    assert (cpu_span["status"], gpu_span["status"]) == ("OK", "ERROR")
    assert gpu_span["status_description"] == JOB_FAILURE_LABELS[reason]
    assert {k: v for k, v in gpu_span["attributes"].items() if k.startswith("job.")} == {
        "job.operation": "consume_prepared_reference",
        "job.status": "failed",
        "job.failure_reason": reason,
    }
    submitted = {str(ev["capacity"]) for ev in _events(store, EXECUTION_JOB_SUBMITTED_EVENT)}
    assert submitted == {"on_demand", "preemptible"}

    _decide(store, "retry")
    assert isinstance(run_execution(plan, store, deps), StageCompleted)
    gpu_specs = [s for n, s in compute.submitted_specs.items() if n.startswith("traceome-gpu-")]
    assert [spec.capacity for spec in gpu_specs] == ["preemptible", "preemptible"]


def test_retry_after_a_crash_picks_up_the_running_gpu_job(tmp_path: Path) -> None:

    class _CrashOnFirstGpuPoll(_SimulatedCloud):
        crashed = False

        def observe(self, job_id: str, *, log_tail_lines: int = 100) -> JobObservation:
            gpu = self._requests[job_id].operation == "consume_prepared_reference"
            if gpu and not self.crashed:
                self.crashed = True
                raise KeyError("bug while polling")
            return super().observe(job_id, log_tail_lines=log_tail_lines)

    store, plan = _setup_approved_plan(tmp_path)
    storage = _RecordingStore([])
    compute = _CrashOnFirstGpuPoll(storage, [])
    deps = _deps(storage, compute)
    with pytest.raises(KeyError) as crash:
        run_execution(plan, store, deps)
    open_crash_review(store, EXECUTION_FAULT_OPTIONS, stage="execution", error=crash.value)
    _decide(store, "retry")

    assert isinstance(run_execution(plan, store, deps), StageCompleted)
    gpu = [
        e
        for e in _events(store, EXECUTION_JOB_SUBMITTED_EVENT)
        if e["operation"] == "consume_prepared_reference"
    ]
    assert len(gpu) == 1
    assert _events(store, EXECUTION_JOB_OBSERVED_EVENT)[-1]["job_id"] == gpu[0]["job_id"]


def test_prepared_reference_reuse_is_recorded_once_across_a_retry(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    storage = _RecordingStore([])
    compute = _SimulatedCloud(storage, [])
    _seed_prepared_ref(storage, plan)
    compute.fail_next = {"consume_prepared_reference"}
    deps = _deps(storage, compute)

    assert isinstance(run_execution(plan, store, deps), StagePausedForReview)
    _decide(store, "retry")
    assert isinstance(run_execution(plan, store, deps), StageCompleted)
    assert len(_events(store, PREPARED_REFERENCE_REUSED_EVENT)) == 1


def test_s3_fastq_inputs_used_in_place_or_server_side_copied_cross_bucket(tmp_path: Path) -> None:
    calls: list[str] = []
    storage = _RecordingStore(calls)
    storage.ensure_bucket(BUCKET)
    storage.ensure_bucket("lab-archive")
    storage.put_bytes(BUCKET, "researcher/s1_R1.fastq.gz", b"@a\nAC\n+\nII\n")
    storage.put_bytes("lab-archive", "2026/s1_R2.fastq.gz", b"@a\nGT\n+\nII\n")
    fqs = (
        inspect_fastq_input(f"s3://{BUCKET}/researcher/s1_R1.fastq.gz", storage),
        inspect_fastq_input("s3://lab-archive/2026/s1_R2.fastq.gz", storage),
    )
    assert all(fq.kind == "s3" and fq.crc32c and fq.mtime_ns is None for fq in fqs)
    store, plan = _setup_approved_plan(tmp_path, fastqs=fqs)
    _seed_prepared_ref(storage, plan)
    compute = _SimulatedCloud(storage, calls)

    out = run_execution(plan, store, _deps(storage, compute))
    assert isinstance(out, StageCompleted)
    assert [c for c in calls if c.startswith(("put_file:inputs", "copy_object:"))] == [
        f"copy_object:lab-archive/2026/s1_R2.fastq.gz->staged-inputs/{plan.run_id}/01-s1_R2.fastq.gz"
    ]
    staged = _events(store, FASTQ_INPUTS_STAGED_EVENT)[0]
    assert staged["modes"] == ["in_place", "copied"]
    gpu_req = next(
        WorkerRequest.model_validate_json(storage.read_small(BUCKET, k))
        for (b, k) in storage._objects
        if b == BUCKET and k.endswith("/request.json") and k.startswith("runs/")
    )
    fastq_keys = [i.key for i in gpu_req.inputs if i.role.startswith("fastq")]
    assert fastq_keys == [
        "researcher/s1_R1.fastq.gz",
        f"staged-inputs/{plan.run_id}/01-s1_R2.fastq.gz",
    ]
    assert [i.role for i in gpu_req.inputs if i.role.startswith("prepared_ref:")] == [
        role for _, role in REFERENCE_FILES
    ]


def test_local_fastq_changed_since_intake_is_refused_before_upload(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    calls: list[str] = []
    storage = _RecordingStore(calls)
    _seed_prepared_ref(storage, plan)
    Path(plan.fastq_inputs[0].location).write_bytes(b"@changed\nACGTACGT\n+\nIIIIIIII\n")

    out = run_execution(plan, store, _deps(storage, _SimulatedCloud(storage, calls)))
    assert isinstance(out, StagePausedForReview)
    assert "fastq_input_changed_since_intake" in out.review_request.reason
    assert out.review_request.subject["operation"] == "stage_fastq_inputs"
    assert not any(c.startswith("put_file:staged-inputs/") for c in calls)


def test_fastq_input_intake_contract_and_inspector(tmp_path: Path) -> None:
    real = tmp_path / "reads.fastq.gz"
    real.write_bytes(b"@r\nA\n+\nI\n")
    link = tmp_path / "link.fastq.gz"
    link.symlink_to(real)
    fq = inspect_fastq_input(str(link))
    assert fq.location == str(real.resolve()) and fq.kind == "local" and fq.mtime_ns
    assert fq.media_type == "application/gzip"

    from traceome.domain.faults import ProviderError

    for bad, detail in (
        (str(tmp_path / "missing.fq"), "fastq_input_missing"),
        (str(tmp_path), "fastq_input_not_regular"),
        ("https://example.org/r.fq", "fastq_input_scheme_unsupported"),
        ("s3://bucket-only", "fastq_input_uri_invalid"),
    ):
        with pytest.raises(ProviderError) as exc_info:
            inspect_fastq_input(bad, InMemoryObjectStore())
        assert exc_info.value.detail == detail

    with pytest.raises(ValidationError, match="absolute path"):
        FastqInput(location="relative/r.fq", byte_count=1, mtime_ns=1)
    with pytest.raises(ValidationError, match="mtime_ns"):
        FastqInput(location="/abs/r.fq", byte_count=1)
    with pytest.raises(ValidationError, match="crc32c or etag"):
        FastqInput(location="s3://b/k.fq", byte_count=1)


def test_receipt_verification_refuses_malformed_wrong_reference_and_toolchain_drift(
    tmp_path: Path,
) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    storage.ensure_bucket(BUCKET)
    storage.put_bytes(BUCKET, f"{_ref_prefix(plan)}/receipt.json", b"{not-json")
    out = run_execution(plan, store, _deps(storage, InMemoryComputeJobRunner()))
    assert isinstance(out, StagePausedForReview)
    assert "worker_receipt_malformed" in out.review_request.reason

    for idx, (kwargs, detail) in enumerate(
        (
            ({"reference_genome": "GCF_WRONG_GENOME.1"}, "worker_receipt_reference_mismatch"),
            (
                {"tool_versions": WORKER_TOOL_VERSIONS.model_copy(update={"bwa": "0.7.18-1"})},
                "worker_receipt_toolchain_mismatch",
            ),
            ({"sha_only": True}, "worker_output_crc32c_missing"),
        )
    ):
        store2, plan2 = _setup_approved_plan(tmp_path / f"case{idx}")
        storage2 = InMemoryObjectStore()
        _seed_prepared_ref(storage2, plan2, **kwargs)  # type: ignore[arg-type]
        out2 = run_execution(plan2, store2, _deps(storage2, InMemoryComputeJobRunner()))
        assert isinstance(out2, StagePausedForReview)
        assert detail in out2.review_request.reason


def test_prepared_reference_prefix_binds_image_and_pinned_toolchain() -> None:
    base = {
        "reference_genome": "GCF_000002985.6",
        "source_url": FASTA_URL,
        "companion_md5": None,
        "worker_image": PINNED_IMAGE,
    }
    p_default = prepared_reference_prefix(**base)  # type: ignore[arg-type]
    assert p_default == prepared_reference_prefix(**base, tool_versions=WORKER_TOOL_VERSIONS)  # type: ignore[arg-type]
    bumped = WORKER_TOOL_VERSIONS.model_copy(update={"samtools": "1.21-1"})
    assert prepared_reference_prefix(**base, tool_versions=bumped) != p_default  # type: ignore[arg-type]
    assert (
        prepared_reference_prefix(**{**base, "worker_image": "img@sha256:" + "b" * 64}) != p_default
    )  # type: ignore[arg-type]
    assert prepared_reference_prefix(**{**base, "source_url": FASTA_URL + ".v2"}) != p_default  # type: ignore[arg-type]
    assert prepared_reference_prefix(**{**base, "companion_md5": "2" * 32}) != p_default  # type: ignore[arg-type]


def test_reuse_namespace_matches_both_worker_protocols() -> None:
    from traceome.domain.execution import (
        ADOPTED_PREFIX,
        STAGE2_REUSE_PREFIX,
        WORKER_CONTRACT_VERSION,
    )
    from traceome.workflows.execution.models import WORKER_REQUEST_SCHEMA

    for schema in (WORKER_REQUEST_SCHEMA, WORKER_RECEIPT_SCHEMA):
        assert schema.endswith(f"/{WORKER_CONTRACT_VERSION}")
    for prefix in (STAGE2_REUSE_PREFIX, ADOPTED_PREFIX):
        assert prefix.endswith(f"/v{WORKER_CONTRACT_VERSION}")


def test_output_contract_is_explicit_and_enforced_by_receipt_model() -> None:
    assert OUTPUT_CONTRACT["prepare_reference"] == OUTPUT_CONTRACT["pull_reference"]
    assert OUTPUT_CONTRACT["prepare_reference"].required == {role for _, role in REFERENCE_FILES}
    gpu = OUTPUT_CONTRACT["consume_prepared_reference"]
    assert gpu.required == {"gvcf", "gvcf_index"}
    assert gpu.declares("qc_metrics:alignment.txt") and not gpu.declares("sample.bam.tmp")

    gvcf = WorkerObjectSpec(role="gvcf", bucket="b", key="k1", byte_count=1, crc32c="AAAAAA==")
    base = {
        "operation": "consume_prepared_reference",
        "run_id": "r",
        "plan_id": "p",
        "reference_genome": "g",
        "image": PINNED_IMAGE,
        "tool_versions": WORKER_TOOL_VERSIONS,
    }
    with pytest.raises(ValidationError, match="missing required output roles"):
        WorkerReceipt(outputs=(gvcf,), **base)  # type: ignore[arg-type]
    stray = gvcf.model_copy(update={"role": "scratch_dir_dump", "key": "k3"})
    tbi = gvcf.model_copy(update={"role": "gvcf_index", "key": "k2"})
    with pytest.raises(ValidationError, match="undeclared output roles"):
        WorkerReceipt(outputs=(gvcf, tbi, stray), **base)  # type: ignore[arg-type]


def test_dockerfile_pins_match_worker_tool_versions_and_uv() -> None:
    dockerfile = (REPO_ROOT / "containers/parabricks-worker/Dockerfile").read_text(encoding="utf-8")
    assert '"-m", "traceome.interfaces.worker"]' in dockerfile
    args = dict(re.findall(r"^ARG (\w+)=(\S+)$", dockerfile, flags=re.MULTILINE))
    assert args["PARABRICKS_VERSION"] == WORKER_TOOL_VERSIONS.parabricks
    assert args["BWA_VERSION"] == WORKER_TOOL_VERSIONS.bwa
    assert args["SAMTOOLS_VERSION"] == WORKER_TOOL_VERSIONS.samtools
    assert re.search(r"^COPY --from=ghcr\.io/astral-sh/uv:\d+\.\d+\.\d+ /uv ", dockerfile, re.M)
    assert "bwa=${BWA_VERSION}" in dockerfile and "samtools=${SAMTOOLS_VERSION}" in dockerfile
    assert "astral.sh/uv/install.sh" not in dockerfile
    for schema in (WORKER_REQUEST_SCHEMA, WORKER_RECEIPT_SCHEMA, WORKER_FAILURE_SCHEMA):
        assert schema in dockerfile
    for env_key in (
        "TRACEOME_PARABRICKS_VERSION",
        "TRACEOME_BWA_VERSION",
        "TRACEOME_SAMTOOLS_VERSION",
    ):
        assert env_key in dockerfile
    requirements = (REPO_ROOT / "containers/parabricks-worker/requirements.txt").read_text()
    pins = [line for line in requirements.splitlines() if line and not line.startswith("#")]
    assert pins and all("==" in line for line in pins)


WORKER_ENV = {
    "TRACEOME_WORKER_SHA256": "c" * 64,
    "TRACEOME_WORKER_IMAGE": PINNED_IMAGE,
    "TRACEOME_PARABRICKS_VERSION": "4.8.0-1",
    "TRACEOME_BWA_VERSION": "0.7.17-6",
    "TRACEOME_SAMTOOLS_VERSION": "1.13-4",
    "TRACEOME_S3_ACCESS_KEY_ID": "AKIAEXAMPLEKEYID",
    "TRACEOME_S3_SECRET_ACCESS_KEY": "super-secret-s3-value",
}


def _gpu_request(storage: InMemoryObjectStore, *, fastq: bytes) -> WorkerRequest:
    storage.ensure_bucket(BUCKET)
    ref = storage.put_bytes(BUCKET, "ref/grch38.fa", b">chr17\nACGTACGT\n")
    fq1 = storage.put_bytes(BUCKET, "in/lane1_r1.fq", fastq)
    fq2 = storage.put_bytes(BUCKET, "in/lane1_r2.fq", b"@r2\nACGT\n+\nIIII\n")
    return WorkerRequest(
        operation="consume_prepared_reference",
        run_id=str(uuid4()),
        plan_id=str(uuid4()),
        reference_genome="GCF_000001405.40",
        bucket=BUCKET,
        output_prefix="runs/demo",
        receipt_key="runs/demo/receipt.json",
        failure_receipt_key="runs/demo/failure.json",
        log_prefix="runs/demo/logs",
        logfile=False,
        bammetrics=False,
        collectmultiplemetrics=False,
        duplicate_metrics=False,
        inputs=tuple(
            WorkerObjectSpec(
                role=role, bucket=BUCKET, key=o.key, byte_count=o.byte_count, crc32c=o.crc32c
            )
            for role, o in (("prepared_ref:fasta", ref), ("fastq_0", fq1), ("fastq_1", fq2))
        ),
    )


def _write(cwd: Path, name: str, data: bytes) -> None:
    (cwd / name).parent.mkdir(parents=True, exist_ok=True)
    (cwd / name).write_bytes(data)


def test_worker_cannot_publish_leftovers_when_tools_produce_no_output(tmp_path: Path) -> None:
    storage = InMemoryObjectStore()
    request = _gpu_request(storage, fastq=b"@r\nACGT\n+\nIIII\n")
    previous = tmp_path / "outputs"
    for name in request.requested_files().values():
        _write(previous, name, b"previous sample")
    with pytest.raises(WorkerFailed) as stopped:
        execute_worker_request(
            request,
            storage=storage,
            scratch_dir=tmp_path,
            image=PINNED_IMAGE,
            tool_versions=WORKER_TOOL_VERSIONS,
            run_cmd=lambda *_: 0,
            fetch=lambda *_: pytest.fail("No reference download expected"),
        )
    assert stopped.value.receipt.step == "output_contract"
    assert storage.head(BUCKET, request.receipt_key) is None
    assert all(p.read_bytes() == b"previous sample" for p in previous.iterdir())
    assert list(tmp_path.iterdir()) == [previous]


def test_worker_streams_large_inputs_uploads_declared_roles_logs_and_toolchain(
    tmp_path: Path,
) -> None:
    storage = InMemoryObjectStore()
    five_mib = b"@r\n" + (b"ACGT" * 1_310_718) + b"\n+\nIII\n"
    assert len(five_mib) > 4 * 1024 * 1024
    req = _gpu_request(storage, fastq=five_mib).validated_copy(
        update={"duplicate_metrics": True, "bammetrics": True, "collectmultiplemetrics": True}
    )

    multi_cmds = build_parabricks_commands(
        req,
        ref_fasta=tmp_path / "grch38.fa",
        fastq_paths=tuple(tmp_path / f"l{i}.fq" for i in range(4)),
        work_dir=tmp_path / "work",
    )
    assert multi_cmds[0].count("--in-fq") == 2 and "--gvcf" in multi_cmds[1]
    assert multi_cmds[2][:3] == ("pbrun", "indexgvcf", "--input")
    assert "--gen-all-metrics" in multi_cmds[-1]

    req_key = "runs/demo/request.json"
    storage.put_bytes(BUCKET, req_key, canonical_json(req.model_dump(mode="json")).encode())
    assert load_worker_request(f"s3://{BUCKET}/{req_key}", storage) == req

    seen = {"fq1": 0}

    def fake_run_cmd(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
        with log_path.open("a") as log:
            log.write(f"running {argv[1]} with key {WORKER_ENV['TRACEOME_S3_SECRET_ACCESS_KEY']}\n")
        if argv[1] == "fq2bam":
            seen["fq1"] = Path(argv[argv.index("--in-fq") + 1]).stat().st_size
            _write(cwd, "sample.bam", b"BAM")
            _write(cwd, "duplicate_metrics.txt", b"DUP=0.05\n")
            _write(cwd, "scratch-junk.tmp", b"never uploaded")
        elif argv[1] == "haplotypecaller":
            _write(cwd, "sample.g.vcf.gz", b"GVCF")
        elif argv[1] == "indexgvcf":
            _write(cwd, "sample.g.vcf.gz.tbi", b"TBI")
        elif argv[1] == "collectmultiplemetrics":
            _write(cwd, "qc_metrics/alignment.txt", b"ALN")
        elif argv[1] == "bammetrics":
            _write(cwd, "bammetrics.txt", b"BAMMETRICS")
        return 0

    rc = worker_main(
        [f"s3://{BUCKET}/{req_key}"],
        storage=storage,
        scratch_dir=tmp_path / "scratch",
        run_cmd=fake_run_cmd,
        environ=WORKER_ENV,
    )
    assert rc == 0 and seen["fq1"] == len(five_mib)
    receipt = WorkerReceipt.model_validate_json(storage.read_small(BUCKET, req.receipt_key))
    assert receipt.worker_sha256 == "c" * 64 and receipt.image == PINNED_IMAGE
    assert receipt.tool_versions == WORKER_TOOL_VERSIONS
    assert {o.role for o in receipt.outputs} == {
        "gvcf",
        "gvcf_index",
        "duplicate_metrics",
        "bammetrics",
        "qc_metrics:alignment.txt",
    }
    assert [log.role for log in receipt.logs] == [
        "log:01-download_inputs",
        "log:02-pbrun_fq2bam",
        "log:03-pbrun_haplotypecaller",
        "log:04-pbrun_indexgvcf",
        "log:05-pbrun_bammetrics",
        "log:06-pbrun_collectmultiplemetrics",
        "log:07-upload_outputs",
    ]
    fq2bam_log = storage.read_small(BUCKET, receipt.logs[1].key).decode()
    assert "[REDACTED]" in fq2bam_log and "super-secret-s3-value" not in fq2bam_log
    assert storage.head(BUCKET, req.failure_receipt_key) is None


def test_worker_crash_uploads_logs_and_writes_secret_checked_failure_receipt(
    tmp_path: Path,
) -> None:
    storage = InMemoryObjectStore()
    req = _gpu_request(storage, fastq=b"@r1\nACGT\n+\nIIII\n")
    secret = WORKER_ENV["TRACEOME_S3_SECRET_ACCESS_KEY"]

    def crashing_run_cmd(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
        with log_path.open("a") as log:
            for i in range(1_500):
                log.write(
                    f"line {i}: auth={secret} key_id={WORKER_ENV['TRACEOME_S3_ACCESS_KEY_ID']}\n"
                )
        return 3 if argv[1] == "fq2bam" else 0

    storage.put_bytes(
        BUCKET, "runs/demo/request.json", canonical_json(req.model_dump(mode="json")).encode()
    )
    rc = worker_main(
        [f"s3://{BUCKET}/runs/demo/request.json"],
        storage=storage,
        scratch_dir=tmp_path / "scratch",
        run_cmd=crashing_run_cmd,
        environ=WORKER_ENV,
    )
    assert rc == 1
    assert storage.head(BUCKET, req.receipt_key) is None
    raw = storage.read_small(BUCKET, req.failure_receipt_key).decode()
    assert secret not in raw and WORKER_ENV["TRACEOME_S3_ACCESS_KEY_ID"] not in raw
    failure = WorkerFailureReceipt.model_validate_json(raw)
    assert (failure.status, failure.step, failure.exit_code) == ("failed", "pbrun_fq2bam", 3)
    tail = failure.stderr_tail.splitlines()
    assert len(tail) == 1_000 and tail[-1].startswith("line 1499: auth=[REDACTED]")
    assert [log.role for log in failure.logs] == ["log:01-download_inputs", "log:02-pbrun_fq2bam"]
    for log in failure.logs:
        assert secret not in storage.read_small(BUCKET, log.key, max_bytes=1 << 20).decode()
    assert failure.image == PINNED_IMAGE and failure.tool_versions == WORKER_TOOL_VERSIONS


@pytest.mark.parametrize(
    ("scenario", "step"),
    [("missing_gvcf", "output_contract"), ("bad_input", "download_inputs")],
)
def test_worker_failure_receipt_for_contract_breach_and_python_exception(
    tmp_path: Path, scenario: str, step: str
) -> None:
    storage = InMemoryObjectStore()
    req = _gpu_request(storage, fastq=b"@r1\nACGT\n+\nIIII\n")
    if scenario == "bad_input":
        bad = req.inputs[1].model_copy(update={"byte_count": 999})
        req = req.model_copy(update={"inputs": (req.inputs[0], bad, req.inputs[2])})

    def run_cmd(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
        if argv[1] == "indexgvcf":
            _write(cwd, "sample.g.vcf.gz.tbi", b"TBI")  # haplotypecaller "forgot" the gVCF
        return 0

    with pytest.raises(WorkerFailed) as exc_info:
        execute_worker_request(
            req,
            fetch=lambda *_: pytest.fail("unexpected worker download"),
            storage=storage,
            scratch_dir=tmp_path / "scratch",
            run_cmd=run_cmd,
            image=PINNED_IMAGE,
            tool_versions=WORKER_TOOL_VERSIONS,
        )
    assert exc_info.value.receipt.step == step
    stored = WorkerFailureReceipt.model_validate_json(
        storage.read_small(BUCKET, req.failure_receipt_key)
    )
    assert stored == exc_info.value.receipt and stored.exit_code is None
    assert stored.logs


def test_prepare_and_pull_reference_upload_only_declared_reference_roles(tmp_path: Path) -> None:
    storage = InMemoryObjectStore()
    storage.ensure_bucket(BUCKET)
    gz_fasta = gzip.compress(b">chr1\nACGTACGT\n")
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        for name, data in (
            ("hg38.fa", b">chr1\nACGT\n"),
            ("hg38.fa.fai", b"chr1\t4\t6\t4\t5\n"),
            ("README.txt", b"galaxy bundle notes"),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    def _fake_fetch(source: WorkerDownloadSpec, dest: Path) -> None:
        dest.write_bytes(gz_fasta if dest.name.endswith(".fna.gz") else tar_buf.getvalue())

    commands: list[tuple[str, ...]] = []

    def _fake_index(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
        commands.append(tuple(argv))
        fasta = Path(argv[-1])
        if argv[0] == "bwa":
            for suffix in (".amb", ".ann", ".bwt", ".pac", ".sa"):
                fasta.with_name(fasta.name + suffix).write_bytes(b"IDX")
            (cwd / "bwa-leftover.tmp").write_bytes(b"scratch")
        else:
            fasta.with_name(fasta.name + ".fai").write_bytes(b"chr1\t8\n")
        return 0

    cases: tuple[tuple[WorkerOperation, str, str], ...] = (
        ("prepare_reference", "ref.fna.gz", "prepared/prep"),
        ("pull_reference", "hg38.tar.gz", "prepared/pull"),
    )
    for op, filename, prefix in cases:
        scratch = tmp_path / op
        leftover = scratch / "unpacked"
        if op == "pull_reference":
            for suffix in (".amb", ".ann", ".bwt", ".pac", ".sa"):
                _write(leftover, f"hg38.fa{suffix}", b"previous index")
        receipt = execute_worker_request(
            WorkerRequest(
                operation=op,
                run_id=str(uuid4()),
                plan_id=str(uuid4()),
                reference_genome="GCF_000001405.40",
                bucket=BUCKET,
                output_prefix=prefix,
                receipt_key=f"{prefix}/receipt.json",
                failure_receipt_key=f"{prefix}/attempts/a1/failure.json",
                log_prefix=f"{prefix}/attempts/a1/logs",
                downloads=(WorkerDownloadSpec(filename=filename, urls=(f"https://x/{filename}",)),),
            ),
            storage=storage,
            scratch_dir=scratch,
            run_cmd=_fake_index,
            fetch=_fake_fetch,
            image=PINNED_IMAGE,
            tool_versions=WORKER_TOOL_VERSIONS,
        )
        assert {o.role for o in receipt.outputs} == OUTPUT_CONTRACT[op].required
        assert all(not o.key.endswith((".tmp", ".txt", ".gz")) for o in receipt.outputs)
        assert all(log.key.startswith(f"{prefix}/attempts/a1/logs/") for log in receipt.logs)
        if op == "pull_reference":
            (index,) = (item for item in receipt.outputs if item.key.endswith(".bwt"))
            assert storage.read_small(BUCKET, index.key) == b"IDX"
            assert (leftover / "hg38.fa.bwt").read_bytes() == b"previous index"
            assert list(scratch.iterdir()) == [leftover]
    assert commands[0][:2] == ("bwa", "index") and commands[0][-1].endswith("ref.fna")
    assert commands[1][:2] == ("samtools", "faidx")
    assert commands[2][:2] == ("bwa", "index") and commands[2][-1].endswith("hg38.fa")
    assert len(commands) == 3


def test_s4_md5_drift_is_refetched_once_then_source_drifted(tmp_path: Path) -> None:
    """S4: a transient MD5 mismatch heals on the single re-fetch; a real drift (twice) stops the
    worker with a typed ``SourceDrifted`` failure receipt carrying expected/actual MD5."""
    from traceome.domain.faults import ProviderCode, ProviderError

    storage = InMemoryObjectStore()
    storage.ensure_bucket(BUCKET)
    fasta = gzip.compress(b">chr1\nACGT\n")
    attempts: list[str] = []
    drift_times = {"n": 1}

    def _fetch(source: WorkerDownloadSpec, dest: Path) -> None:
        attempts.append(source.urls[0])
        if len(attempts) <= drift_times["n"]:
            raise ProviderError(
                "semantic",
                ProviderCode.TRANSFER_SOURCE_MD5_DRIFTED,
                {"expected": source.expected_md5, "actual": "f" * 32},
            )
        dest.write_bytes(fasta)

    def _index(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
        target = Path(argv[-1])
        suffixes = (".amb", ".ann", ".bwt", ".pac", ".sa") if argv[0] == "bwa" else (".fai",)
        for suffix in suffixes:
            target.with_name(target.name + suffix).write_bytes(b"IDX")
        return 0

    def _request(prefix: str) -> WorkerRequest:
        return WorkerRequest(
            operation="prepare_reference",
            run_id=str(uuid4()),
            plan_id=str(uuid4()),
            reference_genome="GCF_000001405.40",
            bucket=BUCKET,
            output_prefix=prefix,
            receipt_key=f"{prefix}/receipt.json",
            failure_receipt_key=f"{prefix}/failure.json",
            log_prefix=f"{prefix}/logs",
            downloads=(
                WorkerDownloadSpec(
                    filename="ref.fna.gz", urls=("https://x/ref.fna.gz",), expected_md5="a" * 32
                ),
            ),
        )

    healed = execute_worker_request(
        _request("healed"),
        storage=storage,
        scratch_dir=tmp_path / "healed",
        fetch=_fetch,
        run_cmd=_index,
        image=PINNED_IMAGE,
        tool_versions=WORKER_TOOL_VERSIONS,
    )
    assert healed.operation == "prepare_reference" and len(attempts) == 2

    attempts.clear()
    drift_times["n"] = 99
    with pytest.raises(WorkerFailed) as exc_info:
        execute_worker_request(
            _request("drifted"),
            storage=storage,
            scratch_dir=tmp_path / "drifted",
            fetch=_fetch,
            run_cmd=_index,
            image=PINNED_IMAGE,
            tool_versions=WORKER_TOOL_VERSIONS,
        )
    assert len(attempts) == 2
    receipt = exc_info.value.receipt
    assert receipt.step == "source_drifted"
    assert receipt.source_drift == SourceDrift(
        url="https://x/ref.fna.gz", expected_md5="a" * 32, actual_md5="f" * 32
    )


def test_s4_source_drifted_failure_opens_review_with_recorded_conflict(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    calls: list[str] = []
    storage = _RecordingStore(calls)
    compute = _SimulatedCloud(storage, calls)
    compute.fail_next = {"prepare_reference"}
    compute.fail_drift = SourceDrift(
        url=FASTA_URL, expected_md5="a" * 32, actual_md5="b" * 32, attempts=2
    )
    out = run_execution(plan, store, _deps(storage, compute))
    assert isinstance(out, StagePausedForReview)
    assert set(out.review_request.legal_actions) == {"retry", "replan", "abort"}
    assert "Conflict: reference source" in out.review_request.reason
    conflict = out.review_request.subject["conflict"]
    assert isinstance(conflict, dict) and conflict["kind"] == "source_drifted"
    assert (conflict["expected_md5"], conflict["actual_md5"]) == ("a" * 32, "b" * 32)
    drift_events = _events(store, SOURCE_DRIFTED_EVENT)
    assert len(drift_events) == 1 and drift_events[0]["url"] == FASTA_URL
    feed = build_journey_feed(store.events())
    drift_item = next(i for i in feed.items if i.event_type == SOURCE_DRIFTED_EVENT)
    assert drift_item.level == "key" and drift_item in feed.decision_flow


@pytest.mark.parametrize(
    ("filename", "media_type", "expected_suffix"),
    [
        ("23b58daf84b43e06ff5bd9621f4e9d3b", "application/gzip", ".fastq.gz"),
        ("sample_R1.fastq", "application/gzip", "sample_R1.fastq.gz"),
        ("sample_R1.fastq.gz", "application/gzip", "sample_R1.fastq.gz"),
        ("sample_R1.fastq", "text/plain", "sample_R1.fastq"),
    ],
)
def test_stage2_preserves_fastq_gz_suffix_for_gzip_inputs(
    tmp_path: Path,
    filename: str,
    media_type: str,
    expected_suffix: str,
) -> None:
    """Live E2E catch: Parabricks fq2bam needs .gz on staged keys even for extensionless blobs."""
    fq_path = tmp_path / filename
    fq_path.write_bytes(b"@r1\nACGT\n+\nIIII\n")
    st = fq_path.stat()
    fq = FastqInput(
        location=str(fq_path),
        byte_count=st.st_size,
        mtime_ns=st.st_mtime_ns,
        media_type=media_type,
    )
    store, plan = _setup_approved_plan(tmp_path, fastqs=(fq,))
    calls: list[str] = []
    storage = _RecordingStore(calls)
    compute = _SimulatedCloud(storage, calls)
    out = run_execution(plan, store, _deps(storage, compute))
    assert isinstance(out, StageCompleted)
    staged_events = _events(store, FASTQ_INPUTS_STAGED_EVENT)
    assert len(staged_events) == 1
    objs = staged_events[0]["objects"]
    assert isinstance(objs, list) and len(objs) == 1 and isinstance(objs[0], dict)
    assert str(objs[0]["location"]).endswith(expected_suffix)


def test_gpu_receipt_missing_a_declared_output_role_is_refused(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    storage.ensure_bucket(BUCKET)
    run_prefix = f"runs/{plan.run_id}/{plan.plan_digest[:12]}"
    gvcf_obj = storage.put_bytes(BUCKET, f"{run_prefix}/sample.g.vcf.gz", b"FAKE-GVCF")
    # Raw JSON: the WorkerReceipt model itself refuses to build one, so the stage must refuse it.
    bad_gpu_receipt = {
        "schema_version": WORKER_RECEIPT_SCHEMA,
        "status": "succeeded",
        "operation": "consume_prepared_reference",
        "run_id": plan.run_id,
        "plan_id": plan.plan_id,
        "reference_genome": plan.reference_genome,
        "outputs": [
            {
                "role": "gvcf",
                "bucket": BUCKET,
                "key": gvcf_obj.key,
                "byte_count": gvcf_obj.byte_count,
                "crc32c": gvcf_obj.crc32c,
            }
        ],
        "image": PINNED_IMAGE,
        "tool_versions": WORKER_TOOL_VERSIONS.model_dump(mode="json"),
        "elapsed_seconds": 10,
    }
    storage.put_bytes(
        BUCKET, f"{run_prefix}/receipt.json", canonical_json(bad_gpu_receipt).encode("utf-8")
    )
    out = run_execution(
        plan, store, _deps(storage, InMemoryComputeJobRunner(default_status="succeeded"))
    )
    assert isinstance(out, StagePausedForReview)
    assert "worker_receipt_malformed" in out.review_request.reason


def test_in_place_composite_only_fastq_is_tagged_crc32c_composite(tmp_path: Path) -> None:
    from traceome.domain.provenance import ArtifactIndex

    storage = _RecordingStore([])
    storage.ensure_bucket(BUCKET)
    for key in ("researcher/s1_R1.fastq.gz", "researcher/s1_R2.fastq.gz"):
        storage.put_bytes(BUCKET, key, b"@a\nAC\n+\nII\n")
    data, receipt = storage._objects[(BUCKET, "researcher/s1_R1.fastq.gz")]
    storage._objects[(BUCKET, "researcher/s1_R1.fastq.gz")] = (
        data,
        receipt.model_copy(update={"crc32c": "nj0eOQ==-9", "full_crc32c": None}),
    )
    fqs = tuple(
        inspect_fastq_input(f"s3://{BUCKET}/researcher/s1_{r}.fastq.gz", storage)
        for r in ("R1", "R2")
    )
    store, plan = _setup_approved_plan(tmp_path, fastqs=fqs)
    _seed_prepared_ref(storage, plan)

    out = run_execution(plan, store, _deps(storage, _SimulatedCloud(storage, [])))

    assert isinstance(out, StageCompleted)
    index = ArtifactIndex.from_events(store.events())
    tags = {
        loc: (c.latest.action, c.latest.check, c.latest.actor)
        for loc in (fq.location for fq in fqs)
        if (c := index.card(loc)) is not None
    }
    assert tags == {
        f"s3://{BUCKET}/researcher/s1_R1.fastq.gz": (
            "staged_in_place",
            "crc32c_composite",
            "worker",
        ),
        f"s3://{BUCKET}/researcher/s1_R2.fastq.gz": ("staged_in_place", "crc32c_full", "worker"),
    }
    reused = [c for c in index.cards if c.latest.event_type == PREPARED_REFERENCE_REUSED_EVENT]
    assert reused and {(c.latest.check, c.latest.actor) for c in reused} == {
        ("receipt_trusted", "host")
    }
    outputs = [c for c in index.cards if c.latest.event_type == "ExecutionOutputsVerified"]
    assert outputs and {(c.latest.action, c.latest.actor) for c in outputs} == {
        ("created", "worker")
    }


class _RacingStore(_RecordingStore):
    """Another same-key run publishes its reuse pointer between this run's HEAD and its write."""

    def __init__(self, calls: list[str], competitor: Stage2ReusePointer) -> None:
        super().__init__(calls)
        self.competitor: Stage2ReusePointer | None = competitor

    def put_bytes(self, bucket: str, key: str, data: bytes, **kwargs: str) -> ObjectReceipt:
        if key.startswith("stage2-reuse/") and self.competitor is not None:
            winner, self.competitor = self.competitor, None
            super().put_bytes(bucket, key, winner.model_dump_json().encode("utf-8"))
        return super().put_bytes(bucket, key, data, **kwargs)


def test_cross_run_reuse_rejects_changed_proof_from_same_worker(tmp_path: Path) -> None:
    first, plan = _setup_approved_plan(tmp_path / "origin")
    storage = InMemoryObjectStore()
    calls: list[str] = []
    deps = _deps(storage, _SimulatedCloud(storage, calls))
    assert isinstance(run_execution(plan, first, deps), StageCompleted)
    assert plan.stage2_reuse_key
    source = find_reuse_pointer(storage, BUCKET, plan.stage2_reuse_key)
    assert source
    second, approved = _setup_approved_plan(
        tmp_path / "next", fastqs=plan.fastq_inputs, reuse_source=source
    )
    where = (BUCKET, source.receipt_key)
    data = json.loads(storage.read_small(*where))
    data["tool_versions"]["parabricks"] = "different build"
    storage._objects.pop(where)
    storage.put_bytes(*where, canonical_json(data).encode())
    calls.clear()
    result = run_execution(approved, second, deps)
    assert isinstance(result, StagePausedForReview)
    assert "reuse_receipt_changed" in result.review_request.reason
    assert not any(c.startswith("submit") for c in calls)
    assert project_milestones(second.events()).verified_outputs is None


def test_older_worker_proofs_stay_out_of_new_reuse_offers() -> None:
    storage = InMemoryObjectStore()
    key = "a" * 64
    storage.put_bytes(BUCKET, f"stage2-reuse/{key}.json", b"{}")
    assert find_reuse_pointer(storage, BUCKET, key) is None


def test_a_reuse_source_is_reverified_and_never_falls_back_to_compute(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path / "a")
    key = plan.stage2_reuse_key
    assert key
    other = str(uuid4())
    competitor = Stage2ReusePointer(
        receipt_digest="d" * 64,
        reuse_key=key,
        run_id=other,
        plan_id=str(uuid4()),
        reference_genome="GCF_000001405.40",
        bucket=BUCKET,
        receipt_key=f"runs/{other}/x/receipt.json",
        output_prefix=f"runs/{other}/x",
        image=PINNED_IMAGE,
    )
    calls: list[str] = []
    storage = _RacingStore(calls, competitor)
    compute = _SimulatedCloud(storage, calls)
    assert isinstance(run_execution(plan, store, _deps(storage, compute)), StageCompleted)
    assert find_reuse_pointer(storage, BUCKET, key) == competitor

    run_prefix = f"runs/{plan.run_id}/{plan.plan_digest[:12]}"
    pointer = competitor.model_copy(
        update={
            "run_id": plan.run_id,
            "plan_id": plan.plan_id,
            "receipt_key": f"{run_prefix}/receipt.json",
            "receipt_digest": canonical_json_digest(
                json.loads(storage.read_small(BUCKET, f"{run_prefix}/receipt.json"))
            ),
            "output_prefix": run_prefix,
        }
    )
    calls.clear()
    today = PINNED_IMAGE.replace("a" * 64, "b" * 64)  # a newer worker image than the origin's
    store_b, plan_b = _setup_approved_plan(
        tmp_path / "b", fastqs=plan.fastq_inputs, reuse_source=pointer
    )
    stash = InMemorySecretStash({sel: "ACTIVE" for _, sel in SECRET_ENV})
    storage.inject_fault("ensure_bucket", ProviderError("rejected", "destination_write_forbidden"))
    read_only = _deps(storage, compute, worker_image=today, bucket="new-bucket", stash=stash)
    out = run_execution(plan_b, store_b, read_only)
    assert isinstance(out, StageCompleted) and not any(c.startswith("submit") for c in calls)
    assert not stash.resolved
    assert not _events(store_b, EXECUTION_PREFLIGHT_VERIFIED_EVENT)
    assert {line.action for line in out.handoff.artifact_lines} == {"reused"}
    assert out.handoff.execution_summary.bucket == pointer.bucket

    for idx, (source, refusal) in enumerate(
        (
            (pointer.model_copy(update={"image": today}), "worker_receipt_toolchain_mismatch"),
            (
                pointer.model_copy(update={"receipt_key": f"{run_prefix}/missing.json"}),
                "stage2_reuse_receipt_missing",
            ),
        )
    ):
        store_c, plan_c = _setup_approved_plan(
            tmp_path / f"c{idx}", fastqs=plan.fastq_inputs, reuse_source=source
        )
        out = run_execution(plan_c, store_c, read_only)
        assert isinstance(out, StagePausedForReview)
        assert not any(c.startswith("submit") for c in calls)
        assert refusal in out.review_request.reason
        assert not stash.resolved


def test_worker_records_inputs_verified_and_unique_output_filenames(tmp_path: Path) -> None:
    from traceome.domain.contracts import crc32c_base64

    storage = InMemoryObjectStore()
    fq1_bytes = b"@r1\nACGTACGT\n+\nIIIIIIII\n"
    req = _gpu_request(storage, fastq=fq1_bytes).model_copy(
        update={"output_stem": "s7cl3_11111111_20261207", "bam_download": True}
    )
    files = OUTPUT_CONTRACT["consume_prepared_reference"].files(req.output_stem)
    assert files["gvcf"] == "s7cl3_11111111_20261207.g.vcf.gz"
    assert files["gvcf_index"] == "s7cl3_11111111_20261207.g.vcf.gz.tbi"
    assert files["bam"] == "s7cl3_11111111_20261207.bam"

    def fake_run_cmd(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
        del log_path
        if argv[1] == "fq2bam":
            assert argv[argv.index("--out-bam") + 1].endswith(files["bam"])
            _write(cwd, files["bam"], b"BAM")
        elif argv[1] == "haplotypecaller":
            assert argv[argv.index("--out-variants") + 1].endswith(files["gvcf"])
            _write(cwd, files["gvcf"], b"GVCF")
        elif argv[1] == "indexgvcf":
            assert argv[argv.index("--input") + 1].endswith(files["gvcf"])
            _write(cwd, files["gvcf_index"], b"TBI")
        return 0

    req_key = "runs/demo/request.json"
    storage.put_bytes(BUCKET, req_key, canonical_json(req.model_dump(mode="json")).encode())
    rc = worker_main(
        [f"s3://{BUCKET}/{req_key}"],
        storage=storage,
        scratch_dir=tmp_path / "scratch",
        run_cmd=fake_run_cmd,
        environ=WORKER_ENV,
    )
    assert rc == 0
    receipt = WorkerReceipt.model_validate_json(storage.read_small(BUCKET, req.receipt_key))
    by_key = {v.key: v for v in receipt.inputs_verified}
    assert len(by_key) == 3
    assert by_key["in/lane1_r1.fq"].byte_count == len(fq1_bytes)
    assert by_key["in/lane1_r1.fq"].crc32c_full == crc32c_base64(fq1_bytes)
    out_keys = {o.role: o.key for o in receipt.outputs}
    assert out_keys["gvcf"].endswith("/s7cl3_11111111_20261207.g.vcf.gz")
    assert out_keys["gvcf_index"].endswith("/s7cl3_11111111_20261207.g.vcf.gz.tbi")
    assert out_keys["bam"].endswith("/s7cl3_11111111_20261207.bam")


def test_stage2_verifies_worker_sha256_and_refuses_mismatch(tmp_path: Path) -> None:
    expected_sha = "c" * 64
    tag_image = f"cr.eu-north1.nebius.cloud/ns/worker:p6a-20261207T120000Z-{expected_sha[:8]}"

    for case, image, receipt_sha, expected_dep in (
        ("missing_sha_with_expected", tag_image, None, expected_sha),
        ("missing_sha_on_digest_image", PINNED_IMAGE, None, None),
        ("wrong_sha", tag_image, "d" * 64, expected_sha),
        ("tag_prefix_mismatch", tag_image, "e" * 64, None),
        ("expected_matches_but_disagrees_with_tag", tag_image, "d" * 64, "d" * 64),
    ):
        storage = InMemoryObjectStore()
        storage.ensure_bucket(BUCKET)
        store, plan = _setup_approved_plan(tmp_path / case)
        run_prefix = f"runs/{plan.run_id}/{plan.plan_digest[:12]}"
        gvcf = storage.put_bytes(BUCKET, f"{run_prefix}/s.g.vcf.gz", b"GVCF")
        tbi = storage.put_bytes(BUCKET, f"{run_prefix}/s.g.vcf.gz.tbi", b"TBI")
        bad_receipt = WorkerReceipt(
            operation="consume_prepared_reference",
            run_id=plan.run_id,
            plan_id=plan.plan_id,
            reference_genome=plan.reference_genome,
            outputs=(
                WorkerObjectSpec(
                    role="gvcf",
                    bucket=BUCKET,
                    key=gvcf.key,
                    byte_count=gvcf.byte_count,
                    crc32c=gvcf.crc32c,
                ),
                WorkerObjectSpec(
                    role="gvcf_index",
                    bucket=BUCKET,
                    key=tbi.key,
                    byte_count=tbi.byte_count,
                    crc32c=tbi.crc32c,
                ),
            ),
            image=image,
            tool_versions=WORKER_TOOL_VERSIONS,
            worker_sha256=receipt_sha,
        )
        storage.put_bytes(
            BUCKET,
            f"{run_prefix}/receipt.json",
            canonical_json(bad_receipt.model_dump(mode="json")).encode(),
        )
        deps = _deps(
            storage,
            InMemoryComputeJobRunner(default_status="succeeded"),
            worker_image=image,
        )
        deps = ExecutionDeps(
            **{
                f: getattr(deps, f)
                for f in ExecutionDeps.__dataclass_fields__
                if f != "expected_worker_sha256"
            },
            expected_worker_sha256=expected_dep,
        )
        out = run_execution(plan, store, deps)
        assert isinstance(out, StagePausedForReview), case
        assert "worker_receipt_sha256_mismatch" in out.review_request.reason, case


def test_stage2_preflight_stops_fast_on_local_worker_sha256_mismatch(tmp_path: Path) -> None:
    storage = InMemoryObjectStore()
    storage.ensure_bucket(BUCKET)
    store, plan = _setup_approved_plan(tmp_path)
    compute = InMemoryComputeJobRunner(default_status="succeeded")
    base = _deps(storage, compute)
    deps = ExecutionDeps(
        **{
            f: getattr(base, f)
            for f in ExecutionDeps.__dataclass_fields__
            if f not in {"expected_worker_sha256", "local_worker_sha256"}
        },
        expected_worker_sha256="1" * 64,
        local_worker_sha256="2" * 64,
    )
    out = run_execution(plan, store, deps)
    assert isinstance(out, StageStopped)
    assert out.fault.step == "preflight"
    assert "TRACEOME_WORKER_SHA256" in out.fault.detail
    assert compute.submitted_specs == {}


def test_worker_sigterm_writes_interrupted_receipt_and_stage2_records_the_stop(
    tmp_path: Path,
) -> None:
    import os
    import signal

    storage = InMemoryObjectStore()
    req = _gpu_request(storage, fastq=b"@r1\nACGT\n+\nIIII\n")
    req_key = "runs/demo/request.json"
    storage.put_bytes(BUCKET, req_key, canonical_json(req.model_dump(mode="json")).encode())

    def sigterm_run_cmd(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
        del cwd
        with log_path.open("a") as log:
            log.write(f"running {argv[1]} before preemption\n")
        os.kill(os.getpid(), signal.SIGTERM)
        return 0

    rc = worker_main(
        [f"s3://{BUCKET}/{req_key}"],
        storage=storage,
        scratch_dir=tmp_path / "scratch",
        run_cmd=sigterm_run_cmd,
        environ=WORKER_ENV,
    )
    assert rc == 143
    assert storage.head(BUCKET, req.receipt_key) is None
    failure = WorkerFailureReceipt.model_validate_json(
        storage.read_small(BUCKET, req.failure_receipt_key)
    )
    assert failure.status == "interrupted"
    assert failure.step == "pbrun_fq2bam"
    assert failure.exit_code == 143
    assert "preemption" in failure.stderr_tail

    store, plan = _setup_approved_plan(tmp_path / "stage2")
    _seed_prepared_ref(storage, plan)
    run_prefix = f"runs/{plan.run_id}/{plan.plan_digest[:12]}"
    storage.put_bytes(
        BUCKET,
        f"{run_prefix}/failure.json",
        canonical_json(
            failure.model_copy(update={"run_id": plan.run_id, "plan_id": plan.plan_id}).model_dump(
                mode="json"
            )
        ).encode(),
    )

    class _PreemptedCompute(InMemoryComputeJobRunner):
        def submit(self, spec: JobSpec) -> JobObservation:
            obs = super().submit(spec)
            self.set_job_status(
                obs.job_id,
                "failed",
                exit_code=143,
                failure_origin="container",
                state_code="ContainerFailed",
            )
            return self.observe(obs.job_id)

    out = run_execution(plan, store, _deps(storage, _PreemptedCompute()))
    assert isinstance(out, StagePausedForReview)
    assert out.review_request.subject["interrupted"] is False
    assert out.review_request.subject["failure_reason"] == "stopped"
    assert JOB_FAILURE_LABELS["stopped"] in out.review_request.reason
    observed = _events(store, EXECUTION_JOB_OBSERVED_EVENT)[-1]
    assert observed["failure_reason"] == "stopped"
    assert observed["worker_failure"]["status"] == "interrupted"  # type: ignore[index]


def test_worker_sigterm_terminates_real_child_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import signal
    import sys
    import threading
    import time

    from traceome.interfaces.worker import run_command

    storage = InMemoryObjectStore()
    storage.ensure_bucket(BUCKET)
    req = WorkerRequest(
        operation="runtime_smoke",
        run_id=str(uuid4()),
        plan_id=str(uuid4()),
        reference_genome="GCF_000001405.40",
        bucket=BUCKET,
        output_prefix="runs/sigterm",
        receipt_key="runs/sigterm/receipt.json",
        failure_receipt_key="runs/sigterm/failure.json",
        log_prefix="runs/sigterm/logs",
    )
    req_key = "runs/sigterm/request.json"
    storage.put_bytes(BUCKET, req_key, canonical_json(req.model_dump(mode="json")).encode())

    def sleep_cmd(_argv: Sequence[str], cwd: Path, log_path: Path) -> int:
        return run_command(
            (
                sys.executable,
                "-c",
                "import os, time, pathlib; "
                "pid=os.fork(); "
                "time.sleep(30 if pid else 0.45); "
                "pathlib.Path('late-write').touch()",
            ),
            cwd,
            log_path,
        )

    import subprocess
    from typing import BinaryIO

    children: list[subprocess.Popen[bytes]] = []
    original_popen = subprocess.Popen
    timer = threading.Timer(0.15, os.kill, args=(os.getpid(), signal.SIGTERM))

    def record_process(
        args: list[str],
        *,
        cwd: Path,
        stdout: BinaryIO,
        stderr: int,
        start_new_session: bool = False,
    ) -> subprocess.Popen[bytes]:
        child = original_popen(
            args, cwd=cwd, stdout=stdout, stderr=stderr, start_new_session=start_new_session
        )
        children.append(child)
        timer.start()
        return child

    monkeypatch.setattr(subprocess, "Popen", record_process)
    previous_handler = signal.getsignal(signal.SIGTERM)
    started = time.monotonic()
    try:
        rc = worker_main(
            [f"s3://{BUCKET}/{req_key}"],
            storage=storage,
            scratch_dir=tmp_path / "scratch",
            run_cmd=sleep_cmd,
            environ=WORKER_ENV,
        )
    finally:
        timer.cancel()

    elapsed = time.monotonic() - started
    assert rc == 143 and elapsed < 5.0
    assert previous_handler == signal.getsignal(signal.SIGTERM)
    time.sleep(0.55)
    assert not list(tmp_path.rglob("late-write"))
    assert len(children) == 1
    assert children[0].returncode is not None
    failure = WorkerFailureReceipt.model_validate_json(
        storage.read_small(BUCKET, req.failure_receipt_key)
    )
    assert failure.status == "interrupted" and failure.exit_code == 143


@pytest.mark.parametrize("live_status", ["queued", "running"])
def test_running_or_queued_job_review_never_offers_retry(
    tmp_path: Path, live_status: Literal["queued", "running"]
) -> None:
    """R1: a still-active paid job offers continue/abort only — never retry (prevents double-submit)."""
    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    storage.ensure_bucket(BUCKET)
    compute = InMemoryComputeJobRunner(default_status=live_status)

    out = run_execution(plan, store, _deps(storage, compute))
    assert isinstance(out, StagePausedForReview)
    assert set(out.review_request.legal_actions) == {"continue", "abort"}
    assert "retry" not in out.review_request.legal_actions


@pytest.mark.parametrize(
    "event_type",
    [
        FASTQ_INPUTS_STAGED_EVENT,
        pytest.param(PREPARED_REFERENCE_REUSED_EVENT, marks=pytest.mark.tail),
        pytest.param(EXECUTION_PREFLIGHT_VERIFIED_EVENT, marks=pytest.mark.tail),
    ],
)
def test_a_receipt_key_alone_cannot_prove_completed_work(tmp_path: Path, event_type: str) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    store.append(event_type, {"receipt_key": "staging/receipt.json"})
    before = store.events()
    calls: list[str] = []
    storage = _RecordingStore(calls)
    compute = _SimulatedCloud(storage, calls)
    outcome = run_execution(plan, store, _deps(storage, compute))
    assert isinstance(outcome, StageStopped)
    assert outcome.fault.fault_class == "invariant"
    assert calls == [] and not compute.submitted_specs
    assert store.events() == before


def test_corrupt_artifact_lines_must_not_look_like_an_empty_history(tmp_path: Path) -> None:
    from traceome.domain.provenance import ArtifactIndex

    store = LocalFileStore(tmp_path / "run")
    store.append("Step", {"artifact_lines": {}})
    with pytest.raises(ValidationError, match="artifact_lines"):
        ArtifactIndex.from_events(store.events())


@pytest.mark.parametrize(("n", "filename"), [(2, "reads.fq"), (4, "x" * 246 + ".fastq.gz")])
def test_worker_keeps_the_ordered_bytes_of_in_place_reads_with_identical_names(
    tmp_path: Path, n: int, filename: str
) -> None:
    storage = InMemoryObjectStore()
    storage.ensure_bucket(BUCKET)
    expected = tuple(bytes([65 + i]) * 4 for i in range(n))
    fastqs = []
    for i, data in enumerate(expected):
        key = f"lane/{i}/{filename}"
        storage.put_bytes(BUCKET, key, data)
        fastqs.append(inspect_fastq_input(f"s3://{BUCKET}/{key}", storage))
    store, plan = _setup_approved_plan(tmp_path, fastqs=fastqs)
    _seed_prepared_ref(storage, plan)
    seen: list[bytes] = []

    class RecordingCloud(_SimulatedCloud):
        def _run(self, job_id: str, req: WorkerRequest) -> None:
            files = OUTPUT_CONTRACT[req.operation].files(req.output_stem)

            def record(argv: Sequence[str], cwd: Path, log_path: Path) -> int:
                if argv[1] == "fq2bam":
                    for i, arg in enumerate(argv):
                        if arg == "--in-fq":
                            for name in argv[i + 1 : i + 3]:
                                assert name.endswith(".gz") == filename.endswith(".gz")
                                seen.append(Path(name).read_bytes())
                    for role, name in files.items():
                        _write(cwd, name, role.encode())
                    _write(cwd, "qc_metrics/example.txt", b"QC")
                return 0

            receipt = execute_worker_request(
                req,
                storage=storage,
                scratch_dir=tmp_path / "scratch",
                run_cmd=record,
                fetch=lambda source, path: None,
                image=PINNED_IMAGE,
                tool_versions=WORKER_TOOL_VERSIONS,
                worker_sha256="a" * 64,
            )
            assert [proof.key for proof in receipt.inputs_verified] == [
                obj.key for obj in req.inputs
            ]
            self.set_job_status(job_id, "succeeded", exit_code=0)

    out = run_execution(plan, store, _deps(storage, RecordingCloud(storage, [])))
    assert isinstance(out, StageCompleted)
    assert tuple(seen) == expected
    assert (
        project_milestones(LocalFileStore(tmp_path / "run").events()).verified_outputs
        == out.handoff
    )


@pytest.mark.parametrize("bucket", [BUCKET, "archive"])
def test_same_size_etag_only_replacement_cannot_run_after_approval(
    tmp_path: Path, bucket: str
) -> None:
    calls: list[str] = []
    storage = _RecordingStore(calls)
    storage.ensure_bucket(bucket)

    def replace(data: bytes) -> None:
        storage.put_external(bucket, "reads.fastq", data, server_checksum="crc32:AAAAAA==")

    replace(b"AAAA")
    approved = inspect_fastq_input(f"s3://{bucket}/reads.fastq", storage)
    assert approved.crc32c is None and approved.etag
    store, plan = _setup_approved_plan(tmp_path, fastqs=(approved,))
    replace(b"CCCC")
    out = run_execution(plan, store, _deps(storage, _SimulatedCloud(storage, calls)))
    assert isinstance(out, StagePausedForReview)
    assert "fastq_input_changed_since_intake" in out.review_request.reason
    assert not any(c.startswith("submit:") for c in calls)


@pytest.mark.parametrize("bad_field", ["identity", "bucket", "key", "checksum", "downgrade"])
def test_fastq_copy_must_prove_staged_object_before_dispatch(
    tmp_path: Path, bad_field: str
) -> None:
    class IncompleteCopy(_RecordingStore):
        def copy_object(
            self,
            source_bucket: str,
            source_key: str,
            dest_bucket: str,
            dest_key: str,
            **kwargs: str | None,
        ) -> ObjectReceipt:
            receipt = super().copy_object(
                source_bucket, source_key, dest_bucket, dest_key, **kwargs
            )
            if bad_field == "identity":
                return receipt.validated_copy(
                    update={"crc32c": None, "full_crc32c": None, "etag": None}
                )
            if bad_field == "checksum":
                return receipt.validated_copy(update={"crc32c": "AAAAAA==", "full_crc32c": None})
            if bad_field == "downgrade":
                return receipt.validated_copy(
                    update={"crc32c": None, "full_crc32c": None, "etag": "other"}
                )
            return receipt.validated_copy(update={bad_field: "other"})

    calls: list[str] = []
    storage = IncompleteCopy(calls)
    storage.ensure_bucket("archive")
    if bad_field in ("checksum", "downgrade"):
        storage.put_bytes("archive", "reads.fastq", b"AAAA")
    else:
        storage.put_external("archive", "reads.fastq", b"AAAA", server_checksum="crc32:AAAAAA==")
    approved = inspect_fastq_input("s3://archive/reads.fastq", storage)
    store, plan = _setup_approved_plan(tmp_path, fastqs=(approved,))
    _seed_prepared_ref(storage, plan)
    cloud = _SimulatedCloud(storage, calls)
    out = run_execution(plan, store, _deps(storage, cloud))
    assert isinstance(out, StagePausedForReview)
    assert out.review_request.subject["operation"] == "stage_fastq_inputs"
    assert "fastq" in out.review_request.reason
    assert not _events(store, FASTQ_INPUTS_STAGED_EVENT) and not cloud.submitted_specs


@pytest.mark.parametrize("prepared", [True, False])
@pytest.mark.parametrize("proof", ["match", "different", "etag"])
def test_resume_requires_the_approved_checksum_even_if_the_staged_receipt_matches_storage(
    tmp_path: Path, proof: str, prepared: bool
) -> None:
    calls: list[str] = []
    storage = _RecordingStore(calls)
    storage.ensure_bucket("archive")
    storage.put_bytes("archive", "reads.fastq.gz", b"AAAA")
    source = inspect_fastq_input("s3://archive/reads.fastq.gz", storage)
    store, plan = _setup_approved_plan(tmp_path, fastqs=(source,))
    if prepared:
        _seed_prepared_ref(storage, plan)
    else:
        storage.ensure_bucket(BUCKET)
    prefix = f"{FAST_POLL_POLICY.staged_inputs_prefix}/{plan.run_id}"
    key = f"{prefix}/00-reads.fastq.gz"
    if proof == "etag":
        staged = storage.put_external(BUCKET, key, b"CCCC", server_checksum="crc32:AAAAAA==")
    else:
        staged = storage.put_bytes(BUCKET, key, b"AAAA" if proof == "match" else b"CCCC")
    item = WorkerObjectSpec(
        role="fastq_0",
        bucket=BUCKET,
        key=key,
        byte_count=4,
        crc32c=staged.crc32c,
        etag=staged.etag,
    )
    receipt = {
        "run_id": plan.run_id,
        "sources": [source.model_dump(mode="json")],
        "objects": [item.model_dump(mode="json")],
    }
    storage.put_bytes(BUCKET, f"{prefix}/staging-receipt.json", canonical_json(receipt).encode())
    compute = _SimulatedCloud(storage, calls)
    result = run_execution(plan, store, _deps(storage, compute))
    if proof == "match":
        assert isinstance(result, StageCompleted)
        assert _events(store, FASTQ_INPUTS_STAGED_EVENT)[0]["reused"] is True
        assert len(compute.submitted_specs) == (1 if prepared else 2)
    else:
        assert isinstance(result, StagePausedForReview)
        assert result.review_request.subject["operation"] == "stage_fastq_inputs"
        assert "fastq_staging_receipt" in result.review_request.reason
        assert not _events(store, FASTQ_INPUTS_STAGED_EVENT) and not compute.submitted_specs


def test_worker_request_rejects_size_only_fastq_even_on_direct_read() -> None:
    request = _gpu_request(InMemoryObjectStore(), fastq=b"AAAA").model_dump(mode="json")
    request["inputs"][1]["crc32c"] = None
    with pytest.raises(ValidationError, match="FASTQ"):
        WorkerRequest.model_validate(request)


def test_worker_rechecks_approved_etag_after_dispatch(tmp_path: Path) -> None:
    storage = InMemoryObjectStore()
    req = _gpu_request(storage, fastq=b"AAAA")
    first = req.inputs[1]
    meta = storage.put_external(BUCKET, first.key, b"AAAA", server_checksum="crc32:AAAAAA==")
    approved = first.validated_copy(update={"crc32c": None, "etag": meta.etag})
    req = req.validated_copy(update={"inputs": (req.inputs[0], approved, req.inputs[2])})
    storage.put_external(BUCKET, first.key, b"BBBB", server_checksum="crc32:AAAAAA==")
    commands: list[Sequence[str]] = []

    def record(argv: Sequence[str], cwd: Path, log: Path) -> int:
        commands.append(argv)
        return 1

    with pytest.raises(WorkerFailed):
        execute_worker_request(
            req,
            storage=storage,
            scratch_dir=tmp_path,
            run_cmd=record,
            fetch=lambda source, path: None,
            image=PINNED_IMAGE,
            tool_versions=WORKER_TOOL_VERSIONS,
        )
    assert not commands and storage.head(BUCKET, req.receipt_key) is None


@pytest.mark.parametrize("target", ["cpu", "gpu"])
@pytest.mark.parametrize("finished", [False, True])
def test_lost_submission_reply_recovers_only_the_original_job(
    tmp_path: Path, target: str, finished: bool
) -> None:
    class ReplyLost(_SimulatedCloud):
        lost: JobObservation | None = None

        def submit(self, spec: JobSpec) -> JobObservation:
            job = super().submit(spec)
            if f"-{target}-" in spec.name and not self.lost:
                self.lost = self.observe(job.job_id) if finished else job
                raise ProviderError("exhausted", "provider_ack_timeout")
            return job

    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    cloud = ReplyLost(storage, [])
    deps = _deps(storage, cloud)
    fault = run_execution(plan, store, deps)
    assert isinstance(fault, StagePausedForReview) and cloud.lost
    assert "provider_ack_timeout" in fault.review_request.reason
    _decide(store, "retry")
    reopened = LocalFileStore(tmp_path / "run")
    done = run_execution(plan, reopened, deps)
    assert isinstance(done, StageCompleted)
    assert not _events(reopened, PREPARED_REFERENCE_REUSED_EVENT)
    assert len([c for c in cloud.calls if c.startswith("submit:")]) == 2
    jobs = compute_run_actuals(reopened.events())
    assert len(jobs.jobs) == 2 and not jobs.unconfirmed_job_names
    paid = next(job for job in jobs.jobs if job.job_id == cloud.lost.job_id)
    assert paid.status == "succeeded" and paid.run_seconds == 89.877
    assert len(_events(reopened, EXECUTION_JOB_SUBMITTED_EVENT)) == 2
    if target == "gpu":
        assert done.handoff.execution_summary.job_id == cloud.lost.job_id


def test_reused_provider_id_preserves_the_first_charge_until_the_second_is_confirmed(
    tmp_path: Path,
) -> None:
    class DuplicateAck(_SimulatedCloud):
        first: str | None = None

        def submit(self, spec: JobSpec) -> JobObservation:
            job = super().submit(spec)
            if self.first is None:
                self.first = job.job_id
                return job
            finished = self.observe(job.job_id)
            return finished.validated_copy(update={"job_id": self.first})

    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    cloud = DuplicateAck(storage, [])
    deps = _deps(storage, cloud)
    result = run_execution(plan, store, deps)
    assert isinstance(result, StagePausedForReview)
    assert "job_submission_mismatch" in result.review_request.reason
    actuals = compute_run_actuals(LocalFileStore(tmp_path / "run").events())
    (original,) = actuals.jobs
    assert original.job_id == cloud.first and original.operation == "prepare_reference"
    assert len(actuals.unconfirmed_job_names) == 1
    _decide(store, "retry")
    fresh = LocalFileStore(tmp_path / "run")
    completed = run_execution(plan, fresh, deps)
    assert isinstance(completed, StageCompleted)
    assert len(cloud.submitted_specs) == 2
    recovered = compute_run_actuals(fresh.events())
    assert recovered.jobs[0] == original
    assert len({job.job_id for job in recovered.jobs}) == 2 and not recovered.unconfirmed_job_names
    assert completed.handoff.execution_summary.job_id == recovered.jobs[1].job_id


def test_unconfirmed_submission_cannot_create_a_new_job_on_retry(tmp_path: Path) -> None:
    class Unknown(_SimulatedCloud):
        attempts: list[str] = []

        def submit(self, spec: JobSpec) -> JobObservation:
            self.attempts.append(spec.name)
            raise ProviderError("exhausted", "provider_ack_timeout")

    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    cloud = Unknown(storage, [])
    deps = _deps(storage, cloud)
    assert isinstance(run_execution(plan, store, deps), StagePausedForReview)
    _decide(store, "retry")
    reopened = LocalFileStore(tmp_path / "run")
    unknown = run_execution(plan, reopened, deps)
    assert len(cloud.attempts) == 1 and isinstance(unknown, StagePausedForReview)
    assert "job_submission_unconfirmed" in unknown.review_request.reason
    _decide(reopened, "abort")
    costs = compute_run_actuals(LocalFileStore(tmp_path / "run").events())
    assert costs.unconfirmed_job_names == (cloud.attempts[0],)
    assert not costs.jobs


@pytest.mark.parametrize("lost", ["error", "unknown"])
def test_poll_failure_reopens_the_same_paid_attempt(tmp_path: Path, lost: str) -> None:
    class PollLost(_SimulatedCloud):
        first = True

        def observe(self, job_id: str, *, log_tail_lines: int = 100) -> JobObservation:
            if self.first:
                self.first = False
                if lost == "error":
                    raise ProviderError("exhausted", "job_observation_timeout")
                return self._jobs_by_id[job_id].validated_copy(update={"status": "unknown"})
            return super().observe(job_id, log_tail_lines=log_tail_lines)

    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    _seed_prepared_ref(storage, plan)
    cloud = PollLost(storage, [])
    deps = _deps(storage, cloud)
    paused = run_execution(plan, store, deps)
    assert isinstance(paused, StagePausedForReview)
    if lost == "unknown":
        assert set(paused.review_request.legal_actions) == {"continue", "abort"}
    else:
        assert "same job" in paused.review_request.consequences["retry"]
        for action in ("abort", "replan"):
            assert "charges" in paused.review_request.consequences[action]
    _decide(store, "retry" if lost == "error" else "continue")
    done = run_execution(plan, LocalFileStore(tmp_path / "run"), deps)
    assert isinstance(done, StageCompleted)
    assert len(cloud.submitted_specs) == 1
    assert (
        done.handoff.execution_summary.job_id
        == _events(store, EXECUTION_JOB_SUBMITTED_EVENT)[0]["job_id"]
    )


def test_return_to_planning_withdraws_the_previous_approval(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    calls: list[str] = []
    storage = _RecordingStore(calls)
    compute = _SimulatedCloud(storage, calls)
    compute.fail_next = {"prepare_reference"}
    assert isinstance(run_execution(plan, store, _deps(storage, compute)), StagePausedForReview)
    _decide(store, "replan")
    before = store.events()
    state = project_milestones(before)
    assert state.approved_plan is None and state.approved_plan_event_id
    stale = plan.validated_copy(update={"supersedes_event_id": state.approved_plan_event_id})
    with pytest.raises(ValueError, match="approval no longer stands"):
        store.append("ExecutionPlanApproved", stale.model_dump(mode="json"))
    assert store.events() == before


def test_abort_precedes_any_new_execution_work_even_without_run_stopped(tmp_path: Path) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    cloud = InMemoryComputeJobRunner(default_status="queued")
    deps = _deps(storage, cloud)
    assert isinstance(run_execution(plan, store, deps), StagePausedForReview)
    _decide(store, "abort")
    before = store.events()
    cold = InMemoryObjectStore()
    paid = InMemoryComputeJobRunner()
    assert isinstance(
        run_execution(plan, LocalFileStore(tmp_path / "run"), _deps(cold, paid)), StageStopped
    )
    assert not paid.submitted_specs and not cold._objects and store.events() == before


def test_worker_and_plan_require_the_gvcf_option_to_be_a_boolean() -> None:
    for request in (execution_parameters(), _gpu_request(InMemoryObjectStore(), fastq=b"AAAA")):
        with pytest.raises(ValidationError, match="emit_gvcf"):
            request.validated_copy(update={"emit_gvcf": 1})


@pytest.mark.parametrize(
    "defect", ["cpu_run", "cpu_index", "inputs", "alias", "swapped", "qc_name", "extra", "missing"]
)
def test_inconsistent_receipt_cannot_publish_or_be_reused(tmp_path: Path, defect: str) -> None:
    class WrongWorker(_SimulatedCloud):
        def _run(self, job_id: str, req: WorkerRequest) -> None:
            super()._run(job_id, req)
            if (req.operation == "consume_prepared_reference") == defect.startswith("cpu_"):
                return
            key = (req.bucket, req.receipt_key)
            data = json.loads(self._storage.read_small(*key))
            if defect == "cpu_run":
                data["run_id"] = str(uuid4())
            elif defect == "cpu_index":
                data["outputs"][1]["role"] = "prepared_ref:amb"
                data["outputs"][2]["role"] = "prepared_ref:fai"
            elif defect == "qc_name":
                data["outputs"][-1]["role"] = "qc_metrics:unrelated.txt"
            elif defect == "extra":
                assert not req.bammetrics
                surplus = self._put(
                    req.bucket, f"{req.output_prefix}/bammetrics.txt", "bammetrics", b"Extra"
                )
                data["outputs"].append(surplus.model_dump(mode="json"))
            elif defect == "missing":
                data["outputs"] = [r for r in data["outputs"] if r["role"] != "fq2bam_log"]
            elif defect == "inputs":
                data["inputs_verified"] = [
                    {"key": "wrong.fq", "byte_count": 4, "crc32c_full": "AAAAAA=="}
                ]
            elif defect == "alias":
                data["outputs"][1] = {**data["outputs"][0], "role": "gvcf_index"}
            else:
                data["outputs"][1]["role"] = "gvcf"
                data["outputs"][0]["role"] = "gvcf_index"
            self._storage._objects.pop(key)
            self._storage.put_bytes(*key, canonical_json(data).encode())

    params = execution_parameters().validated_copy(update={"bammetrics": False})
    store, plan = _setup_approved_plan(tmp_path, parameters=params)
    storage = InMemoryObjectStore()
    result = run_execution(plan, store, _deps(storage, WrongWorker(storage, [])))
    assert isinstance(result, StagePausedForReview)
    assert project_milestones(store.events()).verified_outputs is None
    assert (
        plan.stage2_reuse_key and find_reuse_pointer(storage, BUCKET, plan.stage2_reuse_key) is None
    )


@pytest.mark.parametrize("boundary", ["before", "after"])
@pytest.mark.parametrize("staging_expired", [False, True])
def test_worker_receipt_before_confirmation_still_needs_the_provider_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, staging_expired: bool
) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    cloud = _SimulatedCloud(storage, [])
    deps = _deps(storage, cloud)
    original = store.append

    def interrupt(event_type: str, payload: dict[str, Any], **kwargs: Any) -> Any:
        if (
            event_type == EXECUTION_JOB_SUBMITTED_EVENT
            and payload["operation"] == "consume_prepared_reference"
        ):
            if boundary == "after":
                original(event_type, payload, **kwargs)
            cloud.observe(payload["job_id"])
            raise RuntimeError("lost process")
        return original(event_type, payload, **kwargs)

    monkeypatch.setattr(store, "append", interrupt)
    with pytest.raises(RuntimeError, match="lost process"):
        run_execution(plan, store, deps)
    checkpoint = compute_run_actuals(store.events())
    assert checkpoint.partial_compute
    assert len(checkpoint.unconfirmed_job_names) == int(boundary == "before")
    if staging_expired:
        for key in tuple(storage._objects):
            if key[1].startswith("staged-inputs/"):
                del storage._objects[key]
        for source in plan.fastq_inputs:
            Path(source.location).unlink()
    reopened = LocalFileStore(tmp_path / "run")
    done = run_execution(plan, reopened, deps)
    assert isinstance(done, StageCompleted)
    actual = done.handoff.execution_summary
    assert actual.timing and actual.timing.run_seconds == 89.877
    assert [j.status for j in job_actuals(reopened.events())] == ["succeeded"] * 2
    assert len([c for c in cloud.calls if c.startswith("submit:")]) == 2


@pytest.mark.parametrize("duration_only", [False, True])
def test_completed_observation_keeps_its_identity_and_reference_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duration_only: bool
) -> None:
    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    cloud = _SimulatedCloud(storage, [])
    deps = _deps(storage, cloud)
    original = store.append

    def interrupt(event_type: str, payload: dict[str, Any], **kwargs: Any) -> Any:
        if (
            event_type == EXECUTION_JOB_OBSERVED_EVENT
            and payload["operation"] == "consume_prepared_reference"
        ):
            if duration_only:
                payload = {
                    **payload,
                    "created_at": None,
                    "started_at": None,
                    "finished_at": None,
                    "queue_seconds": None,
                    "run_seconds": 0.0,
                }
            original(event_type, payload, **kwargs)
            raise RuntimeError("lost process")
        return original(event_type, payload, **kwargs)

    monkeypatch.setattr(store, "append", interrupt)
    with pytest.raises(RuntimeError, match="lost process"):
        run_execution(plan, store, deps)
    done = run_execution(plan, LocalFileStore(tmp_path / "run"), deps)
    assert isinstance(done, StageCompleted)
    actual = done.handoff.execution_summary
    assert actual.job_id == _events(store, EXECUTION_JOB_OBSERVED_EVENT)[-1]["job_id"]
    expected = 0.0 if duration_only else 89.877
    assert actual.timing and actual.timing.run_seconds == expected
    assert job_actuals(store.events())[-1].run_seconds == expected
    assert len(done.handoff.artifact_lines) == len(REFERENCE_FILES) + len(done.handoff.outputs)
    assert {line.action for line in done.handoff.artifact_lines} == {"created"}
    assert len(cloud.submitted_specs) == 2


@pytest.mark.parametrize("conflict", ["running", "time", "job_id"])
def test_contradictory_observation_cannot_replace_a_finished_job(
    tmp_path: Path, conflict: str
) -> None:
    from tests.support.interruptions import cut_after

    store, plan = _setup_approved_plan(tmp_path)
    storage = InMemoryObjectStore()
    cloud = _SimulatedCloud(storage, [])
    deps = _deps(storage, cloud)
    with cut_after(
        "file",
        EXECUTION_JOB_OBSERVED_EVENT,
        match=lambda event: event.payload["operation"] == "consume_prepared_reference",
    ):
        run_execution(plan, store, deps)
    final = _events(store, EXECUTION_JOB_OBSERVED_EVENT)[-1]
    assert final["status"] == "succeeded" and final["run_seconds"] == 89.877
    replacement = {
        "running": {
            "status": "running",
            "finished_at": None,
            "run_seconds": None,
            "exit_code": None,
        },
        "time": {"run_seconds": 0.0},
        "job_id": {"job_id": "other-provider-id"},
    }[conflict]
    store.append(EXECUTION_JOB_OBSERVED_EVENT, {**final, **replacement})
    cold = LocalFileStore(tmp_path / "run")
    with pytest.raises(ValueError, match="Job observation"):
        compute_run_actuals(cold.events())
    cloud.calls.clear()
    outcome = run_execution(plan, cold, deps)
    assert isinstance(outcome, StageStopped) and outcome.fault.invariant_id == "execution-receipts"
    assert not cloud.calls


def test_worker_scrubs_both_tool_logs_as_well_as_step_logs(tmp_path: Path) -> None:
    storage = InMemoryObjectStore()
    request = _gpu_request(storage, fastq=b"AAAA").validated_copy(update={"logfile": True})
    marker = "synthetic-private-credential"

    def record(argv: Sequence[str], cwd: Path, log: Path) -> int:
        log.write_text(marker)
        if "--logfile" in argv:
            Path(argv[argv.index("--logfile") + 1]).write_text(marker)
        _write(cwd, "sample.g.vcf.gz", b"GVCF")
        _write(cwd, "sample.g.vcf.gz.tbi", b"TBI")
        return 0

    receipt = execute_worker_request(
        request,
        storage=storage,
        scratch_dir=tmp_path,
        run_cmd=record,
        fetch=lambda source, path: None,
        image=PINNED_IMAGE,
        tool_versions=WORKER_TOOL_VERSIONS,
        secret_values=(marker,),
    )
    assert {"fq2bam_log", "haplotypecaller_log"} <= {r.role for r in receipt.outputs}
    assert all(marker.encode() not in data for data, _ in storage._objects.values())
