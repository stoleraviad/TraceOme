"""Run an approved execution plan and reconcile recorded worker attempts on restart."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from pydantic import JsonValue

from traceome.domain.contracts import (
    ArtifactProof,
    canonical_json,
)
from traceome.domain.events import JourneyEvent
from traceome.domain.execution import (
    EXECUTION_JOB_OBSERVED_EVENT,
    EXECUTION_JOB_REQUESTED_EVENT,
    EXECUTION_JOB_SUBMITTED_EVENT,
    OPTIONAL_OUTPUTS,
    ExecutionJobObservedPayload,
    ExecutionJobRequestedPayload,
    ExecutionJobSubmittedPayload,
    ExecutionSummary,
    Stage2ReusePointer,
    WorkerOperation,
)
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import (
    ApprovedExecutionPlan,
    StageCompleted,
    StageOutcome,
    StagePausedForReview,
    StageStopped,
    VerifiedExecutionOutputs,
)
from traceome.domain.index_source import ReusePreparedS3Index
from traceome.domain.ports import (
    JobObservation,
    JobSpec,
    JourneyStore,
    compute_job_spec_digest,
)
from traceome.domain.provenance import ArtifactLineRecord, crc_check
from traceome.domain.vocab import JOB_FAILURE_LABELS, ArtifactAction
from traceome.observability import traced_span
from traceome.workflows.coordinator import ExecutionStageRunner
from traceome.workflows.execution.models import (
    PREPARED_REF_ROLE_PREFIX,
    WORKER_IMAGE_ENV,
    WORKER_TOOL_VERSIONS,
    ExecutionDeps,
    WorkerDownloadSpec,
    WorkerObjectSpec,
    WorkerReceipt,
    WorkerRequest,
)
from traceome.workflows.execution.monitoring import (
    EXECUTION_FAULT_OPTIONS,
    job_failure,
    job_timing,
    open_job_review,
    poll_until_terminal,
    retry_suffix,
    route_provider_error,
)
from traceome.workflows.execution.preflight import (
    preflight_stop,
    verify_contact_free_preflight,
    verify_secret_selectors,
)
from traceome.workflows.execution.staging import check_inputs, stage_inputs
from traceome.workflows.execution.verification import (
    prepared_reference_prefix,
    publish_prepared_reference,
    publish_reuse_pointer,
    slug,
    verify_attempt_receipt,
    verify_prepared_reference_receipt,
    verify_reuse_receipt,
)
from traceome.workflows.execution_receipts import (
    TERMINAL_JOB_STATUSES,
    ExecutionPreflight,
    ExecutionStep,
    FastqInputsStaged,
    JobHistory,
    PreparedReferenceReused,
    SelectorReceipt,
    recorded_steps,
)
from traceome.workflows.milestones import (
    EXECUTION_OUTPUTS_VERIFIED_EVENT,
    RunMilestones,
    project_milestones,
)
from traceome.workflows.selection import published_selection

__all__ = [
    "EXECUTION_FAULT_OPTIONS",
    "STAGE_INPUTS_STEP",
    "make_execution_runner",
    "run_execution",
]

STAGE_INPUTS_STEP = "stage_fastq_inputs"
"""Review ``subject.operation`` for upload-branch faults (keeps CPU/GPU retry suffixes stable)."""


def _output_stem(
    plan: ApprovedExecutionPlan,
    milestones: RunMilestones,
) -> str:
    """Name the outputs of this sample and run."""
    req = milestones.run_request
    if req is None:
        raise ProviderError("semantic", "run_request_missing", {"run_id": plan.run_id})
    sample_slug = slug(req.sample_id, max_len=32)
    run8 = plan.run_id.replace("-", "")[:8]
    date_part = req.requested_at[:10].replace("-", "")
    return f"{sample_slug}_{run8}_{date_part}"


def _download_filename_from_url(url: str, *, fallback_stem: str) -> str:
    """Keep the original file extension, including compressed reference formats."""
    path = urlsplit(url).path.rstrip("/")
    name = PurePosixPath(path).name if path else ""
    if name and "." in name and "/" not in name and "\\" not in name:
        return name
    return f"{fallback_stem}.fna.gz"


def _receipt_line(item: WorkerObjectSpec, action: ArtifactAction) -> ArtifactLineRecord:
    """A receipt-listed object: reused on the strength of its verified receipt (ADR 0002), or
    created by the worker and checked by the S3 transfer edge on upload."""
    return ArtifactLineRecord(
        location=item.location,
        action=action,
        check="receipt_trusted" if action == "reused" else crc_check(item.crc32c),
        actor="host" if action == "reused" else "worker",
        byte_count=item.byte_count,
        crc32c=item.crc32c,
        sha256=item.sha256,
    )


def _put_request(deps: ExecutionDeps, key: str, request: WorkerRequest) -> str:
    deps.storage.put_bytes(
        deps.bucket,
        key,
        canonical_json(request.model_dump(mode="json")).encode("utf-8"),
        content_type="application/json",
    )
    return request.digest


@dataclass(frozen=True, slots=True)
class _Attempt:
    """Bind a job name to its exact worker request, control files and output location."""

    name: str
    operation: WorkerOperation
    prefix: str
    controls: str

    @property
    def request_key(self) -> str:
        return f"{self.controls}/request.json"

    @property
    def failure_key(self) -> str:
        return f"{self.controls}/failure.json"

    @property
    def receipt_key(self) -> str:
        return f"{self.prefix}/receipt.json"

    def request(self, plan: ApprovedExecutionPlan, bucket: str) -> WorkerRequest:
        return WorkerRequest(
            operation=self.operation,
            run_id=plan.run_id,
            plan_id=plan.plan_id,
            reference_genome=plan.reference_genome,
            bucket=bucket,
            output_prefix=self.prefix,
            receipt_key=self.receipt_key,
            failure_receipt_key=self.failure_key,
            log_prefix=f"{self.controls}/logs",
        )

    def verify(
        self, deps: ExecutionDeps, plan: ApprovedExecutionPlan, jobs: JobHistory
    ) -> tuple[WorkerReceipt, tuple[ArtifactProof, ...]] | None:
        """A prepared reference comes from its own receipt. A new job needs this plan's request."""
        if jobs.needs_status(self.name):
            return None
        consuming = self.operation == "consume_prepared_reference"
        index = plan.reference_selection.index_source
        prepared = index if not consuming and isinstance(index, ReusePreparedS3Index) else None
        if prepared is not None:
            return verify_prepared_reference_receipt(
                deps,
                bucket=prepared.bucket,
                prefix=self.prefix,
                reference_genome=plan.reference_genome,
                operation=self.operation,
            )
        return verify_attempt_receipt(
            deps,
            bucket=deps.bucket,
            receipt_key=self.receipt_key,
            prefix=self.prefix,
            reference_genome=plan.reference_genome,
            operation=self.operation,
            run_id=plan.run_id,
            plan_id=plan.plan_id,
            request_key=self.request_key,
            request_digest=jobs.request_digest(self.name),
            reuse_key=plan.stage2_reuse_key if consuming else None,
        )


class _Execution:
    """One approval, its job history and the next parent for a durable execution receipt."""

    def __init__(
        self,
        plan: ApprovedExecutionPlan,
        journey: JourneyStore,
        deps: ExecutionDeps,
        events: Sequence[JourneyEvent],
        state: RunMilestones,
    ) -> None:
        self.plan, self.deps, self.state = plan, deps, state
        self.operation = "preflight"
        self.step = "cloud_execution"
        self._steps = recorded_steps(events)
        self.jobs = JobHistory(events)
        self.journey = journey
        self.parents: tuple[str, ...] = (events[-1].event_id,) if events else ()

    @contextmanager
    def _phase(self, *, operation: str | None = None, step: str | None = None) -> Iterator[None]:
        prev_operation, prev_step = self.operation, self.step
        if operation is not None:
            self.operation = operation
        if step is not None:
            self.step = step
        try:
            yield
        except ProviderError:
            raise
        else:
            self.operation, self.step = prev_operation, prev_step

    def append(self, event_type: str, payload: Mapping[str, JsonValue]) -> None:
        event = self.journey.append(event_type, payload, parent_ids=self.parents)
        self.parents = (event.event_id,)

    def append_once(self, step: ExecutionStep) -> None:
        """Keep the first transfer receipt when a retry reuses the same objects."""
        for prior in self._steps:
            if prior == step:
                return
            if (
                isinstance(step, FastqInputsStaged)
                and isinstance(prior, FastqInputsStaged)
                and prior.receipt_key == step.receipt_key
            ):
                if prior.objects != step.objects or prior.sources != step.sources:
                    raise ProviderError("semantic", "staged_input_receipt_changed")
                return
        self.append(step.event_type, step.model_dump(mode="json"))
        self._steps.append(step)

    def _submit(self, attempt: _Attempt, request_digest: str) -> JobObservation:
        """Resolve the same approved worker on dispatch, acknowledgement loss and resume."""
        plan, deps = self.plan, self.deps
        params = plan.parameters
        operation = attempt.operation
        gpu = operation == "consume_prepared_reference"
        spec = JobSpec(
            name=attempt.name,
            image=deps.worker_image,
            disk_size=f"{params.h100_disk_gib if gpu else params.cpu_disk_gib}Gi",
            gpu=params.gpu_hardware if gpu else None,
            cpu=None if gpu else params.cpu_hardware,
            capacity=params.gpu_capacity if gpu else "on_demand",
            shm_size="16Gi" if gpu else None,
            timeout_seconds=params.gpu_timeout_seconds if gpu else params.cpu_timeout_seconds,
            args=(f"s3://{deps.bucket}/{attempt.request_key}",),
            env=(*deps.env, (WORKER_IMAGE_ENV, deps.worker_image)),
            secret_env=deps.secret_env,
            labels=(
                ("run-id", plan.run_id),
                ("stage", "execution"),
                ("operation", operation.replace("_", "-")),
            ),
        )
        request = ExecutionJobRequestedPayload(
            operation=operation,
            job_name=spec.name,
            request_digest=request_digest,
            spec_digest=compute_job_spec_digest(spec),
        )
        prior = self.jobs.by_name.get(spec.name)
        if prior:
            if not prior.matches(request):
                raise ProviderError("semantic", "recorded_job_request_mismatch")
            current = deps.compute.observe(prior.job_id, log_tail_lines=deps.policy.log_tail_lines)
            if (current.job_id, current.name) != (prior.job_id, prior.job_name):
                raise ProviderError("semantic", "job_observation_mismatch")
            return current
        if pending := self.jobs.pending.get(spec.name):
            if pending != request:
                raise ProviderError("semantic", "recorded_job_request_mismatch")
            submitted = deps.compute.lookup(spec)
            if submitted is None:
                raise ProviderError("exhausted", "job_submission_unconfirmed", {"name": spec.name})
        else:
            self.append(EXECUTION_JOB_REQUESTED_EVENT, request.model_dump(mode="json"))
            submitted = deps.compute.submit(spec)
        if submitted.name != spec.name:
            raise ProviderError("semantic", "job_submission_mismatch")
        job = ExecutionJobSubmittedPayload(
            request_digest=request_digest,
            spec_digest=request.spec_digest,
            timing=job_timing(submitted),
            operation=operation,
            job_id=submitted.job_id,
            job_name=submitted.name,
            status=submitted.status,
            reused=submitted.reused,
            disk_size=spec.disk_size,
            timeout_seconds=spec.timeout_seconds,
            capacity=spec.capacity,
            image=spec.image,
            secret_selectors=dict(spec.secret_env),
        )
        try:
            self.jobs.record_submission(job)
        except ValueError as exc:
            raise ProviderError("semantic", "job_submission_mismatch") from exc
        self.append(EXECUTION_JOB_SUBMITTED_EVENT, job.model_dump(mode="json"))
        return submitted

    def _finish_job(
        self, attempt: _Attempt, submitted: JobObservation
    ) -> JobObservation | StagePausedForReview:
        """Record a confirmed outcome or open the review for that exact submission."""
        deps = self.deps
        job = self.jobs.by_name[submitted.name]
        operation = job.operation
        with traced_span("traceome.execution.job", **{"job.operation": operation}) as span:
            obs = poll_until_terminal(
                deps, submitted, operation=operation, job_timeout_seconds=job.timeout_seconds
            )
            failure = job_failure(deps, obs, capacity=job.capacity, failure_key=attempt.failure_key)
            span.set(**{"job.status": obs.status})
            if failure is not None:
                span.set(**{"job.failure_reason": failure.reason})
                span.set_error(JOB_FAILURE_LABELS[failure.reason])
        if obs.status != submitted.status or obs.status in TERMINAL_JOB_STATUSES:
            recorded = ExecutionJobObservedPayload(
                operation=operation,
                job_id=obs.job_id,
                job_name=obs.name,
                status=obs.status,
                exit_code=obs.exit_code,
                state_code=obs.state_code,
                detail=obs.detail,
                failure_reason=failure.reason if failure else None,
                worker_failure=failure.worker if failure else None,
                **job_timing(obs).model_dump(),
            )
            try:
                self.jobs.record_observation(recorded)
            except ValueError as exc:
                raise ProviderError("semantic", "job_observation_mismatch") from exc
            self.append(EXECUTION_JOB_OBSERVED_EVENT, recorded.model_dump(mode="json"))
        if obs.status != "succeeded":
            return open_job_review(
                self.journey, obs=obs, operation=operation, parent_ids=self.parents, failure=failure
            )
        return obs

    def reuse(self, source: Stage2ReusePointer) -> StageCompleted[VerifiedExecutionOutputs]:
        """Verify the approved origin without preparing a destination bucket or starting workers."""
        plan, deps = self.plan, self.deps
        with self._phase(operation="consume_prepared_reference"):
            verified = verify_reuse_receipt(
                deps,
                source=source,
                reference_genome=plan.reference_genome,
                reuse_key=plan.stage2_reuse_key,
            )
            if verified is None:
                raise ProviderError(
                    "semantic",
                    "stage2_reuse_receipt_missing",
                    {"run_id": source.run_id, "receipt_key": source.receipt_key},
                )
            return self._record(source, verified)

    def _reference_request(self, cpu: _Attempt) -> str:
        if digest := self.jobs.request_digest(cpu.name):
            return digest
        plan, deps = self.plan, self.deps
        reference = plan.reference_selection
        galaxy = reference.galaxy
        downloads: tuple[WorkerDownloadSpec, ...] = ()
        if galaxy:
            downloads = tuple(
                WorkerDownloadSpec(
                    filename=file.url.rsplit("/", 1)[-1],
                    urls=(file.url,),
                    expected_byte_count=file.byte_count,
                    expected_md5=file.md5,
                )
                for file in galaxy.files
            )
        elif reference.companion_fasta_url:
            downloads = (
                WorkerDownloadSpec(
                    filename=_download_filename_from_url(
                        reference.companion_fasta_url,
                        fallback_stem=slug(
                            plan.reference_genome, max_len=deps.policy.job_slug_max_len
                        ),
                    ),
                    urls=(reference.companion_fasta_url,),
                    expected_md5=reference.companion_md5,
                ),
            )
        return _put_request(
            deps,
            cpu.request_key,
            cpu.request(plan, deps.bucket).validated_copy(update={"downloads": downloads}),
        )

    def _prepare(
        self,
        cpu: _Attempt,
        gpu: _Attempt,
        base: str,
        prepared: ReusePreparedS3Index | None,
    ) -> tuple[str, tuple[WorkerObjectSpec, ...]] | StagePausedForReview:
        """Start reference work after input checks and join both branches before recording a GPU request."""
        plan, deps = self.plan, self.deps
        prepared_now: tuple[WorkerObjectSpec, ...] = ()
        with self._phase(operation=STAGE_INPUTS_STEP):
            checked = check_inputs(plan, deps)
        with self._phase(operation=cpu.operation):
            verified_ref = cpu.verify(deps, plan, self.jobs)
            if prepared and (not verified_ref or verified_ref[0].digest != prepared.receipt_digest):
                raise ProviderError("semantic", "prepared_reference_receipt_changed")
            cpu_submitted: JobObservation | None = None
            if verified_ref is not None and cpu.name in self.jobs.by_name and not prepared:
                self.jobs.completed_job(cpu.name)
                prepared_now = verified_ref[0].outputs
            elif verified_ref is not None:
                self.append_once(
                    PreparedReferenceReused(
                        reference_genome=plan.reference_genome,
                        receipt_key=cpu.receipt_key,
                        object_count=len(verified_ref[0].outputs),
                        artifact_lines=tuple(
                            _receipt_line(item, "reused") for item in verified_ref[0].outputs
                        ),
                    )
                )
            else:
                cpu_submitted = self._submit(cpu, self._reference_request(cpu))

        with self._phase(operation=STAGE_INPUTS_STEP):
            inputs, transfer = stage_inputs(plan, deps, checked)
            self.append_once(transfer)

        with self._phase(operation=cpu.operation):
            if cpu_submitted is not None:
                cpu_obs = self._finish_job(cpu, cpu_submitted)
                if isinstance(cpu_obs, StagePausedForReview):
                    return cpu_obs
                verified_ref = cpu.verify(deps, plan, self.jobs)
                if verified_ref is None:
                    raise ProviderError("semantic", "prepared_reference_receipt_missing")
                prepared_now = verified_ref[0].outputs
            assert verified_ref is not None
            ref_receipt, _ = verified_ref
            if not prepared:
                publish_prepared_reference(
                    deps, base, cpu.prefix, ref_receipt, plan.reference_selection.galaxy
                )

        with self._phase(operation=gpu.operation):
            reference_files = tuple(
                item
                for item in ref_receipt.outputs
                if item.role.startswith(PREPARED_REF_ROLE_PREFIX)
            )
            gpu_request = gpu.request(plan, deps.bucket).validated_copy(
                update={
                    "output_stem": _output_stem(plan, self.state),
                    "inputs": (*reference_files, *inputs),
                    "prepared_reference_prefix": cpu.prefix,
                    "reuse_key": plan.stage2_reuse_key,
                    **plan.parameters.model_dump(include=set(OPTIONAL_OUTPUTS)),
                }
            )
            return _put_request(deps, gpu.request_key, gpu_request), prepared_now

    def compute(self) -> StageCompleted[VerifiedExecutionOutputs] | StagePausedForReview:
        """Recover the worker receipt or its original request before scheduling new work."""
        plan, deps, milestones = self.plan, self.deps, self.state
        reference = plan.reference_selection
        with self._phase(step="secret_preflight"):
            checks = verify_secret_selectors(deps)
            self.append_once(
                ExecutionPreflight(
                    worker_image=deps.worker_image,
                    tool_versions=WORKER_TOOL_VERSIONS,
                    secret_selectors=tuple(
                        SelectorReceipt(env=env_key, **check.model_dump())
                        for (env_key, _), check in zip(deps.secret_env, checks, strict=True)
                    ),
                )
            )
        deps.storage.ensure_bucket(deps.bucket)

        ref_slug = slug(plan.reference_genome, max_len=deps.policy.job_slug_max_len)
        plan_short = plan.plan_digest[:12]
        prepared = (
            reference.index_source
            if isinstance(reference.index_source, ReusePreparedS3Index)
            else None
        )
        galaxy = reference.galaxy
        base = prepared_reference_prefix(
            reference_genome=plan.reference_genome,
            source_url=reference.companion_fasta_url,
            companion_md5=reference.companion_md5,
            worker_image=deps.worker_image,
            slug_max_len=deps.policy.job_slug_max_len,
        )
        cpu_op: WorkerOperation = "pull_reference" if galaxy else "prepare_reference"
        cpu_id = plan_short + retry_suffix(milestones.reviews, operation=cpu_op)
        gpu_id = plan_short + retry_suffix(
            milestones.reviews, operation="consume_prepared_reference"
        )
        ref_prefix = prepared.prefix if prepared else f"{base}/runs/{plan.run_id}/{cpu_id}"
        run_prefix = f"runs/{plan.run_id}/{gpu_id}"
        cpu = _Attempt(
            f"traceome-cpu-{ref_slug}-{cpu_id}",
            cpu_op,
            ref_prefix,
            f"{ref_prefix}/attempts/{cpu_id}",
        )
        gpu = _Attempt(
            f"traceome-gpu-{ref_slug}-{gpu_id}",
            "consume_prepared_reference",
            run_prefix,
            run_prefix,
        )
        with self._phase(operation=gpu.operation):
            verified = gpu.verify(deps, plan, self.jobs)
            created: tuple[WorkerObjectSpec, ...] = ()
            if verified is None:
                digest = self.jobs.request_digest(gpu.name)
                if digest is None:
                    ready = self._prepare(cpu, gpu, base, prepared)
                    if isinstance(ready, StagePausedForReview):
                        return ready
                    digest, created = ready
                submitted = self._submit(gpu, digest)
                outcome = self._finish_job(gpu, submitted)
                if isinstance(outcome, StagePausedForReview):
                    return outcome
                verified = gpu.verify(deps, plan, self.jobs)
                if not verified:
                    raise ProviderError("semantic", "parabricks_output_receipt_missing")

        if not prepared and not created and cpu.name in self.jobs.by_name:
            with self._phase(operation=cpu.operation):
                self.jobs.completed_job(cpu.name)
                prior = cpu.verify(deps, plan, self.jobs)
                if not prior:
                    raise ProviderError("semantic", "prepared_reference_receipt_missing")
                created = prior[0].outputs
        with self._phase(operation=gpu.operation):
            return self._record(gpu, verified, created=created)

    def _record(
        self,
        origin: Stage2ReusePointer | _Attempt,
        verified: tuple[WorkerReceipt, tuple[ArtifactProof, ...]],
        *,
        created: tuple[WorkerObjectSpec, ...] = (),
    ) -> StageCompleted[VerifiedExecutionOutputs]:
        """Use the recorded provider timing for both first delivery and recovery."""
        plan, deps = self.plan, self.deps
        params = plan.parameters
        gpu_receipt, output_proofs = verified
        source = origin if isinstance(origin, Stage2ReusePointer) else None
        worker_job = self.jobs.completed_job(origin.name) if isinstance(origin, _Attempt) else None
        outputs = VerifiedExecutionOutputs(
            run_id=plan.run_id,
            plan_id=plan.plan_id,
            plan_digest=plan.plan_digest,
            reference_genome=plan.reference_genome,
            run_assembly=plan.run_assembly,
            outputs=output_proofs,
            execution_summary=ExecutionSummary(
                bucket=source.bucket if source else deps.bucket,
                receipt_key=origin.receipt_key,
                reused_from_run_id=source.run_id if source else None,
                bioneb_origin=f"{source.output_prefix.split('/')[0]} (sample {source.bioneb.sample})"
                if source and source.bioneb
                else None,
                job_id=worker_job.job_id if worker_job else "reused",
                gpu_hardware=params.gpu_hardware,
                gpu_timeout_seconds=params.gpu_timeout_seconds,
                h100_disk_gib=params.h100_disk_gib,
                bam_download=params.bam_download,
                elapsed_seconds=gpu_receipt.elapsed_seconds,
                output_roles=tuple(item.role for item in gpu_receipt.outputs),
                image=gpu_receipt.image,
                tool_versions=gpu_receipt.tool_versions,
                logs=tuple(item.pointer() for item in gpu_receipt.logs),
                timing=worker_job.timing if worker_job else None,
            ),
            supersedes_event_id=self.state.verified_outputs_event_id,
            artifact_lines=(
                *(_receipt_line(item, "created") for item in created),
                *(
                    _receipt_line(item, "created" if worker_job is not None else "reused")
                    for item in gpu_receipt.outputs
                ),
            ),
        )
        if isinstance(origin, _Attempt):
            publish_reuse_pointer(
                deps,
                plan,
                receipt=gpu_receipt,
                receipt_key=origin.receipt_key,
                output_prefix=origin.prefix,
            )
        self.append(EXECUTION_OUTPUTS_VERIFIED_EVENT, outputs.model_dump(mode="json"))
        return StageCompleted(handoff=outputs)


def run_execution(
    plan: ApprovedExecutionPlan,
    journey: JourneyStore,
    deps: ExecutionDeps,
) -> StageOutcome[VerifiedExecutionOutputs]:
    """Authorize the exact plan before reopening prior outputs or running its workers."""
    events = journey.events()
    milestones = project_milestones(events)
    if stop := milestones.stop:
        return StageStopped(fault=stop)

    preflight = verify_contact_free_preflight(plan, milestones, deps)
    if isinstance(preflight, StageStopped):
        return preflight
    if plan != milestones.approved_plan:
        return preflight_stop("Execution received a different plan", "ADR-0038")
    try:
        published_selection(events, milestones)
    except ValueError as exc:
        return preflight_stop(str(exc), "ADR-0038")

    if milestones.verified_outputs and milestones.verified_outputs.plan_id == plan.plan_id:
        return StageCompleted(handoff=milestones.verified_outputs)
    pending_exec = milestones.reviews.pending_for_stage("execution")
    if pending_exec:
        return StagePausedForReview(review_request=pending_exec[0].request)

    try:
        execution = _Execution(plan, journey, deps, events, milestones)
    except ValueError:
        return preflight_stop("Invalid execution step receipt", "execution-receipts")

    try:
        if plan.reuse_source:
            return execution.reuse(plan.reuse_source)
        return execution.compute()
    except ProviderError as exc:
        return route_provider_error(
            journey,
            step=execution.step,
            operation=execution.operation,
            exc=exc,
            parent_ids=execution.parents,
        )


def make_execution_runner(deps: ExecutionDeps) -> ExecutionStageRunner:
    """Bind ``deps`` into a narrow synchronous ``ExecutionStageRunner`` for ``Coordinator``."""

    def _runner(
        plan: ApprovedExecutionPlan,
        journey: JourneyStore,
    ) -> StageOutcome[VerifiedExecutionOutputs]:
        return run_execution(plan, journey, deps)

    return _runner
