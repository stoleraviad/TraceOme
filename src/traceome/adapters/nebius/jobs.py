"""Submit and observe Nebius jobs with stable request identities."""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping
from typing import Any

from traceome.adapters.nebius.cli import NebiusCli
from traceome.domain.faults import ProviderCode, ProviderError
from traceome.domain.ports import (
    JobObservation,
    JobSpec,
    compute_job_spec_digest,
)
from traceome.domain.vocab import JobStatus

SPEC_DIGEST_LABEL = "traceome-spec"
CONTAINER_FAILED_CODE = "ContainerFailed"
"""``status.state_details.code`` of a job whose container exited non-zero (seen 2026-12-02)."""

_STATE_MAP: Mapping[str, JobStatus] = {
    "STATE_UNSPECIFIED": "queued",
    "CREATED": "queued",
    "PENDING": "queued",
    "QUEUED": "queued",
    "PROVISIONING": "queued",
    "INITIALIZING": "queued",
    "IMAGE_PULLING": "queued",
    "PREPARING": "queued",
    "SCHEDULED": "queued",
    "STARTING": "queued",
    "RUNNING": "running",
    "CANCELLING": "running",
    "CANCELING": "running",
    "DELETING": "running",
    "STOPPING": "running",
    "COMPLETED": "succeeded",
    "SUCCEEDED": "succeeded",
    "FAILED": "failed",
    "ERROR": "failed",
    "CANCELLED": "cancelled",
    "CANCELED": "cancelled",
    "STOPPED": "cancelled",
}


def _name_filter(job_name: str) -> str:
    """Build exact case-sensitive Nebius 0.12.313 ``list --filter`` expression."""
    return f"metadata.name = {json.dumps(job_name)}"


def _normalize_status(raw_state: Any) -> JobStatus:
    if not isinstance(raw_state, str):
        return "unknown"
    return _STATE_MAP.get(raw_state.strip().upper(), "unknown")


def _timestamp(block: Mapping[str, Any], key: str) -> str | None:
    raw = block.get(key)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _extract_job_observation(
    payload: Mapping[str, Any],
    *,
    reused: bool = False,
    log_tail: str = "",
) -> JobObservation:
    metadata = payload.get("metadata", {}) if isinstance(payload.get("metadata"), Mapping) else {}
    status_block = payload.get("status", {}) if isinstance(payload.get("status"), Mapping) else {}
    job_id = str(metadata.get("id") or payload.get("resource_id") or "").strip()
    name = str(metadata.get("name") or "").strip()
    if not job_id or not name:
        raise ProviderError("semantic", "nebius_job_payload_missing_identity")
    raw_state = status_block.get("state") or status_block.get("phase") or payload.get("state")
    exit_code_raw = status_block.get("exit_code")
    exit_code = (
        exit_code_raw
        if isinstance(exit_code_raw, int) and not isinstance(exit_code_raw, bool)
        else None
    )
    details = status_block.get("state_details")
    details = details if isinstance(details, Mapping) else {}
    detail_raw = details.get("message")
    detail = str(detail_raw).strip() if isinstance(detail_raw, str) and detail_raw.strip() else None
    code_raw = details.get("code")
    state_code = code_raw.strip() if isinstance(code_raw, str) and code_raw.strip() else None
    status = _normalize_status(raw_state)
    return JobObservation(
        job_id=job_id,
        name=name,
        status=status,
        resource_count=1,
        reused=reused,
        exit_code=exit_code,
        log_tail=log_tail,
        detail=detail,
        state_code=state_code,
        failure_origin=(
            ("container" if state_code == CONTAINER_FAILED_CODE else "provider")
            if status == "failed"
            else None
        ),
        created_at=_timestamp(metadata, "created_at"),
        started_at=_timestamp(status_block, "started_at"),
        finished_at=_timestamp(status_block, "finished_at"),
    )


def _check_existing_spec_label(payload: Mapping[str, Any], spec: JobSpec) -> None:
    """Fail-closed H3 check: refuse reuse if ``traceome-spec`` is missing or differs."""
    metadata = payload.get("metadata", {})
    labels = metadata.get("labels") if isinstance(metadata, Mapping) else None
    recorded = labels.get(SPEC_DIGEST_LABEL) if isinstance(labels, Mapping) else None
    expected = compute_job_spec_digest(spec)
    if not isinstance(recorded, str) or not recorded or recorded != expected:
        raise ProviderError(
            "rejected",
            "job_spec_mismatch",
            {
                "name": spec.name,
                "expected": expected,
                "recorded": recorded if isinstance(recorded, str) else "<missing>",
            },
        )


def build_create_args(
    spec: JobSpec,
    *,
    project_id: str | None,
    subnet_id: str | None = None,
) -> tuple[str, ...]:
    """Compile a ``JobSpec`` into deterministic Nebius CLI 0.12.313 ``ai job create`` args."""
    args: list[str] = ["ai", "job", "create", "--name", spec.name, "--image", spec.image, "--async"]
    if project_id:
        args.extend(("--parent-id", project_id))
    if subnet_id:
        args.extend(("--subnet-id", subnet_id))
    if spec.gpu is not None:
        args.extend(("--gpu", spec.gpu))
    elif spec.cpu is not None:
        args.extend(("--cpu", spec.cpu))
    if spec.capacity == "preemptible":
        args.extend(("--preemptible", "--follows-spot-price"))
    else:
        args.append("--on-demand")
    args.extend(("--disk-size", spec.disk_size))
    if spec.shm_size is not None:
        args.extend(("--shm-size", spec.shm_size))
    if spec.timeout_seconds is not None:
        args.extend(("--timeout", f"{spec.timeout_seconds}s"))
    args.extend(("--restart-policy", "never"))
    if spec.args:
        args.extend(("--args", shlex.join(spec.args)))
    for key, value in spec.env:
        args.extend(("--env", f"{key}={value}"))
    for key, secret_selector in spec.secret_env:
        args.extend(("--env-secret", f"{key}={secret_selector}"))
    for local_path, container_path in spec.inject_files:
        args.extend(("--inject-file", f"{local_path}:{container_path}"))
    merged_labels = dict(spec.labels)
    merged_labels[SPEC_DIGEST_LABEL] = compute_job_spec_digest(spec)
    labels_arg = ",".join(f"{k}={v}" for k, v in merged_labels.items())
    args.extend(("--labels", labels_arg))
    for volume in spec.volumes:
        args.extend(("--volume", volume))
    if spec.dry_run:
        args.append("--dry-run")
    return tuple(args)


class NebiusJobRunner:
    """Implements ``ComputeJobPort`` using modernized Nebius CLI 0.12.313 commands."""

    def __init__(self, cli: NebiusCli) -> None:
        self._cli = cli

    def lookup(self, spec: JobSpec) -> JobObservation | None:
        """Only the provider's matching spec label can recover an interrupted submission."""
        existing = self._find_by_name(spec.name)
        if len(existing) == 1:
            _check_existing_spec_label(existing[0], spec)
            return _extract_job_observation(existing[0], reused=True)
        if len(existing) > 1:
            raise ProviderError(
                "exhausted",
                "job_name_not_unique",
                {"name": spec.name, "match_count": len(existing)},
            )
        return None

    def submit(self, spec: JobSpec) -> JobObservation:
        if prior := self.lookup(spec):
            return prior
        create_args = build_create_args(
            spec,
            project_id=self._cli.config.project_id,
            subnet_id=self._cli.config.subnet_id,
        )
        try:
            created = self._cli.mutate_json(
                create_args,
                timeout_seconds=self._cli.policy.create_timeout_seconds,
            )
        except ProviderError as exc:
            should_reconcile = (
                exc.fault_class in {"transient", "semantic"}
                or exc.code == ProviderCode.RESOURCE_ALREADY_EXISTS
            )
            if not should_reconcile:
                raise
            if prior := self.lookup(spec):
                return prior
            raise ProviderError(
                "exhausted",
                "job_create_ambiguous",
                {"name": spec.name, "reconciled_matches": 0},
            ) from None

        if not isinstance(created, Mapping):
            raise ProviderError("semantic", "nebius_job_create_invalid_payload")
        if spec.dry_run:
            return JobObservation(
                job_id=str(created.get("resource_id") or f"dry-run:{spec.name}"),
                name=spec.name,
                status="queued",
                resource_count=0,
                reused=False,
                detail="dry_run_validated",
            )
        if "resource_id" in created and "metadata" not in created:
            job_id = str(created["resource_id"]).strip()
            if not job_id:
                raise ProviderError("semantic", "nebius_job_operation_missing_resource_id")
            return JobObservation(
                job_id=job_id,
                name=spec.name,
                status="queued",
                resource_count=1,
                reused=False,
            )
        return _extract_job_observation(created, reused=False)

    def observe(self, job_id: str, *, log_tail_lines: int = 100) -> JobObservation:
        """Read current job status via ``ai job get`` and bounded tail via ``ai job logs``."""
        cleaned_id = job_id.strip()
        if not cleaned_id:
            raise ProviderError("rejected", "empty_job_id")
        payload = self._cli.read_json(("ai", "job", "get", "--id", cleaned_id))
        if not isinstance(payload, Mapping):
            raise ProviderError("semantic", "nebius_job_get_invalid_payload")
        log_tail = ""
        if log_tail_lines > 0:
            try:
                log_tail = self._cli.read_text(
                    (
                        "ai",
                        "job",
                        "logs",
                        cleaned_id,
                        "--timestamps",
                        "--tail",
                        str(log_tail_lines),
                    ),
                    timeout_seconds=self._cli.policy.logs_timeout_seconds,
                )
            except ProviderError:
                log_tail = ""
        return _extract_job_observation(payload, reused=False, log_tail=log_tail)

    def _find_by_name(self, name: str) -> list[Mapping[str, Any]]:
        matches: list[Mapping[str, Any]] = []
        for item in project_jobs(self._cli, name=name):
            meta = item.get("metadata", {})
            if isinstance(meta, Mapping) and meta.get("name") == name:
                matches.append(item)
        return matches


def project_jobs(cli: NebiusCli, *, name: str | None = None) -> tuple[Mapping[str, Any], ...]:
    args = ["ai", "job", "list"]
    if name is not None:
        args.extend(("--filter", _name_filter(name)))
    if cli.config.project_id:
        args.extend(("--parent-id", cli.config.project_id))
    payload = cli.read_json(args)
    if not isinstance(payload, Mapping):
        raise ProviderError("semantic", "nebius_job_list_invalid_payload")
    if any(payload.get(key) not in ("", None) for key in ("next_page_token", "nextPageToken")):
        raise ProviderError("semantic", "invalid_continuation", {"operation": "job_list"})
    items = payload.get("items", [])
    if not isinstance(items, list):
        raise ProviderError("semantic", "nebius_job_list_items_invalid")
    return tuple(item for item in items if isinstance(item, Mapping))
