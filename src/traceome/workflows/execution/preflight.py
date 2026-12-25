"""Contact-free approval/image/credential checks and SecretStash preflight for Stage 2."""

import hashlib
from functools import cache
from pathlib import Path

from traceome.domain.faults import Fault, ProviderError
from traceome.domain.handoffs import ApprovedExecutionPlan, StageStopped
from traceome.domain.ports import SecretSelectorCheck
from traceome.workflows.execution.models import WORKER_IMAGE_ENV, ExecutionDeps
from traceome.workflows.execution.verification import pinned_image
from traceome.workflows.milestones import RunMilestones


@cache
def local_worker_sha256() -> str:
    """Return the SHA-256 hex digest of the installed local ``worker.py`` source."""
    worker_path = Path(__file__).with_name("worker.py")
    return hashlib.sha256(worker_path.read_bytes()).hexdigest()


def preflight_stop(detail: str, invariant_id: str) -> StageStopped:
    return StageStopped(
        fault=Fault(
            stage="execution",
            step="preflight",
            fault_class="invariant",
            original_class="invariant",
            route="stop",
            detail=detail,
            invariant_id=invariant_id,
        )
    )


def verify_contact_free_preflight(
    plan: ApprovedExecutionPlan,
    milestones: RunMilestones,
    deps: ExecutionDeps,
) -> StageStopped | None:
    """Check approval, worker identity and credential bindings before contacting providers."""
    if plan.approval_receipt.decision.action != "approve":
        return preflight_stop(
            "ApprovedExecutionPlan does not carry an 'approve' ReviewReceipt", "ADR-0038"
        )
    if plan.approval_receipt.decision.basis_digest != plan.plan_digest:
        return preflight_stop(
            "ApprovedExecutionPlan approval_receipt basis_digest mismatches plan_digest",
            "ADR-0038",
        )
    if plan.approval_receipt not in milestones.reviews.receipts:
        return preflight_stop(
            "ApprovedExecutionPlan approval_receipt is not recorded in this Journey "
            "(refusing unrecorded/forged approval before cloud contact)",
            "ADR-0038",
        )
    if not deps.allow_unpinned_image and not pinned_image(deps.worker_image):
        return preflight_stop(
            f"worker_image {deps.worker_image!r} must be pinned to an immutable "
            "@sha256:<digest> reference (never mutable :latest)",
            "ADR-0029",
        )
    if (
        deps.expected_worker_sha256
        and deps.local_worker_sha256
        and deps.expected_worker_sha256 != deps.local_worker_sha256
    ):
        return preflight_stop(
            "configured TRACEOME_WORKER_SHA256 "
            f"({deps.expected_worker_sha256[:12]}…) disagrees with local worker.py "
            f"({deps.local_worker_sha256[:12]}…); rebuild and push the worker image "
            "or update TRACEOME_WORKER_SHA256 before launching Stage 2",
            "ADR-0029",
        )
    bound = {key for key, _ in deps.secret_env}
    missing = [key for key in deps.policy.required_worker_secret_env if key not in bound]
    plain_conflicts = sorted(
        key
        for key, _ in deps.env
        if key in deps.policy.required_worker_secret_env or key == WORKER_IMAGE_ENV
    )
    if missing or plain_conflicts:
        return preflight_stop(
            "worker S3 credentials must be bound as SecretStash selectors in secret_env "
            f"(missing: {missing}, passed as plain env / reserved: {plain_conflicts})",
            "C5",
        )
    return None


def verify_secret_selectors(deps: ExecutionDeps) -> tuple[SecretSelectorCheck, ...]:
    """Require active SecretStash selectors before submission."""
    checks: list[SecretSelectorCheck] = []
    problems: list[str] = []
    for env_key, selector in deps.secret_env:
        check = deps.secrets.resolve(selector)
        if check is None:
            problems.append(f"{env_key}={selector} (not found)")
        elif check.state != "ACTIVE":
            problems.append(f"{env_key}={selector} (state {check.state})")
        else:
            checks.append(check)
    if problems:
        raise ProviderError(
            "rejected",
            "secret_selector_unresolved",
            {"selectors": "; ".join(problems)},
        )
    return tuple(checks)
