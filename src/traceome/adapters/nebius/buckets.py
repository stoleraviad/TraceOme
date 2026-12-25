"""Nebius CLI bucket provisioning and lifecycle reconciliation (control-plane side of S3)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from traceome.adapters.nebius.cli import NebiusCli, NebiusConfig
from traceome.adapters.policies import S3Policy
from traceome.domain.faults import ProviderCode, ProviderError
from traceome.domain.ports import BucketReceipt

MPU_LIFECYCLE_RULE_ID = "traceome-abort-incomplete-mpu"
STAGED_INPUT_EXPIRY_RULE_ID = "traceome-expire-staged-inputs"


def ensure_bucket(
    name: str,
    *,
    cli: NebiusCli,
    config: NebiusConfig,
    policy: S3Policy,
    ensure_lifecycle: Callable[[str], None],
) -> BucketReceipt:
    """Look up ``name`` and reuse if active, or create once + ensure MPU lifecycle (ADR 0017)."""
    if not name.strip():
        raise ProviderError("rejected", "empty_bucket_name")
    existing = find_buckets(name, cli=cli, config=config)
    if len(existing) == 1:
        receipt = validate_bucket(name, existing[0], config=config, reused=True)
        ensure_lifecycle(name)
        return receipt
    if len(existing) > 1:
        raise ProviderError(
            "exhausted",
            "bucket_match_not_unique",
            {"name": name, "match_count": len(existing)},
        )

    args: list[str] = [
        "storage",
        "bucket",
        "create",
        "--name",
        name,
        "--default-storage-class",
        policy.default_storage_class,
    ]
    if config.project_id:
        args.extend(("--parent-id", config.project_id))
    try:
        payload = cli.mutate_json(args, timeout_seconds=cli.policy.create_timeout_seconds)
        receipt = validate_bucket(name, payload, config=config, reused=False)
    except ProviderError as exc:
        should_reconcile = (
            exc.fault_class in {"transient", "semantic"}
            or exc.code == ProviderCode.RESOURCE_ALREADY_EXISTS
        )
        if not should_reconcile:
            raise
        matches = find_buckets(name, cli=cli, config=config)
        if len(matches) == 1:
            reconciled = validate_bucket(name, matches[0], config=config, reused=True)
            ensure_lifecycle(name)
            return reconciled
        raise ProviderError(
            "exhausted",
            "bucket_create_ambiguous",
            {"name": name, "reconciled_matches": len(matches)},
        ) from None

    ensure_lifecycle(name)
    return receipt


def find_buckets(name: str, *, cli: NebiusCli, config: NebiusConfig) -> list[Mapping[str, Any]]:
    args: list[str] = ["storage", "bucket", "list", "--all"]
    if config.project_id:
        args.extend(("--parent-id", config.project_id))
    payload = cli.read_json(args)
    items = payload.get("items", []) if isinstance(payload, Mapping) else []
    if not isinstance(items, list):
        raise ProviderError("semantic", "bucket_lookup_invalid")
    return [
        item
        for item in items
        if isinstance(item, Mapping)
        and isinstance(item.get("metadata"), Mapping)
        and item["metadata"].get("name") == name
    ]


def validate_bucket(
    name: str,
    payload: Any,
    *,
    config: NebiusConfig,
    reused: bool,
) -> BucketReceipt:
    if not isinstance(payload, Mapping):
        raise ProviderError("rejected", "bucket_identity_mismatch")
    meta = payload.get("metadata")
    status = payload.get("status")
    if not isinstance(meta, Mapping) or not isinstance(status, Mapping):
        raise ProviderError("rejected", "bucket_identity_mismatch")
    if status.get("state") != "ACTIVE":
        raise ProviderError("rejected", "bucket_not_active")
    bucket_id = str(meta.get("id") or "").strip()
    region = str(status.get("region") or config.region).strip()
    if meta.get("name") != name or not bucket_id:
        raise ProviderError("rejected", "bucket_identity_mismatch")
    if config.project_id and meta.get("parent_id") != config.project_id:
        raise ProviderError("rejected", "bucket_project_mismatch")
    return BucketReceipt(
        name=name,
        provider_id=bucket_id,
        region=region,
        resource_count=1,
        reused=reused,
    )


def desired_lifecycle_rules(policy: S3Policy) -> list[dict[str, Any]]:
    return [
        {
            "ID": MPU_LIFECYCLE_RULE_ID,
            "Status": "Enabled",
            "Filter": {"Prefix": ""},
            "AbortIncompleteMultipartUpload": {
                "DaysAfterInitiation": policy.incomplete_mpu_lifecycle_days
            },
        },
        {
            "ID": STAGED_INPUT_EXPIRY_RULE_ID,
            "Status": "Enabled",
            "Filter": {"Prefix": policy.staged_input_prefix},
            "Expiration": {"Days": policy.staged_input_expiry_days},
        },
    ]
