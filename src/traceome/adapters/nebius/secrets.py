"""Resolve approved Nebius SecretStash selectors without recording secret values."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from traceome.adapters.nebius.cli import NebiusCli
from traceome.domain.faults import ProviderCode, ProviderError
from traceome.domain.ports import SecretSelectorCheck


def _nested(payload: Any, *keys: str) -> Any:
    value = payload
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


class NebiusSecretStash:
    """Implements ``SecretSelectorPort`` over Nebius CLI 0.12.313 ``mysterybox`` metadata reads."""

    def __init__(self, cli: NebiusCli) -> None:
        self._cli = cli

    def resolve(self, selector: str) -> SecretSelectorCheck | None:
        """Resolve one selector to an ACTIVE-or-not secret/version identity, or ``None``."""
        cleaned = selector.strip()
        if not cleaned:
            raise ProviderError("rejected", "empty_secret_selector")
        secret_part, at, version_part = cleaned.partition("@")
        if at:
            secret = self._get(("mysterybox", "secret", "get", "--id", secret_part))
            version = self._get(("mysterybox", "secret-version", "get", "--id", version_part))
            if secret is None or version is None:
                return None
            if _nested(version, "metadata", "parent_id") != _nested(secret, "metadata", "id"):
                return None
            return self._check(cleaned, secret, version_id=version_part, version=version)

        secret = self._get(("mysterybox", "secret", "get", "--id", cleaned))
        if secret is None and self._cli.config.project_id:
            secret = self._get(
                (
                    "mysterybox",
                    "secret",
                    "get-by-name",
                    "--name",
                    cleaned,
                    "--parent-id",
                    self._cli.config.project_id,
                )
            )
        if secret is not None:
            primary = _nested(secret, "spec", "primary_version_id")
            return self._check(
                cleaned, secret, version_id=primary if isinstance(primary, str) else None
            )

        version = self._get(("mysterybox", "secret-version", "get", "--id", cleaned))
        parent = _nested(version, "metadata", "parent_id")
        if version is None or not isinstance(parent, str):
            return None
        parent_secret = self._get(("mysterybox", "secret", "get", "--id", parent))
        if parent_secret is None:
            return None
        return self._check(cleaned, parent_secret, version_id=cleaned, version=version)

    def _get(self, subcommand: tuple[str, ...]) -> Mapping[str, Any] | None:
        try:
            payload = self._cli.read_json(subcommand)
        except ProviderError as exc:
            if exc.code == ProviderCode.RESOURCE_NOT_FOUND:
                return None
            raise
        if not isinstance(payload, Mapping):
            raise ProviderError("semantic", "nebius_secret_payload_invalid")
        return payload

    @staticmethod
    def _check(
        selector: str,
        secret: Mapping[str, Any],
        *,
        version_id: str | None,
        version: Mapping[str, Any] | None = None,
    ) -> SecretSelectorCheck:
        """Report the secret's state, or a pinned version's non-ACTIVE state when it has one.

        A pinned version can be ``DESTROYED``/``SCHEDULED_FOR_DESTRUCTION`` while its parent
        secret stays ``ACTIVE`` (a newer version is primary); preflight must still refuse it.
        """
        secret_id = _nested(secret, "metadata", "id")
        raw_state = _nested(secret, "status", "state")
        if not isinstance(secret_id, str) or not secret_id:
            raise ProviderError("semantic", "nebius_secret_payload_missing_identity")
        state = raw_state if isinstance(raw_state, str) and raw_state else "UNKNOWN"
        version_state = _nested(version, "status", "state") if version is not None else None
        if state == "ACTIVE" and isinstance(version_state, str) and version_state:
            state = version_state
        return SecretSelectorCheck(
            selector=selector,
            secret_id=secret_id,
            version_id=version_id,
            state=state,
        )
