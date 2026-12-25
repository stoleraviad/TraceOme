"""Thin Nebius CLI 0.12.313 runner and shared configuration context."""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from pydantic import SecretStr

from traceome.adapters.policies import NEBIUS_CLI_POLICY, NebiusCliPolicy
from traceome.adapters.retry import call_with_retries
from traceome.domain.faults import ProviderCode, ProviderError
from traceome.observability import traced_span
from traceome.settings import Settings

CliExecutor = Callable[[Sequence[str], float], tuple[int, str, str]]
"""Callable executing ``(argv, timeout_seconds)`` and returning ``(rc, stdout, stderr)``."""

_TRANSIENT_STDERR_RE = re.compile(
    r"\b(?:unavailable|deadline exceeded|connection reset|http\s*503|http\s*504|status\s*503|status\s*504)\b",
    re.IGNORECASE,
)
_EXISTS_STDERR_RE = re.compile(r"\b(?:already[_\s]+exists)\b", re.IGNORECASE)
_NOT_FOUND_STDERR_RE = re.compile(r"(?:\bnot[_\s]+found\b|\bNotFound\b)", re.IGNORECASE)
_CAPACITY_STDERR_RE = re.compile(
    r"\b(?:no capacity|insufficient capacity|resource exhausted)\b",
    re.IGNORECASE,
)
_AUTH_STDERR_RE = re.compile(
    r"\b(?:unauthenticated|permission denied|token expired)\b",
    re.IGNORECASE,
)


S3_ADDRESSING_STYLE = "path"
"""The one S3 addressing style for boto3 and htslib (Nebius buckets are path-addressed)."""


@dataclass(frozen=True, slots=True)
class NebiusConfig:
    """Shared Nebius control-plane and S3 configuration derived from ``Settings``.

    ``s3_secret_access_key`` is always wrapped in ``SecretStr`` with ``repr=False``
    so it never appears in tracebacks, logs, or ``repr()`` output.
    """

    executable: str = "nebius"
    profile: str | None = None
    project_id: str | None = None
    subnet_id: str | None = None
    region: str = "eu-north1"
    s3_endpoint_url: str = "https://storage.eu-north1.nebius.cloud"
    s3_access_key_id: str | None = None
    s3_secret_access_key: SecretStr | str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.s3_secret_access_key, str):
            object.__setattr__(self, "s3_secret_access_key", SecretStr(self.s3_secret_access_key))

    def s3_secret_value(self) -> str | None:
        """Unwrap ``s3_secret_access_key`` strictly at the S3 client boundary."""
        if self.s3_secret_access_key is None:
            return None
        if isinstance(self.s3_secret_access_key, SecretStr):
            return self.s3_secret_access_key.get_secret_value()
        return self.s3_secret_access_key

    def htslib_s3_env(self) -> dict[str, str]:
        """The htslib S3 environment for bcftools, from the same endpoint, region, credentials and
        path style as ``create_nebius_s3_client`` (ADR 0007).

        Keys stay within the biotools adapter's ``ALLOWED_S3_ENV_KEYS``; the values are meant for
        the tool subprocess env only and must never be logged or recorded.
        """
        host = urlsplit(self.s3_endpoint_url).netloc or self.s3_endpoint_url
        env = {
            "HTS_S3_HOST": host,
            "HTS_S3_ADDRESS_STYLE": S3_ADDRESSING_STYLE,
            "AWS_DEFAULT_REGION": self.region,
        }
        secret = self.s3_secret_value()
        if self.s3_access_key_id and secret:
            env["AWS_ACCESS_KEY_ID"] = self.s3_access_key_id
            env["AWS_SECRET_ACCESS_KEY"] = secret
        return env

    @classmethod
    def from_settings(cls, settings: Settings) -> NebiusConfig:
        """Build a ``NebiusConfig`` from application ``Settings``."""
        return cls(
            executable=settings.nebius_cli_executable,
            profile=settings.nebius_profile,
            project_id=settings.nebius_project_id,
            subnet_id=settings.nebius_subnet_id,
            region=settings.nebius_region,
            s3_endpoint_url=settings.nebius_s3_endpoint_url,
            s3_access_key_id=settings.s3_access_key_id,
            s3_secret_access_key=settings.s3_secret_access_key,
        )


def _subprocess_executor(argv: Sequence[str], timeout_seconds: float) -> tuple[int, str, str]:
    completed = subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=timeout_seconds,
    )
    return completed.returncode, completed.stdout, completed.stderr


class NebiusCli:
    """Minimal, shell-free wrapper over the deterministic Nebius 0.12.313 CLI."""

    def __init__(
        self,
        config: NebiusConfig,
        *,
        executor: CliExecutor | None = None,
        policy: NebiusCliPolicy = NEBIUS_CLI_POLICY,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._executor = executor or _subprocess_executor
        self._policy = policy
        self._sleep = sleep

    @property
    def config(self) -> NebiusConfig:
        return self._config

    @property
    def policy(self) -> NebiusCliPolicy:
        return self._policy

    def global_args(self) -> tuple[str, ...]:
        """Return deterministic global CLI flags (no update checks, no spinners)."""
        args: list[str] = ["--no-check-update", "--no-progress"]
        if self._config.profile:
            args.extend(("--profile", self._config.profile))
        return tuple(args)

    def _run_text(
        self,
        subcommand: Sequence[str],
        *,
        timeout_seconds: float | None = None,
        retry_transient: bool = False,
    ) -> str:
        effective_timeout = (
            self._policy.default_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        argv = (self._config.executable, *subcommand, *self.global_args())

        def attempt_once(attempt: int) -> str:
            try:
                with traced_span("traceome.adapters.nebius.cli", attempt=attempt):
                    rc, stdout, stderr = self._executor(argv, effective_timeout)
            except subprocess.TimeoutExpired:
                raise ProviderError(
                    "transient",
                    "nebius_cli_timeout",
                    {
                        "command": " ".join(subcommand[:3]),
                        "timeout_seconds": effective_timeout,
                        "attempts": attempt,
                    },
                    source_down=True,
                ) from None
            except OSError as exc:
                raise ProviderError(
                    "rejected",
                    "nebius_cli_unavailable",
                    {"error_type": type(exc).__name__},
                ) from None
            if rc != 0:
                raise _classify_cli_failure(subcommand, rc, stderr, attempts=attempt)
            return stdout

        if not retry_transient:
            return attempt_once(1)
        return call_with_retries(
            attempt_once, policy=self._policy.read_failure_policy, sleep=self._sleep
        )

    def _parse_json(self, subcommand: Sequence[str], stdout: str) -> Any:
        try:
            return json.loads(stdout)
        except ValueError as exc:
            raise ProviderError(
                "semantic",
                "nebius_cli_invalid_json",
                {"command": " ".join(subcommand[:3])},
            ) from exc

    def read_text(
        self,
        subcommand: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> str:
        """Run an idempotent read subcommand with transient retries and return stdout text."""
        return self._run_text(subcommand, timeout_seconds=timeout_seconds, retry_transient=True)

    def read_json(
        self,
        subcommand: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> Any:
        """Run an idempotent read subcommand with ``--format json`` and transient retries."""
        stdout = self._run_text(
            (*subcommand, "--format", "json"),
            timeout_seconds=timeout_seconds,
            retry_transient=True,
        )
        return self._parse_json(subcommand, stdout)

    def mutate_json(
        self,
        subcommand: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> Any:
        """Run a mutating subcommand once with ``--format json`` (never retried; ADR 0017)."""
        stdout = self._run_text(
            (*subcommand, "--format", "json"),
            timeout_seconds=timeout_seconds,
            retry_transient=False,
        )
        return self._parse_json(subcommand, stdout)


def _classify_cli_failure(
    subcommand: Sequence[str],
    return_code: int,
    stderr: str,
    *,
    attempts: int = 1,
) -> ProviderError:
    cmd = " ".join(subcommand[:3])
    if _TRANSIENT_STDERR_RE.search(stderr):
        return ProviderError(
            "transient",
            "nebius_cli_transient_error",
            {"command": cmd, "return_code": return_code, "attempts": attempts},
            source_down=True,
        )
    if _EXISTS_STDERR_RE.search(stderr):
        return ProviderError(
            "rejected",
            ProviderCode.RESOURCE_ALREADY_EXISTS,
            {"command": cmd, "return_code": return_code},
        )
    if _NOT_FOUND_STDERR_RE.search(stderr):
        return ProviderError(
            "rejected",
            ProviderCode.RESOURCE_NOT_FOUND,
            {"command": cmd, "return_code": return_code},
        )
    if _CAPACITY_STDERR_RE.search(stderr):
        return ProviderError(
            "rejected",
            "no_capacity",
            {"command": cmd, "return_code": return_code},
        )
    if _AUTH_STDERR_RE.search(stderr):
        return ProviderError(
            "rejected",
            "nebius_auth_refused",
            {"command": cmd, "return_code": return_code},
        )
    return ProviderError(
        "rejected",
        "nebius_command_failed",
        {"command": cmd, "return_code": return_code},
    )
