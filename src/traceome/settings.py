"""12-factor application settings for TraceOme."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SecretsSettingsSource,
    SettingsConfigDict,
)

from traceome.domain.contracts import BucketName

DBOS_LOCK_NAME = "traceome-dbos.sqlite.lock"


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_prefix="TRACEOME_",
        frozen=True,
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    env: Literal["development", "staging", "production", "test"] = "development"
    data_dir: Path = Field(default=Path(".traceome"))
    store_backend: Literal["sqlite", "file"] = "sqlite"
    """Persistence backend for ``RunService`` (``sqlite`` WAL DB default; ``file`` JSONL)."""
    db_filename: str = "traceome.db"
    """SQLite database filename inside ``data_dir`` when ``store_backend == 'sqlite'``."""
    executor_backend: Literal["dbos", "in_process"] = "dbos"
    """Durable background execution backend for the API (``dbos`` default; ``in_process``)."""
    dbos_db_filename: str = "traceome-dbos.sqlite"
    """DBOS SQLite system DB filename inside ``data_dir`` when ``executor_backend == 'dbos'``."""
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    api_token: SecretStr | None = None
    """Shared bearer token required on all API routes except ``GET /health`` when set."""

    s3_bucket: str | None = None
    """Bucket a ``configured_bucket`` run uses when the command names none."""
    default_reuse_bucket: BucketName = "bio-neb-evals"
    worker_image: str | None = None
    """Pinned Stage 2 worker image (digest or immutable build tag); required for live runs."""
    worker_sha256: str | None = None
    """Optional pinned SHA-256 of ``worker.py`` baked into ``worker_image`` (verified by Stage 2)."""
    requested_by: str = "researcher"
    """Who a run or review is recorded as when the command names nobody."""

    nebius_api_key: SecretStr | None = None
    nebius_base_url: str = "https://api.tokenfactory.us-north1.nebius.com/v1"
    default_model_name: str = "nvidia/Nemotron-3.5-Super-VL"
    default_model_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    default_model_max_tokens: int = Field(default=256_000, ge=1)
    """Reply token cap, reasoning included; a reply cut off there gets one more attempt."""
    default_model_timeout_seconds: float = Field(default=300.0, gt=0, allow_inf_nan=False)
    """How long one model call waits for its reply. A silent model gets one more attempt."""
    default_model_connect_timeout_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    """How long one model call waits to connect, so an unreachable service fails fast."""

    nebius_cli_executable: str = "nebius"
    nebius_profile: str | None = None
    nebius_project_id: str | None = None
    nebius_subnet_id: str | None = None
    nebius_region: str = "eu-north1"
    nebius_s3_endpoint_url: str = "https://storage.eu-north1.nebius.cloud"
    s3_access_key_id: str | None = None
    s3_secret_access_key: SecretStr | None = None
    s3_access_key_id_secret_selector: str | None = None
    s3_secret_access_key_secret_selector: str | None = None

    ncbi_api_key: SecretStr | None = None
    http_user_agent: str = "traceome/0.1"

    observability_backend: Literal["none", "logfire", "jsonl", "otlp"] = "none"
    observability_service_name: str = "traceome"
    observability_environment: str | None = None
    observability_system_metrics: bool = True
    observability_jsonl_path: Path | None = None
    logfire_token: SecretStr | None = None
    otlp_endpoint: str | None = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Include Docker/VM ``secrets_dir`` (``TRACEOME_SECRETS_DIR`` or ``/run/secrets``) when present."""
        raw_dir = os.environ.get("TRACEOME_SECRETS_DIR", "/run/secrets")
        secrets_path = Path(raw_dir)
        if secrets_path.is_dir():
            return (
                init_settings,
                env_settings,
                dotenv_settings,
                SecretsSettingsSource(settings_cls, secrets_dir=secrets_path),
            )
        return (init_settings, env_settings, dotenv_settings, file_secret_settings)

    def worker_secret_env(
        self,
        *,
        s3_access_key_id_selector: str | None = None,
        s3_secret_access_key_selector: str | None = None,
    ) -> tuple[tuple[str, str], ...]:
        """Map worker environment names to secret selectors, using any run-specific overrides."""
        key_id = s3_access_key_id_selector or self.s3_access_key_id_secret_selector
        secret_key = s3_secret_access_key_selector or self.s3_secret_access_key_secret_selector
        bindings: list[tuple[str, str]] = []
        if key_id:
            bindings.append(("TRACEOME_S3_ACCESS_KEY_ID", key_id))
        if secret_key:
            bindings.append(("TRACEOME_S3_SECRET_ACCESS_KEY", secret_key))
        return tuple(bindings)

    @model_validator(mode="after")
    def _separate_databases(self) -> Settings:
        names = {self.db_filename, self.dbos_db_filename, DBOS_LOCK_NAME}
        if len(names) != 3 or any(
            not name or name == ".." or name != Path(name).name or "?" in name for name in names
        ):
            raise ValueError("Use distinct database filenames inside the data directory")
        return self

    def resolved_data_dir(self) -> Path:
        """Return the absolute path to the configured local data directory."""
        return self.data_dir.expanduser().resolve()

    def resolved_db_path(self) -> Path:
        """Return the absolute path to the SQLite database file inside ``data_dir``."""
        return self.resolved_data_dir() / self.db_filename

    def resolved_dbos_db_path(self) -> Path:
        """Return the absolute path to the DBOS SQLite system database inside ``data_dir``."""
        return self.resolved_data_dir() / self.dbos_db_filename
