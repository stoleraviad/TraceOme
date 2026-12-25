"""Unit tests for 12-factor TraceOme settings."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from traceome.settings import Settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRACEOME_ENV", raising=False)
    monkeypatch.delenv("TRACEOME_DATA_DIR", raising=False)
    monkeypatch.delenv("TRACEOME_LOG_LEVEL", raising=False)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.env == "development"
    assert settings.data_dir == Path(".traceome")
    assert settings.log_level == "INFO"


def test_settings_are_fixed_after_construction() -> None:
    settings = Settings()
    with pytest.raises(ValidationError, match="frozen"):
        settings.env = "test"


@pytest.mark.parametrize(
    "filename", ["../worker.sqlite", "traceome.db", "traceome-dbos.sqlite.lock"]
)
def test_workflow_database_stays_separate_in_the_same_data_directory(
    monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setenv("TRACEOME_DBOS_DB_FILENAME", filename)
    with pytest.raises(ValidationError, match="distinct database filenames"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "state"
    monkeypatch.setenv("TRACEOME_ENV", "production")
    monkeypatch.setenv("TRACEOME_DATA_DIR", str(target))
    monkeypatch.setenv("TRACEOME_LOG_LEVEL", "WARNING")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.env == "production"
    assert settings.resolved_data_dir() == target.resolve()
    assert settings.log_level == "WARNING"


def test_empty_secret_values_are_unset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """NCBI permits a higher request rate only when the key accompanies the request."""
    env_file = tmp_path / ".env"
    env_file.write_text("TRACEOME_API_TOKEN=\n", encoding="utf-8")
    monkeypatch.setenv("TRACEOME_NCBI_API_KEY", "")
    monkeypatch.delenv("TRACEOME_API_TOKEN", raising=False)

    settings = Settings(_env_file=env_file)  # type: ignore[call-arg]
    assert settings.ncbi_api_key is None
    assert settings.api_token is None


def test_default_model_limits_are_documented_with_the_values_settings_uses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    knobs = [name for name in Settings.model_fields if name.startswith("default_model_")]
    for name in knobs:
        monkeypatch.delenv(f"TRACEOME_{name.upper()}", raising=False)
    defaults = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (defaults.default_model_max_tokens, defaults.default_model_timeout_seconds) == (
        256_000,
        300.0,
    )

    example = Path(__file__).parents[2] / ".env.example"
    documented = re.findall(r"^# (TRACEOME_DEFAULT_MODEL_\w+=.+)$", example.read_text(), re.M)
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(documented), encoding="utf-8")
    from_example = Settings(_env_file=env_file)  # type: ignore[call-arg]
    assert {line.split("=")[0] for line in documented} == {f"TRACEOME_{k.upper()}" for k in knobs}
    assert [getattr(from_example, k) for k in knobs] == [getattr(defaults, k) for k in knobs]

    monkeypatch.setenv("TRACEOME_DEFAULT_MODEL_TIMEOUT_SECONDS", "90")
    assert Settings(_env_file=None).default_model_timeout_seconds == 90.0  # type: ignore[call-arg]
