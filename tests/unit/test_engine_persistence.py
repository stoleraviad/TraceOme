"""Unit tests for crash-safe POSIX persistence primitives and canonical UTC clock."""

import stat
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from traceome.domain.events import UtcTimestamp
from traceome.engine import persistence
from traceome.engine.persistence import (
    append_durable,
    publish_once,
    read_published,
    retain_immutable,
    utc_now,
    utc_text,
)


def test_publish_once_atomic_write_once_and_reuse_equal(tmp_path: Path) -> None:
    target = tmp_path / "artifact.bin"
    publish_once(target, b"hello", mode=0o444)

    assert read_published(target) == b"hello"
    assert stat.S_IMODE(target.stat().st_mode) == 0o444
    # No leftover staging files in parent directory
    assert [p.name for p in tmp_path.iterdir()] == ["artifact.bin"]

    # Refuses overwriting even with identical bytes when reuse_equal=False
    with pytest.raises(FileExistsError):
        publish_once(target, b"hello")

    # reuse_equal=True succeeds on identical bytes and refuses differing bytes
    publish_once(target, b"hello", reuse_equal=True)
    with pytest.raises(FileExistsError):
        publish_once(target, b"mutated", reuse_equal=True)
    assert read_published(target) == b"hello"


def test_publish_once_rolls_back_target_if_post_link_sync_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "rollback.bin"
    calls = 0

    def _fail_first_dir_sync(_directory: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("simulated power loss before dir fsync")

    monkeypatch.setattr(persistence, "fsync_directory", _fail_first_dir_sync)
    with pytest.raises(OSError, match="simulated power loss"):
        publish_once(target, b"payload")

    # Both the linked target and the temporary staging file must be cleaned up.
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_read_published_and_publish_once_refuse_symlinks(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"top-secret")
    link = tmp_path / "link.txt"
    link.symlink_to(secret)

    with pytest.raises(OSError):
        read_published(link)
    with pytest.raises(OSError):
        publish_once(link, b"top-secret", reuse_equal=True)
    with pytest.raises(OSError):
        append_durable(link, b"extra\n")


def test_retain_immutable_and_append_durable(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "blob"
    retain_immutable(nested, b"immutable-bytes")
    retain_immutable(nested, b"immutable-bytes")
    with pytest.raises(ValueError, match="immutable content changed"):
        retain_immutable(nested, b"tampered-bytes")

    journal = tmp_path / "journey.jsonl"
    append_durable(journal, b'{"seq":1}\n')
    append_durable(journal, b'{"seq":2}\n')
    assert journal.read_bytes() == b'{"seq":1}\n{"seq":2}\n'


def test_utc_now_and_utc_text_canonical_format() -> None:
    now = utc_now()
    assert now.tzinfo == UTC

    formatted = utc_text(now)
    assert TypeAdapter(UtcTimestamp).validate_python(formatted) == formatted

    # Non-UTC aware datetime is converted to canonical UTC Z with 6 microsecond digits
    tz_plus = timezone(timedelta(hours=5, minutes=30))
    dt = datetime(2026, 11, 30, 12, 30, 0, 42, tzinfo=tz_plus)
    assert utc_text(dt) == "2026-11-30T07:00:00.000042Z"

    # Naive datetime is refused
    with pytest.raises(ValueError, match="timezone"):
        utc_text(datetime(2026, 11, 30, 12, 0, 0))
