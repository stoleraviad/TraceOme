"""Unit tests for LocalFileStore persistence, reopen verification, tamper detection, and LRU."""

import json
from pathlib import Path

import pytest

from traceome.domain.contracts import ArtifactIOPolicy, ContentId
from traceome.domain.review import REVIEW_REQUESTED_EVENT
from traceome.engine.store import EventValidationError, JourneyValidationError, LocalFileStore
from traceome.workflows.milestones import MilestoneEventValidator

JOURNEY_ID = "11111111-1111-4111-8111-111111111111"
OTHER_JOURNEY_ID = "99999999-9999-4999-8999-999999999999"
EVT_1 = "22222222-2222-4222-8222-222222222222"
EVT_2 = "33333333-3333-4333-8333-333333333333"


def test_local_file_store_reopens_cleanly_and_checks_journey_id(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    store = LocalFileStore(run_dir, journey_id=JOURNEY_ID)
    ref = store.put_bytes(
        b"verified-payload",
        media_type="text/plain",
        journey_id=JOURNEY_ID,
        source_event_id=EVT_1,
    )
    e1 = store.append("RunRequested", {"k": "v"}, artifact_references=(ref,), event_id=EVT_1)
    bundle_before = store.bundle_identity()

    reopened = LocalFileStore(run_dir)
    assert reopened.journey_id == JOURNEY_ID
    assert reopened.events() == (e1,)
    assert reopened.get_bytes(ref) == b"verified-payload"
    assert reopened.bundle_identity() == bundle_before

    with pytest.raises(JourneyValidationError, match="journey_id"):
        LocalFileStore(run_dir, journey_id=OTHER_JOURNEY_ID)


def test_local_file_store_detects_tampered_artifact_symlink_and_put_bytes_conflict(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    store = LocalFileStore(run_dir, journey_id=JOURNEY_ID, policy=ArtifactIOPolicy(cache_limit=1))
    ref1 = store.put_bytes(
        b"aaaa", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
    )
    ref2 = store.put_bytes(
        b"bbbb", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
    )
    store.append("RunRequested", {}, artifact_references=(ref1, ref2), event_id=EVT_1)

    cid1 = ContentId.parse(ref1.artifact_id)
    artifact_path = run_dir / "artifacts" / "sha256" / cid1.digest
    artifact_path.unlink()
    artifact_path.write_bytes(b"zzzz")
    with pytest.raises(JourneyValidationError, match="digest"):
        store.get_bytes(ref1)
    with pytest.raises(JourneyValidationError, match="immutable content changed"):
        store.put_bytes(
            b"aaaa", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
        )

    decoy = tmp_path / "decoy"
    decoy.write_bytes(b"aaaa")
    artifact_path.unlink()
    artifact_path.symlink_to(decoy)
    assert store.exists(cid1) is False
    with pytest.raises(JourneyValidationError):
        store.get_bytes(ref1)
    with pytest.raises(JourneyValidationError):
        store.put_bytes(
            b"aaaa", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
        )


def test_local_file_store_detects_post_open_log_divergence_and_corrupt_reopens(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "post-open"
    store = LocalFileStore(run_dir, journey_id=JOURNEY_ID)
    store.append("RunRequested", {"ok": True}, event_id=EVT_1)
    log_path = run_dir / "journey.jsonl"
    with log_path.open("ab") as fh:
        fh.write(b"CORRUPTED_GARBAGE\n")
    with pytest.raises(JourneyValidationError, match="diverged"):
        store.bundle_identity()

    log_path.unlink()
    with pytest.raises(JourneyValidationError, match="cannot read"):
        store.bundle_identity()

    noncanon_dir = tmp_path / "noncanon"
    s2 = LocalFileStore(noncanon_dir, journey_id=JOURNEY_ID)
    ev = s2.append("RunRequested", {"b": 1, "a": 2}, event_id=EVT_1)
    pretty = json.dumps(ev.model_dump(mode="json"), indent=None) + "\n"
    (noncanon_dir / "journey.jsonl").write_bytes(pretty.encode("utf-8"))
    with pytest.raises(JourneyValidationError, match="non-canonical"):
        LocalFileStore(noncanon_dir)

    bad_nl = tmp_path / "bad-nl"
    s3 = LocalFileStore(bad_nl, journey_id=JOURNEY_ID)
    s3.append("RunRequested", {}, event_id=EVT_1)
    raw = (bad_nl / "journey.jsonl").read_bytes()
    (bad_nl / "journey.jsonl").write_bytes(raw.rstrip(b"\n"))
    with pytest.raises(JourneyValidationError, match="trailing newline"):
        LocalFileStore(bad_nl)

    empty_line_dir = tmp_path / "empty-line"
    empty_line_dir.mkdir()
    (empty_line_dir / "journey.jsonl").write_bytes(raw + b"\n")
    with pytest.raises(JourneyValidationError, match="empty line"):
        LocalFileStore(empty_line_dir)

    mixed_dir = tmp_path / "mixed"
    s4 = LocalFileStore(mixed_dir, journey_id=JOURNEY_ID)
    e1 = s4.append("RunRequested", {}, event_id=EVT_1)
    e2_bad = e1.model_copy(update={"event_id": EVT_2, "journey_id": OTHER_JOURNEY_ID})
    from traceome.domain.contracts import canonical_json

    with (mixed_dir / "journey.jsonl").open("ab") as fh:
        fh.write(canonical_json(e2_bad.model_dump(mode="json")).encode("utf-8") + b"\n")
    with pytest.raises(JourneyValidationError, match="mixed journey_id"):
        LocalFileStore(mixed_dir)

    symlink_dir = tmp_path / "symlink-log"
    symlink_dir.mkdir()
    (symlink_dir / "journey.jsonl").symlink_to(bad_nl / "journey.jsonl")
    with pytest.raises(JourneyValidationError, match="cannot read"):
        LocalFileStore(symlink_dir)

    empty_log_dir = tmp_path / "empty-log"
    empty_log_dir.mkdir()
    (empty_log_dir / "journey.jsonl").write_bytes(b"")
    with pytest.raises(JourneyValidationError, match="empty"):
        LocalFileStore(empty_log_dir)
    empty_with_id = LocalFileStore(empty_log_dir, journey_id=JOURNEY_ID)
    assert empty_with_id.journey_id == JOURNEY_ID
    assert empty_with_id.events() == ()


def test_snapshot_ignores_an_in_progress_append_and_never_writes(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    e1 = LocalFileStore(run_dir, journey_id=JOURNEY_ID).append("RunRequested", {}, event_id=EVT_1)
    log = run_dir / "journey.jsonl"
    complete = log.read_bytes()

    # A reader catches a concurrent append mid-write: the torn tail is not yet an event.
    log.write_bytes(complete + b'{"artifact_references":[')

    def disk() -> list[tuple[Path, bytes]]:
        return sorted((p, p.read_bytes() if p.is_file() else b"") for p in tmp_path.rglob("*"))

    on_disk = disk()
    snapshot = LocalFileStore(run_dir, journey_id=JOURNEY_ID, snapshot=True)
    assert snapshot.events() == (e1,)
    with pytest.raises(JourneyValidationError, match="snapshot never writes"):
        snapshot.append("RunRequested", {}, event_id=EVT_2)
    with pytest.raises(JourneyValidationError, match="snapshot never writes"):
        snapshot.put_bytes(
            b"x", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
        )
    with pytest.raises(JourneyValidationError, match="no Journey log"):
        LocalFileStore(tmp_path / "absent", journey_id=JOURNEY_ID, snapshot=True)
    assert disk() == on_disk
    with pytest.raises(JourneyValidationError, match="trailing newline"):
        LocalFileStore(run_dir)

    log.write_bytes(complete + b"not json\n")
    with pytest.raises(JourneyValidationError, match="invalid JSON at line 2"):
        LocalFileStore(run_dir, snapshot=True)


def test_event_validation_error_sanitizes_pydantic_inputs(tmp_path: Path) -> None:
    store = LocalFileStore(
        tmp_path / "redact",
        journey_id=JOURNEY_ID,
        validators=(MilestoneEventValidator(),),
    )
    with pytest.raises(EventValidationError) as exc_info:
        store.append(REVIEW_REQUESTED_EVENT, {"request_id": "sk-secret-token-999"})
    assert "sk-secret-token-999" not in str(exc_info.value)
    assert store.events() == ()


def test_local_file_store_lru_evicts_least_recently_used_entry(tmp_path: Path) -> None:
    run_dir = tmp_path / "lru"
    store = LocalFileStore(run_dir, journey_id=JOURNEY_ID, policy=ArtifactIOPolicy(cache_limit=2))
    ref0 = store.put_bytes(
        b"blob-0", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
    )
    ref1 = store.put_bytes(
        b"blob-1", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
    )
    # Touch ref0 so ref1 becomes the least-recently-used entry (kills missing move_to_end mutant)
    assert store.get_bytes(ref0) == b"blob-0"
    ref2 = store.put_bytes(
        b"blob-2", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
    )

    assert store.cached_digests == {ContentId.parse(r.artifact_id).digest for r in (ref0, ref2)}
    for ref in (ref0, ref1):
        cid = ContentId.parse(ref.artifact_id)
        p = run_dir / "artifacts" / "sha256" / cid.digest
        p.unlink()
        p.write_bytes(b"XXXXXX")

    with pytest.raises(JourneyValidationError, match="digest"):
        store.get_bytes(ref0)
    assert store.get_bytes(ref2) == b"blob-2"
    with pytest.raises(JourneyValidationError, match="digest"):
        store.get_bytes(ref1)

    with pytest.raises(ValueError, match="cache_limit"):
        ArtifactIOPolicy(cache_limit=0)
    with pytest.raises(ValueError, match="cache_limit"):
        ArtifactIOPolicy(cache_limit=True)


def test_journey_open_trusts_created_artifacts_without_rehash_adr0002(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR 0002: reopen lstat-checks artifacts (no SHA-256 re-hash); small reads stay verified."""
    run_dir = tmp_path / "trust_on_open"
    store = LocalFileStore(run_dir, journey_id=JOURNEY_ID)
    ref = store.put_bytes(
        b"ACGT" * 1024,
        media_type="application/gzip",
        journey_id=JOURNEY_ID,
        source_event_id=EVT_1,
    )
    store.append("RunRequested", {"ok": True}, event_id=EVT_1, artifact_references=(ref,))

    cid = ContentId.parse(ref.artifact_id)
    art_path = run_dir / "artifacts" / "sha256" / cid.digest
    art_path.unlink()
    art_path.write_bytes(b"XXXX" * 1024)

    def _no_rehash(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Journey open must not re-hash artifacts (ADR 0002)")

    monkeypatch.setattr("traceome.engine.cas.verify_published_sha256", _no_rehash)
    reopened = LocalFileStore(run_dir)
    assert len(reopened.events()) == 1
    assert reopened.cached_digests == frozenset()

    with pytest.raises(JourneyValidationError, match="digest"):
        reopened.get_bytes(ref)

    art_path.unlink()
    with pytest.raises(JourneyValidationError, match="missing"):
        LocalFileStore(run_dir)
    art_path.write_bytes(b"short")
    with pytest.raises(JourneyValidationError, match="byte count"):
        LocalFileStore(run_dir)


def test_get_bytes_above_policy_threshold_is_verified_and_never_cached(tmp_path: Path) -> None:
    """A file too large for the cache must still match its content address."""
    policy = ArtifactIOPolicy(max_cacheable_bytes=8)
    run_dir = tmp_path / "big"
    store = LocalFileStore(run_dir, journey_id=JOURNEY_ID, policy=policy)
    assert store.policy is policy
    small = store.put_bytes(
        b"tiny", media_type="text/plain", journey_id=JOURNEY_ID, source_event_id=EVT_1
    )
    big = store.put_bytes(
        b"B" * 64, media_type="application/gzip", journey_id=JOURNEY_ID, source_event_id=EVT_1
    )
    store.append("RunRequested", {}, event_id=EVT_1, artifact_references=(small, big))
    reopened = LocalFileStore(run_dir, policy=policy)
    big_path = run_dir / "artifacts" / "sha256" / ContentId.parse(big.artifact_id).digest
    assert reopened.get_bytes(big) == b"B" * 64
    assert reopened.cached_digests == frozenset()
    big_path.unlink()
    big_path.write_bytes(b"Z" * 64)
    with pytest.raises(JourneyValidationError, match="digest"):
        reopened.get_bytes(big)
    assert reopened.get_bytes(small) == b"tiny"
    assert reopened.cached_digests == {ContentId.parse(small.artifact_id).digest}


def test_local_file_store_put_file_streams_in_o1_ram_and_refuses_symlinks(
    tmp_path: Path,
) -> None:
    """put_file stream-copies into CAS without populating _cache and refuses symlinks."""
    src_file = tmp_path / "sample_R1.fastq.gz"
    payload = b"@read1\nACGTACGT\n+\nIIIIIIII\n" * 200
    src_file.write_bytes(payload)

    store = LocalFileStore(tmp_path / "run", journey_id=JOURNEY_ID)
    ref1 = store.put_file(
        src_file,
        media_type="application/gzip",
        journey_id=JOURNEY_ID,
        source_event_id=EVT_1,
    )
    assert ref1.byte_count == len(payload)
    assert store.cached_digests == frozenset()
    ref2 = store.put_file(
        src_file,
        media_type="application/gzip",
        journey_id=JOURNEY_ID,
        source_event_id=EVT_1,
    )
    assert ref2 == ref1
    assert store.get_bytes(ref1) == payload

    sym = tmp_path / "link.fastq.gz"
    sym.symlink_to(src_file)
    with pytest.raises(JourneyValidationError, match="safely"):
        store.put_file(
            sym,
            media_type="application/gzip",
            journey_id=JOURNEY_ID,
            source_event_id=EVT_1,
        )


def test_artifact_io_policy_is_one_shared_instance_across_layers(tmp_path: Path) -> None:
    """C4: engine, adapters and workflows share the single domain ArtifactIOPolicy."""
    from traceome.adapters import policies as adapter_policies
    from traceome.domain.contracts import ARTIFACT_IO_POLICY
    from traceome.engine import persistence
    from traceome.workflows import policies as workflow_policies

    assert adapter_policies.ARTIFACT_IO_POLICY is ARTIFACT_IO_POLICY
    assert workflow_policies.ARTIFACT_IO_POLICY is ARTIFACT_IO_POLICY
    assert LocalFileStore(tmp_path / "p", journey_id=JOURNEY_ID).policy is ARTIFACT_IO_POLICY
    assert (
        adapter_policies.WORKER_TRANSFER_POLICY.stream_read_bytes
        == ARTIFACT_IO_POLICY.copy_chunk_bytes
    )
    defaults = persistence.verify_published_sha256.__kwdefaults__ or {}
    assert defaults["chunk_bytes"] == ARTIFACT_IO_POLICY.copy_chunk_bytes
    staged = workflow_policies.EXECUTION_ESTIMATOR_POLICY.staged_inputs_prefix
    assert adapter_policies.S3_POLICY.staged_input_prefix == f"{staged}/"
