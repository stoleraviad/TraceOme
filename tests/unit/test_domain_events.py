"""Unit tests for JourneyEvent, ArtifactReference, EventPointer, and BundleIdentity."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from traceome.domain.contracts import canonical_json, canonical_json_digest
from traceome.domain.events import (
    ArtifactReference,
    EventPointer,
    EventPointerUnresolved,
    JourneyBundleIdentity,
    JourneyEvent,
    JourneyFileIdentity,
    artifact_manifest,
    compute_bundle_sha256,
    event_content_digest,
    resolve_event_pointer,
    verify_event_pointer,
)

JOURNEY_ID = "11111111-1111-4111-8111-111111111111"
EVENT_ID_1 = "22222222-2222-4222-8222-222222222222"
EVENT_ID_2 = "33333333-3333-4333-8333-333333333333"
HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64

# Donor-verified known-answer SHA-256 vectors (cross-checked against bio_neb.journey).
KNOWN_EVENT_DIGEST = "fcd9a79123545ad5e9873ad3d0806e45aa356b3f0661daf2ba52798353068871"
KNOWN_BUNDLE_SHA256 = "ffcfd28ad1db796dd463933049ca184af5cb2609257532b2d507f25bd86c4857"


def _make_event(
    event_id: str = EVENT_ID_1,
    event_type: str = "RunRequested",
    parent_ids: list[str] | tuple[str, ...] = (),
    artifacts: list[ArtifactReference] | tuple[ArtifactReference, ...] = (),
    payload: dict | None = None,
) -> JourneyEvent:
    return JourneyEvent.model_validate(
        {
            "event_id": event_id,
            "journey_id": JOURNEY_ID,
            "event_type": event_type,
            "occurred_at": "2026-11-30T20:00:00.000000Z",
            "parent_ids": parent_ids,
            "artifact_references": artifacts,
            "payload": payload if payload is not None else {"sample": "HG001"},
        }
    )


def test_journey_event_coerces_json_lists_to_immutable_tuples() -> None:
    ref = ArtifactReference(
        artifact_id=HASH_A,
        byte_count=5,
        journey_id=JOURNEY_ID,
        media_type="text/plain",
        source_event_id=EVENT_ID_2,
    )
    event = _make_event(
        event_id=EVENT_ID_2,
        parent_ids=[EVENT_ID_1],
        artifacts=[ref],
    )
    assert isinstance(event.parent_ids, tuple)
    assert event.parent_ids == (EVENT_ID_1,)
    assert isinstance(event.artifact_references, tuple)
    assert event.artifact_references == (ref,)

    # JSON round-trip preserves exact strict model equality.
    roundtripped = JourneyEvent.model_validate_json(event.model_dump_json())
    assert roundtripped == event


def test_journey_event_payload_is_deeply_read_only_and_serializes_cleanly() -> None:
    event = _make_event(payload={"sample": "HG001", "nested": {"tags": ["a"]}})
    with pytest.raises(TypeError, match="read-only"):
        event.payload["sample"] = "HG002"
    with pytest.raises(TypeError, match="read-only"):
        nested = event.payload["nested"]
        assert isinstance(nested, dict)
        nested["extra"] = True
    with pytest.raises(TypeError, match="read-only"):
        nested = event.payload["nested"]
        assert isinstance(nested, dict)
        tags = nested["tags"]
        assert isinstance(tags, list)
        tags.append("b")

    # Copying produces ordinary mutable containers; canonical JSON still works natively.
    copied = deepcopy(event.payload)
    copied["sample"] = "HG002"
    assert event.payload["sample"] == "HG001"
    assert '"sample":"HG001"' in canonical_json(event.model_dump(mode="json"))


@pytest.mark.parametrize(
    "bad_payload",
    [
        pytest.param({"score": float("nan")}, id="top-level-nan"),
        pytest.param({"score": float("inf")}, id="top-level-inf"),
        pytest.param({"nested": [{"x": float("-inf")}]}, id="nested-neg-inf"),
    ],
)
def test_journey_event_rejects_non_finite_floats(bad_payload: dict) -> None:
    with pytest.raises(ValidationError, match="NaN or Infinity"):
        _make_event(payload=bad_payload)


@pytest.mark.parametrize(
    "bad_timestamp",
    [
        pytest.param("2026-11-30T20:00:00", id="naive-no-tz"),
        pytest.param("2026-11-30T20:00:00.000000+00:00", id="offset-plus-zero"),
        pytest.param("2026-11-30T20:00:00.000000+05:00", id="non-utc-offset"),
        pytest.param("2026-11-30T20:00:00Z", id="missing-microseconds"),
        pytest.param("20261130T200000Z", id="basic-iso-format"),
        pytest.param("2026-02-30T20:00:00.000000Z", id="impossible-calendar-date"),
        pytest.param("not-a-timestamp", id="garbage"),
    ],
)
def test_journey_event_rejects_non_canonical_utc_timestamps(bad_timestamp: str) -> None:
    with pytest.raises(ValidationError, match="canonical UTC timestamp"):
        JourneyEvent(
            event_id=EVENT_ID_1,
            journey_id=JOURNEY_ID,
            event_type="RunRequested",
            occurred_at=bad_timestamp,
            payload={},
        )


def test_journey_event_rejects_self_parent_and_duplicate_parents() -> None:
    with pytest.raises(ValidationError, match="itself in parent_ids"):
        _make_event(event_id=EVENT_ID_1, parent_ids=(EVENT_ID_1,))
    with pytest.raises(ValidationError, match="duplicates"):
        _make_event(event_id=EVENT_ID_2, parent_ids=(EVENT_ID_1, EVENT_ID_1))


def test_artifact_reference_rejects_bad_id_and_negative_size() -> None:
    with pytest.raises(ValidationError, match="sha256"):
        ArtifactReference(
            artifact_id="md5:" + "a" * 64,
            byte_count=10,
            journey_id=JOURNEY_ID,
            media_type="application/octet-stream",
            source_event_id=EVENT_ID_1,
        )
    with pytest.raises(ValidationError):
        ArtifactReference(
            artifact_id=HASH_A,
            byte_count=-1,
            journey_id=JOURNEY_ID,
            media_type="application/octet-stream",
            source_event_id=EVENT_ID_1,
        )


def test_event_pointer_resolves_model_and_mapping_and_pins_known_digest() -> None:
    event = _make_event()
    assert event_content_digest(event) == KNOWN_EVENT_DIGEST

    pointer = EventPointer.at(event)
    assert pointer.source_event_id == EVENT_ID_1
    assert pointer.event_type == "RunRequested"
    assert pointer.content_digest == KNOWN_EVENT_DIGEST
    assert resolve_event_pointer(event, pointer) == event

    # Full canonical Mapping path produces identical pointer and resolves cleanly.
    raw = event.model_dump(mode="json")
    assert EventPointer.at(raw) == pointer
    assert resolve_event_pointer(raw, pointer) == raw

    # Malformed Mapping raises ValueError (not bare KeyError).
    with pytest.raises(ValueError, match="missing required key: event_id"):
        EventPointer.at({"event_type": "RunRequested"})
    with pytest.raises(ValueError, match="missing required key: event_type"):
        resolve_event_pointer({"event_id": EVENT_ID_1}, pointer)

    # Missing event
    with pytest.raises(EventPointerUnresolved) as missing_exc:
        resolve_event_pointer(None, pointer)
    assert missing_exc.value.reason == "event_missing"
    assert missing_exc.value.source_event_id == EVENT_ID_1

    # Type changed — lazy digest callback must not even run
    digest_called = False

    def _boom() -> str:
        nonlocal digest_called
        digest_called = True
        return pointer.content_digest

    with pytest.raises(EventPointerUnresolved) as type_exc:
        verify_event_pointer(pointer, "OtherEventType", _boom)
    assert type_exc.value.reason == "event_type_changed"
    assert digest_called is False

    # Payload tampered -> digest mismatch
    tampered = _make_event(payload={"sample": "HG002"})
    with pytest.raises(EventPointerUnresolved) as digest_exc:
        resolve_event_pointer(tampered, pointer)
    assert digest_exc.value.reason == "digest_mismatch"


def test_artifact_manifest_and_bundle_identity_pin_known_vector() -> None:
    ref_b = ArtifactReference(
        artifact_id=HASH_B,
        byte_count=4,
        journey_id=JOURNEY_ID,
        media_type="text/plain",
        source_event_id=EVENT_ID_1,
    )
    ref_a = ArtifactReference(
        artifact_id=HASH_A,
        byte_count=5,
        journey_id=JOURNEY_ID,
        media_type="text/plain",
        source_event_id=EVENT_ID_2,
    )
    e1 = _make_event(event_id=EVENT_ID_1, artifacts=(ref_b,))
    e2 = _make_event(event_id=EVENT_ID_2, parent_ids=(EVENT_ID_1,), artifacts=(ref_a,))

    # Order of input events does not change the canonical manifest order.
    manifest_12 = artifact_manifest([e1, e2])
    manifest_21 = artifact_manifest([e2, e1])
    assert manifest_12 == manifest_21
    assert len(manifest_12) == 2

    file_id = JourneyFileIdentity(
        journey_id=JOURNEY_ID,
        event_count=2,
        byte_count=512,
        journey_sha256="c" * 64,
        head_event_id=EVENT_ID_2,
        head_event_type="RunRequested",
        head_sha256="d" * 64,
    )
    assert compute_bundle_sha256(file_id, "e" * 64) == KNOWN_BUNDLE_SHA256

    manifest_sha = canonical_json_digest(manifest_12)
    bundle_sha = compute_bundle_sha256(file_id, manifest_sha)
    bundle = JourneyBundleIdentity(
        journey=file_id,
        artifact_manifest_sha256=manifest_sha,
        bundle_sha256=bundle_sha,
    )
    assert bundle.bundle_sha256 == bundle_sha

    with pytest.raises(ValidationError, match="bundle identity changed"):
        JourneyBundleIdentity(
            journey=file_id,
            artifact_manifest_sha256=manifest_sha,
            bundle_sha256="d" * 64,
        )
