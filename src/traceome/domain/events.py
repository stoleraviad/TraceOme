"""Append-only Journey event models, content-addressed references, and event pointers."""

import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    Field,
    JsonValue,
    StrictInt,
    StrictStr,
    model_validator,
)

from traceome.domain.contracts import (
    ContentId,
    Digest,
    JsonTuple,
    OneLine,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_json,
    canonical_json_digest,
)
from traceome.domain.immutable import ReadOnlyJsonObject

CONTRACT_VERSION = "1.0"
_UTC_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")


def _validate_content_id_str(value: str) -> str:
    ContentId.parse(value)
    return value


def _validate_utc_iso_timestamp(value: str) -> str:
    if not _UTC_TIMESTAMP_RE.fullmatch(value):
        raise ValueError(
            "occurred_at must be a canonical UTC timestamp (YYYY-MM-DDTHH:MM:SS.ffffffZ)"
        )
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError(
            "occurred_at must be a canonical UTC timestamp (YYYY-MM-DDTHH:MM:SS.ffffffZ)"
        ) from error
    return value


ContentIdStr = Annotated[StrictStr, AfterValidator(_validate_content_id_str)]
UtcTimestamp = Annotated[StrictStr, AfterValidator(_validate_utc_iso_timestamp)]
EventPointerFailureReason = Literal["event_missing", "event_type_changed", "digest_mismatch"]


class ArtifactReference(StrictFrozenContract):
    """Content-addressed identity and Journey lineage for one immutable byte sequence."""

    contract_version: Literal["1.0"] = CONTRACT_VERSION
    artifact_id: ContentIdStr
    byte_count: StrictInt = Field(ge=0)
    journey_id: Uuid
    media_type: OneLine
    source_event_id: Uuid

    def matches_bytes(self, content: bytes) -> bool:
        return len(content) == self.byte_count and str(ContentId.of(content)) == self.artifact_id


ArtifactRefTuple = JsonTuple[ArtifactReference]
UuidTuple = JsonTuple[Uuid]


class EventRevision(StrictFrozenContract):
    """Revision fields shared by facts, drafts and handoffs."""

    supersedes_event_id: Uuid | None = None
    stale_reason: Text | None = None


class JourneyEvent(StrictFrozenContract):
    """One deeply immutable semantic fact in a Journey's append-only lineage."""

    contract_version: Literal["1.0"] = CONTRACT_VERSION
    event_id: Uuid
    journey_id: Uuid
    event_type: OneLine
    occurred_at: UtcTimestamp
    parent_ids: UuidTuple = ()
    artifact_references: ArtifactRefTuple = ()
    payload: ReadOnlyJsonObject

    @model_validator(mode="after")
    def _validate_parent_lineage(self) -> "JourneyEvent":
        if self.event_id in self.parent_ids:
            raise ValueError("event cannot list itself in parent_ids")
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError("parent_ids must not contain duplicates")
        return self


def _mapping_field(event: Mapping[str, Any], key: str) -> Any:
    if key not in event:
        raise ValueError(f"event mapping missing required key: {key}")
    return event[key]


def event_content_digest(event: JourneyEvent | Mapping[str, Any]) -> str:
    """Return the canonical JSON SHA-256 digest of one whole stored Journey event.

    Raw ``Mapping`` inputs are hashed verbatim and must already be full canonical stored
    event records (defaults are not filled in).
    """
    material = event.model_dump(mode="json") if isinstance(event, JourneyEvent) else event
    return canonical_json_digest(material)


class EventPointer(StrictFrozenContract):
    """Exact cryptographic pointer to one stored Journey event (ADR 0038)."""

    source_event_id: Uuid
    event_type: OneLine
    content_digest: Digest

    @classmethod
    def at(cls, event: JourneyEvent | Mapping[str, Any]) -> "EventPointer":
        """Mint an ``EventPointer`` bound to ``event``'s exact canonical digest.

        When ``event`` is a raw ``Mapping``, it must be a full canonical stored event dict
        containing ``event_id`` and ``event_type``; missing keys raise ``ValueError``.
        """
        material = event.model_dump(mode="json") if isinstance(event, JourneyEvent) else event
        return cls(
            source_event_id=_mapping_field(material, "event_id"),
            event_type=_mapping_field(material, "event_type"),
            content_digest=event_content_digest(material),
        )


class EventPointerUnresolved(ValueError):
    """Raised when a Journey event pointer fails to resolve cleanly."""

    def __init__(self, source_event_id: str, reason: EventPointerFailureReason) -> None:
        super().__init__(f"Journey event pointer {source_event_id} does not resolve: {reason}")
        self.source_event_id = source_event_id
        self.reason: EventPointerFailureReason = reason


def verify_event_pointer(
    pointer: EventPointer,
    event_type: str | None,
    content_digest: Callable[[], str],
) -> None:
    """Verify an event pointer's target type and lazily computed whole-event digest."""
    if event_type is None:
        raise EventPointerUnresolved(pointer.source_event_id, "event_missing")
    if event_type != pointer.event_type:
        raise EventPointerUnresolved(pointer.source_event_id, "event_type_changed")
    if content_digest() != pointer.content_digest:
        raise EventPointerUnresolved(pointer.source_event_id, "digest_mismatch")


def resolve_event_pointer(
    event: JourneyEvent | Mapping[str, Any] | None,
    pointer: EventPointer,
) -> JourneyEvent | Mapping[str, Any]:
    """Return ``event`` once verified against ``pointer``; raise ``EventPointerUnresolved``.

    Raw ``Mapping`` inputs must be full canonical stored event dicts containing ``event_type``.
    """
    if event is None:
        verify_event_pointer(pointer, None, lambda: "")
        raise AssertionError("unreachable")  # pragma: no cover
    event_type = (
        event.event_type if isinstance(event, JourneyEvent) else _mapping_field(event, "event_type")
    )
    verify_event_pointer(pointer, event_type, lambda: event_content_digest(event))
    return event


class JourneyFileIdentity(StrictFrozenContract):
    """Whole-file identity of one admitted Journey prefix."""

    journey_id: Uuid
    event_count: StrictInt = Field(ge=1)
    byte_count: StrictInt = Field(ge=1)
    journey_sha256: Digest
    head_event_id: Uuid
    head_event_type: OneLine
    head_sha256: Digest


def compute_bundle_sha256(journey: JourneyFileIdentity, artifact_manifest_sha256: str) -> str:
    """Compute the canonical SHA-256 identity binding a Journey file and its artifact manifest."""
    return canonical_json_digest(
        {
            "journey_id": journey.journey_id,
            "journey_sha256": journey.journey_sha256,
            "artifact_manifest_sha256": artifact_manifest_sha256,
        }
    )


class JourneyBundleIdentity(StrictFrozenContract):
    """Exact identity of a Journey file plus its retained artifact manifest."""

    journey_contract_version: Literal["1.0"] = CONTRACT_VERSION
    journey: JourneyFileIdentity
    artifact_manifest_sha256: Digest
    bundle_sha256: Digest

    @model_validator(mode="after")
    def _verify_bundle_sha256(self) -> "JourneyBundleIdentity":
        expected = compute_bundle_sha256(self.journey, self.artifact_manifest_sha256)
        if self.bundle_sha256 != expected:
            raise ValueError("Journey bundle identity changed")
        return self


def artifact_manifest(events: Sequence[JourneyEvent]) -> list[dict[str, JsonValue]]:
    """Return every retained artifact reference paired with its event id, canonically sorted."""
    entries: list[dict[str, JsonValue]] = [
        {
            "referencing_event_id": event.event_id,
            "reference": reference.model_dump(mode="json"),
        }
        for event in events
        for reference in event.artifact_references
    ]
    return sorted(entries, key=canonical_json)
