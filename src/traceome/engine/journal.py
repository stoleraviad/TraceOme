"""Shared admission and identity rules for file and SQLite Journeys."""

import json
import uuid
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from pydantic import JsonValue, ValidationError

from traceome.domain.contracts import ContentId, canonical_json, canonical_json_digest
from traceome.domain.events import (
    ArtifactReference,
    JourneyBundleIdentity,
    JourneyEvent,
    JourneyFileIdentity,
    artifact_manifest,
    compute_bundle_sha256,
    event_content_digest,
)
from traceome.domain.faults import reason_evidence
from traceome.domain.ports import EventValidator
from traceome.engine.cas import LocalCasArtifactStore
from traceome.engine.errors import EventValidationError, JourneyValidationError
from traceome.engine.persistence import utc_text


def decode_canonical_event(
    canonical_text: str,
    *,
    source: str,
    location: str,
    expected_journey_id: str | None = None,
) -> JourneyEvent:
    """Validate one canonical JSON event record, failing closed on corruption."""
    try:
        parsed = json.loads(canonical_text)
    except json.JSONDecodeError as error:
        raise JourneyValidationError(
            f"corrupt Journey {source}: invalid JSON at {location}"
        ) from error
    try:
        event = JourneyEvent.model_validate(parsed)
    except ValidationError as error:
        raise JourneyValidationError(
            f"corrupt Journey {source}: invalid event at {location}"
        ) from error
    expected_canon = canonical_json(event.model_dump(mode="json"))
    if canonical_text != expected_canon:
        raise JourneyValidationError(f"corrupt Journey {source}: non-canonical JSON at {location}")
    if expected_journey_id is not None and event.journey_id != expected_journey_id:
        raise JourneyValidationError(f"corrupt Journey {source}: mixed journey_id at {location}")
    return event


class CasArtifactMixin:
    """Shared CAS forwarding for file and SQLite Journey stores."""

    def _cas_store(self) -> LocalCasArtifactStore:
        raise NotImplementedError

    def _guard_artifact_write(self) -> None:
        pass

    def events(self) -> tuple[JourneyEvent, ...]:
        raise NotImplementedError

    def put_bytes(
        self,
        content: bytes,
        *,
        media_type: str,
        journey_id: str,
        source_event_id: str,
    ) -> ArtifactReference:
        """Retain exact bytes once by SHA-256 and return a validated ``ArtifactReference``."""
        self._guard_artifact_write()
        return self._cas_store().put_bytes(
            content,
            media_type=media_type,
            journey_id=journey_id,
            source_event_id=source_event_id,
        )

    def put_file(
        self,
        source_path: Path,
        *,
        media_type: str,
        journey_id: str,
        source_event_id: str,
    ) -> ArtifactReference:
        """Stream-retain a file of arbitrary size (e.g. multi-GB FASTQ) in O(1) RAM."""
        self._guard_artifact_write()
        return self._cas_store().put_file(
            source_path,
            media_type=media_type,
            journey_id=journey_id,
            source_event_id=source_event_id,
        )

    def get_bytes(self, reference: ArtifactReference) -> bytes:
        """Read the exact bytes named by ``reference`` (``O_NOFOLLOW``)."""
        return self._cas_store().get_bytes(reference)

    def exists(self, content_id: ContentId) -> bool:
        """Return whether ``content_id`` exists as a regular file in the CAS directory."""
        return self._cas_store().exists(content_id)

    def check_artifacts(self) -> None:
        cas = self._cas_store()
        for event in self.events():
            for ref in event.artifact_references:
                cas.trust_artifact(ref)


def run_event_validators(
    validators: Sequence[EventValidator],
    prefix: Sequence[JourneyEvent],
    candidate: JourneyEvent,
) -> None:
    """Run all write-time ``EventValidator`` hooks, normalizing failures to ``EventValidationError``."""
    for validator in validators:
        try:
            validator.validate_append(prefix, candidate)
        except ValidationError as error:
            safe_reason = str(reason_evidence(error)["reason"])
            raise EventValidationError(
                type(validator).__name__,
                candidate.event_type,
                safe_reason,
            ) from error
        except ValueError as error:
            raise EventValidationError(
                type(validator).__name__,
                candidate.event_type,
                str(error),
            ) from error


def make_event(
    journey_id: str,
    event_type: str,
    payload: Mapping[str, JsonValue],
    *,
    event_id: str | None = None,
    occurred_at: str | None = None,
    parent_ids: Sequence[str] = (),
    artifact_references: Sequence[ArtifactReference] = (),
) -> JourneyEvent:
    return JourneyEvent(
        event_id=event_id if event_id is not None else str(uuid.uuid4()),
        journey_id=journey_id,
        event_type=event_type,
        occurred_at=occurred_at if occurred_at is not None else utc_text(),
        parent_ids=tuple(parent_ids),
        artifact_references=tuple(artifact_references),
        payload=dict(payload),
    )


def validate_lineage(event: JourneyEvent, admitted: Collection[str]) -> None:
    if event.event_id in admitted:
        raise JourneyValidationError(f"duplicate event_id: {event.event_id}")
    for parent in event.parent_ids:
        if parent not in admitted:
            raise JourneyValidationError(f"unknown parent_id: {parent}")


def validate_event(
    validators: Sequence[EventValidator],
    prefix: Sequence[JourneyEvent],
    event: JourneyEvent,
    artifacts: LocalCasArtifactStore,
    *,
    reopening: bool = False,
) -> None:
    verify = artifacts.trust_artifact if reopening else artifacts.verify_artifact
    for reference in event.artifact_references:
        if reference.journey_id != event.journey_id:
            raise JourneyValidationError("artifact belongs to another Journey")
        if reference.source_event_id != event.event_id and not any(
            earlier.event_id == reference.source_event_id
            and reference in earlier.artifact_references
            for earlier in prefix
        ):
            raise JourneyValidationError("artifact is missing from its source event")
        verify(reference)
    run_event_validators(validators, prefix, event)


def validate_initial(
    journey_id: str,
    events: tuple[JourneyEvent, ...],
    validators: Sequence[EventValidator],
    artifacts: LocalCasArtifactStore,
) -> None:
    """Validate the whole first write before publishing any part of it."""
    if not events:
        raise JourneyValidationError("empty initial Journey")
    admitted: set[str] = set()
    for index, event in enumerate(events):
        if event.journey_id != journey_id:
            raise JourneyValidationError("initial events must belong to this Journey")
        validate_lineage(event, admitted)
        validate_event(validators, events[:index], event, artifacts)
        admitted.add(event.event_id)


def bundle_identity(
    events: Sequence[JourneyEvent], *, byte_count: int, log_sha: str
) -> JourneyBundleIdentity:
    if not events:
        raise JourneyValidationError("cannot compute bundle identity for an empty Journey")
    head = events[-1]
    identity = JourneyFileIdentity(
        journey_id=head.journey_id,
        event_count=len(events),
        byte_count=byte_count,
        journey_sha256=log_sha,
        head_event_id=head.event_id,
        head_event_type=head.event_type,
        head_sha256=event_content_digest(head),
    )
    manifest = canonical_json_digest(artifact_manifest(events))
    return JourneyBundleIdentity(
        journey=identity,
        artifact_manifest_sha256=manifest,
        bundle_sha256=compute_bundle_sha256(identity, manifest),
    )
