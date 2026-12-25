"""Append, verify and recover local Journey files and their artifacts."""

import hashlib
import threading
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import JsonValue

from traceome.domain.contracts import (
    ARTIFACT_IO_POLICY,
    ArtifactIOPolicy,
    canonical_json,
    canonical_uuid,
    sha256_bytes,
)
from traceome.domain.events import (
    ArtifactReference,
    JourneyBundleIdentity,
    JourneyEvent,
)
from traceome.domain.ports import EventValidator
from traceome.engine.cas import LocalCasArtifactStore
from traceome.engine.errors import (
    EventValidationError,
    JourneyAlreadyExists,
    JourneyChanged,
    JourneyValidationError,
)
from traceome.engine.journal import (
    CasArtifactMixin,
    bundle_identity,
    decode_canonical_event,
    make_event,
    validate_event,
    validate_initial,
    validate_lineage,
)
from traceome.engine.persistence import (
    append_durable,
    publish_once,
    read_published,
)
from traceome.observability import log_event, traced_span


class LocalFileStore(CasArtifactMixin):
    """A POSIX Journey log and content-addressed artifact store.

    Read-only snapshots tolerate one incomplete trailing line. Writers load strictly.
    A snapshot diverges when more bytes exist beyond its complete prefix.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        journey_id: str | None = None,
        validators: Sequence[EventValidator] = (),
        policy: ArtifactIOPolicy = ARTIFACT_IO_POLICY,
        snapshot: bool = False,
    ) -> None:
        if journey_id is not None:
            journey_id = canonical_uuid(journey_id, "journey_id")

        self._run_dir = Path(run_dir)
        self._log_path = self._run_dir / "journey.jsonl"
        self._cas = LocalCasArtifactStore(
            self._run_dir / "artifacts" / "sha256",
            policy=policy,
            read_only=snapshot,
        )
        self._validators: tuple[EventValidator, ...] = tuple(validators)
        self._snapshot = snapshot
        self._lock = threading.RLock()
        self._events: list[JourneyEvent] = []
        self._by_id: dict[str, JourneyEvent] = {}
        self._journey_id: str = ""
        self._log_byte_count: int = 0
        self._log_hasher = hashlib.sha256()

        if self._log_path.exists() or self._log_path.is_symlink():
            with traced_span("traceome.engine.load_journey"):
                self._load_existing(journey_id)
        elif snapshot:
            raise JourneyValidationError("no Journey log to snapshot")
        else:
            self._journey_id = journey_id if journey_id is not None else str(uuid.uuid4())

    @property
    def run_dir(self) -> Path:
        """Root directory holding ``journey.jsonl`` and ``artifacts/``."""
        return self._run_dir

    @property
    def journey_id(self) -> str:
        """Canonical UUID of the Journey managed by this store."""
        return self._journey_id

    @property
    def policy(self) -> ArtifactIOPolicy:
        """The shared ``ArtifactIOPolicy`` governing chunking, caching and read verification."""
        return self._cas.policy

    @property
    def cached_digests(self) -> frozenset[str]:
        """Digests currently pinned in the bounded in-memory verified-bytes LRU cache."""
        return self._cas.cached_digests

    def _record_admitted_bytes(self, chunk: bytes) -> None:
        self._log_byte_count += len(chunk)
        self._log_hasher.update(chunk)

    def _load_existing(self, expected_journey_id: str | None) -> None:
        try:
            raw = read_published(self._log_path, journal=True)
        except OSError as error:
            raise JourneyValidationError(f"cannot read Journey log safely: {error}") from error

        if self._log_byte_count:
            if sha256_bytes(raw[: self._log_byte_count]) != self._log_hasher.hexdigest():
                raise JourneyValidationError("Journey log no longer extends the admitted prefix")
            raw = raw[self._log_byte_count :]
        if self._snapshot:
            # External constraint: concurrent append may expose a trailing line without a newline.
            raw = raw[: raw.rfind(b"\n") + 1]

        if not raw:
            if expected_journey_id is None:
                raise JourneyValidationError("existing Journey log is empty and has no journey_id")
            self._journey_id = expected_journey_id
            return

        if not raw.endswith(b"\n"):
            raise JourneyValidationError("corrupt Journey log: missing trailing newline")

        lines = raw[:-1].split(b"\n")
        for index, raw_line in enumerate(lines, start=1):
            if not raw_line:
                raise JourneyValidationError(f"corrupt Journey log: empty line at {index}")
            try:
                line_text = raw_line.decode("utf-8")
            except UnicodeDecodeError as error:
                raise JourneyValidationError(
                    f"corrupt Journey log: invalid JSON at line {index}"
                ) from error
            event = decode_canonical_event(
                line_text,
                source="log",
                location=f"line {index}",
                expected_journey_id=self._journey_id or None,
            )

            if not self._journey_id:
                if expected_journey_id is not None and event.journey_id != expected_journey_id:
                    raise JourneyValidationError(
                        f"Journey journey_id mismatch: expected {expected_journey_id}, "
                        f"found {event.journey_id}"
                    )
                self._journey_id = event.journey_id

            self._validate_candidate(event, reopening=True)
            self._events.append(event)
            self._by_id[event.event_id] = event
            self._record_admitted_bytes(raw_line + b"\n")

    def _observe_growth(self) -> None:
        if self._snapshot:
            return
        try:
            size = self._log_path.stat(follow_symlinks=False).st_size
        except FileNotFoundError:
            if self._log_byte_count:
                raise JourneyValidationError("The admitted Journey disappeared") from None
            return
        if size != self._log_byte_count:
            self._load_existing(self.journey_id)

    def _refuse_snapshot_write(self) -> None:
        if self._snapshot:
            raise JourneyValidationError("a read-only Journey snapshot never writes")

    def _validate_candidate(self, candidate: JourneyEvent, *, reopening: bool = False) -> None:
        validate_lineage(candidate, self._by_id)
        validate_event(
            self._validators, tuple(self._events), candidate, self._cas, reopening=reopening
        )

    def _cas_store(self) -> LocalCasArtifactStore:
        return self._cas

    def initialize(self, events: tuple[JourneyEvent, ...]) -> None:
        """Make the opening events visible in one atomic publish."""
        self._refuse_snapshot_write()
        with self._lock:
            validate_initial(self.journey_id, events, self._validators, self._cas)
            data = b"".join(
                canonical_json(e.model_dump(mode="json")).encode() + b"\n" for e in events
            )
            try:
                publish_once(self._log_path, data)
            except FileExistsError as exc:
                raise JourneyAlreadyExists("The Journey already exists") from exc
            self._events.extend(events)
            self._by_id.update((e.event_id, e) for e in events)
            self._record_admitted_bytes(data)
        for event in events:
            log_event(event)

    def append(
        self,
        event_type: str,
        payload: Mapping[str, JsonValue],
        *,
        parent_ids: Sequence[str] = (),
        artifact_references: Sequence[ArtifactReference] = (),
        occurred_at: str | None = None,
        event_id: str | None = None,
        expected_count: int | None = None,
    ) -> JourneyEvent:
        """Validate structurally and via injected validators, then durably append one event."""
        self._refuse_snapshot_write()
        with self._lock:
            self._observe_growth()
            if expected_count is not None and len(self._events) != expected_count:
                raise JourneyChanged("The Journey changed before append")
            candidate = make_event(
                self._journey_id,
                event_type,
                payload,
                event_id=event_id,
                occurred_at=occurred_at,
                parent_ids=parent_ids,
                artifact_references=artifact_references,
            )
            self._validate_candidate(candidate)
            line = canonical_json(candidate.model_dump(mode="json")).encode("utf-8") + b"\n"
            append_durable(self._log_path, line, expected_bytes=self._log_byte_count)
            self._events.append(candidate)
            self._by_id[candidate.event_id] = candidate
            self._record_admitted_bytes(line)
        log_event(candidate)
        return candidate

    def events(self) -> tuple[JourneyEvent, ...]:
        """Return all admitted events in exact append order."""
        with self._lock:
            self._observe_growth()
            return tuple(self._events)

    def get_event(self, event_id: str) -> JourneyEvent | None:
        """Return the admitted event with ``event_id``, or ``None`` if absent."""
        with self._lock:
            self._observe_growth()
            return self._by_id.get(event_id)

    def head(self) -> JourneyEvent | None:
        """Return the most recently appended event, or ``None`` if empty."""
        with self._lock:
            self._observe_growth()
            return self._events[-1] if self._events else None

    def bundle_identity(self) -> JourneyBundleIdentity:
        """Compute the cryptographic identity of ``journey.jsonl`` and its artifact manifest."""
        with self._lock:
            if not self._events:
                raise JourneyValidationError("cannot compute bundle identity for an empty Journey")
            try:
                raw_log = read_published(self._log_path, journal=True)
            except OSError as error:
                raise JourneyValidationError(f"cannot read Journey log safely: {error}") from error
            log_sha = sha256_bytes(raw_log)
            if len(raw_log) != self._log_byte_count or log_sha != self._log_hasher.hexdigest():
                raise JourneyValidationError(
                    "Journey log on disk diverged from admitted in-memory state"
                )
            return bundle_identity(self._events, byte_count=len(raw_log), log_sha=log_sha)


__all__ = [
    "EventValidationError",
    "JourneyValidationError",
    "LocalFileStore",
]
