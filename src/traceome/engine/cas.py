"""Shared content-addressed storage. A stat check never counts as verifying bytes."""

import os
import stat
import threading
from collections import OrderedDict
from pathlib import Path

from traceome.domain.contracts import ARTIFACT_IO_POLICY, ArtifactIOPolicy, ContentId
from traceome.domain.events import ArtifactReference
from traceome.engine.errors import JourneyValidationError
from traceome.engine.persistence import (
    read_published,
    retain_immutable,
    retain_immutable_file,
    verify_published_sha256,
)


class LocalCasArtifactStore:
    """Thread-safe local SHA-256 content-addressed ``ArtifactStore`` (ADR 0002)."""

    def __init__(
        self,
        artifacts_dir: Path,
        *,
        policy: ArtifactIOPolicy = ARTIFACT_IO_POLICY,
        read_only: bool = False,
    ) -> None:
        self._artifacts_dir = Path(artifacts_dir)
        self._policy = policy
        self._read_only = read_only
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self._verified: dict[str, tuple[int, int, int, int]] = {}
        self._lock = threading.RLock()
        if not self._read_only:
            self._artifacts_dir.mkdir(parents=True, exist_ok=True)

    @property
    def artifacts_dir(self) -> Path:
        """Directory holding ``<sha256>`` immutable artifact files."""
        return self._artifacts_dir

    @property
    def policy(self) -> ArtifactIOPolicy:
        """The shared ``ArtifactIOPolicy`` governing chunking, caching and read verification."""
        return self._policy

    @property
    def cached_digests(self) -> frozenset[str]:
        """Digests currently pinned in the bounded in-memory verified-bytes LRU cache."""
        with self._lock:
            return frozenset(self._cache)

    def _artifact_path(self, content_id: ContentId) -> Path:
        return self._artifacts_dir / content_id.digest

    def _refuse_read_only(self) -> None:
        if self._read_only:
            raise JourneyValidationError("a read-only Journey snapshot never writes")

    def _cache_put(self, digest: str, content: bytes, stamp: tuple[int, int, int, int]) -> None:
        self._verified[digest] = stamp
        if len(content) > self._policy.max_cacheable_bytes:
            return
        self._cache.pop(digest, None)
        self._cache[digest] = content
        while len(self._cache) > self._policy.cache_limit:
            self._cache.popitem(last=False)

    def _stamp(self, reference: ArtifactReference) -> tuple[int, int, int, int]:
        cid = ContentId.parse(reference.artifact_id)
        try:
            info = os.lstat(self._artifact_path(cid))
        except FileNotFoundError as error:
            raise JourneyValidationError("referenced artifact is missing") from error
        except OSError as error:
            raise JourneyValidationError("referenced artifact cannot be read safely") from error
        if not stat.S_ISREG(info.st_mode):
            raise JourneyValidationError("referenced artifact is not a regular file")
        if info.st_size != reference.byte_count:
            raise JourneyValidationError("referenced artifact byte count does not match")
        return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size

    def trust_artifact(self, reference: ArtifactReference) -> None:
        """Check existence and size on reopen (ADR 0002)."""
        self._stamp(reference)

    def verify_artifact(self, reference: ArtifactReference) -> None:
        """Prove the bytes before admission, once per immutable file."""
        with self._lock:
            cid = ContentId.parse(reference.artifact_id)
            stamp = self._stamp(reference)
            if self._verified.get(cid.digest) == stamp:
                return
            path = self._artifact_path(cid)
            try:
                verify_published_sha256(
                    path,
                    cid.digest,
                    reference.byte_count,
                    chunk_bytes=self._policy.copy_chunk_bytes,
                )
            except FileNotFoundError as error:
                raise JourneyValidationError("referenced artifact is missing") from error
            except ValueError as error:
                raise JourneyValidationError(str(error)) from error
            except OSError as error:
                raise JourneyValidationError(
                    f"referenced artifact cannot be read safely: {error}"
                ) from error
            self._verified[cid.digest] = stamp

    def put_bytes(
        self,
        content: bytes,
        *,
        media_type: str,
        journey_id: str,
        source_event_id: str,
    ) -> ArtifactReference:
        """Retain exact bytes once by SHA-256 and return a validated ``ArtifactReference``."""
        self._refuse_read_only()
        with self._lock:
            cid = ContentId.of(content)
            reference = ArtifactReference(
                artifact_id=str(cid),
                byte_count=len(content),
                journey_id=journey_id,
                media_type=media_type,
                source_event_id=source_event_id,
            )
            try:
                retain_immutable(self._artifact_path(cid), content)
            except (ValueError, OSError) as error:
                raise JourneyValidationError(
                    f"failed to retain artifact safely: {error}"
                ) from error
            self._cache_put(cid.digest, content, self._stamp(reference))
            return reference

    def put_file(
        self,
        source_path: Path,
        *,
        media_type: str,
        journey_id: str,
        source_event_id: str,
    ) -> ArtifactReference:
        """Stream-retain a file of arbitrary size (e.g. multi-GB FASTQ) in O(1) RAM."""
        self._refuse_read_only()
        with self._lock:
            try:
                digest, byte_count = retain_immutable_file(
                    source_path,
                    self._artifacts_dir,
                    chunk_bytes=self._policy.copy_chunk_bytes,
                )
            except (ValueError, OSError) as error:
                raise JourneyValidationError(
                    f"failed to retain artifact file safely: {error}"
                ) from error
            ref = ArtifactReference(
                artifact_id=f"sha256:{digest}",
                byte_count=byte_count,
                journey_id=journey_id,
                media_type=media_type,
                source_event_id=source_event_id,
            )
            self._verified[digest] = self._stamp(ref)
            return ref

    def get_bytes(self, reference: ArtifactReference) -> bytes:
        """Check the digest on each uncached read. Keep only small verified values in memory."""
        with self._lock:
            cid = ContentId.parse(reference.artifact_id)
            stamp = self._stamp(reference)
            if self._verified.get(cid.digest) == stamp and cid.digest in self._cache:
                cached = self._cache[cid.digest]
                self._cache.move_to_end(cid.digest)
                return cached

            path = self._artifact_path(cid)
            try:
                content = read_published(path)
            except FileNotFoundError as error:
                raise JourneyValidationError("referenced artifact is missing") from error
            except OSError as error:
                raise JourneyValidationError(
                    f"referenced artifact cannot be read safely: {error}"
                ) from error

            if not reference.matches_bytes(content):
                raise JourneyValidationError(
                    "referenced artifact digest or byte count does not match"
                )
            self._cache_put(cid.digest, content, stamp)
            return content

    def exists(self, content_id: ContentId) -> bool:
        """Return whether ``content_id`` exists as a regular file in the CAS directory."""
        path = self._artifact_path(content_id)
        try:
            info = os.lstat(path)
        except OSError:
            return False
        return stat.S_ISREG(info.st_mode)
