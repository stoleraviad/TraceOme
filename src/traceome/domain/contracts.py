"""Define shared validation, canonical encodings and content identities."""

import base64
import hashlib
import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Final, Self, TypeVar

import crc32c as _crc32c  # type: ignore[import-untyped]
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

from traceome.domain.immutable import ReadOnlyDict


class FrozenContract(BaseModel):
    """Reject extra fields and freeze attribute assignment, with Pydantic coercion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    def validated_copy(self, *, update: Mapping[str, Any]) -> Self:
        """Return a copy with ``update`` applied and full Pydantic validation re-run."""
        data = {name: getattr(self, name) for name in type(self).model_fields}
        data.update(update)
        return type(self).model_validate(data)


class StrictFrozenContract(FrozenContract):
    """Reject extra fields, freeze attribute assignment, and require strict validation."""

    model_config = ConfigDict(strict=True)


class LlmOutputContract(StrictFrozenContract):
    """Owning base for structured LLM output models; every field must declare ``Field(description=...)``."""


def coerce_list_to_tuple(value: Any) -> Any:
    """Coerce JSON-decoded ``list`` values to immutable ``tuple`` in strict models."""
    return tuple(value) if isinstance(value, list) else value


_Item = TypeVar("_Item")
JsonTuple = Annotated[tuple[_Item, ...], BeforeValidator(coerce_list_to_tuple)]
NonEmptyTuple = Annotated[
    tuple[_Item, ...], Field(min_length=1), BeforeValidator(coerce_list_to_tuple)
]


def is_uuid(value: Any) -> bool:
    """Return whether ``value`` is a canonical lowercase hyphenated UUID string."""
    if not isinstance(value, str):
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def canonical_uuid(value: Any, name: str = "value") -> str:
    """Return ``value`` if it is a canonical UUID string; otherwise raise ``ValueError``."""
    if not is_uuid(value):
        raise ValueError(f"{name} must be a canonical UUID")
    return value


def _validate_uuid(value: str, info: ValidationInfo) -> str:
    return canonical_uuid(value, info.field_name or "value")


Uuid = Annotated[StrictStr, AfterValidator(_validate_uuid)]
"""Canonical lowercase hyphenated UUID string; intentionally adds no JSON Schema
regex/format rule so LLM tool schemas stay concise."""

DIGEST_PATTERN = r"^[0-9a-f]{64}$"
PREFIXED_DIGEST_PATTERN = r"^[a-z0-9]+(?:-[a-z0-9]+)*:[0-9a-f]{64}$"
_PREFIX = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_HEX = re.compile(r"[0-9a-f]{64}")

Digest = Annotated[StrictStr, Field(pattern=DIGEST_PATTERN)]
"""64 lowercase hex characters (a SHA-256 hex digest)."""

PrefixedDigest = Annotated[StrictStr, Field(pattern=PREFIXED_DIGEST_PATTERN)]
"""Generic namespaced SHA-256 digest of the form ``<kebab-prefix>:<64-lowercase-hex>``.

When a contract requires one specific digest kind, define a static per-kind alias
(see ``ArtifactProofId`` below) so Pydantic validates the exact prefix at runtime on
model fields while remaining statically valid in Pyright. (If static nominal separation
in Pyright is ever required, wrap with ``typing.NewType``.)
"""

ArtifactProofId = Annotated[StrictStr, Field(pattern=r"^artifact-proof:[0-9a-f]{64}$")]
"""Static per-kind prefixed digest for ``ArtifactProof.proof_id``."""


def _validate_prefix(prefix: str) -> str:
    if not isinstance(prefix, str) or not _PREFIX.fullmatch(prefix):
        raise ValueError("a digest prefix must be a lowercase kebab-case kind name")
    return prefix


def is_digest(value: Any, prefix: str | None = None) -> bool:
    """Return whether ``value`` is a 64-hex SHA-256 digest (after ``<prefix>:`` if given)."""
    head = f"{_validate_prefix(prefix)}:" if prefix is not None else None
    if not isinstance(value, str):
        return False
    if head is not None:
        if not value.startswith(head):
            return False
        value = value[len(head) :]
    return _HEX.fullmatch(value) is not None


TEXT_PATTERN = r"^\S(?:[\s\S]*\S)?$"
ONE_LINE_PATTERN = r"^[^\s\x00](?:[^\r\n\x00]*[^\s\x00])?$"
TEXT_WORDS = "Not blank, with no leading or trailing whitespace."
ONE_LINE_WORDS = "One line: not blank, with no leading or trailing whitespace and no line break."


def is_text(value: str) -> bool:
    """Return whether ``value`` is non-empty and unchanged by ``str.strip()``."""
    return bool(value) and value.strip() == value


def is_one_line(value: str) -> bool:
    """Return whether ``value`` is ``Text`` containing no ``\\r``, ``\\n``, or NUL."""
    return is_text(value) and not any(char in value for char in "\r\n\0")


def validate_text(value: str) -> str:
    """Pydantic ``AfterValidator`` enforcing ``is_text`` (handles ASCII U+001C–U+001F)."""
    if not is_text(value):
        raise ValueError("must be non-empty with no leading or trailing whitespace")
    return value


def validate_one_line(value: str) -> str:
    """Pydantic ``AfterValidator`` enforcing ``is_one_line``."""
    if not is_one_line(value):
        raise ValueError("must be one non-empty line with no leading or trailing whitespace")
    return value


Text = Annotated[
    StrictStr,
    StringConstraints(min_length=1, pattern=TEXT_PATTERN),
    AfterValidator(validate_text),
]
"""Non-empty text with no leading or trailing whitespace; may span multiple lines.

For a length-bounded variant, place ``StringConstraints(min_length=1, max_length=n,
pattern=TEXT_PATTERN)`` before ``AfterValidator(validate_text)``.
"""

OneLine = Annotated[
    StrictStr,
    StringConstraints(min_length=1, pattern=ONE_LINE_PATTERN),
    AfterValidator(validate_one_line),
]
"""Single-line non-empty text with no leading/trailing whitespace, line breaks, or NUL.

For a length-bounded variant, place ``StringConstraints(min_length=1, max_length=n,
pattern=ONE_LINE_PATTERN)`` before ``AfterValidator(validate_one_line)``.
"""

BUCKET_NAME_RE: Final = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
"""An S3 bucket name: one lowercase component (never a path, ``.`` or ``..``)."""
BucketName = Annotated[OneLine, Field(pattern=f"^{BUCKET_NAME_RE.pattern}$")]

OneLineTuple = JsonTuple[OneLine]
"""Immutable tuple of ``OneLine`` values coerced from JSON lists."""

NULL_LIKE_TEXTS: Final[frozenset[str]] = frozenset({"", "none", "null", "nil", "n/a", "na"})
"""Texts a model sends for "no value" in an optional field (F13: ``prebuilt_index_id="None"``)."""


def none_if_null_like(value: Any) -> Any:
    """Read a null-like text (``NULL_LIKE_TEXTS``, any case or padding) as ``None``."""
    if isinstance(value, str) and value.strip().casefold() in NULL_LIKE_TEXTS:
        return None
    return value


NullLikeAsNone = BeforeValidator(none_if_null_like)
"""Put on every optional field of an ``LlmOutputContract``: ``"None"`` is no value, not a retry."""

MaybeOneLine = Annotated[OneLine | None, NullLikeAsNone]
"""An optional ``OneLine`` a model fills: a null-like text reads as ``None``."""


def canonical_json(value: object) -> str:
    """Render deterministic compact UTF-8 JSON (sorted keys, no NaN/Infinity)."""
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_bytes(value: bytes) -> str:
    """Return the lowercase 64-hex SHA-256 digest of exact bytes."""
    return hashlib.sha256(value).hexdigest()


def crc32c_base64(value: bytes) -> str:
    """Return the S3-style base64 big-endian CRC32C (Castagnoli) of exact bytes."""
    return base64.b64encode(_crc32c.crc32c(value).to_bytes(4, "big")).decode("ascii")


def canonical_json_digest(value: object) -> str:
    """Hash the canonical UTF-8 JSON representation of ``value``."""
    return sha256_bytes(canonical_json(value).encode("utf-8"))


InputsDigest = Annotated[dict[StrictStr, Digest], AfterValidator(ReadOnlyDict)]
"""A derived fact remains current while each named input has the same digest."""


def changed_inputs(previous: Mapping[str, object], current: Mapping[str, str]) -> tuple[str, ...]:
    """Names of ``current`` inputs the previous fact read with another digest or never read."""
    return tuple(name for name, digest in current.items() if previous.get(name) != digest)


def prefixed_digest(prefix: str, value: object) -> str:
    """Return ``<prefix>:<canonical_json_digest(value)>``."""
    return f"{_validate_prefix(prefix)}:{canonical_json_digest(value)}"


def mint_id(prefix: str | None, model: BaseModel, *id_fields: str) -> str:
    """Compute a content-derived identity from ``model`` excluding ``id_fields``."""
    digest_hex = canonical_json_digest(model.model_dump(mode="json", exclude=set(id_fields)))
    return digest_hex if prefix is None else f"{_validate_prefix(prefix)}:{digest_hex}"


_CONTROL_EXCEPT_NEWLINE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")


def shown_to_model(value: object) -> object:
    """Replace non-newline ASCII control characters with single spaces for safe LLM JSON."""
    if isinstance(value, str):
        return _CONTROL_EXCEPT_NEWLINE.sub(" ", value)
    if isinstance(value, dict):
        return {shown_to_model(k): shown_to_model(v) for k, v in value.items()}
    if isinstance(value, list):
        return [shown_to_model(item) for item in value]
    return value


CONTENT_ID_PATTERN = r"^sha256:[0-9a-f]{64}$"
_CONTENT_ID_PREFIX = "sha256:"


@dataclass(frozen=True, slots=True)
class ContentId:
    """Immutable ``sha256:<digest>`` content identifier for exact bytes."""

    digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.digest, str) or not is_digest(self.digest):
            raise ValueError("content id digest must be 64 lowercase hex characters")

    @classmethod
    def of(cls, content: bytes) -> "ContentId":
        """Compute the ``ContentId`` of exact bytes."""
        return cls(sha256_bytes(content))

    @classmethod
    def parse(cls, value: str) -> "ContentId":
        """Parse a ``sha256:<digest>`` string into a ``ContentId``."""
        if not isinstance(value, str) or not value.startswith(_CONTENT_ID_PREFIX):
            raise ValueError("content id must use sha256")
        return cls(value.removeprefix(_CONTENT_ID_PREFIX))

    def __str__(self) -> str:
        return _CONTENT_ID_PREFIX + self.digest


_CRC32C_PATTERN = r"^[A-Za-z0-9+/]{6}==(?:-[1-9][0-9]*)?$"
_FULL_CRC32C_PATTERN = r"^[A-Za-z0-9+/]{6}==$"
Crc32cChecksum = Annotated[StrictStr, Field(pattern=_CRC32C_PATTERN)]
"""Base64-encoded 32-bit CRC32C checksum (optional S3 multipart ``-N`` composite suffix)."""
FullCrc32cChecksum = Annotated[StrictStr, Field(pattern=_FULL_CRC32C_PATTERN)]
"""Whole-object base64-encoded 32-bit CRC32C checksum (no multipart ``-N`` suffix)."""

ServerChecksum = Annotated[StrictStr, Field(pattern=r"^(?:crc32|crc64nvme):[A-Za-z0-9+/]+={0,2}$")]
"""Store-provided full-object checksum in algorithm:base64 form."""


class ArtifactIdentity(StrictFrozenContract):
    """Exact byte length and transfer/content checksum(s) of a verified artifact.

    Bulk multi-GB genomic blobs verify once at transfer edges via hardware ``crc32c``;
    small local CAS files and canonical JSON payloads use ``sha256``. At least one
    checksum is required.
    """

    byte_count: StrictInt = Field(gt=0)
    sha256: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    crc32c: Crc32cChecksum | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _require_at_least_one_checksum(self) -> "ArtifactIdentity":
        if self.sha256 is None and self.crc32c is None:
            raise ValueError("ArtifactIdentity requires at least one of sha256 or crc32c")
        return self


class ArtifactProof(StrictFrozenContract):
    """Exact created content and placement proof (ADR 0029; proof never grants authority).

    ``expected_identity`` is intentionally required (no default): passing ``None`` explicitly
    records that the producer established an acquired identity without an independent upstream
    comparison.
    """

    identity: ArtifactIdentity
    location: OneLine
    producer: OneLine
    expected_identity: ArtifactIdentity | None
    source_proof: OneLine | None = None

    @model_validator(mode="after")
    def _verify_expected_identity(self) -> "ArtifactProof":
        if self.expected_identity is not None and self.expected_identity != self.identity:
            raise ValueError("artifact identity differs from independent expectation")
        return self

    @property
    def proof_id(self) -> ArtifactProofId:
        """Deterministic content-addressed identifier for this proof."""
        return prefixed_digest("artifact-proof", self.model_dump(mode="json"))


MIB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ArtifactIOPolicy:
    """The cache size only controls retention. Every uncached local read checks its digest."""

    copy_chunk_bytes: int = 1 * MIB
    worker_stream_chunk_bytes: int = 16 * MIB
    cache_limit: int = 64
    max_cacheable_bytes: int = 16 * MIB

    def __post_init__(self) -> None:
        if isinstance(self.cache_limit, bool) or self.cache_limit < 1:
            raise ValueError("cache_limit must be a positive integer")
        if self.copy_chunk_bytes < 4096:
            raise ValueError("copy_chunk_bytes must be at least 4096")
        if self.worker_stream_chunk_bytes < 4096:
            raise ValueError("worker_stream_chunk_bytes must be at least 4096")
        if self.max_cacheable_bytes < 0:
            raise ValueError("max_cacheable_bytes must be >= 0")


ARTIFACT_IO_POLICY = ArtifactIOPolicy()
"""Process-wide default ``ArtifactIOPolicy`` (single source for every artifact I/O constant)."""
