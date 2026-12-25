"""Keep agent notes, evidence references and artifact integrity checks distinct."""

import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Final

from pydantic import AfterValidator, Field, StrictInt

from traceome.domain.contracts import (
    NULL_LIKE_TEXTS,
    Digest,
    JsonTuple,
    NullLikeAsNone,
    OneLine,
    StrictFrozenContract,
    Text,
    Uuid,
)
from traceome.domain.events import JourneyEvent
from traceome.domain.vocab import ArtifactAction, ArtifactActor, IntegrityCheck

_CAMEL_1_RE = re.compile(r"([a-z])([A-Z])")
_CAMEL_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_ALNUM_BOUNDARY_RE = re.compile(r"([a-zA-Z])([0-9])|([0-9])([a-zA-Z])")
_SEP_RE = re.compile(r"[_\-/|().,:;]+")
_SPACE_RE = re.compile(r"\s+")

_CLINICAL_VERDICT_RE = re.compile(
    r"\b(?:"
    r"likely\s*pathogenic|"
    r"pathogenic|"
    r"pathogenicity|"
    r"likely\s*benign|"
    r"benign|"
    r"vus|"
    r"uncertain\s+significance|"
    r"diagnosed|"
    r"diagnosis|"
    r"disease\s*causing|"
    r"disease\s*associated|"
    r"deleterious|"
    r"causative|"
    r"acmg"
    r")\b",
    re.IGNORECASE,
)


def normalize_guard_text(text: str) -> str:
    """Normalize camelCase, digit boundaries, and punctuation/separators (incl. ``|``) to spaces."""
    step = _CAMEL_1_RE.sub(r"\1 \2", text)
    step = _CAMEL_2_RE.sub(r"\1 \2", step)
    step = _ALNUM_BOUNDARY_RE.sub(
        lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}", step
    )
    step = _SEP_RE.sub(" ", step)
    return _SPACE_RE.sub(" ", step).strip().lower()


def find_clinical_verdict_violation(text: str) -> str | None:
    """Return the matched forbidden clinical/ACMG verdict term, or ``None`` if factual."""
    if not text or not text.strip():
        return None
    normalized = normalize_guard_text(text)
    match = _CLINICAL_VERDICT_RE.search(normalized)
    return match.group(0) if match is not None else None


PLACEHOLDER_NOTES: Final[frozenset[str]] = NULL_LIKE_TEXTS | frozenset(
    {"-", "--", "...", "tbd", "undefined", "nothing"}
)
"""Texts a model writes when it has nothing to say; never a note (m19 Gate 2 reason "None")."""


def note_problem(text: str | None) -> str | None:
    """Return why ``text`` cannot be an agent note (empty or a placeholder), else ``None``."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "the note is empty"
    if cleaned.casefold() in PLACEHOLDER_NOTES or cleaned.strip(" .").casefold() in (
        PLACEHOLDER_NOTES
    ):
        return f"the note {cleaned!r} is a placeholder, not a note"
    return None


def require_note(text: str) -> str:
    problem = note_problem(text)
    if problem is not None:
        raise ValueError(f"{problem}; write what you mean, or leave an optional note out")
    return text


NoteText = Annotated[Text, AfterValidator(require_note)]
"""Agent-written note text (ADR 0007): refused when empty or a placeholder. Every model-facing note
field and tool argument uses it, so a bad note is a validation retry, then a ``semantic`` fault."""

MaybeNoteText = Annotated[NoteText | None, NullLikeAsNone]
"""An optional agent note: a null-like text (``"None"``) reads as no note, not a retry (F13)."""


class FactReference(StrictFrozenContract):
    """A value inserted by code from a named field of the reviewed evidence."""

    path: OneLine
    value: OneLine
    support_digest: Digest | None = Field(default=None, exclude_if=lambda v: v is None)


FactReferences = JsonTuple[FactReference]


class AgentNote(StrictFrozenContract):
    """Agent-written words, tagged with their author and run (PROSE: never a key or a fact)."""

    role: OneLine
    """The agent role that wrote it (``AgentRole`` in the workflows; the generic loop is open)."""
    text: NoteText
    run_event_id: Uuid
    references: FactReferences = Field(default=(), exclude_if=lambda refs: not refs)


AgentNoteTuple = JsonTuple[AgentNote]


def agent_note(role: str, text: str | None, run_event_id: str) -> AgentNote | None:
    """Build a note from ``text``, or ``None`` when it is empty or a placeholder."""
    if text is None or note_problem(text) is not None:
        return None
    return AgentNote(role=role, text=text.strip(), run_event_id=run_event_id)


def crc_check(crc32c: str | None) -> IntegrityCheck:
    """The check a CRC32C allows: whole-object ``crc32c_full``, multipart ``crc32c_composite``
    (``<b64>-<parts>``), or ``byte_count_only`` when absent."""
    if not crc32c:
        return "byte_count_only"
    return "crc32c_composite" if "-" in crc32c else "crc32c_full"


class ArtifactLineRecord(StrictFrozenContract):
    """One step's record for one object: what was done, which check gated it and who ran it."""

    location: OneLine
    action: ArtifactAction
    check: IntegrityCheck
    actor: ArtifactActor
    byte_count: StrictInt | None = Field(default=None, ge=0)
    crc32c: OneLine | None = None
    sha256: OneLine | None = None


ArtifactLineRecords = JsonTuple[ArtifactLineRecord]


class ArtifactLine(ArtifactLineRecord):
    """A card line: the record plus the event that recorded it."""

    event_id: Uuid
    event_type: OneLine


class ArtifactCard(StrictFrozenContract):
    """Everything the Journey recorded about one trusted object, oldest line first (derived)."""

    location: OneLine
    lines: JsonTuple[ArtifactLine]

    @property
    def latest(self) -> ArtifactLine:
        return self.lines[-1]


class _ArtifactHistory(StrictFrozenContract):
    artifact_lines: ArtifactLineRecords = ()


class ArtifactIndex:
    """One pass over a Journey: every object's ``ArtifactCard`` keyed by location (ADR 0007)."""

    def __init__(self, cards: Mapping[str, ArtifactCard]) -> None:
        self._cards = dict(cards)

    @classmethod
    def from_events(cls, events: Sequence[JourneyEvent]) -> "ArtifactIndex":
        lines: dict[str, list[ArtifactLine]] = {}
        for event in events:
            history = _ArtifactHistory.model_validate(event.payload, extra="ignore")
            for record in history.artifact_lines:
                lines.setdefault(record.location, []).append(
                    ArtifactLine(
                        **record.model_dump(),
                        event_id=event.event_id,
                        event_type=event.event_type,
                    )
                )
        return cls({loc: ArtifactCard(location=loc, lines=tuple(ls)) for loc, ls in lines.items()})

    @property
    def cards(self) -> tuple[ArtifactCard, ...]:
        """Every card, in the order its object was first recorded."""
        return tuple(self._cards.values())

    def card(self, location: str) -> ArtifactCard | None:
        return self._cards.get(location)
