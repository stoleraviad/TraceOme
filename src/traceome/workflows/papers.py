"""Record an extraction once and verify its exact text wherever a Journey quotes it."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Self
from uuid import uuid4

from pydantic import Field, StrictInt, model_validator

from traceome.domain.assembly_names import assembly_key, paper_builds
from traceome.domain.contracts import OneLine, StrictFrozenContract, Text, Uuid
from traceome.domain.events import ArtifactReference, JourneyEvent
from traceome.domain.grounding import (
    Cited,
    cited_in_source,
    gene_change_in_quote,
    holds,
    paper_identifier,
    site_in_quote,
)
from traceome.domain.handoffs import TargetSite
from traceome.domain.ports import ArtifactReader, ArtifactStore, JourneyStore, PaperDocument

PAPER_TEXT_EXTRACTED_EVENT = "PaperTextExtracted"


class ExtractedPaperText(StrictFrozenContract):
    media_type: OneLine
    page_count: StrictInt = Field(ge=1)
    text: Text


class PaperTextExtractedPayload(StrictFrozenContract):
    paper_index: StrictInt = Field(ge=0)
    media_type: OneLine
    page_count: StrictInt = Field(ge=1)
    char_count: StrictInt = Field(gt=0)
    inspection: Uuid | None = None
    pmcid: Annotated[OneLine, Field(pattern=r"^PMC[0-9]+$")] | None = None
    locator: OneLine | None = None

    @model_validator(mode="after")
    def _source(self) -> Self:
        if (self.pmcid is None) != (self.locator is None) or (self.pmcid is None) == (
            self.inspection is None
        ):
            raise ValueError("A paper must identify its input inspection or its external source")
        return self

    @classmethod
    def from_event(cls, event: JourneyEvent) -> Self:
        if event.event_type != PAPER_TEXT_EXTRACTED_EVENT or len(event.artifact_references) != 2:
            raise ValueError("Missing paper extraction or its two artifacts")
        source = cls.model_validate(event.payload)
        raw, text = event.artifact_references
        if (
            raw.journey_id != event.journey_id
            or text.journey_id != event.journey_id
            or text.source_event_id != event.event_id
            or text.media_type != "text/plain"
            or (source.pmcid and raw.source_event_id != event.event_id)
        ):
            raise ValueError("The paper artifacts belong to another extraction")
        return source


@dataclass(frozen=True, slots=True)
class PaperDocumentRecord:
    source_event_id: str
    extracted: ExtractedPaperText
    label: str


def record_extraction(
    journey: JourneyStore,
    artifacts: ArtifactStore,
    *,
    parent_event_id: str,
    paper_index: int,
    extracted: ExtractedPaperText,
    original: ArtifactReference | PaperDocument,
    inspection: str | None = None,
    pmcid: str | None = None,
) -> PaperDocumentRecord:
    event_id = str(uuid4())
    payload = PaperTextExtractedPayload(
        paper_index=paper_index,
        media_type=extracted.media_type,
        page_count=extracted.page_count,
        char_count=len(extracted.text),
        inspection=inspection,
        pmcid=pmcid,
        locator=original.locator if isinstance(original, PaperDocument) else None,
    )
    if isinstance(original, PaperDocument):
        raw = artifacts.put_bytes(
            original.content,
            media_type=original.media_type,
            journey_id=journey.journey_id,
            source_event_id=event_id,
        )
    else:
        raw = original
    text = artifacts.put_bytes(
        extracted.text.encode("utf-8"),
        media_type="text/plain",
        journey_id=journey.journey_id,
        source_event_id=event_id,
    )
    event = journey.append(
        PAPER_TEXT_EXTRACTED_EVENT,
        payload.model_dump(mode="json", exclude_none=True),
        parent_ids=(parent_event_id,),
        artifact_references=(raw, text),
        event_id=event_id,
    )
    return PaperDocumentRecord(event.event_id, extracted, pmcid or f"paper-{paper_index}")


def read_extraction(event: JourneyEvent, artifacts: ArtifactReader) -> PaperDocumentRecord:
    payload = PaperTextExtractedPayload.from_event(event)
    text = event.artifact_references[1]
    body = artifacts.get_bytes(text)
    if not text.matches_bytes(body):
        raise ValueError("The paper text does not match its recorded identity")
    words = body.decode("utf-8")
    if len(words) != payload.char_count:
        raise ValueError("The paper text differs from its recorded character count")
    return PaperDocumentRecord(
        event.event_id,
        ExtractedPaperText(
            media_type=payload.media_type, page_count=payload.page_count, text=words
        ),
        payload.pmcid or f"paper-{payload.paper_index}",
    )


def verify_paper_target(site: TargetSite, text: str, builds: frozenset[str]) -> None:
    """Check the structured site against its actual quote and assembly context."""
    cited, *context = site.citations
    quote = text[cited.start_offset : cited.end_offset]
    if any(c.source_event_id != cited.source_event_id for c in context):
        raise ValueError("A paper target cannot combine sources")
    names = tuple(value for value in (site.gene, site.change) if value)
    identifier = paper_identifier(site.label, quote)
    if identifier in names:
        identifier = None
    if identifier:
        names = (*names, identifier)
    if site.position is not None and site.contig:
        if not site_in_quote(
            text,
            site.contig,
            site.position,
            site.ref,
            site.alt,
            names=names,
            span=(cited.start_offset, cited.end_offset),
        ):
            raise ValueError(
                f"Cite {site.contig}:{site.position} with the full REF and ALT when written, "
                "and any gene, change or identifier in one statement. Leave uncertain associations out."
            )
    elif site.gene and not gene_change_in_quote(quote, site.gene, site.change, identifier):
        raise ValueError("Cite the stated gene, change and identifier together in one statement.")
    if assembly := site.stated_assembly:
        local = holds(cited.line, assembly)
        if not local and not any(c.value == assembly for c in context):
            raise ValueError(f"Missing paper evidence for assembly {assembly!r}")
        if (paper_builds(cited.line) if local else builds) - {assembly_key(assembly)}:
            raise ValueError(
                "Several builds or a different build in the source. Use an unambiguous site line or leave stated_assembly null."
            )


def verify_citations(
    citations: Sequence[Cited],
    events: Mapping[str, JourneyEvent],
    artifacts: ArtifactReader,
    *,
    sites: Iterable[TargetSite],
) -> None:
    """Check each quoted span against the saved extraction. Read each cited paper once."""
    targets: dict[str, list[TargetSite]] = {}
    by_source: dict[str, set[Cited]] = {}
    for site in sites:
        if site.source == "paper_discovered":
            uid = site.citations[0].source_event_id
            targets.setdefault(uid, []).append(site)
            by_source.setdefault(uid, set()).update(site.citations)
    for citation in citations:
        by_source.setdefault(citation.source_event_id, set()).add(citation)
    for uid, group in by_source.items():
        event = events.get(uid)
        if event is None:
            raise ValueError("Missing source for a recorded citation")
        words = read_extraction(event, artifacts).extracted.text
        if not all(cited_in_source(c, words, uid) for c in group):
            raise ValueError("A paper quote does not match its source")
        builds = paper_builds(words)
        for site in targets.get(uid, ()):
            verify_paper_target(site, words, builds)
