"""Flag references and verified item-reply evidence pages bound to recorded observations."""

import re
from collections.abc import Iterable, Sequence
from typing import Literal, Self, TypedDict

from pydantic import Field, StrictBool, model_validator

from traceome.domain.assembly_names import ASSEMBLY_NAME_ALIASES
from traceome.domain.contracts import LlmOutputContract, OneLine, StrictFrozenContract, Text
from traceome.domain.observations import (
    InvestigationTable,
    LimitCheck,
    ObservationThresholds,
    ObservedTargetRow,
)
from traceome.domain.provenance import AgentNote, FactReference, FactReferences, require_note
from traceome.domain.publication import finding_label
from traceome.workflows.evidence.facts import (
    Row,
    block_limits,
    coverage_statement,
    expected_alt_listed,
    expected_call_statement,
    file_filters,
    genotype_indices,
    read_counts,
    record_details,
    record_location,
    recorded_genotype,
    row_status,
)

_FIELD_LABELS = {
    "depth": "File DP",
    "genotype_quality": "File GQ",
    "genotype": "File GT",
    "record_kind": "Record kind",
    "status": "Outcome",
    "verdict": "Identity check",
    "allele_concordance": "Allele comparison",
}
_ASSEMBLY_NAMES = frozenset(ASSEMBLY_NAME_ALIASES) | frozenset(ASSEMBLY_NAME_ALIASES.values())
FLAG_REFERENCE_GUIDE = (
    "A flag reason is one complete reference or a brief comment without numbers or braces. "
    "Use {item.evidence} for the check, cited source and recorded fields. "
    "Use {item.coverage} for coverage and {item.expected_call} for the named allele. "
    "Use {item.depth} or {item.genotype_quality} alone for a recorded measurement."
)


def value_range(values: Sequence[int]) -> str:
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def finding_reference(row: Row) -> str | None:
    """Name the complete observation required in a flag or exception note, if any."""
    if row.status == "no_coverage" or row.record_kind == "overlap":
        return "{item.coverage}"
    if row.status == "different_allele_or_anomaly" and expected_call_statement(row) is not None:
        return "{item.expected_call}"
    if (row.status == "low_confidence" and row.citations) or (
        row.verdict != "verified" and check_reason(row)
    ):
        return "{item.evidence}"
    return None


def check_reason(row: Row) -> str | None:
    note = row.resolution_note if isinstance(row, ObservedTargetRow) else row.note
    reason = note or row.translation_note
    return " ".join(reason.split()) if reason else None


def source_line(row: Row) -> str | None:
    """Only a unique current citation can stand in for this item's source."""
    lines = {(c.source_event_id, c.line) for c in row.citations}
    return next(iter(lines))[1] if len(lines) == 1 else None


def item_evidence(row: Row, limits: ObservationThresholds) -> str:
    """Keep the source separate from the recorded file fields and the limits on their use."""
    parts = [finding_label(row_status(row))]
    if row.citations:
        line = source_line(row)
        if line and len(line) <= 240:
            parts.append(f"Source «{line}»")
        else:
            parts.append("See the source lines on this item")
    if row.verdict != "verified":
        parts.append("Not checked")
        if reason := check_reason(row):
            parts.append(reason)
    elif row.record_kind == "none":
        parts.append("No covering record")
    else:
        parts.extend(record_details(row))
        parts.append(f"File GT {row.genotype or 'not recorded'}")
        for field, value, minimum in (
            ("DP", row.depth, limits.minimum_depth),
            ("GQ", row.genotype_quality, limits.minimum_genotype_quality),
        ):
            if value is None:
                parts.append(f"{field} not recorded")
            else:
                parts.append(f"{field} {value}" + (f" (< {minimum})" if value < minimum else ""))
    return " · ".join(parts)


class BoundText(StrictFrozenContract):
    text: Text
    references: FactReferences

    def note(self, role: str, run_id: str, *, prefix: str = "") -> AgentNote:
        return AgentNote(
            role=role, text=prefix + self.text, references=self.references, run_event_id=run_id
        )


def _statement(row: Row, field: str, limits: ObservationThresholds) -> str | None:
    match field:
        case "position":
            return f"Target position {row.position_label}" if row.position_label else None
        case "coverage":
            return coverage_statement(row)
        case "expected_call":
            return expected_call_statement(row)
        case "evidence":
            return item_evidence(row, limits)
        case "source":
            line = source_line(row)
            return f"Source «{line}»" if line else None
        case "status":
            return f"Outcome · {finding_label(row_status(row))}"
    if field in _FIELD_LABELS and (value := getattr(row, field)) is not None:
        return f"{_FIELD_LABELS[field]} {value}"
    return None


def bind_flag(row: Row, reason: str, limits: ObservationThresholds) -> BoundText:
    """A model may choose the field. Code supplies its name, value and source together."""
    item = row.target_id
    if (required := finding_reference(row)) and reason != required:
        raise ValueError(
            f"For {item} use {required} as the entire note. Code supplies the statement."
        )
    if match := re.fullmatch(r"\{item\.([a-z_]+)\}", reason):
        field = match[1]
        if (value := _statement(row, field, limits)) is None:
            raise ValueError(f"Unavailable reference {reason} for {item}.")
        return BoundText(
            text=require_note(value),
            references=(FactReference(path=f"{item}.{field}", value=value),),
        )
    if "{" in reason or "}" in reason:
        raise ValueError(FLAG_REFERENCE_GUIDE)
    allowed = _ASSEMBLY_NAMES | {item.casefold()}
    if row.locus:
        allowed = allowed | {f"{row.contig}:{row.position}".casefold()}
    if any(
        token.casefold() not in allowed and any(c.isdigit() for c in token)
        for token in re.findall(r"[\w:.-]+", reason.rstrip("."))
    ):
        raise ValueError(FLAG_REFERENCE_GUIDE)
    return BoundText(text=require_note(reason), references=())


REPLY_MODE = "item-evidence-v1"
REPLY_TOOL = "read_reply_evidence"


class ReplyChoices(LlmOutputContract):
    """One decision per available topic. An empty selection leaves the request unresolved."""

    source: StrictBool = Field(description="A source line or its absence.")
    sample: StrictBool = Field(description="The sample column in the file.")
    position: StrictBool = Field(description="Current position and assembly.")
    record: StrictBool = Field(
        description="Record type, coverage and whether a usable call is missing."
    )
    reference: StrictBool = Field(description="Requested and explicit REF at this position.")
    genotype: StrictBool = Field(description="Literal file GT and its separator.")
    alternate: StrictBool = Field(
        description="ALT list, symbolic placeholder or expected ALT in GT."
    )
    support: StrictBool = Field(
        description="DP and GQ including missing values and recorded limits."
    )
    read_counts: StrictBool = Field(description="Availability of AD, read split or block minimum.")
    scope: StrictBool = Field(description="Limits on population, carrier or relationship claims.")

    def selected(self) -> tuple[str, ...]:
        return tuple(k for k, enabled in self.model_dump().items() if enabled)


class ReplyPage(TypedDict):
    target_id: str
    claim_id: str
    parts: dict[str, str]
    include_with_call: list[str]


def _support(check: LimitCheck) -> str:
    field, value, minimum = check
    state = check.state
    if state == "not_recorded":
        return f"{field} was not recorded. The recorded minimum is {minimum}."
    comparison = "is below" if state == "below_limit" else "meets"
    return f"{field} {value} {comparison} the recorded minimum of {minimum}."


def _genotype(row: ObservedTargetRow) -> str:
    if not row.genotype:
        return "No file GT was recorded."
    gt = f"File GT {row.genotype}."
    slots = genotype_indices(row.genotype)
    if slots and all(slot == 0 for slot in slots):
        gt += " It contains only REF indices."
    elif None in slots:
        gt += " At least one GT slot is missing."
    return gt


def _alternate(row: ObservedTargetRow) -> str:
    if result := expected_call_statement(row):
        return f"Record ALT {row.observed_alt}. {result}"
    request = (
        f"Requested ALT {row.expected_alt}." if row.expected_alt else "No single ALT was requested."
    )
    if row.record_kind == "reference_block":
        marker = f"{row.observed_alt} is a symbolic placeholder."
        if row.expected_alt:
            return f"{marker} It does not identify the requested ALT {row.expected_alt}."
        return f"{marker} {request}"
    if row.record_kind == "none":
        return f"{request} No file ALT was recorded for this item."
    listed = expected_alt_listed(row)
    if listed is None:
        return (
            f"{request} Record ALT {row.observed_alt}. The expected ALT comparison is undetermined."
        )
    verb = "lists" if listed else "does not list"
    membership = "Inclusion in the file GT is undetermined."
    if (included := recorded_genotype(row).includes_expected) is not None:
        action = "includes" if included else "does not include"
        membership = f"The literal file GT {action} it."
    return (
        f"Record ALT {row.observed_alt}. The record {verb} the expected ALT {row.expected_alt}. "
        f"{membership} The review does not establish a supported call for the requested allele."
    )


def _source(row: ObservedTargetRow) -> str:
    if not row.citations:
        return "No source line is attached to this item."
    line = source_line(row)
    if not line or len(line) > 240:
        return "See the complete source citations attached to this item."
    return f"Cited source line «{line}»."


def _sample(table: InvestigationTable) -> str:
    match table.sample_names:
        case (name,):
            return f"The file has one sample column, {name}."
        case ():
            return "The table gives no file sample name."
        case _:
            if table.selected_sample:
                return f"The file has multiple sample columns. The selected column is {table.selected_sample}."
            return "The file has multiple sample columns. This table alone does not identify the selected column."


def reply_page(table: InvestigationTable, target_id: str) -> ReplyPage:
    """Compute the exact choices shown to the model and later resolved in the Journey."""
    row = table.by_id.get(target_id)
    if row is None:
        raise ValueError(f"Unknown target {target_id!r}.")
    if row.locus:
        position = f"Target position {row.position_label} on {table.reference_genome}."
    elif row.position_label:
        position = f"{row.position_label}."
    else:
        position = "A target position is unavailable."
    requested = (
        f"Requested REF {row.expected_ref}." if row.expected_ref else "No REF was requested."
    )
    recorded = (
        f"Recorded REF {row.observed_ref} at this position."
        if row.observed_ref
        else "No explicit REF at this position is recorded in the table."
    )
    record = coverage_statement(row) or f"The item was not checked in the file ({row.verdict})."
    if row.record_kind != "overlap" and (location := record_location(row)):
        record += f" {location}."
    metrics = table.checks(row)
    include_with_call: list[str] = []
    if row.status == "no_coverage" or row.verdict != "verified" or row.record_kind == "overlap":
        include_with_call.append("record")
    if row.record_kind != "none" and (
        row.status == "low_confidence" or any(check.state != "meets_limit" for check in metrics)
    ):
        include_with_call.append("support")
    support = " ".join(_support(metric) for metric in metrics)
    if limits := block_limits(row):
        support += " " + limits
        if block := table.block_check(row):
            support += " " + _support(block)
    if filters := file_filters(row):
        support += f" {filters}."
    parts = {
        "source": _source(row),
        "sample": _sample(table),
        "position": position,
        "record": record,
        "reference": f"{requested} {recorded}",
        "genotype": _genotype(row),
        "alternate": _alternate(row),
        "support": support,
        "read_counts": read_counts(row)
        or (
            "Allele depths (AD) and block minimum depth (MIN_DP) are not available in this table. "
            "Total DP alone cannot give a read split or its proportions."
        ),
        "scope": (
            "This item alone cannot establish a population frequency, the number of carriers, "
            "individual genotypes in a pool or a relationship between samples."
        ),
        "unanswered": "The selected evidence leaves this question unresolved.",
        "partial": "The table leaves the rest of this question unresolved.",
    }
    return ReplyPage(
        target_id=target_id, claim_id=row.claim_id, parts=parts, include_with_call=include_with_call
    )


class EvidenceReply(LlmOutputContract):
    """Choose complete statements for one question."""

    target_id: OneLine = Field(description="Current target_id from the question.")
    parts: ReplyChoices = Field(
        description=(
            "Select true only for parts of the page needed by this item question. "
            "Set every other field to false. All false means no part resolves this request."
        ),
    )
    resolution: Literal["complete", "partial", "unresolved"] = Field(
        description=(
            "Coverage of this answer, independent of call quality. Complete if every request "
            "is addressed, including negative answers. Partial if a separate request remains "
            "unanswered. Unresolved if no part answers the question."
        )
    )

    @model_validator(mode="after")
    def _resolution(self) -> Self:
        if bool(self.parts.selected()) == (self.resolution == "unresolved"):
            raise ValueError(
                "Choose evidence for a complete or partial answer. Mark all parts false for unresolved."
            )
        return self

    def bind(self, table: InvestigationTable) -> BoundText:
        page = reply_page(table, self.target_id)
        chosen = ["unanswered"] if self.resolution == "unresolved" else list(self.parts.selected())
        if {"genotype", "alternate", "read_counts"}.intersection(chosen):
            chosen.extend(part for part in page["include_with_call"] if part not in chosen)
        if self.resolution == "partial":
            chosen.append("partial")
        refs = tuple(
            FactReference(path=f"{self.target_id}.reply.{part}", value=page["parts"][part])
            for part in chosen
        )
        return BoundText(text=" ".join(ref.value for ref in refs), references=refs)


def verify_reply_reads(
    table: InvestigationTable, targets: tuple[str, ...], pages: Iterable[object]
) -> None:
    """A choice must come from a delivered page for the current target, claim and facts."""
    received = tuple(pages)
    for target in targets:
        if reply_page(table, target) not in received:
            raise ValueError(
                "Load the reply_evidence capability if needed, then call "
                f"read_reply_evidence(target_id={target!r}) before selecting parts."
            )
