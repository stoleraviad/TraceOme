"""Accepted investigation statements shared by the stage, trace and report readers."""

from collections.abc import Iterable, Mapping, Sequence
from itertools import takewhile
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from traceome.domain.contracts import (
    Digest,
    InputsDigest,
    JsonTuple,
    LlmOutputContract,
    NullLikeAsNone,
    OneLine,
    OneLineTuple,
    StrictFrozenContract,
    Text,
    Uuid,
    canonical_json_digest,
)
from traceome.domain.events import ArtifactReference, JourneyEvent
from traceome.domain.evidence import EvidenceIndex
from traceome.domain.faults import ObservationSourceError
from traceome.domain.grounding import CitedTuple
from traceome.domain.immutable import ReadOnlyDict
from traceome.domain.observations import (
    DeepDiveNote,
    FindingSection,
    FlaggedTarget,
    InvestigationFindings,
    InvestigationTable,
    UnreportedTarget,
)
from traceome.domain.ports import ArtifactReader
from traceome.domain.provenance import AgentNote, NoteText
from traceome.domain.review import ReviewRequest
from traceome.domain.review_subjects import Gate2Subject
from traceome.domain.steering import MAX_QUESTIONS, ItemConsultation, ItemQuestion
from traceome.domain.vocab import RowKey
from traceome.workflows.evidence.comparisons import EvidenceChoice, compare_group
from traceome.workflows.evidence.facts import (
    consistent_alleles,
    investigation_results,
    reclassify_row,
)
from traceome.workflows.evidence.references import BoundText, EvidenceReply, bind_flag

GATE2_NOT_REQUIRED_EVENT = "Gate2NotRequired"


class Gate2Skip(StrictFrozenContract):
    """A skipped review needs an explicit policy decision for this draft."""

    basis_digest: Digest
    reason: Literal["no_exceptions_and_require_gate2_false"]
    require_gate2: StrictBool
    total_targets: StrictInt = Field(ge=0)

    @field_validator("require_gate2")
    @classmethod
    def _optional(cls, value: bool) -> bool:
        if value:
            raise ValueError("A required review cannot be skipped")
        return value


def gate2_skip(basis_digest: str, total_targets: int) -> Gate2Skip:
    return Gate2Skip(
        basis_digest=basis_digest,
        reason="no_exceptions_and_require_gate2_false",
        require_gate2=False,
        total_targets=total_targets,
    )


def recorded_gate2_skip(
    events: Iterable[JourneyEvent], draft_id: str, expected: Gate2Skip
) -> JourneyEvent | None:
    skips = [
        e
        for e in events
        if e.event_type == GATE2_NOT_REQUIRED_EVENT and e.parent_ids == (draft_id,)
    ]
    if not skips:
        return None
    try:
        saved = Gate2Skip.model_validate(skips[0].payload)
    except ValueError as exc:
        raise ObservationSourceError("Invalid Gate 2 skip") from exc
    if len(skips) != 1 or saved != expected:
        raise ObservationSourceError("Inconsistent Gate 2 skip for this draft")
    return skips[0]


SUMMARY_MAX_CHARS = 1_500


class InvestigationSummaryOutput(LlmOutputContract):
    """Select comparisons to show the researcher and reply to explicit item questions."""

    summary: JsonTuple[EvidenceChoice] = Field(
        max_length=5,
        description=(
            "Select up to five distinct comparisons for the researcher's question. Start with the "
            "most important exception. Code supplies the results. Use [] if none apply."
        ),
    )
    replies: JsonTuple[EvidenceReply] = Field(
        default=(),
        max_length=MAX_QUESTIONS,
        description="For each explicit item question in the working context, reply once using its current target_id. Leave empty without item questions.",
    )
    review_reason: Annotated[EvidenceChoice | None, NullLikeAsNone] = Field(
        default=None,
        description="Select one comparison to request Gate 2 review. Otherwise use null.",
    )

    def bind(
        self, table: InvestigationTable, flags: Mapping[str, str]
    ) -> "InvestigationStatements":
        if missing := flags.keys() - table.by_id.keys():
            raise ValueError(f"Unknown items in flags: {sorted(missing)}")

        def resolve(choices: tuple[EvidenceChoice, ...]) -> BoundText:
            refs = tuple(compare_group(table, flags.keys(), c).bind() for c in choices)
            if len({ref.path for ref in refs}) != len(refs):
                raise ValueError("Select each comparison only once.")
            return BoundText(
                text=" ".join(ref.value for ref in refs) or "No comparisons selected.",
                references=refs,
            )

        summary = resolve(self.summary)
        replies = {r.target_id: r.bind(table) for r in self.replies}
        if len(replies) != len(self.replies):
            raise ValueError("Reply only once per requested item.")
        if any(len(note.text) > SUMMARY_MAX_CHARS for note in (summary, *replies.values())):
            raise ValueError(
                f"Keep each note within {SUMMARY_MAX_CHARS} characters after inserting values."
            )
        return InvestigationStatements(
            summary=summary,
            reason=resolve((self.review_reason,)) if self.review_reason else None,
            flags={
                tid: bind_flag(table.by_id[tid], reason, table) for tid, reason in flags.items()
            },
            replies=replies,
        )


class InvestigationStatements(StrictFrozenContract):
    """Investigator choices and comments bound to the table and final flags of the same attempt."""

    summary: BoundText
    reason: BoundText | None
    flags: Annotated[dict[str, BoundText], AfterValidator(ReadOnlyDict)]
    replies: Annotated[dict[str, BoundText], AfterValidator(ReadOnlyDict)]

    def review_reason(self, run_id: str) -> AgentNote | None:
        return self.reason.note("investigation_agent", run_id) if self.reason else None

    def consultations(
        self, questions: Sequence[ItemQuestion], run_id: str
    ) -> tuple[ItemConsultation, ...]:
        if self.replies.keys() - {q.target_id for q in questions}:
            raise ValueError("An item reply does not belong to these questions")
        return tuple(
            ItemConsultation(
                question=q,
                reply=self.replies[q.target_id].note("investigation_agent", run_id)
                if q.target_id in self.replies
                else None,
            )
            for q in questions
        )


STATEMENT_FORMAT = "investigation-statements/1"


class InvestigationAcceptance(StrictFrozenContract):
    """Original language and the independent tool state and model choices that produced it."""

    groups: Digest
    output_digest: Digest
    statements: InvestigationStatements

    def checked(self, output: InvestigationSummaryOutput, groups: str) -> InvestigationStatements:
        if self.groups != groups or self.output_digest != canonical_json_digest(
            output.model_dump(mode="json")
        ):
            raise ObservationSourceError("Investigation statements have different inputs")
        return self.statements


class InvestigationDraft(StrictFrozenContract):
    table_event_id: Uuid
    target_list_id: Uuid
    reference_genome: OneLine
    basis_digest: Digest
    findings: InvestigationFindings
    citations: CitedTuple
    flagged_count: StrictInt = Field(ge=0)
    agent_rerun: StrictBool
    agent_run_event_id: Uuid
    carried_from_draft_event_id: Uuid | None
    inputs_digest: InputsDigest
    stale_reason: Text | None
    review: ReviewRequest | None

    @property
    def agent_request_event_id(self) -> str | None:
        return (
            Gate2Subject.model_validate(self.review.subject).agent_request_event_id
            if self.review
            else None
        )

    @property
    def consultations(self) -> tuple[ItemConsultation, ...]:
        return Gate2Subject.model_validate(self.review.subject).consultations if self.review else ()

    @model_validator(mode="after")
    def _bind_review(self) -> "InvestigationDraft":
        if not {"source", "feedback"}.issubset(self.inputs_digest):
            raise ValueError("Missing source or feedback digest for this grouping")
        if self.flagged_count != len(self.findings.flagged_for_review):
            raise ValueError("The count of flagged targets differs from the findings")
        if self.agent_rerun != (self.carried_from_draft_event_id is None):
            raise ValueError("Only a carried grouping refers to an earlier draft")
        if self.table_event_id != self.findings.table_artifact_ref.source_event_id:
            raise ValueError("The draft belongs to another table")
        if self.review is not None and (
            self.review.kind != "gate2"
            or self.review.stage != "investigation"
            or self.review.basis_digest != self.basis_digest
        ):
            raise ValueError("The saved investigation question must match this draft")
        if self.review is None and self.findings.flagged:
            raise ValueError("A flagged finding requires review")
        if self.agent_request_event_id not in (None, self.agent_run_event_id):
            raise ValueError("The request for review belongs to a different investigation")
        return self


ROW_INPUT = "row:"


def grouping_inputs(table: InvestigationTable, source: str, feedback_digest: str) -> dict[str, str]:
    """A changed status, added claim, new source or new feedback needs a fresh grouping."""
    return {
        "source": source,
        "feedback": feedback_digest,
        **{f"{ROW_INPUT}{row.claim_id}": canonical_json_digest(row.key) for row in table.rows},
    }


def finding_sections(
    table: InvestigationTable, flags: Mapping[str, AgentNote | None]
) -> tuple[FindingSection, ...]:
    """Each unflagged row belongs to its observed category in table order."""
    groups: dict[RowKey, list[str]] = {}
    for row in table.rows:
        if row.target_id not in flags:
            groups.setdefault(row.key, []).append(row.target_id)
    return tuple(FindingSection(key=k, target_ids=tuple(groups[k])) for k in sorted(groups))


def investigation_findings(
    table: InvestigationTable,
    ref: ArtifactReference,
    *,
    summary: AgentNote | None,
    flags: Mapping[str, AgentNote | None],
    inspections: Mapping[str, Sequence[str]],
    unreported: Iterable[UnreportedTarget],
    historical_draft_event_id: str | None = None,
) -> InvestigationFindings:
    """Assemble the same ordered evidence for a fresh or carried grouping."""
    if (flags.keys() | inspections.keys()) - table.by_id.keys():
        raise ObservationSourceError("Investigation annotations belong to another table")
    return InvestigationFindings(
        table_artifact_ref=ref,
        summary=summary,
        historical_draft_event_id=historical_draft_event_id,
        sections=finding_sections(table, flags),
        flagged_for_review=tuple(
            FlaggedTarget(target_id=tid, note=flags[tid]) for tid in table.by_id if tid in flags
        ),
        deep_dive_notes=tuple(
            DeepDiveNote(target_id=tid, notes=tuple(inspections[tid]))
            for tid in table.by_id
            if tid in inspections
        ),
        unreported=tuple(sorted(unreported, key=lambda u: u.label.casefold())),
        results=investigation_results(table),
    )


def investigation_basis_digest(
    run_id: str, target_list_id: str, reference_genome: str, findings: InvestigationFindings
) -> str:
    return canonical_json_digest(
        {
            "run_id": run_id,
            "target_list_id": target_list_id,
            "reference_genome": reference_genome,
            "table_artifact_id": findings.table_artifact_ref.artifact_id,
            "findings": findings.model_dump(mode="json"),
        }
    )


class FlagRows(StrictFrozenContract):
    """Flag the selected items together or leave every item unchanged."""

    target_ids: OneLineTuple = Field(min_length=1)
    reason: NoteText = Field(
        description="Use the row's statement_ref alone when present. Otherwise give one field reference or a brief comment without numbers."
    )


def flag_result(target_ids: Sequence[str]) -> dict[str, object]:
    """Public receipt committed by the flag tool's recorded result fingerprint."""
    return {"flagged_count": len(target_ids), "target_ids": list(target_ids)}


def grouping_digest(groups: Mapping[str, str], flags: Mapping[str, str]) -> str:
    return canonical_json_digest({"rows": groups, "flagged": flags})


def investigation_state(groups_digest: str, notes: Mapping[str, Sequence[str]]) -> str:
    return canonical_json_digest({"groups": groups_digest, "notes": notes})


def review_notes(
    request: AgentNote | None, flags: Mapping[str, AgentNote | None]
) -> tuple[AgentNote, ...]:
    annotations = tuple(
        note.validated_copy(update={"text": f"{tid}: {note.text}"})
        for tid, note in sorted(flags.items())
        if note is not None
    )
    return (request, *annotations) if request else annotations


def read_observations(
    ref: ArtifactReference, artifacts: ArtifactReader, events: Sequence[JourneyEvent]
) -> InvestigationTable:
    """Recompute each assessment using only checks available when the table was written."""
    try:
        body = artifacts.get_bytes(ref)
        if not ref.matches_bytes(body):
            raise ObservationSourceError("Observation table does not match its recorded identity")
        table = InvestigationTable.model_validate_json(body)
        checks = None
        for row in table.rows:
            bases = None
            if row.observed_ref and not row.expected_ref:
                if checks is None:
                    checks = EvidenceIndex.from_events(
                        takewhile(lambda event: event.event_id != ref.source_event_id, events)
                    )
                card = checks.card(row.claim_id) if checks.has_claim(row.claim_id) else None
                if not card or not card.matches_row(row) or not (bases := card.reference_bases):
                    raise ObservationSourceError(
                        f"{row.target_id} has no matching run reference check"
                    )
            if not consistent_alleles(row, reference_bases=bases):
                raise ObservationSourceError(
                    f"{row.target_id} allele assessment differs from its recorded file fields"
                )
            expected = reclassify_row(row, table)
            if expected.status != row.status:
                raise ObservationSourceError(
                    f"{row.target_id} status differs from its recorded call and limits"
                )
        return table
    except ObservationSourceError:
        raise
    except (OSError, ValueError) as exc:
        raise ObservationSourceError("Could not verify the recorded observation table") from exc
