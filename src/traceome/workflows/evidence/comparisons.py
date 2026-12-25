"""Select an investigation scope and bind a complete comparison to its recorded members."""

import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, NamedTuple
from urllib.parse import quote

from pydantic import BeforeValidator, Field, model_validator

from traceome.domain.contracts import (
    LlmOutputContract,
    OneLine,
    canonical_json_digest,
    coerce_list_to_tuple,
)
from traceome.domain.grounding import holds
from traceome.domain.observations import InvestigationTable, ObservedTargetRow
from traceome.domain.provenance import AgentNote, FactReference, FactReferences
from traceome.domain.publication import finding_label
from traceome.domain.vocab import CONFIDENT_STATUSES, ROW_KEYS, RowKey
from traceome.workflows.evidence.facts import (
    called_genotype,
    expected_alt_listed,
    investigation_results,
    record_scope,
    recorded_genotype,
)
from traceome.workflows.evidence.references import (
    check_reason,
    item_evidence,
    source_line,
    value_range,
)

SelectedTargets = Annotated[
    tuple[OneLine, ...], Field(min_length=1, max_length=50), BeforeValidator(coerce_list_to_tuple)
]
TableGroup = Literal["all"] | RowKey | SelectedTargets
Scope = TableGroup | Literal["flagged"]
Check = (
    Literal[
        "outcome",
        "record",
        "depth",
        "quality",
        "listed",
        "in_gt",
        "in_supported_gt",
        "details",
        "source_groups",
    ]
    | Annotated[str, Field(pattern=r"^finding\.[a-z][a-z_]*$")]
)


class EvidenceChoice(LlmOutputContract):
    group: Scope = Field(
        description="Use all, flagged, a recorded status, or a list of exact current target IDs."
    )
    check: Check = Field(
        description="Choose details for exceptions, source_groups for cited groups, outcome for totals, or another check or finding key."
    )

    @model_validator(mode="after")
    def _independent_check(self) -> "EvidenceChoice":
        if self.check == "outcome" and self.group in ROW_KEYS:
            raise ValueError(
                "The filter already specifies the outcome. Use all with outcome for status counts, "
                "or choose a different check for this status."
            )
        return self


class _CitedField(NamedTuple):
    source_event_id: str
    number: int
    by_claim: dict[str, str]


@dataclass(frozen=True, slots=True)
class Comparison:
    reference: FactReference
    members: dict[str, tuple[str, ...]]
    source_field: _CitedField | None = None

    def bind(self, recorded: FactReference | None = None) -> FactReference:
        """Check the complete group membership against the wording saved at review."""
        path = self.reference.path
        value = recorded.value if recorded else self.reference.value
        support: dict[str, object] = {"path": path, "members": self.members, "value": value}
        if self.source_field:
            support["source_field"] = self.source_field
        bound = FactReference(path=path, value=value, support_digest=canonical_json_digest(support))
        if recorded and recorded != bound and (self.source_field or recorded != self.reference):
            raise ValueError("Comparison does not match the recorded groups")
        return recorded or bound


def _select(
    table: InvestigationTable, flags: Collection[str], group: Scope
) -> tuple[str, str, tuple[ObservedTargetRow, ...]]:
    if isinstance(group, tuple):
        ids = set(group)
        if len(ids) != len(group):
            raise ValueError("Select each target only once.")
        rows = tuple(r for r in table.rows if r.target_id in ids)
        if len(rows) != len(ids):
            raise ValueError("Select only current target IDs from this table.")
        key = "selected." + ",".join(quote(r.target_id, safe="") for r in rows)
        return key, "Selected targets", rows
    if group == "all":
        return group, "All targets", table.rows
    if group == "flagged":
        selected = set(flags)
        rows = tuple(r for r in table.rows if r.target_id in selected)
        if len(rows) != len(selected):
            raise ValueError("Unknown flagged target in this revision.")
    else:
        rows = tuple(r for r in table.rows if r.key == group)
    return group, finding_label(group), rows


def _answer(row: ObservedTargetRow, check: Check, table: InvestigationTable) -> str:
    if check == "outcome":
        return row.key
    if check in ("listed", "in_gt", "in_supported_gt"):
        answer = (
            expected_alt_listed(row)
            if check == "listed"
            else called_genotype(row).includes_expected
            if check == "in_supported_gt"
            else recorded_genotype(row).includes_expected
        )
        return "unknown" if answer is None else "yes" if answer else "no"
    if row.verdict != "verified":
        return "unchecked"
    if row.record_kind == "none":
        return "no_record"
    if check == "record":
        return row.record_kind
    depth, quality = table.checks(row)
    result = depth if check == "depth" else quality
    return "zero" if result.value == 0 else result.state


def _target_count(n: int, total: int) -> str:
    return f"{n} of {total} {'target' if total == 1 else 'targets'}"


def _part(key: str, ids: tuple[str, ...], total: int) -> str:
    label = {
        "zero": "zero",
        "below_limit": "positive below limit",
        "no_record": "no covering record",
        "unchecked": "not checked",
        "other": "outside this finding",
        "unknown": "undetermined",
    }.get(key, finding_label(key).lower())
    detail = f" ({', '.join(ids)})" if len(ids) <= 3 else ""
    return f"{_target_count(len(ids), total)} · {label}{detail}"


def compare_group(
    table: InvestigationTable, flags: Collection[str], choice: EvidenceChoice
) -> Comparison:
    """Calculate the answer from the full table and the current flags, independent of pagination."""
    key, scope, rows = _select(table, flags, choice.group)
    if not rows and key == "all" and choice.check == "outcome":
        return Comparison(
            FactReference(
                path="comparison.all.outcome", value="There are no targets in this table."
            ),
            {},
        )
    if not rows:
        raise ValueError(f"The {scope} group is empty. Choose another group or omit the check.")
    check = choice.check
    if check in ("source_groups", "details"):
        field = _source_field(rows) if check == "source_groups" else None
        text, members = (
            _source_groups(rows, field) if check == "source_groups" else _details(rows, table)
        )
        return Comparison(
            FactReference(path=f"comparison.{key}.{check}", value=f"{scope} — {text}"),
            members,
            field,
        )
    buckets: dict[str, list[str]] = {}
    if check.startswith("finding."):
        finding = next((f for f in investigation_results(table) if f.path == check), None)
        if finding is None:
            raise ValueError(f"Unknown table finding {check}. Use a listed finding.")
        support = set(finding.target_ids)
        for row in rows:
            bucket = "supported" if row.target_id in support else "other"
            buckets.setdefault(bucket, []).append(row.target_id)
        if "supported" not in buckets:
            raise ValueError(f"No selected target supports {check}. Choose a different check.")
        question = finding.statement
    else:
        question = {
            "outcome": "Recorded outcome",
            "record": "Covering record",
            "depth": f"DP (limit {table.minimum_depth})",
            "quality": f"GQ (limit {table.minimum_genotype_quality})",
            "listed": "Does the record list the expected ALT?",
            "in_gt": "Does the recorded file GT include the expected ALT?",
            "in_supported_gt": "Does a supported GT include the expected ALT?",
        }[check]
        if check in ("depth", "quality"):
            values = [r.depth if check == "depth" else r.genotype_quality for r in rows]
            measured = [v for v in values if v is not None]
            if measured:
                question += f" · recorded {value_range(measured)}"
        for row in rows:
            buckets.setdefault(_answer(row, check, table), []).append(row.target_id)
    members = {name: tuple(ids) for name, ids in buckets.items()}
    answer = " · ".join(_part(name, ids, len(rows)) for name, ids in members.items())
    value = (
        f"{scope} — {answer}. Supported observation — {question}"
        if check.startswith("finding.")
        else f"{scope} — {question} · {answer}."
    )
    if check in ("depth", "quality"):
        value = " ".join((value, *record_scope(rows)))
    return Comparison(FactReference(path=f"comparison.{key}.{check}", value=value), members)


type _Rows = Sequence[ObservedTargetRow]
type _Answer = tuple[str, dict[str, tuple[str, ...]]]


def _members(groups: dict[str, list[ObservedTargetRow]]) -> dict[str, tuple[str, ...]]:
    return {name: tuple(r.target_id for r in rows) for name, rows in groups.items()}


def _examples(rows: _Rows) -> str:
    ids = ", ".join(r.target_id for r in rows[:3])
    return f" ({ids}{', …' if len(rows) > 3 else ''})"


def _detail_key(row: ObservedTargetRow, table: InvestigationTable) -> str:
    if row.verdict != "verified":
        return f"{row.key}.{check_reason(row) or 'unchecked'}"
    keys = [row.key, row.record_kind, _answer(row, "depth", table), _answer(row, "quality", table)]
    if row.status == "different_allele_or_anomaly":
        keys.extend((_answer(row, "listed", table), _answer(row, "in_gt", table)))
    return ".".join(keys)


def _detail_line(rows: _Rows, table: InvestigationTable, *, mixed: bool) -> str:
    first = rows[0]
    prefix = f"{finding_label(first.key)} · " if mixed else ""
    if first.verdict != "verified":
        reason = check_reason(first)
        return prefix + (f"Not checked · {reason}" if reason else "Not checked")
    if first.record_kind == "none":
        return prefix + "No covering record"
    if len(rows) == 1 and first.citations and first.status == "low_confidence":
        return item_evidence(first, table)
    parts = [prefix + finding_label(first.record_kind)]
    if first.status == "different_allele_or_anomaly":
        if mixed:
            parts.append(f"Expected ALT listed · {_answer(first, 'listed', table)}")
        parts.append(
            {
                "yes": "File GT includes the expected ALT",
                "no": "File GT does not include the expected ALT",
                "unknown": "File GT comparison undetermined",
            }[_answer(first, "in_gt", table)]
        )
    for field, values, minimum in (
        ("DP", [r.depth for r in rows], table.minimum_depth),
        ("GQ", [r.genotype_quality for r in rows], table.minimum_genotype_quality),
    ):
        measurements = [v for v in values if v is not None]
        if measurements:
            limit = f" (< {minimum})" if measurements[0] < minimum else ""
            parts.append(f"{field} {value_range(measurements)}{limit}")
        else:
            parts.append(f"{field} not recorded")
    return " · ".join(parts)


def _details(rows: _Rows, table: InvestigationTable) -> _Answer:
    """Partition the complete scope before showing examples. A measured zero has its own group."""
    groups: dict[str, list[ObservedTargetRow]] = {}
    for row in rows:
        groups.setdefault(_detail_key(row, table), []).append(row)
    mixed = len({r.key for r in rows}) > 1
    if len(rows) == 1 and rows[0].citations and rows[0].status == "low_confidence":
        return f"{_examples(rows).strip()} · {item_evidence(rows[0], table)}.", _members(groups)
    parts: list[str] = []
    if not mixed and rows[0].status == "different_allele_or_anomaly":
        counts = Counter(_answer(r, "listed", table) for r in rows)
        quality = [r.genotype_quality for r in rows if r.genotype_quality is not None]
        parts.append(
            "Expected ALT listed · "
            + " · ".join(
                _part(
                    key,
                    tuple(r.target_id for r in rows if _answer(r, "listed", table) == key),
                    len(rows),
                )
                for key in counts
            )
        )
        if quality:
            parts.append(f"Recorded GQ {value_range(quality)}")
    for items in sorted(groups.values(), key=len)[:6]:
        detail = _detail_line(items, table, mixed=mixed)
        ids = (
            _examples(items)
            if len(groups) > 1 or len(rows) == 1 or items[0].verdict != "verified"
            else ""
        )
        parts.append(f"{_target_count(len(items), len(rows))}{ids} · {detail}")
    if len(groups) > 6:
        parts.append(f"{len(groups) - 6} additional groups in the table")
    return " ".join((". ".join(parts) + ".", *record_scope(rows))), _members(groups)


def _source_field(rows: _Rows) -> _CitedField | None:
    """Find one varying repeated field before the cited value in a single tabular source."""
    sources = {c.source_event_id for row in rows for c in row.citations}
    if len(sources) != 1:
        return None
    fields: list[list[str]] = []
    tabular = "\t" in rows[0].citations[0].line if rows[0].citations else False
    for row in rows:
        line = source_line(row)
        if not line or ("\t" in line) != tabular:
            return None
        cells = [cell.strip() for cell in line.split("\t")] if tabular else re.split(r" {2,}", line)
        anchors = [
            i for i, cell in enumerate(cells) if any(holds(cell, c.value) for c in row.citations)
        ]
        if len(anchors) != 1 or not anchors[0]:
            return None
        fields.append(cells[: anchors[0]])
    if len({len(f) for f in fields}) != 1:
        return None
    candidates = [
        (i, list(column))
        for i, column in enumerate(zip(*fields, strict=True), 1)
        if 1 < len(set(column)) < len(rows) and all(v and len(v) <= 80 for v in column)
    ]
    if len(candidates) != 1:
        return None
    number, values = candidates[0]
    labels = {row.claim_id: label for row, label in zip(rows, values, strict=True)}
    return _CitedField(sources.pop(), number, labels)


def _source_groups(rows: _Rows, field: _CitedField | None) -> _Answer:
    if field is None:
        return (
            "Source grouping unavailable. Check the cited lines.",
            {"unavailable": tuple(r.target_id for r in rows)},
        )
    groups: dict[str, list[ObservedTargetRow]] = {}
    for row in rows:
        groups.setdefault(field.by_claim[row.claim_id], []).append(row)
    parts = []
    for label, items in list(groups.items())[:6]:
        outcomes: dict[RowKey, list[ObservedTargetRow]] = {}
        for item in items:
            outcomes.setdefault(item.key, []).append(item)
        result = ", ".join(
            f"{finding_label(key)} {_target_count(len(members), len(items))}{_examples(members)}"
            for key, members in outcomes.items()
        )
        parts.append(f"«{label}» · {result}")
    if len(groups) > len(parts):
        parts.append(f"{len(groups) - len(parts)} additional groups in the cited lines")
    return f"Cited field {field.number} · " + ". ".join(parts) + ".", _members(groups)


def _review_choices(table: InvestigationTable, *, suggest_groups: bool) -> list[EvidenceChoice]:
    """Offer the same recorded comparisons to the investigator and the report writer."""
    counts: Counter[RowKey] = Counter(row.key for row in table.rows)
    choices: list[EvidenceChoice] = []
    if suggest_groups and table.rows and _source_field(table.rows) is not None:
        choices.append(EvidenceChoice(group="all", check="source_groups"))
    for key, n in counts.items():
        if key in CONFIDENT_STATUSES:
            continue
        if key == "low_confidence" and n > 3:
            choices.extend(
                (
                    EvidenceChoice(group=key, check="depth"),
                    EvidenceChoice(group=key, check="quality"),
                )
            )
        else:
            choices.append(EvidenceChoice(group=key, check="details"))
    return choices


def review_options(table: InvestigationTable) -> tuple[tuple[EvidenceChoice, FactReference], ...]:
    return tuple(
        (c, compare_group(table, (), c).reference)
        for c in _review_choices(table, suggest_groups=True)
    )


def review_comparisons(
    table: InvestigationTable,
    summary: AgentNote | None,
    *,
    exclude: Collection[str] = (),
    recorded: FactReferences | None = None,
) -> FactReferences:
    """Filter the investigation's original cited column without selecting a new one."""
    rows = tuple(row for row in table.rows if row.target_id not in exclude)
    if not rows:
        return ()
    comparisons: list[Comparison] = []
    if summary and any(r.path == "comparison.all.source_groups" for r in summary.references):
        original = compare_group(table, (), EvidenceChoice(group="all", check="source_groups"))
        original.bind(next(r for r in summary.references if r.path == original.reference.path))
        if exclude:
            text, members = _source_groups(rows, original.source_field)
            original = Comparison(
                FactReference(path=original.reference.path, value=f"Included targets — {text}"),
                members,
                original.source_field,
            )
        comparisons.append(original)
    included = table.validated_copy(update={"rows": rows}) if exclude else table
    comparisons.extend(
        compare_group(included, (), c) for c in _review_choices(included, suggest_groups=False)
    )
    if recorded is None:
        return tuple(c.bind() for c in comparisons)
    if len(recorded) != len(comparisons):
        raise ValueError("Missing or extra recorded comparison")
    references = [c.bind(r) for c, r in zip(comparisons, recorded, strict=True)]
    return tuple(references)
