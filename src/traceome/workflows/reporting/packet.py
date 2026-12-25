"""The recorded facts, writer choices and deterministic rendering for a single report."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from pydantic import JsonValue

from traceome.domain.comparison import ReviewedComparison
from traceome.domain.contracts import (
    Digest,
    OneLineTuple,
    StrictFrozenContract,
    canonical_json_digest,
)
from traceome.domain.observations import FindingTuple
from traceome.domain.provenance import AgentNote, FactReference, FactReferences
from traceome.domain.publication import finding_label
from traceome.domain.report import (
    ExplanationCoverage,
    ExplanationStatus,
    ExplanationSummary,
    ExplanatorySynthesis,
    ReportEntryFact,
    ReportGroup,
    ReportThresholds,
)
from traceome.domain.vocab import CONFIDENT_STATUSES, RowKey
from traceome.workflows.comparison_text import comparison_highlight
from traceome.workflows.evidence import bind_flag, finding_reference
from traceome.workflows.policies import REPORTING_POLICY, ReportingPolicy
from traceome.workflows.reporting.basis import (
    exception_facts,
    group_facts,
    measurement_ranges,
)
from traceome.workflows.reporting.models import (
    FrozenReportBasis,
    PreparedReportBasis,
    ReportExplanationOutput,
)


def is_exception(entry: ReportEntryFact) -> bool:
    """An exception is any row that is not a confident, concordant observation."""
    return entry.status not in CONFIDENT_STATUSES or entry.allele_concordance not in {
        "exact_match",
        "not_applicable",
    }


def select_details(
    exceptions: tuple[ReportEntryFact, ...], limit: int, findings: FindingTuple
) -> tuple[ReportEntryFact, ...]:
    """Give each status, group and investigation result a first example, in that order."""
    if len(exceptions) <= limit:
        return exceptions
    by_status: dict[str, str] = {}
    by_group: dict[tuple[str, str, tuple[str, ...]], str] = {}
    by_result: dict[tuple[str, str, tuple[str, ...], str], str] = {}
    keys: dict[str, list[str]] = {}
    for finding in findings:
        for target in finding.target_ids:
            keys.setdefault(target, []).append(finding.key)
    for entry in exceptions:
        group = (entry.block, entry.status, entry.differences)
        by_status.setdefault(entry.status, entry.target_id)
        by_group.setdefault(group, entry.target_id)
        for key in keys.get(entry.target_id, ()):
            by_result.setdefault((*group, key), entry.target_id)
    ranked = dict.fromkeys(
        (
            *by_status.values(),
            *by_group.values(),
            *by_result.values(),
            *(e.target_id for e in exceptions),
        )
    )
    selected = set(tuple(ranked)[:limit])
    return tuple(e for e in exceptions if e.target_id in selected)


def summarize(
    entries: Sequence[ReportEntryFact], detail_target_ids: Sequence[str]
) -> ExplanationSummary:
    ids = set(detail_target_ids)
    totals: Counter[RowKey] = Counter(e.status for e in entries)
    exceptions = Counter(e.status for e in entries if is_exception(e))
    detailed = Counter(e.status for e in entries if e.target_id in ids and is_exception(e))
    if detailed.total() != len(detail_target_ids) or len(ids) != len(detail_target_ids):
        raise ValueError("Detailed rows must be distinct exceptions in this report")
    return ExplanationSummary(
        row_count=len(entries),
        exception_count=exceptions.total(),
        omitted_count=exceptions.total() - detailed.total(),
        statuses=tuple(
            ExplanationStatus(
                status=status,
                row_count=totals[status],
                exceptions=exceptions[status],
                detailed=detailed[status],
            )
            for status in sorted(totals)
        ),
    )


class WrittenHighlights(StrictFrozenContract):
    """The evidence window and exact language selected by the writer, before review."""

    basis_digest: Digest
    detail_target_ids: OneLineTuple
    references: FactReferences


@dataclass(frozen=True)
class ExplainerPacket:
    """The bounded deterministic input of one ``report_explainer`` run (ADR 0052)."""

    groups: tuple[ReportGroup, ...]
    entries: tuple[ReportEntryFact, ...]
    exceptions: tuple[ReportEntryFact, ...]
    omitted_exceptions: int
    thresholds: ReportThresholds
    findings: FindingTuple
    comparisons: FactReferences = ()
    comparison: ReviewedComparison | None = None

    @cached_property
    def offered_comparisons(self) -> FactReferences:
        if not self.comparison or self.comparison.result is None:
            return self.comparisons
        selection = FactReference(
            path="comparison.selection.result",
            value=comparison_highlight(self.comparison),
        )
        return (selection, *self.comparisons)

    @cached_property
    def detail_target_ids(self) -> tuple[str, ...]:
        return tuple(e.target_id for e in self.exceptions)

    @cached_property
    def selection_digest(self) -> str:
        return canonical_json_digest(list(self.detail_target_ids))

    @cached_property
    def coverage(self) -> ExplanationSummary:
        return summarize(self.entries, self.detail_target_ids)

    @cached_property
    def totals(self) -> FactReferences:
        return self._totals()

    def _totals(self, *, legacy: bool = False) -> FactReferences:
        flagged = sum(row.block == "flagged" for row in self.entries)
        totals = [
            FactReference(path="all.count", value=f"Included items · {len(self.entries)}"),
            FactReference(path="flagged.count", value=f"Items flagged for review · {flagged}"),
        ]
        for field, statement in measurement_ranges(
            self.entries, scope="v0" if legacy else "report"
        ):
            totals.append(FactReference(path=f"all.{field}.range", value=statement))
        return tuple(totals)

    @cached_property
    def _groups(self) -> tuple[tuple[ReportGroup, str, FactReference], ...]:
        by_id = {e.target_id: e for e in self.entries}
        groups: list[tuple[ReportGroup, str, FactReference]] = []
        for i, group in enumerate(self.groups, 1):
            facts = group_facts([by_id[tid] for tid in group.target_ids])
            ref = FactReference(path=f"group.{i}", value=f"{finding_label(group.name)} · {facts}")
            groups.append((group, facts, ref))
        return tuple(groups)

    @cached_property
    def _details(self) -> tuple[tuple[ReportEntryFact, str, FactReference], ...]:
        details: list[tuple[ReportEntryFact, str, FactReference]] = []
        for entry in self.exceptions:
            line = exception_facts(entry, self.thresholds)
            if required := finding_reference(entry):
                line += " · " + bind_flag(entry, required, self.thresholds).text
            ref = FactReference(
                path=f"{entry.target_id}.observation", value=f"{entry.target_id} · {line}"
            )
            details.append((entry, line, ref))
        return tuple(details)

    def resolve(self, output: ReportExplanationOutput, *, legacy: bool = False) -> FactReferences:
        """Resolve the exact choices offered to this writer, including the detail cutoff."""
        available = (
            *self.offered_comparisons,
            *(self._totals(legacy=True) if legacy else self.totals),
            *(FactReference(path=f.path, value=f.display) for f in self.findings),
            *(ref for _, _, ref in self._groups),
            *(ref for _, _, ref in self._details),
        )
        choices = {"{" + ref.path + "}": ref for ref in available}
        try:
            return tuple(choices[path] for path in output.highlights)
        except KeyError as exc:
            raise ValueError("Choose only a reference supplied in this report packet.") from exc

    def record(self, raw: JsonValue, basis: FrozenReportBasis) -> JsonValue:
        refs = self.resolve(ReportExplanationOutput.model_validate(raw))
        return WrittenHighlights(
            basis_digest=basis.basis_digest,
            detail_target_ids=self.detail_target_ids,
            references=refs,
        ).model_dump(mode="json")

    def explain(
        self,
        output: ReportExplanationOutput,
        basis: FrozenReportBasis,
        run_event_id: str,
        disclaimer: str,
        saved: JsonValue,
    ) -> tuple[ExplanatorySynthesis, tuple[AgentNote, ...]]:
        """Check the writer's selected paths and scope without regenerating their wording."""
        if basis.sections.format_version or saved is not None:
            recorded = WrittenHighlights.model_validate(saved)
            refs = recorded.references
            if (
                recorded.basis_digest != basis.basis_digest
                or recorded.detail_target_ids != self.detail_target_ids
                or tuple("{" + ref.path + "}" for ref in refs) != output.highlights
            ):
                raise ValueError(
                    "Report explanation cannot be traced to the reviewed rows and notes"
                )
        else:
            refs = self.resolve(output, legacy=True)
        coverage = ExplanationCoverage(
            run_event_id=run_event_id,
            summary=self.coverage,
            detail_target_ids=self.detail_target_ids,
            output_digest=canonical_json_digest(output.model_dump(mode="json")),
        )
        synthesis = ExplanatorySynthesis(
            report_id=basis.report_id,
            basis_digest=basis.basis_digest,
            narrative=ExplanatorySynthesis.selected_text(refs),
            coverage=coverage,
            references=refs,
            disclaimer=disclaimer,
        )
        notes = tuple(
            AgentNote(
                role="report_explainer",
                text=ref.value,
                run_event_id=run_event_id,
                references=(ref,),
            )
            for ref in refs
        )
        return synthesis, notes

    def payload(self, policy: ReportingPolicy) -> dict[str, JsonValue]:
        detailed = set(self.detail_target_ids)
        groups: list[JsonValue] = []
        for group, facts, ref in self._groups:
            examples: list[JsonValue] = [ident for ident in group.target_ids if ident in detailed]
            groups.append(
                {
                    "reference": "{" + ref.path + "}",
                    "section": group.name,
                    "block": group.block,
                    "facts": facts,
                    "example_target_ids": examples[: policy.explanation_group_example_cap],
                }
            )
        return {
            "thresholds": self.thresholds.model_dump(
                mode="json", include={"minimum_depth", "minimum_genotype_quality", "amended"}
            ),
            "comparisons": [
                {"reference": "{" + r.path + "}", "statement": r.value}
                for r in self.offered_comparisons
            ],
            "totals": [
                {"reference": "{" + r.path + "}", "statement": r.value} for r in self.totals
            ],
            "groups": groups,
            "findings": [
                {
                    "reference": "{" + f.path + "}",
                    "statement": f.display,
                    "detail_target_ids": [tid for tid in f.target_ids if tid in detailed],
                }
                for f in self.findings
            ],
            "coverage": self.coverage.model_dump(mode="json"),
            "exceptions": [
                {
                    "reference": "{" + ref.path + "}",
                    "target_id": e.target_id,
                    "label": e.label,
                    "record_kind": e.record_kind,
                    "status": e.status,
                    "fact_line": line,
                }
                for e, line, ref in self._details
            ],
            "omitted_exceptions": self.omitted_exceptions,
        }


def packet_for_report(
    prepared: PreparedReportBasis,
    *,
    policy: ReportingPolicy = REPORTING_POLICY,
    recorded_detail_ids: tuple[str, ...] | None = None,
) -> ExplainerPacket:
    """Bind the writer and its replay to one complete report, including its comparison."""
    sections = prepared.basis.sections
    return build_explainer_packet(
        prepared.all_entries,
        sections.groups,
        thresholds=sections.thresholds,
        findings=sections.findings,
        comparisons=sections.comparisons,
        comparison=sections.comparison,
        policy=policy,
        recorded_detail_ids=recorded_detail_ids,
    )


def build_explainer_packet(
    entries: Sequence[ReportEntryFact],
    groups: Sequence[ReportGroup],
    *,
    thresholds: ReportThresholds,
    findings: FindingTuple = (),
    comparisons: FactReferences = (),
    comparison: ReviewedComparison | None = None,
    policy: ReportingPolicy = REPORTING_POLICY,
    recorded_detail_ids: tuple[str, ...] | None = None,
) -> ExplainerPacket:
    """Choose details on first write and use the recorded selection on replay."""
    exceptions = tuple(e for e in entries if is_exception(e))
    if recorded_detail_ids is None:
        kept = select_details(exceptions, policy.explanation_exception_cap, findings)
    else:
        by_id = {e.target_id: e for e in exceptions}
        kept = tuple(by_id[tid] for tid in recorded_detail_ids)
    return ExplainerPacket(
        groups=tuple(groups),
        entries=tuple(entries),
        exceptions=kept,
        omitted_exceptions=len(exceptions) - len(kept),
        thresholds=thresholds,
        findings=findings,
        comparisons=comparisons,
        comparison=comparison,
    )
