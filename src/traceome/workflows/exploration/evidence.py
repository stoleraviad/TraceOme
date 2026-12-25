"""A closed set of reads over the verified projection of a single run."""

import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Literal

from traceome.domain.comparison import ComparisonPlan, ComparisonResult, ReviewedComparison
from traceome.domain.contracts import is_uuid
from traceome.domain.exploration import (
    EvidenceCard,
    EvidenceLink,
    ExplorationOverview,
    SelectionStep,
    TargetGroup,
    target_focus,
)
from traceome.domain.observations import ObservationThresholds, UnreportedTarget
from traceome.domain.publication import finding_label
from traceome.domain.report import (
    AnsweredReview,
    PaperSource,
    ReportEntryFact,
    ReportPreference,
    StopReason,
)
from traceome.domain.vocab import RunMode
from traceome.workflows.comparison import evaluate
from traceome.workflows.comparison_text import (
    comparison_lines,
    count_text,
    missing_lines,
    rule_text,
)
from traceome.workflows.evidence import (
    Row,
    claim_for,
    coverage_statement,
    expected_call_statement,
    file_filters,
    read_counts,
    record_location,
    record_scope,
    row_status,
)


def _target_matches(text: str, thresholds: ObservationThresholds) -> Callable[[Row], bool]:
    """Resolve exact file coordinates before the case-insensitive label search."""
    field, separator, value = text.partition(":")
    field, needle = field.casefold(), text.casefold()
    if field == "contig" and separator:
        return lambda row: row.locus is not None and row.contig == value
    if separator and value.isdigit():
        return lambda row: row.locus is not None and text == f"{row.contig}:{row.position}"
    if re.fullmatch(r"t-\d+", needle):
        return lambda row: needle == row.target_id.casefold()
    if separator and field in {"depth", "quality", "joint"}:

        def measured(row: Row) -> bool:
            depth, quality = (check.state for check in thresholds.checks(row))
            return needle in (f"depth:{depth}", f"quality:{quality}", f"joint:{depth}:{quality}")

        return measured
    if separator and field == "status":
        return lambda row: needle == f"status:{row_status(row)}"
    if separator and field == "record":
        return lambda row: needle == f"record:{row.record_kind}"
    if separator and field == "source":
        return lambda row: any(needle == f"source:{c.source_event_id}" for c in row.citations)
    return lambda row: needle == row.target_id.casefold() or needle in row.label.casefold()


Topic = Literal[
    "overview",
    "highlights",
    "question",
    "plan",
    "outputs",
    "decisions",
    "comparison",
    "omissions",
    "papers",
    "stop",
]


def _groups(result: ComparisonResult) -> tuple[TargetGroup, ...]:
    return tuple(
        TargetGroup(key=name, label=finding_label(name), target_ids=ids)
        for name, ids in result.groups().items()
    )


def _rank_line(
    plan: ComparisonPlan, result: ComparisonResult, rows: tuple[Row, ...]
) -> tuple[str, ...]:
    """State a known winning value only for a resolved, single-rule rank."""
    if plan.right or result.unresolved or not result.matches:
        return ()
    metric = {"highest_depth": "DP", "highest_quality": "GQ"}.get(plan.left.test)
    if not metric:
        return ()
    row = next(row for row in rows if row.target_id == result.matches[0])
    value = row.depth if metric == "DP" else row.genotype_quality
    winners = target_focus(result.matches)
    label = ", ".join(winners) if winners else f"{len(result.matches)} matching targets"
    return (f"{metric} {value} · {label}",) if value is not None else ()


def _metrics(row: Row) -> str:
    fields = (("GT", row.genotype), ("DP", row.depth), ("GQ", row.genotype_quality))
    return " · ".join(
        f"{name} {value if value is not None else 'not recorded'}" for name, value in fields
    )


def _details(row: Row, minima: ObservationThresholds) -> tuple[str, ...]:
    location = row.position_label or "Position unavailable"
    lines = [
        f"{location} · {finding_label(row.record_kind)}",
        f"File fields · {_metrics(row)}",
        read_counts(row) or "AD not recorded. MIN_DP not recorded.",
    ]
    if row.expected_ref or row.expected_alt:
        lines.append(f"Requested REF {row.expected_ref or '?'} · ALT {row.expected_alt or '?'}")
    if row.observed_ref or row.observed_alt:
        lines.append(f"File REF {row.observed_ref or '?'} · ALT {row.observed_alt or '?'}")
    if row.record_kind != "overlap" and (span := record_location(row)):
        lines.append(span)
    if coverage := coverage_statement(row):
        lines.append(coverage)
    if expected := expected_call_statement(row):
        lines.append(expected)
    status = row_status(row)
    claim = row.claim if isinstance(row, ReportEntryFact) else claim_for(status)
    lines.append(f"{finding_label(status)} · {claim}")
    for check in (*minima.checks(row), minima.block_check(row)):
        if check and check.state == "below_limit":
            lines.append(
                f"{check.field} {check.value} is below the saved minimum of {check.minimum}."
            )
    if filters := file_filters(row):
        lines.append(filters)
    if isinstance(row, ReportEntryFact):
        lines.append("Asserted by " + ", ".join(row.asserted_by))
        if row.note:
            lines.append(f"Resolution · {row.note}")
    return tuple(lines)


@dataclass(frozen=True, kw_only=True)
class RunEvidence:
    """Only immutable values reach the agent. No service, store, file paths or execution ports."""

    run_id: str
    revision: str
    mode: RunMode
    report_id: str | None
    basis_digest: str | None
    original_question: str
    sample_id: str
    file_sample: str | None
    request: EvidenceLink
    end: EvidenceLink
    plan: EvidenceCard | None
    outputs: EvidenceCard | None
    highlights: EvidenceCard | None
    reviews: tuple[AnsweredReview, ...]
    stop: StopReason | None
    stop_details: tuple[tuple[str, EvidenceLink], ...] = ()
    papers: tuple[PaperSource, ...]
    rows: tuple[Row, ...]
    thresholds: ObservationThresholds | None
    table: EvidenceLink | None
    comparison: ReviewedComparison | None
    excluded: tuple[ReportPreference, ...]
    unreported: tuple[UnreportedTarget, ...]
    paper_warnings: tuple[str, ...]
    notice: str | None

    @property
    def sources(self) -> tuple[EvidenceLink, ...]:
        return (self.table, self.end) if self.table else (self.end,)

    @property
    def scope(self) -> str:
        return "Partial rows · unapproved" if self.stop else "Published entries"

    @property
    def _notices(self) -> tuple[str, ...]:
        return (self.notice,) if self.notice else ()

    def unavailable(
        self, reason: str, *, target_id: str | None = None, parents: tuple[SelectionStep, ...] = ()
    ) -> EvidenceCard:
        return EvidenceCard(
            title="Unavailable in this view",
            lines=(reason, *self._notices),
            sources=(self.end,),
            kind="unavailable",
            focus=(target_id,) if target_id else (),
            parents=parents,
        )

    def overview(self) -> ExplorationOverview:
        suggestions = []
        if self.stop:
            suggestions.append("Why did the run stop?")
        if self.comparison:
            suggestions.append("Explain the saved comparison.")
        if self.rows:
            suggestions.extend(
                [
                    f"What does {self.rows[0].target_id} show?",
                    "Which targets fall below the saved limits?",
                    "Which targets have the highest DP?",
                ]
            )
        suggestions.append("Which decisions were made?")
        return ExplorationOverview(
            run_id=self.run_id,
            revision=self.revision,
            mode=self.mode,
            kind="stopped" if self.stop else "published",
            report_id=self.report_id,
            basis_digest=self.basis_digest,
            original_question=self.original_question,
            sample_id=self.sample_id,
            file_sample=self.file_sample,
            thresholds=self.thresholds,
            row_count=len(self.rows) if self.thresholds else None,
            initial=self.read("overview"),
            suggestions=tuple(suggestions),
        )

    def _stop(self) -> EvidenceCard:
        if not self.stop:
            return self.unavailable("The run reached publication. There is no early stop.")
        abort = self.stop.abort
        lines = [self.stop.fault.detail]
        links = [self.end]
        if abort:
            lines.append(
                f"{abort.decided_by} stopped the run. {abort.reason or 'No reason recorded.'}"
            )
            links = [EvidenceLink(label="Stop decision", event_id=abort.decision_event_id)]
        for detail_line, detail_link in self.stop_details:
            lines.append(detail_line)
            if detail_link not in links:
                links.append(detail_link)
        return EvidenceCard(
            title=f"Stopped during {self.stop.stage}", lines=tuple(lines), sources=tuple(links)
        )

    def _comparison_title(self, comparison: ReviewedComparison) -> str:
        if comparison.result is None:
            return "Expired comparison"
        return "Unapproved comparison" if self.stop else "Approved comparison"

    def _overview(self) -> EvidenceCard:
        lines = []
        if self.stop:
            lines.append(f"Stopped during {self.stop.stage}. No report was published.")
        if self.thresholds:
            limits = self.thresholds
            lines.append(
                f"{self.scope} · {len(self.rows)} total · DP minimum {limits.minimum_depth} · GQ minimum {limits.minimum_genotype_quality}"
            )
            counts = Counter(row_status(row) for row in self.rows)
            if counts:
                lines.append(" · ".join(f"{finding_label(key)} {n}" for key, n in counts.items()))
        else:
            lines.append(
                "No verified observation table is available. Target measurements are unknown."
            )
        if self.notice:
            lines.append(self.notice)
        lines.extend(self.paper_warnings)
        if self.excluded:
            lines.append(
                f"{len(self.excluded)} {'unapproved draft' if self.stop else 'reporting'} exclusions"
            )
        if self.unreported:
            lines.append(f"{len(self.unreported)} removed during investigation")
        if self.comparison:
            lines.append(
                self._comparison_title(self.comparison) + f" · {self.comparison.plan.question}"
            )
        return EvidenceCard(
            title="Closing record" if self.stop else "Published findings",
            lines=tuple(lines),
            sources=(*self.sources, self.request),
        )

    def _decisions(self) -> EvidenceCard:
        if not self.reviews:
            return self.unavailable("No review decisions were recorded.")
        return EvidenceCard(
            title="Review decisions",
            lines=tuple(
                f"{r.stage.capitalize()} · {r.action} by {r.decided_by}"
                + (f" · {r.reason}" if r.reason else "")
                for r in self.reviews
            ),
            sources=tuple(
                EvidenceLink(
                    label=f"{r.stage.capitalize()} · {r.action}", event_id=r.decision_event_id
                )
                for r in self.reviews
            ),
        )

    def _omissions(self) -> EvidenceCard:
        labels = [f"{u.label} · {finding_label(u.reason)}" for u in self.unreported]
        labels.extend(
            f"{e.target_id} · {e.label} · excluded · {e.reason or 'No reason supplied.'}"
            for e in self.excluded
        )
        if self.notice:
            labels.append(self.notice)
        if not labels:
            return self.unavailable("No saved removal or exclusion is available in this record.")
        return EvidenceCard(
            title="Removals and unapproved exclusions" if self.stop else "Removed or excluded",
            lines=tuple(labels),
            sources=(
                *dict.fromkeys(
                    EvidenceLink(label="Exclusion decision", event_id=e.decision_event_id)
                    for e in self.excluded
                ),
                *dict.fromkeys(
                    EvidenceLink(label="Removal decision", event_id=u.decision_event_id)
                    for u in self.unreported
                ),
                self.end,
            ),
        )

    def _comparison(self) -> EvidenceCard:
        c = self.comparison
        if c is None:
            return self.unavailable(
                "No comparison was saved. You can ask about the available rows."
            )
        result = c.result
        return EvidenceCard(
            title=self._comparison_title(c),
            lines=(
                *(
                    f"{key} · {value}"
                    for key, value in comparison_lines(c, compact=True, include_decision_id=False)
                ),
                *(
                    record_scope(tuple(self.by_id[tid] for tid in result.target_ids))
                    if result
                    else ()
                ),
                *self._notices,
            ),
            groups=_groups(result) if result else (),
            selection=rule_text(c.plan, c.reviewed_minima) if result else None,
            focus=target_focus(result.matches) if result else (),
            sources=(EvidenceLink(label="Proposal", event_id=c.decision_event_id), *self.sources),
        )

    def _papers(self) -> EvidenceCard:
        if not self.papers and not self.paper_warnings:
            return self.unavailable("This record contains no cited paper excerpts.")
        lines = list(self.paper_warnings)
        for paper in self.papers:
            lines.append(f"{paper.paper} · {paper.label}")
            for quote in paper.quotes:
                lines.append(
                    f"{quote.value} · {quote.quote}"
                    + (" · " + ", ".join(quote.target_ids) if quote.target_ids else "")
                )
        links = tuple(
            EvidenceLink(label=paper.paper, event_id=paper.source_event_id)
            for paper in self.papers
            if is_uuid(paper.source_event_id)
        )
        return EvidenceCard(
            title="Saved paper excerpts", lines=tuple(lines), sources=(*links, self.end)
        )

    def read(self, topic: Topic) -> EvidenceCard:
        match topic:
            case "overview":
                return self._overview()
            case "highlights":
                return self.highlights or self.unavailable("This run has no approved explanation.")
            case "question":
                return EvidenceCard(
                    title="Original question",
                    lines=(self.original_question,),
                    sources=(self.request,),
                )
            case "stop":
                return self._stop()
            case "plan":
                return self.plan or self.unavailable("No approved plan was recorded.")
            case "outputs":
                return self.outputs or self.unavailable("No verified outputs were recorded.")
            case "decisions":
                return self._decisions()
            case "omissions":
                return self._omissions()
            case "comparison":
                return self._comparison()
            case "papers":
                return self._papers()

    @cached_property
    def by_id(self) -> Mapping[str, Row]:
        return MappingProxyType({r.target_id: r for r in self.rows})

    def target(self, target_id: str) -> EvidenceCard:
        row = self.by_id.get(target_id)
        excluded = next((e for e in self.excluded if e.target_id == target_id), None)
        decisions = (
            (EvidenceLink(label="Exclusion decision", event_id=excluded.decision_event_id),)
            if excluded
            else ()
        )
        if not row or not self.thresholds:
            if excluded:
                return EvidenceCard(
                    title="Excluded from publication",
                    kind="unavailable",
                    lines=(
                        f"{excluded.target_id} was excluded. {excluded.reason or 'No reason supplied.'}",
                    ),
                    sources=(*decisions, self.end),
                    focus=(target_id,),
                )
            return self.unavailable(
                f"No verified row for this target is available in the saved scope ({target_id}).",
                target_id=target_id,
            )
        links = self.sources
        if isinstance(row, ReportEntryFact):
            links = (
                EvidenceLink(
                    label="Open finding", event_id=self.end.event_id, claim_id=row.claim_id
                ),
                *links,
            )
        return EvidenceCard(
            title=f"{row.target_id} · {row.label}",
            lines=(
                *_details(row, self.thresholds),
                *self._notices,
                *(
                    (
                        f"Excluded from the unapproved draft. {excluded.reason or 'No reason supplied.'}",
                    )
                    if excluded
                    else ()
                ),
            ),
            sources=(*decisions, *links),
            focus=target_focus((row.target_id,)),
        )

    def find(self, text: str) -> EvidenceCard:
        """Search target labels, loci or a single exact measurement or identity filter across all pages."""
        if not self.thresholds or not text.strip():
            return self.unavailable("No searchable table or search term is available.")
        matches = _target_matches(text.strip(), self.thresholds)
        ids = tuple(row.target_id for row in self.rows if matches(row))
        return EvidenceCard(
            title="Matching targets",
            lines=(
                f"Search for {text}",
                f"{self.scope} · {len(ids)} of {len(self.rows)}",
                *self._notices,
            ),
            groups=(TargetGroup(key="matches", label="Matches", target_ids=ids),),
            selection=f"Search for {text}",
            sources=self.sources,
            focus=target_focus(ids),
        )

    def compare(
        self,
        plan: ComparisonPlan,
        *,
        parents: tuple[SelectionStep, ...] = (),
        sources: tuple[EvidenceLink, ...] = (),
    ) -> EvidenceCard:
        if not self.thresholds or not self.rows:
            return self.unavailable("A comparison needs verified observations. None are available.")
        if plan.target_ids != "all":
            missing = tuple(tid for tid in plan.target_ids if tid not in self.by_id)
            if missing:
                return self.unavailable(
                    f"Outside the saved scope · {', '.join(missing)}. No comparison was made.",
                    parents=parents,
                )
        result = evaluate(plan, self.rows, self.thresholds)
        rule = rule_text(plan, self.thresholds)
        scope = f"{self.scope} · {len(result.target_ids)} in scope"
        if parents:
            last = parents[-1]
            scope += f" · {last.group.label} · {last.selection}"
        elif plan.target_ids != "all":
            scope += " · " + ", ".join(plan.target_ids)
        return EvidenceCard(
            title="Exploratory comparison",
            kind="exploratory",
            lines=(
                rule,
                *_rank_line(plan, result, self.rows),
                scope,
                f"Possible match counts · {count_text(result.possible_counts)}",
                *(f"{name} · {value}" for name, value in missing_lines(result, plan)),
                *record_scope(tuple(self.by_id[tid] for tid in result.target_ids)),
                *self._notices,
                "The saved limits and findings are unchanged.",
            ),
            groups=_groups(result),
            selection=rule if parents or plan.target_ids == "all" else f"{scope} → {rule}",
            parents=parents,
            sources=tuple(dict.fromkeys((*self.sources, *sources))),
            focus=target_focus(result.matches),
        )
