"""Render the saved report with the recorded wording and evidence links."""

import re
from collections.abc import Mapping, Sequence

from traceome.domain.comparison import ReviewedComparison
from traceome.domain.publication import finding_label
from traceome.domain.report import JourneyLogLine, ReportEntryFact
from traceome.domain.request_scope import coverage_warnings
from traceome.workflows.comparison_text import comparison_lines
from traceome.workflows.evidence import record_details
from traceome.workflows.reporting.models import FrozenReportBasis


def _fmt_alleles(ref: str | None, alt: str | None) -> str:
    if ref and alt:
        return f"{ref}>{alt}"
    if ref:
        return ref
    if alt:
        return alt
    return "—"


def _literal(text: str) -> str:
    marker = "`" * (1 + max((len(x) for x in re.findall(r"`+", text)), default=0))
    return f"{marker} {text} {marker}"


def markdown_text(value: str) -> str:
    """Keep inline scientific fields literal even if they contain Markdown or HTML."""
    clean = " ".join(value.split())
    if any(c in clean for c in "[]<*&~`\\") or re.search(r"(?<!\w)_|_(?!\w)", clean):
        return _literal(clean)
    return clean


def literal_block(text: str) -> list[str]:
    fence = "`" * max(3, 1 + max((len(x) for x in re.findall(r"`+", text)), default=0))
    return [fence, text, fence]


def comparison_markdown(comparison: ReviewedComparison) -> list[str]:
    return [f"- **{label}** · {_literal(value)}" for label, value in comparison_lines(comparison)]


def markdown_cell(value: object) -> str:
    """One markdown table cell (pipes escaped, whitespace collapsed)."""
    text = markdown_text(str(value)) if value is not None else ""
    return text.replace("|", "\\|") or "—"


_BLOCK_TITLES: Mapping[str, str] = {
    "verified": "Verified target identities and sample observations",
    "not_verified": "Not verified (no sample conclusion)",
    "flagged": "Flagged for researcher review",
}
_UNREPORTED_TEXT: Mapping[str, str] = {
    "dropped_at_gate2": "dropped by the researcher at Gate 2",
    "replaced_at_gate2": "replaced by the researcher at Gate 2",
}
_HEADER = (
    "| Target ID | Label | Source | Source text | Status | Verdict | Differences | Concordance | Position | "
    "Expected | Observed | File GT | DP | GQ | Inclusion decision | Claim |"
)


def _row_cells(entry: ReportEntryFact) -> tuple[object, ...]:
    record = f"{','.join(entry.record_alts)} (record)" if entry.record_alts else None
    return (
        entry.target_id,
        entry.label,
        ", ".join(entry.asserted_by),
        " · ".join(c.line for c in entry.citations) or None,
        finding_label(entry.status),
        entry.verdict,
        ", ".join(entry.differences) or None,
        entry.allele_concordance,
        entry.position_label or "—",
        _fmt_alleles(entry.expected_ref, entry.expected_alt or record),
        _fmt_alleles(entry.observed_ref, entry.observed_alt),
        entry.genotype,
        entry.depth,
        entry.genotype_quality,
        ", ".join(entry.approved_by) or None,
        entry.claim,
    )


def _row_notes(entry: ReportEntryFact) -> list[str]:
    notes = [
        n
        for n in (
            f"Record kind `{entry.record_kind}`" if entry.status == "no_coverage" else None,
            *record_details(entry),
            entry.translation_note,
            entry.note if entry.note != entry.translation_note else None,
            *entry.check_notes,
        )
        if n
    ]
    if entry.review_event_id:
        notes.append(f"accepted at Gate 2 (`{entry.review_event_id}`)")
    lines = [f"- {entry.target_id}: {' · '.join(markdown_text(n) for n in notes)}"] if notes else []
    for prior in entry.earlier_claims:
        lines.append(
            f"- {entry.target_id} · Earlier target only · {markdown_text(prior.label)} · claim `{prior.claim_id}` · replacement decision `{prior.decision_event_id}`"
        )
        for c in prior.citations:
            lines.append(
                f"  - Earlier source `{c.source_event_id}` · span {c.start_offset}–{c.end_offset} · {markdown_text(c.line)}"
            )
    return lines


def render_grounded_report_markdown(
    basis: FrozenReportBasis,
    *,
    entries: Sequence[ReportEntryFact] | None = None,
    journey_log: Sequence[JourneyLogLine] = (),
) -> str:
    """Render the selected facts, evidence links and decisions in the frozen report."""
    sections = basis.sections
    rows = sections.entries if entries is None else entries
    th = sections.thresholds
    dp_label = f"DP >= {th.minimum_depth}"
    gq_label = f"GQ >= {th.minimum_genotype_quality}"

    question = sections.run_metadata.research_question
    lines = [
        f"# TraceOme Grounded Report (`{basis.report_id}`)",
        "",
        "## Question and observations",
        "",
        "Research question",
        "",
        *literal_block(question),
        "",
        f"{sections.entry_count} reported · {len(sections.excluded_targets)} excluded from publication · "
        f"{len(sections.unreported)} removed during investigation",
        "",
    ]
    for warning in coverage_warnings(sections.run_metadata.paper_coverage):
        lines.extend([_literal(warning), ""])
    if sample := sections.run_metadata.file_sample:
        lines.extend([f"File sample · {_literal(sample)}", ""])
    if comparison := sections.comparison:
        lines.extend(
            [
                "### Researcher comparison",
                "",
                f"Reviewed limits · {dp_label} · {gq_label}. The comparison leaves recorded statuses unchanged.",
                "",
            ]
        )
        lines.extend(comparison_markdown(comparison))
        lines.append("")
    if sections.comparisons:
        lines.extend(["### Recorded comparisons", ""])
        for ref in sections.comparisons:
            lines.append(f"- {_literal(ref.value)}")
        lines.append("")
    if sections.findings:
        lines.extend(
            ["### Investigation findings", "", "An item can support more than one finding.", ""]
        )
        lines.extend(f"- {f.display} (`{f.path}`)" for f in sections.findings)
    lines.extend(
        [
            "",
            "A verified item has a checked identity. Its observation is a separate result. "
            "A missing or unusable call leaves the sample result unknown.",
            "",
            "Source text is copied from the supplied material. File GT is the raw genotype field. "
            "DP is depth. GQ is genotype quality. A dash means no value was recorded.",
            "",
            "## Supporting evidence",
            "",
            f"- **Run ID:** `{basis.run_id}`",
            f"- **Reference Genome:** `{basis.reference_genome}`",
            f"- **Basis Digest:** `{basis.basis_digest}`",
            f"- **Active Observation Thresholds:** {dp_label}, {gq_label}",
            f"- **Verified Evidence Pointers:** {len(basis.evidence_pointers)}",
            f"- **Recorded citations** · {len(basis.citations)}",
            f"- The appendix ends at event {sections.journey_log_count}. "
            "The later review and publication decisions are recorded in the Journey.",
        ]
    )
    if th.amended:
        lines.append(
            f"- **Amended Thresholds Notice:** Researcher overrode baseline "
            f"(DP >= {th.default_minimum_depth}, GQ >= {th.default_minimum_genotype_quality}) "
            f"to {dp_label}, {gq_label}."
        )

    if sections.findings:
        lines.extend(["", "**Supporting items by finding**", ""])
        lines.extend(f"- `{f.path}` · {', '.join(f.target_ids)}" for f in sections.findings)

    by_id = {entry.target_id: entry for entry in rows}
    block = None
    for group in sections.groups:
        members = [by_id[tid] for tid in group.target_ids if tid in by_id]
        if not members:
            continue
        if group.block != block:
            block = group.block
            lines.extend(["", f"## {_BLOCK_TITLES[block]}"])
        lines.extend(["", f"### {finding_label(group.name)} ({len(members)})", ""])
        lines.extend([f"_{group.caption}_", ""])
        lines.extend([_HEADER, "| " + " | ".join([":---"] * (_HEADER.count("|") - 1)) + " |"])
        notes: list[str] = []
        for entry in members:
            lines.append("| " + " | ".join(markdown_cell(c) for c in _row_cells(entry)) + " |")
            notes.extend(_row_notes(entry))
        if notes:
            lines.extend(["", *notes])
    if not rows:
        lines.extend(["", "_No target entries recorded._"])

    if sections.unreported or sections.excluded_targets:
        lines.extend(["", "## Accounted, not reported", ""])
        for un in sections.unreported:
            lines.append(
                f"- {markdown_text(un.label)}: {_UNREPORTED_TEXT[un.reason]} (`{un.decision_event_id}`)"
            )
        for ex in sections.excluded_targets:
            lines.append(
                f"- {ex.target_id} ({markdown_text(ex.label or '—')}): excluded at Gate 3 — {markdown_cell(ex.reason)}"
            )

    if sections.papers:
        lines.extend(["", "## Papers"])
        for paper in sections.papers:
            lines.extend(
                [
                    "",
                    f"### {paper.paper} — {markdown_text(paper.label)} (`{paper.source_event_id}`)",
                    "",
                ]
            )
            for quote in paper.quotes:
                asserted = f" — cited for {', '.join(quote.target_ids)}" if quote.target_ids else ""
                lines.extend(literal_block(quote.quote))
                lines.append(f"> — `{quote.value}`{asserted}")
                lines.append("")

    if sections.artifacts:
        lines.extend(["", "## Artifacts", ""])
        for card in sections.artifacts:
            steps = "; ".join(
                f"{line.action}, {line.check} by {line.actor} (`{line.event_id}`)"
                for line in card.lines
            )
            lines.append(f"- {_literal(card.location)}: {steps}")

    lines.extend(["", "## Key Decision Flow", ""])
    for line in sections.key_decision_flow:
        details = f" — {'; '.join(line.details)}" if line.details else ""
        lines.append(
            f"{line.seq}. [{line.phase}] {markdown_text(line.title)}{' ' + markdown_text(details) if details else ''} (`{line.event_id}`)"
        )
    if not sections.key_decision_flow:
        lines.append("_No recorded decisions._")

    if journey_log:
        lines.extend(
            [
                "",
                "## Appendix: Full Journey Log",
                "",
                "| # | Event ID | Event | Phase | Level | Title | Artifacts |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for line in journey_log:
            artifacts = ", ".join(f"`{a}`" for a in line.artifact_ids)
            lines.append(
                f"| {line.seq} | `{line.event_id}` | {line.event_type} | {line.phase} | "
                f"{line.level} | {markdown_cell(line.title)} | {artifacts or '—'} |"
            )

    return "\n".join(lines).rstrip() + "\n"
