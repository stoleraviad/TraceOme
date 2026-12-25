"""Planning agents can only cite delivered paper windows and assembly records."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import Field, StrictInt
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import Capability

from traceome.agents.guards import ToolLedger
from traceome.agents.loop_agent import LoopAgent, ToolRefusal, build_loop_agent
from traceome.agents.packets import PacketCut, clip_text_ends, whole_token_window
from traceome.agents.prompts import PromptSpec, load_prompt
from traceome.domain.assembly_names import assembly_key, paper_builds
from traceome.domain.contracts import StrictFrozenContract
from traceome.domain.grounding import (
    Cited,
    covered_ranges,
    ground_cited,
    holds,
)
from traceome.domain.handoffs import TargetSite
from traceome.domain.ports import (
    ArtifactStore,
    JourneyStore,
    PaperSearchResult,
    PaperSourcePort,
    ReferenceSourcePort,
    TaxonCandidate,
)
from traceome.domain.reference import AssemblySummary, ReferenceChoice
from traceome.domain.request_scope import PaperCoverage
from traceome.domain.steering import label_key
from traceome.workflows.agent_loop import loop_for
from traceome.workflows.papers import PaperDocumentRecord, record_extraction, verify_paper_target
from traceome.workflows.planning.models import (
    PaperRead,
    PaperReadingOutput,
    PaperTargetCandidate,
    ReferencePlannerOutput,
)
from traceome.workflows.planning.paper_intake import PaperIntakeError, extract_paper_text
from traceome.workflows.policies import PAPER_INTAKE_POLICY, PaperIntakePolicy

_PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass
class PaperReaderDeps:
    """Server-owned runtime dependencies for ``paper_reader`` (invisible to LLM tool args)."""

    papers: list[PaperDocumentRecord]
    artifacts: ArtifactStore
    journey: JourneyStore
    parent_event_id: str
    paper_source: PaperSourcePort | None = None
    policy: PaperIntakePolicy = PAPER_INTAKE_POLICY
    read: PaperRead = field(default_factory=PaperRead)


@dataclass
class ReferencePlannerDeps:
    """Server-owned runtime dependencies for ``reference_planner`` (invisible to LLM tool args)."""

    references: ReferenceSourcePort
    paper_notes: str = ""
    required_accession: str | None = None
    required_assembly: str | None = None
    """``assembly_key`` of a researcher-amended assembly name; the NCBI record must match it."""
    rejected_accessions: tuple[str, ...] = ()
    policy: PaperIntakePolicy = PAPER_INTAKE_POLICY
    observed: AssemblySummary | None = None


class _PaperWindow(StrictFrozenContract):
    paper_index: StrictInt = Field(ge=0)
    start_char: StrictInt = Field(ge=0)
    end_char: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    text: str
    label: str
    cut: PacketCut | None

    def matches(self, source: str) -> bool:
        return (
            self.start_char <= self.end_char <= self.total_chars == len(source)
            and self.text == source[self.start_char : self.end_char]
        )


def _ground_candidate(
    candidate: PaperTargetCandidate,
    docs: list[PaperDocumentRecord],
    windows: Sequence[_PaperWindow],
    builds: Sequence[frozenset[str]],
) -> TargetSite | str:
    """Deterministically verify one paper target candidate using ADR 0049 ``domain/grounding.py``."""
    if candidate.paper_index < 0 or candidate.paper_index >= len(docs):
        return (
            f"target {candidate.label!r} references invalid paper_index {candidate.paper_index} "
            f"(available: 0..{len(docs) - 1})"
        )
    doc = docs[candidate.paper_index]
    text = doc.extracted.text
    quote = candidate.quote

    anchor_value = candidate.contig if candidate.position is not None else candidate.gene
    anchor_value = anchor_value or candidate.label
    observed = [
        (w.start_char, w.end_char)
        for w in windows
        if w.paper_index == candidate.paper_index and w.matches(text)
    ]
    cited = ground_cited(text, doc.source_event_id, quote, anchor_value, observed_ranges=observed)
    if not isinstance(cited, Cited):
        guidance = (
            "Read the missing passage with read_paper_window before citing it."
            if cited == "quote_unobserved"
            else "Copy the exact passage and whole identifier from the paper without changing whitespace."
        )
        return f"target {candidate.label!r}: citation refused ({cited}). {guidance}"

    citations = [cited]
    if assembly := candidate.stated_assembly:
        witness = ground_cited(
            text, doc.source_event_id, assembly, assembly, observed_ranges=observed
        )
        if not isinstance(witness, Cited):
            return f"Assembly {assembly!r} is absent from the delivered text of {doc.label}."
        if not holds(cited.line, assembly):
            citations.append(witness)
    try:
        site = TargetSite(
            label=candidate.label,
            source="paper_discovered",
            stated_assembly=candidate.stated_assembly,
            contig=candidate.contig,
            position=candidate.position,
            ref=candidate.ref,
            alt=candidate.alt,
            gene=candidate.gene,
            change=candidate.change,
            citations=tuple(citations),
        )
        verify_paper_target(site, text, builds[candidate.paper_index])
        return site
    except ValueError as exc:
        return f"target {candidate.label!r}: {exc}"


def _coverage(
    docs: list[PaperDocumentRecord], windows: Sequence[_PaperWindow], ledger: ToolLedger
) -> tuple[PaperCoverage, ...]:
    coverage: list[PaperCoverage] = []
    for i, doc in enumerate(docs):
        spans = covered_ranges(
            [
                (w.start_char, w.end_char)
                for w in windows
                if w.paper_index == i and w.matches(doc.extracted.text)
            ]
        )
        coverage.append(
            PaperCoverage(
                label=doc.label,
                source_event_id=doc.source_event_id,
                read_chars=sum(hi - lo for lo, hi in spans),
                total_chars=len(doc.extracted.text),
            )
        )
    unavailable = {
        str(args.get("pmcid", "Paper")).strip().upper() or "Paper"
        for args, result in ledger.calls("fetch_europe_pmc_full_text", delivered_only=True)
        if isinstance(result, dict) and result.get("status") != "loaded"
    }
    for label in sorted(unavailable.difference(d.label for d in docs)):
        coverage.append(
            PaperCoverage(label=label, source_event_id=None, read_chars=0, total_chars=0)
        )
    return tuple(coverage)


def observed_assembly(choice: ReferenceChoice, ledger: ToolLedger) -> AssemblySummary | str:
    assemblies: dict[str, AssemblySummary] = {}
    for result in ledger.delivered_results("discover_assemblies", "describe_assembly"):
        items = result if isinstance(result, list) else [result]
        for item in items:
            if isinstance(item, dict):
                summary = AssemblySummary.model_validate(item)
                assemblies[summary.accession] = summary
    observed_asm = assemblies.get(choice.accession)
    if observed_asm is None:
        return (
            f"Accession {choice.accession!r} was not observed from NCBI tools. "
            "Verify it via discover_assemblies or describe_assembly before selecting."
        )
    return observed_asm


def build_paper_reader_prompt(
    *,
    research_question: str,
    target_hints: tuple[str, ...],
    paper_count: int,
    researcher_notes: str = "",
) -> PromptSpec:
    """Load and render Stage 1's SHA-256 content-addressed ``paper_reader`` prompt.

    ``researcher_notes`` carries Gate 1 feedback, including ``rejected: x, y`` target labels.
    """
    return load_prompt(
        _PROMPTS_DIR / "paper_reader.md",
        "paper_reader",
        research_question=research_question,
        target_hints=", ".join(target_hints) if target_hints else "none",
        paper_count=str(paper_count),
        researcher_notes=researcher_notes or "none",
    )


def build_paper_reader_agent() -> LoopAgent[PaperReaderDeps, PaperReadingOutput]:
    """Build Stage 1's ``paper_reader`` agent with deferred Europe PMC capability & ADR 0049 gate."""
    europe_pmc_cap: Capability[PaperReaderDeps] = Capability(
        id="europe_pmc_lookup",
        description=(
            "Search Europe PMC and fetch open-access JATS XML full text when a prompt or paper "
            "cites an external PMCID/DOI not already attached."
        ),
        instructions=(
            "Fetch full text by PMCID, then read windows from the newly appended paper_index "
            "so every extracted target carries a verbatim quote from the fetched text."
        ),
        defer_loading=True,
    )

    @europe_pmc_cap.tool
    def search_europe_pmc(
        ctx: RunContext[PaperReaderDeps], query: str, page_size: StrictInt = 5
    ) -> tuple[PaperSearchResult, ...] | ToolRefusal:
        """Search Europe PMC for open-access papers matching ``query``."""
        if ctx.deps.paper_source is None:
            return ToolRefusal(error="paper_source_unavailable")
        capped = min(max(page_size, 1), ctx.deps.policy.max_tool_items)
        return ctx.deps.paper_source.search_papers(query, page_size=capped)

    @europe_pmc_cap.tool(sequential=True)
    def fetch_europe_pmc_full_text(ctx: RunContext[PaperReaderDeps], pmcid: str) -> dict:
        """Download Europe PMC full-text XML for ``pmcid``, record Claim-Check event, and register."""
        if ctx.deps.paper_source is None:
            return {"status": "unavailable"}
        pmcid = pmcid.strip().upper()
        for index, loaded in enumerate(ctx.deps.papers):
            if loaded.label == pmcid:
                return {
                    "status": "loaded",
                    "paper_index": index,
                    "pmcid": pmcid,
                    "source_event_id": loaded.source_event_id,
                    "total_chars": len(loaded.extracted.text),
                }
        doc = ctx.deps.paper_source.fetch_full_text(pmcid)
        if doc is None:
            return {"status": "not_found", "pmcid": pmcid}
        try:
            extracted = extract_paper_text(doc.content, doc.media_type, policy=ctx.deps.policy)
        except PaperIntakeError as exc:
            return {"status": "extract_failed", "code": exc.code, "detail": exc.detail}

        new_index = len(ctx.deps.papers)
        paper = record_extraction(
            ctx.deps.journey,
            ctx.deps.artifacts,
            parent_event_id=ctx.deps.parent_event_id,
            paper_index=new_index,
            extracted=extracted,
            original=doc,
            pmcid=pmcid,
        )
        ctx.deps.parent_event_id = paper.source_event_id
        ctx.deps.papers.append(paper)
        return {
            "status": "loaded",
            "paper_index": new_index,
            "pmcid": pmcid,
            "source_event_id": paper.source_event_id,
            "total_chars": len(extracted.text),
        }

    loop_agent = build_loop_agent(
        loop=loop_for("paper_reader"),
        deps_type=PaperReaderDeps,
        output_type=PaperReadingOutput,
        capabilities=[europe_pmc_cap],
    )
    agent = loop_agent.agent

    @agent.tool
    def read_paper_window(
        ctx: RunContext[PaperReaderDeps],
        paper_index: StrictInt = 0,
        start_char: StrictInt = 0,
        max_chars: StrictInt | None = None,
    ) -> _PaperWindow:
        """Read a bounded verbatim character window from paper ``paper_index``."""
        if paper_index < 0 or paper_index >= len(ctx.deps.papers):
            raise IndexError(
                f"no paper is loaded at paper_index {paper_index} "
                f"(count={len(ctx.deps.papers)}); fetch the cited paper first"
            )
        record = ctx.deps.papers[paper_index]
        text = record.extracted.text
        requested = ctx.deps.policy.default_window_chars if max_chars is None else max_chars
        capped = min(max(requested, 256), ctx.deps.policy.page_window_chars)
        start = max(0, min(start_char, len(text)))
        end = min(len(text), start + capped)
        whole_start, whole_end = whole_token_window(text, start, end)
        if whole_start < whole_end:
            end = whole_end
        split = whole_start != start or whole_end != end
        remaining = len(text) - end
        cut = None
        if remaining or split:
            cut = PacketCut(
                field="text",
                omitted_count=remaining or start,
                why="bounded window split a token at an edge"
                if split
                else "bounded paper reading window",
                read_with=f"read_paper_window(paper_index={paper_index}, start_char={end})"
                if remaining
                else None,
            )
        return _PaperWindow(
            paper_index=paper_index,
            label=record.label,
            start_char=start,
            end_char=end,
            total_chars=len(text),
            text=text[start:end],
            cut=cut,
        )

    @loop_agent.result_validator
    def verify_paper_targets(
        ctx: RunContext[PaperReaderDeps],
        output: PaperReadingOutput,
    ) -> PaperReadingOutput:
        ledger = ctx.validation_context
        if not isinstance(ledger, ToolLedger):
            raise TypeError("paper_reader must run under run_agent_loop (no ToolLedger)")
        windows = [
            _PaperWindow.model_validate(r) for r in ledger.delivered_results("read_paper_window")
        ]
        if not any(w.text.strip() for w in windows):
            raise ModelRetry("Read the paper with read_paper_window before drawing any conclusion.")
        if output.stated_assembly and not any(
            holds(w.text, output.stated_assembly) for w in windows
        ):
            raise ModelRetry("Only state an assembly written in a delivered paper window.")
        if len({label_key(t.label) for t in output.targets}) != len(output.targets):
            raise ModelRetry("Use a unique, unambiguous label for each paper target.")
        grounded: list[TargetSite] = []
        errors: list[str] = []
        builds = [paper_builds(doc.extracted.text) for doc in ctx.deps.papers]
        for candidate in output.targets:
            result = _ground_candidate(candidate, ctx.deps.papers, windows, builds)
            if isinstance(result, str):
                errors.append(result)
            else:
                grounded.append(result)
        if errors:
            raise ModelRetry("ADR 0049 citation verification failed: " + "; ".join(errors))
        ctx.deps.read = PaperRead(
            targets=tuple(grounded), coverage=_coverage(ctx.deps.papers, windows, ledger)
        )
        return output

    return loop_agent


def build_reference_planner_prompt(
    *,
    sample_id: str,
    research_question: str,
    target_hints: tuple[str, ...],
    amendment_notes: str,
) -> PromptSpec:
    """Load and render Stage 1's SHA-256 content-addressed ``reference_planner`` prompt."""
    return load_prompt(
        _PROMPTS_DIR / "reference_planner.md",
        "reference_planner",
        sample_id=sample_id,
        research_question=research_question,
        target_hints=", ".join(target_hints) if target_hints else "none",
        amendment_notes=amendment_notes or "none",
    )


def build_reference_planner_agent() -> LoopAgent[ReferencePlannerDeps, ReferencePlannerOutput]:
    """Build Stage 1's ``reference_planner`` agent with deferred specialist capabilities."""
    paper_check_cap: Capability[ReferencePlannerDeps] = Capability(
        id="paper_evidence_check",
        description=(
            "Read extracted paper summary and stated assembly notes when reconciling a paper or "
            "researcher amendment."
        ),
        instructions="Treat paper claims as unverified evidence to reconcile against NCBI.",
        defer_loading=True,
    )

    @paper_check_cap.tool
    def read_paper_summary(ctx: RunContext[ReferencePlannerDeps]) -> str:
        """Return bounded summary of optional paper notes & stated assembly claims."""
        if not ctx.deps.paper_notes:
            return "No paper evidence was supplied for this run."
        return clip_text_ends(ctx.deps.paper_notes, ctx.deps.policy.summary_clip_chars)

    loop_agent = build_loop_agent(
        loop=loop_for("reference_planner"),
        deps_type=ReferencePlannerDeps,
        output_type=ReferencePlannerOutput,
        capabilities=[paper_check_cap],
    )
    agent = loop_agent.agent

    @agent.tool
    def resolve_taxon(
        ctx: RunContext[ReferencePlannerDeps], query: str
    ) -> tuple[TaxonCandidate, ...]:
        """Resolve a species name or NCBI taxon ID."""
        return ctx.deps.references.resolve_taxon(query)

    @agent.tool
    def discover_assemblies(
        ctx: RunContext[ReferencePlannerDeps],
        taxon_id: StrictInt,
        limit: StrictInt = 10,
    ) -> tuple[AssemblySummary, ...]:
        """Discover candidate reference genome assemblies for ``taxon_id``."""
        capped = min(max(limit, 1), ctx.deps.policy.max_tool_items)
        return ctx.deps.references.discover_assemblies(taxon_id, limit=capped)

    @agent.tool
    def describe_assembly(
        ctx: RunContext[ReferencePlannerDeps], accession: str
    ) -> AssemblySummary | None:
        """Fetch exact metadata for one assembly accession (e.g. ``GCF_000001405.40``)."""
        return ctx.deps.references.describe_assembly(accession)

    @loop_agent.result_validator
    def verify_reference_choice(
        ctx: RunContext[ReferencePlannerDeps],
        choice: ReferencePlannerOutput,
    ) -> ReferencePlannerOutput:
        if (
            ctx.deps.required_accession is not None
            and choice.accession != ctx.deps.required_accession
        ):
            raise ModelRetry(
                f"Researcher amended reference_genome to {ctx.deps.required_accession!r}; "
                "verify and select that exact accession via describe_assembly."
            )
        if choice.accession in ctx.deps.rejected_accessions:
            raise ModelRetry(
                f"rejected: {', '.join(ctx.deps.rejected_accessions)} — the researcher rejected "
                f"{choice.accession!r} at Gate 1; select a different verified assembly."
            )
        ledger = ctx.validation_context
        if not isinstance(ledger, ToolLedger):  # pragma: no cover - run_agent_loop always sets it
            raise TypeError("reference_planner must run under run_agent_loop (no ToolLedger)")
        selection = observed_assembly(choice, ledger)
        if isinstance(selection, str):
            raise ModelRetry(selection)
        required = ctx.deps.required_assembly
        if required is not None and assembly_key(selection.assembly_name) != required:
            raise ModelRetry(
                f"Researcher amended reference_genome to assembly {required!r}; NCBI names "
                f"{choice.accession!r} {selection.assembly_name!r}. Select an observed NCBI "
                "assembly with that name."
            )
        ctx.deps.observed = selection
        return choice

    return loop_agent
