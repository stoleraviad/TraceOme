"""Build a demo from the verified observations and recorded inputs of a completed run."""

import json
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from pathlib import Path

from pydantic import TypeAdapter

from traceome.adapters.biotools import PysamBioToolsAdapter
from traceome.adapters.nebius import NebiusConfig
from traceome.domain.events import EventPointer, JourneyEvent
from traceome.domain.evidence import CHECK_BATCH_RAN_EVENT, CheckBatch
from traceome.domain.execution import EXECUTION_JOB_OBSERVED_EVENT, ExecutionJobObservedPayload
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import RunAssembly, TargetSite, parse_target_hint
from traceome.domain.observations import (
    GVCF_OBSERVATION_TABLE_EVENT,
    FlankingRecord,
    GvcfObservationTablePayload,
    InvestigationTable,
    ObservedTargetRow,
    TargetEvidence,
)
from traceome.domain.ports import TaxonCandidate, VcfRegionQuery
from traceome.domain.proposal import ReferenceSelectedFact
from traceome.domain.vocab import CONFIDENT_STATUSES
from traceome.engine.errors import JourneyValidationError
from traceome.interfaces import demo
from traceome.interfaces.commands import RunConfiguration, RunServiceError
from traceome.interfaces.repository import RunStore, run_repository
from traceome.settings import Settings
from traceome.workflows.evidence.receipts import InvestigationHistory
from traceome.workflows.investigation import (
    ObservationContext,
    normalize_targets,
    observe_targets_in_gvcf,
    read_sample_records,
)
from traceome.workflows.milestones import REFERENCE_SELECTED_EVENT, project_milestones
from traceome.workflows.planning import ReferenceMetadata
from traceome.workflows.policies import INVESTIGATION_POLICY
from traceome.workflows.reporting import read_reviewed_report

_TAXA = TypeAdapter(tuple[TaxonCandidate, ...])


class ScenarioRecordError(ValueError):
    """The run folder cannot become a faithful scenario (the message says why)."""


GvcfReader = Callable[[Sequence[VcfRegionQuery], str], Sequence[FlankingRecord]]
"""Reads every gVCF record overlapping the regions, for the named sample (``--gvcf``)."""


def record_scenario(
    run_dir: Path,
    *,
    source: str | None = None,
    gvcf: GvcfReader | None = None,
    flank_bases: int | None = None,
    db_path: Path | None = None,
) -> demo.RecordedScenario:
    """Capture a replayable scenario from verified table records or the matching gVCF."""
    resolved_db = (
        db_path
        if db_path is not None
        else run_dir.parent.parent / str(Settings.model_fields["db_filename"].default)
    )
    use_file = (run_dir / "journey.jsonl").is_file() or not resolved_db.is_file()
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        store_backend="file" if use_file else "sqlite",
        data_dir=run_dir.parent.parent if use_file else resolved_db.parent,
        db_filename=resolved_db.name,
    )
    try:
        with closing(run_repository(settings)) as repo:
            opened = repo.open(run_dir.name)
            return _record_scenario_from_store(
                run_dir, opened.store, source=source, gvcf=gvcf, flank_bases=flank_bases
            )
    except ScenarioRecordError:
        raise
    except (JourneyValidationError, RunServiceError, ValueError, OSError) as exc:
        raise ScenarioRecordError(f"{run_dir} could not be verified") from exc


def _record_scenario_from_store(
    run_dir: Path,
    store: RunStore,
    *,
    source: str | None = None,
    gvcf: GvcfReader | None = None,
    flank_bases: int | None = None,
) -> demo.RecordedScenario:
    events = store.events()
    milestones = project_milestones(events)
    request, target_list = milestones.run_request, milestones.target_list
    outcome = milestones.investigation_outcome
    if request is None or target_list is None or outcome is None:
        raise ScenarioRecordError(f"{run_dir} has no request, target list or investigation outcome")
    if milestones.published_report is None:
        raise ScenarioRecordError(f"{run_dir} is not finished: it published no report")
    history = InvestigationHistory.read(events, store)
    report = read_reviewed_report(milestones, history)
    _refuse_unreplayable_targets(target_list.targets)

    table_event = _outcome_table_event(events, outcome.evidence_pointers)
    table = report.tables[outcome.findings.table_artifact_ref]
    if gvcf is None:
        cut = [r.target_id for r in table.rows if _cut_may_reach_target(r)]
        if cut:
            raise ScenarioRecordError(
                f"the observation table's cut of the nearby gVCF records may reach the target "
                f"for {', '.join(cut)} (InvestigationPolicy.region_record_limit): "
                "pass --gvcf to read them from the gVCF"
            )
        records: Iterable[FlankingRecord] = (r for row in table.rows for r in row.flanking_records)
    else:
        records = gvcf(
            _target_windows(table, flank_bases), table.selected_sample or request.sample_id
        )
    built = GvcfObservationTablePayload.model_validate(table_event.payload)
    _refuse_unreplayable_table(built, table, target_list.targets)

    config = RunConfiguration.find(events)
    if config and config.mode != "live":
        raise ScenarioRecordError(f"{run_dir} is not a live run")
    selected = _event(events, milestones.reference_selected_event_id, REFERENCE_SELECTED_EVENT)
    reference = ReferenceSelectedFact.model_validate(selected.payload)
    metadata = ReferenceMetadata.from_record(selected, reference.selection(), store)
    payload = {
        "source": source
        or f"live run on {reference.accession} ({request.requested_at[:10]}), recorded by "
        "`traceome demo record` from its Journey and observation table",
        "sample_id": request.sample_id,
        "research_question": request.research_question,
        "target_hints": [t.label for t in target_list.targets],
        "taxon": _recorded_taxon(history, selected, reference.taxon_id),
        "assembly": metadata.assembly,
        "sequences": metadata.sequences,
        "companion": metadata.companion,
        "planner_rationale": reference.rationale,
        "eva_aliases": {
            s.refseq_accession: s.sequence_name for s in metadata.sequences if s.refseq_accession
        },
        "reference_spans": _reference_spans(events),
        "group_statuses": list(
            dict.fromkeys(row.key for row in table.rows if row.key not in CONFIDENT_STATUSES)
        ),
        "expected_status_counts": built.summary.status_counts,
        "gvcf_records": _gvcf_lines(records),
        "job_timings": {
            job.operation: [round(job.queue_seconds), round(job.run_seconds)]
            for job in (
                ExecutionJobObservedPayload.model_validate(e.payload)
                for e in events
                if e.event_type == EXECUTION_JOB_OBSERVED_EVENT
            )
            if job.status == "succeeded"
            and job.queue_seconds is not None
            and job.run_seconds is not None
        },
    }
    recorded = demo.RecordedScenario.model_validate(payload)
    _verify_replay(recorded, table)
    return recorded


def _verify_replay(recorded: demo.RecordedScenario, table: InvestigationTable) -> None:
    """Only accept a replay that reproduces every selected measurement and omission."""
    scenario = recorded.to_demo_scenario("verify")
    assembly = RunAssembly(
        accession=scenario.assembly.accession,
        assembly_name=scenario.assembly.assembly_name,
        paired_accession=scenario.assembly.paired_accession,
    )
    try:
        targets = normalize_targets(
            [
                parse_target_hint(hint, stated_assembly=assembly.assembly_name)
                for hint in scenario.target_hints
            ],
            run_assembly=assembly,
            header_contigs=[name for name, _ in scenario.gvcf_contigs],
            variants=demo.demo_variant_source(scenario),
        )
        with tempfile.TemporaryDirectory() as scratch:
            path, index = demo.build_demo_gvcf(Path(scratch), scenario)
            replay = observe_targets_in_gvcf(
                targets,
                ObservationContext(
                    run_id=table.run_id,
                    target_list_id=table.target_list_id,
                    reference_genome=table.reference_genome,
                    vcf_uri=str(path),
                    index_path=str(index),
                    sample_id=scenario.gvcf_sample,
                ),
                biotools=PysamBioToolsAdapter(),
            )
    except (ValueError, OSError, ProviderError) as exc:
        raise ScenarioRecordError(
            "The supplied evidence does not reproduce the recorded observations"
        ) from exc
    fields = {*TargetEvidence.model_fields, "target_id", "label", "status", "block_end"}
    for actual, saved in zip(replay.rows, table.rows, strict=True):
        if actual.model_dump(include=fields) != saved.model_dump(include=fields):
            raise ScenarioRecordError(
                f"Replay does not reproduce the recorded observation for {saved.target_id}"
            )
    if {key: count for key, count in recorded.expected_status_counts.items() if count} != dict(
        Counter(r.key for r in replay.rows)
    ):
        raise ScenarioRecordError("Replay does not reproduce the reviewed totals")


def gvcf_reader(uri: str, settings: Settings) -> GvcfReader:
    """Read a gVCF (local path or ``s3://`` URI) with the Stage 3 observer's own query and sample
    rule (``select_sample_index``: a multi-sample file must name the run's sample)."""
    tools = PysamBioToolsAdapter()
    try:
        s3_env = (
            NebiusConfig.from_settings(settings).htslib_s3_env()
            if uri.startswith("s3://")
            else None
        )
    except (ProviderError, ValueError) as exc:
        raise ScenarioRecordError(f"cannot configure S3 access for {uri}: {exc}") from exc

    def read(regions: Sequence[VcfRegionQuery], sample_id: str) -> Sequence[FlankingRecord]:
        try:
            header = tools.read_vcf_header(uri, s3_env=s3_env)
            if sample_id not in header.samples:
                raise ScenarioRecordError("The selected sample differs from the recorded column")
            return read_sample_records(
                tools, uri, regions, samples=header.samples, sample_id=sample_id, s3_env=s3_env
            )
        except ProviderError as exc:
            raise ScenarioRecordError(f"Cannot read the selected input. {exc.detail}") from exc

    return read


def write_scenario(scenario: demo.RecordedScenario, path: Path) -> Path:
    """Use the shipped layout and canonical order for the embedded provider records."""
    payload = scenario.model_dump(mode="json", exclude_unset=True)
    for key in ("taxon", "assembly", "companion"):
        if payload[key] is not None:
            payload[key] = dict(sorted(payload[key].items()))
    payload["sequences"] = [dict(sorted(item.items())) for item in payload["sequences"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _event(events: Sequence[JourneyEvent], event_id: str | None, event_type: str) -> JourneyEvent:
    found = next((e for e in events if e.event_id == event_id), None)
    if found is None or found.event_type != event_type:
        raise ScenarioRecordError(f"the run has no active {event_type}")
    return found


def _outcome_table_event(
    events: Sequence[JourneyEvent], pointers: Sequence[EventPointer]
) -> JourneyEvent:
    """The observation table the approved investigation outcome rests on."""
    ids = [p.source_event_id for p in pointers if p.event_type == GVCF_OBSERVATION_TABLE_EVENT]
    if len(ids) != 1:
        raise ScenarioRecordError("the investigation outcome names no single observation table")
    return _event(events, ids[0], GVCF_OBSERVATION_TABLE_EVENT)


def _refuse_unreplayable_targets(targets: Sequence[TargetSite]) -> None:
    """The replay re-enters each target as a researcher hint: only positional hints survive that
    (an rsID needs its recorded dbSNP placements, a paper target its source)."""
    unreplayable = [
        t.label
        for t in targets
        if t.source != "user_request" or t.contig is None or t.position is None
    ]
    if unreplayable:
        raise ScenarioRecordError(
            f"only positional researcher targets can be replayed; not: {', '.join(unreplayable)}"
        )


def _cut_may_reach_target(row: ObservedTargetRow) -> bool:
    """A capped, position-ordered prefix may omit a record that covers the target."""
    if not row.truncated_flanking_count or row.position is None:
        return False
    span_end = row.position + max(1, len(row.expected_ref or "")) - 1
    return not row.flanking_records or row.flanking_records[-1].position <= span_end


def _refuse_unreplayable_table(
    built: GvcfObservationTablePayload, table: InvestigationTable, targets: Sequence[TargetSite]
) -> None:
    """The replay starts from the Stage 1 target list under the demo's investigation policy, so a
    table that Gate 2 changed (targets dropped, added or replaced, DP/GQ amended, rows retried) or
    that ran under other thresholds cannot be reproduced from what a scenario carries."""
    if [r.label for r in table.rows] != [t.label for t in targets]:
        raise ScenarioRecordError("Gate 2 changed the observed targets; the replay cannot")
    if built.retry_decision_ids or built.base_table_event_id is not None:
        raise ScenarioRecordError("the observation table was rebuilt by a Gate 2 decision")
    policy = INVESTIGATION_POLICY
    used = (table.minimum_depth, table.minimum_genotype_quality, table.window_flank_bases)
    replayed = (policy.minimum_depth, policy.minimum_genotype_quality, policy.window_flank_bases)
    if used != replayed:
        raise ScenarioRecordError(f"the table used DP/GQ/window {used}; the replay uses {replayed}")


def _target_windows(table: InvestigationTable, flank_bases: int | None) -> list[VcfRegionQuery]:
    flank = table.window_flank_bases if flank_bases is None else flank_bases
    return [
        VcfRegionQuery(contig=contig, start=max(1, position - flank), end=position + flank)
        for contig, position in filter(None, (row.locus for row in table.rows))
    ]


def _recorded_taxon(
    history: InvestigationHistory, selected: JourneyEvent, taxon_id: int
) -> TaxonCandidate | None:
    """A direct assembly choice may have no taxonomy lookup."""
    attempts = history.evidence_before(selected).runs
    if len(selected.parent_ids) != 1 or selected.parent_ids[0] not in attempts:
        raise ScenarioRecordError("The reference has no recorded planner")
    run = attempts[selected.parent_ids[0]]
    if run.inputs.role != "reference_planner":
        raise ScenarioRecordError("The reference belongs to another agent")
    for uid in reversed(run.chain):
        for tool in reversed(attempts[uid].tools.values()):
            if tool.tool_name == "resolve_taxon" and tool.result_ref:
                for candidate in _TAXA.validate_json(history.artifacts.get_bytes(tool.result_ref)):
                    if candidate.taxon_id == taxon_id:
                        return candidate
    return None


def _reference_spans(events: Sequence[JourneyEvent]) -> dict[str, str]:
    spans: dict[str, str] = {}
    for event in events:
        if event.event_type != CHECK_BATCH_RAN_EVENT:
            continue
        batch = CheckBatch.model_validate(event.payload)
        if batch.method != "ref_on_run_fasta":
            continue
        for answer in batch.answers:
            if answer.outcome not in ("pass", "conflict"):
                continue
            span = answer.reference_span
            if span is None or span.length != len(span.bases):
                raise ScenarioRecordError("The reference check lacks the exact recorded span")
            key = f"{span.sequence}:{span.position}:{span.length}"
            if spans.setdefault(key, span.bases.upper()) != span.bases.upper():
                raise ScenarioRecordError("The same reference span has conflicting readings")
    return spans


def _gvcf_lines(records: Iterable[FlankingRecord]) -> list[str]:
    lines: list[str] = []
    for r in sorted(dict.fromkeys(records), key=lambda row: (row.contig, row.position)):
        info = f"END={r.end_position}" if r.end_position is not None else "."
        fields = {
            "GT": r.genotype,
            "DP": r.depth,
            "GQ": r.genotype_quality,
            "AD": r.ad_text,
            "MIN_DP": r.min_dp,
            "FT": r.sample_filter,
        }
        sample = {tag: str(value) for tag, value in fields.items() if value is not None}
        lines.append(
            "\t".join(
                (
                    r.contig,
                    str(r.position),
                    ".",
                    r.ref,
                    r.alt,
                    ".",
                    r.site_filter or ".",
                    info,
                    ":".join(sample) or ".",
                    ":".join(sample.values()) or ".",
                )
            )
        )
    return lines
