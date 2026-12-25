"""Replay a recorded scenario with local data, scripted models and native file reads."""

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Final

from pydantic import AfterValidator, BeforeValidator, Field, StrictInt
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from traceome.adapters.biotools import PysamBioToolsAdapter
from traceome.adapters.biotools.vcf_index import compress_and_index_vcf
from traceome.adapters.fakes import (
    InMemoryComputeJobRunner,
    InMemoryObjectStore,
    InMemoryPriceSource,
    InMemoryReferenceSource,
    InMemoryVariantSource,
)
from traceome.domain.contracts import (
    JsonTuple,
    StrictFrozenContract,
    canonical_json,
    coerce_list_to_tuple,
    sha256_bytes,
)
from traceome.domain.exploration import MAX_ANSWER_CARDS, ExplorationPromptPayload
from traceome.domain.faults import ProviderError
from traceome.domain.handoffs import split_s3_uri
from traceome.domain.immutable import ReadOnlyDict
from traceome.domain.ports import (
    AssemblyReportRecord,
    CompanionFile,
    JobObservation,
    JobSpec,
    ObjectReceipt,
    TaxonCandidate,
    ToolCommandResult,
    VariantPlacement,
    VcfHeaderInfo,
    VcfRegionQuery,
)
from traceome.domain.reference import AssemblySummary
from traceome.domain.vocab import ROW_KEYS
from traceome.interfaces.commands import BUCKET_NAME_RE, SCENARIO_NAME_RE
from traceome.interfaces.demo_exploration import asks_for_fields, script
from traceome.settings import Settings
from traceome.workflows.evidence import ReplyChoices
from traceome.workflows.execution import (
    FASTA_ROLE,
    OUTPUT_CONTRACT,
    REFERENCE_INDEX_SUFFIXES,
    WORKER_TOOL_VERSIONS,
    VerifiedWorkerInput,
    WorkerObjectSpec,
    WorkerReceipt,
    WorkerRequest,
)
from traceome.workflows.policies import ExecutionEstimatorPolicy

DEMO_BUCKET: Final = "traceome-demo"
DEMO_IMAGE: Final = "cr.eu-north1.nebius.cloud/traceome/parabricks-worker@sha256:" + "a" * 64
DEMO_SECRET_ENV: Final = (
    ("TRACEOME_S3_ACCESS_KEY_ID", "s3-key-id-secret"),
    ("TRACEOME_S3_SECRET_ACCESS_KEY", "s3-secret-key-secret"),
)
DEMO_EXEC_POLICY: Final = ExecutionEstimatorPolicy(poll_interval_seconds=0.0, max_poll_checks=5)
DEMO_PRICES: Final = InMemoryPriceSource(
    {("h100:1", "preemptible"): 0.79, ("h100:1", "on_demand"): 4.5, ("amd:16", "on_demand"): 0.528},
    source="demo snapshot of Nebius eu-north1 rates",
    pulled_at="2026-12-07T09:00:00Z",
)
"""Fixed price snapshot for demo Gate 1 estimates."""
_DEMO_JOB_CREATED: Final = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
"""The fake job runner's fixed creation time."""
_DEFAULT_TIMINGS: Final = {"prepare_reference": (30, 12), "consume_prepared_reference": (30, 45)}
"""``operation: (queue seconds, run seconds)``."""

_GVCF_HEADER: Final = (
    "##fileformat=VCFv4.2",
    '##INFO=<ID=END,Number=1,Type=Integer,Description="Stop position">',
    '##FORMAT=<ID=FT,Number=1,Type=String,Description="Sample filter">',
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
    '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">',
    '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype quality">',
    '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
    '##FORMAT=<ID=MIN_DP,Number=1,Type=Integer,Description="Minimum depth in block">',
)


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True, slots=True)
class DemoScenario:
    """Everything the outside world answers in one demo run, as a live run recorded it."""

    name: str
    source: str
    """Which run it was recorded from (a dev-cycle run says so)."""
    sample_id: str
    research_question: str
    target_hints: tuple[str, ...]
    fastq_names: tuple[str, ...]
    taxon: TaxonCandidate | None
    assembly: AssemblySummary
    sequences: tuple[AssemblyReportRecord, ...]
    companion: CompanionFile
    planner_rationale: str
    gvcf_sample: str
    gvcf_contigs: tuple[tuple[str, int], ...]
    gvcf_records: tuple[str, ...]
    """Tab-separated VCF body lines (without the header)."""
    eva_aliases: Mapping[str, str]
    reference_spans: Mapping[tuple[str, int, int], str]
    group_statuses: tuple[str, ...]
    """The demo groups these recorded statuses first. Edited selections can add others."""
    refsnp: Mapping[str, tuple[VariantPlacement, ...]] = field(default_factory=dict)
    job_timings: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    """``operation: (queue s, run s)`` as the run's provider reported them."""


class RecordedScenario(StrictFrozenContract):
    """Single Pydantic v2 schema for ``demo_data/<name>.json`` (owned by writer & reader)."""

    source: str
    sample_id: str
    research_question: str
    target_hints: JsonTuple[str]
    taxon: TaxonCandidate | None
    assembly: AssemblySummary
    sequences: JsonTuple[AssemblyReportRecord]
    companion: CompanionFile
    planner_rationale: str
    eva_aliases: Annotated[dict[str, str], AfterValidator(ReadOnlyDict)]
    reference_spans: Annotated[dict[str, str], AfterValidator(ReadOnlyDict)]
    group_statuses: JsonTuple[str]
    expected_status_counts: Annotated[dict[str, StrictInt], AfterValidator(ReadOnlyDict)] = Field(
        default_factory=dict, validate_default=True
    )
    gvcf_records: JsonTuple[str]
    job_timings: Annotated[
        dict[str, Annotated[tuple[StrictInt, StrictInt], BeforeValidator(coerce_list_to_tuple)]],
        AfterValidator(ReadOnlyDict),
    ] = Field(default_factory=dict, validate_default=True)

    def to_demo_scenario(self, name: str) -> DemoScenario:
        spans: dict[tuple[str, int, int], str] = {}
        for key, bases in self.reference_spans.items():
            contig, pos, length = key.rsplit(":", 2)
            spans[(contig, int(pos), int(length))] = bases
        return DemoScenario(
            name=name,
            source=self.source,
            sample_id=self.sample_id,
            research_question=self.research_question,
            target_hints=self.target_hints,
            fastq_names=(f"{self.sample_id}_1.fastq", f"{self.sample_id}_2.fastq"),
            taxon=self.taxon,
            assembly=self.assembly,
            sequences=self.sequences,
            companion=self.companion,
            planner_rationale=self.planner_rationale,
            gvcf_sample="sample",
            gvcf_contigs=tuple(
                (s.refseq_accession, s.sequence_length)
                for s in self.sequences
                if s.refseq_accession and s.sequence_length
            ),
            gvcf_records=self.gvcf_records,
            eva_aliases=self.eva_aliases,
            reference_spans=spans,
            group_statuses=self.group_statuses,
            job_timings=self.job_timings,
        )


DEFAULT_SCENARIO: Final = "celegans-m19b"
"""What ``--mode demo`` replays when the command names no scenario."""
_DATA_DIR: Final = "demo_data"


def data_dir() -> Path:
    """Folder holding the shipped ``demo_data/<name>.json`` showcase scenarios."""
    return Path(__file__).parent / _DATA_DIR


def files_dir(settings: Settings) -> Path:
    """Shared read-only fixture cache under ``<data_dir>/demo/files``."""
    return settings.resolved_data_dir() / "demo" / "files"


@cache
def scenarios() -> Mapping[str, DemoScenario]:
    """Every recorded scenario shipped as ``demo_data/<name>.json``, by name (sorted)."""
    folder = resources.files("traceome.interfaces").joinpath(_DATA_DIR)
    found: dict[str, DemoScenario] = {}
    for entry in sorted(folder.iterdir(), key=lambda e: e.name):
        if entry.name.endswith(".json"):
            name = entry.name.removesuffix(".json")
            if not SCENARIO_NAME_RE.fullmatch(name):
                raise ValueError(f"demo scenario file {entry.name!r} is not <scenario-name>.json")
            recorded = RecordedScenario.model_validate_json(entry.read_text(encoding="utf-8"))
            found[name] = recorded.to_demo_scenario(name)
    return found


def scenario(name: str) -> DemoScenario:
    """The shipped scenario ``name``; ``KeyError`` names the ones that exist."""
    shipped = scenarios()
    if name not in shipped:
        raise KeyError(f"no demo scenario {name!r} (shipped: {', '.join(shipped)})")
    return shipped[name]


def default_scenario() -> DemoScenario:
    """What ``--mode demo`` replays when the command names no scenario."""
    return scenario(DEFAULT_SCENARIO)


def build_demo_gvcf(folder: Path, scenario: DemoScenario) -> tuple[Path, Path]:
    """Publish a matching data/index pair, keyed by the exact replay content."""
    filters = {
        token
        for line in scenario.gvcf_records
        for token in line.split("\t")[6].split(";")
        if token not in {".", "PASS"}
    }
    header = [
        *_GVCF_HEADER,
        *(f'##FILTER=<ID={code},Description="Recorded filter">' for code in sorted(filters)),
        *(f"##contig=<ID={name},length={length}>" for name, length in scenario.gvcf_contigs),
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + scenario.gvcf_sample,
    ]
    body = ("\n".join([*header, *scenario.gvcf_records]) + "\n").encode()
    target = folder / sha256_bytes(body)
    target.parent.mkdir(parents=True, exist_ok=True)
    gz_path = target / "sample.g.vcf.gz"
    tbi_path = Path(f"{gz_path}.tbi")
    if not (gz_path.is_file() and tbi_path.is_file()):
        with tempfile.TemporaryDirectory(dir=folder) as pending:
            raw = Path(pending) / "sample.g.vcf"
            raw.write_bytes(body)
            pair = Path(pending) / "pair"
            pair.mkdir()
            gz = pair / gz_path.name
            compress_and_index_vcf(raw, gz)
            try:
                pair.rename(target)
            except OSError:
                if not (gz_path.is_file() and tbi_path.is_file()):
                    raise
    return gz_path, tbi_path


def build_demo_fastqs(folder: Path, scenario: DemoScenario) -> tuple[Path, ...]:
    """Write the tiny stand-in FASTQs a demo run names as its inputs (never sent anywhere real)."""
    target = folder / scenario.name
    target.mkdir(parents=True, exist_ok=True)
    paths = tuple(target / name for name in scenario.fastq_names)
    for path in paths:
        if not path.is_file():
            path.write_bytes(b"@read1\nACGTACGT\n+\nIIIIIIII\n")
    return paths


class DemoObjectStore(InMemoryObjectStore):
    """A local bucket shared across demo processes. Each key can be published once."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._root = root.resolve()
        for path in sorted(p for p in self._root.rglob("*") if p.is_file() and not p.is_symlink()):
            bucket, _, key = path.relative_to(self._root).as_posix().partition("/")
            if key and not key.endswith(".part"):
                super().put_bytes(bucket, key, path.read_bytes())

    def _path(self, bucket: str, key: str) -> Path:
        """``<root>/<bucket>/<key>``, refused unless it stays inside ``root`` (symlinks included)."""
        if not BUCKET_NAME_RE.fullmatch(bucket):
            raise ProviderError("rejected", "bucket_name_invalid", {"bucket": bucket})
        parts = key.split("/")
        if any(part in {"", ".", ".."} or "\\" in part for part in parts):
            raise ProviderError("rejected", "object_key_invalid", {"key": key})
        path = self._root.joinpath(bucket, *parts)
        if not path.resolve().is_relative_to(self._root):
            raise ProviderError("rejected", "object_key_invalid", {"key": key})
        return path

    def _load(self, bucket: str, key: str, path: Path) -> None:
        """Adopt an object another instance published since this one was built."""
        if super().head(bucket, key) is None and path.is_file() and not path.is_symlink():
            super().put_bytes(bucket, key, path.read_bytes())

    def head(self, bucket: str, key: str) -> ObjectReceipt | None:
        self._load(bucket, key, self._path(bucket, key))
        return super().head(bucket, key)

    def read_small(self, bucket: str, key: str, *, max_bytes: int | None = None) -> bytes:
        self._load(bucket, key, self._path(bucket, key))
        return super().read_small(bucket, key, max_bytes=max_bytes)

    def get_file(
        self,
        bucket: str,
        key: str,
        path: str,
        *,
        expected_byte_count: int | None = None,
        expected_crc32c: str | None = None,
        expected_etag: str | None = None,
    ) -> ObjectReceipt:
        self._load(bucket, key, self._path(bucket, key))
        return super().get_file(
            bucket,
            key,
            path,
            expected_byte_count=expected_byte_count,
            expected_crc32c=expected_crc32c,
            expected_etag=expected_etag,
        )

    def put_bytes(
        self,
        bucket: str,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> ObjectReceipt:
        path = self._path(bucket, key)
        self._load(bucket, key, path)
        if super().head(bucket, key) is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            # External constraint: POSIX link() refuses existing targets and never follows symlinks.
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.link(tmp, path)
            except FileExistsError:
                self._load(bucket, key, path)
                if super().head(bucket, key) is None:
                    raise ProviderError("rejected", "object_key_invalid", {"key": key}) from None
            finally:
                Path(tmp).unlink()
        return super().put_bytes(bucket, key, data, content_type=content_type)


class DemoCompute(InMemoryComputeJobRunner):
    """Fake compute that writes valid ``WorkerReceipt``s (and the demo gVCF) on submit."""

    def __init__(
        self,
        *,
        storage: InMemoryObjectStore,
        gvcf_path: Path,
        tbi_path: Path,
        timings: Mapping[str, tuple[int, int]] | None = None,
    ) -> None:
        super().__init__(default_status="running")
        self._timings = {**_DEFAULT_TIMINGS, **(timings or {})}
        self._storage = storage
        self._gvcf_bytes = gvcf_path.read_bytes()
        self._tbi_bytes = tbi_path.read_bytes()
        self.submit_log: list[JobSpec] = []

    def _output(self, bucket: str, key: str, role: str, data: bytes) -> WorkerObjectSpec:
        meta = self._storage.put_bytes(bucket, key, data)
        return WorkerObjectSpec(
            role=role, bucket=bucket, key=key, byte_count=meta.byte_count, crc32c=meta.crc32c
        )

    def submit(self, spec: JobSpec) -> JobObservation:
        self.submit_log.append(spec)
        obs = super().submit(spec)
        req_uri = next(arg for arg in spec.args if arg.startswith("s3://"))
        bucket, key = split_s3_uri(req_uri)
        request = WorkerRequest.model_validate_json(self._storage.read_small(bucket, key))

        if request.operation in ("prepare_reference", "pull_reference"):
            prefix = request.prepared_reference_prefix or request.output_prefix
            ref_files = (("", FASTA_ROLE), *REFERENCE_INDEX_SUFFIXES.items())
            outputs = tuple(
                self._output(bucket, f"{prefix}/ref.fna{suffix}", role, b"REFDATA")
                for suffix, role in ref_files
            )
        elif request.operation == "consume_prepared_reference":
            files = OUTPUT_CONTRACT["consume_prepared_reference"].files(request.output_stem)
            gvcf_key = f"{request.output_prefix}/{files['gvcf']}"
            tbi_key = f"{request.output_prefix}/{files['gvcf_index']}"
            outputs = (
                self._output(bucket, gvcf_key, "gvcf", self._gvcf_bytes),
                self._output(bucket, tbi_key, "gvcf_index", self._tbi_bytes),
                *(
                    self._output(bucket, f"{request.output_prefix}/{name}", role, b"Demo output")
                    for role, name in request.requested_files().items()
                    if role not in ("gvcf", "gvcf_index")
                ),
            )
            if request.collectmultiplemetrics:
                outputs += (
                    self._output(
                        bucket,
                        f"{request.output_prefix}/qc_metrics/example.txt",
                        "qc_metrics:example.txt",
                        b"Demo metrics",
                    ),
                )
        else:
            raise ProviderError(
                "rejected",
                f"demo compute does not implement operation {request.operation!r}",
                {"operation": request.operation},
            )
        queue, elapsed = self._timings.get(request.operation, (30, 60))
        inputs = []
        for item in request.inputs:
            head = self._storage.head(item.bucket, item.key)
            if not head or not head.full_crc32c:
                raise ProviderError("semantic", "demo_worker_input_missing")
            inputs.append(
                VerifiedWorkerInput(
                    key=item.key,
                    byte_count=head.byte_count,
                    crc32c_full=head.full_crc32c,
                    etag=head.etag,
                )
            )
        receipt = WorkerReceipt(
            request_digest=request.digest,
            inputs_verified=tuple(inputs),
            operation=request.operation,
            run_id=request.run_id,
            plan_id=request.plan_id,
            reference_genome=request.reference_genome,
            outputs=outputs,
            image=spec.image,
            tool_versions=WORKER_TOOL_VERSIONS,
            worker_sha256="a" * 64,
            elapsed_seconds=elapsed,
        )
        self._storage.put_bytes(
            bucket,
            request.receipt_key,
            canonical_json(receipt.model_dump(mode="json")).encode("utf-8"),
        )
        started = _DEMO_JOB_CREATED + timedelta(seconds=queue)
        self.set_job_status(
            obs.job_id,
            "succeeded",
            exit_code=0,
            started_at=_stamp(started),
            finished_at=_stamp(started + timedelta(seconds=elapsed)),
        )
        return self.observe(obs.job_id)


class DemoBioTools(PysamBioToolsAdapter):
    """Native C bcftools over the bundled gVCF: any ``*.g.vcf.gz`` URI maps to the local file.

    Only the gVCF is mapped: the index must be the verified local copy Stage 3 placed through
    ``place_index`` (ADR 0007); any other ``index_path`` is refused.
    """

    def __init__(self, gvcf_path: Path, *, work_dir: Path | None = None) -> None:
        super().__init__(work_dir=work_dir)
        self._gvcf_path = str(gvcf_path)

    def _vcf(self, uri: str) -> str:
        return self._gvcf_path if uri.endswith(".g.vcf.gz") else uri

    @staticmethod
    def _index(path: str | None) -> str:
        if path is None or not Path(path).is_file():
            raise ProviderError("rejected", "demo_index_not_local", {"index_path": path})
        return path

    def read_vcf_header(
        self,
        vcf_uri: str,
        *,
        index_path: str | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> VcfHeaderInfo:
        del s3_env
        return super().read_vcf_header(
            self._vcf(vcf_uri),
            index_path=self._index(index_path),
            timeout_seconds=timeout_seconds,
            s3_env=None,
        )

    def query_vcf_regions(
        self,
        vcf_uri: str,
        regions: Sequence[VcfRegionQuery],
        *,
        format_spec: str = "%CHROM\t%POS\t%REF\t%ALT[\t%GT\t%DP\t%GQ\t%AD]\n",
        index_path: str | None = None,
        timeout_seconds: float | None = None,
        s3_env: Mapping[str, str] | None = None,
    ) -> ToolCommandResult:
        del s3_env
        return super().query_vcf_regions(
            self._vcf(vcf_uri),
            regions,
            format_spec=format_spec,
            index_path=self._index(index_path),
            timeout_seconds=timeout_seconds,
            s3_env=None,
        )


def demo_reference_source(scenario: DemoScenario) -> InMemoryReferenceSource:
    """The NCBI records the run's planner read: taxon, assembly, sequences, FASTA companion."""
    accession = scenario.assembly.accession
    return InMemoryReferenceSource(
        taxa={scenario.taxon.scientific_name.casefold(): (scenario.taxon,)}
        if scenario.taxon
        else {},
        assemblies=(scenario.assembly,),
        sequences={accession: scenario.sequences},
        companions={accession: (scenario.companion,)},
    )


def demo_variant_source(scenario: DemoScenario) -> InMemoryVariantSource:
    """The rsID placements, EVA contig aliases and run-sequence bases the run's checks fetched."""
    return InMemoryVariantSource(
        refsnp=scenario.refsnp,
        eva_aliases={scenario.assembly.accession: scenario.eva_aliases},
        reference_spans=scenario.reference_spans,
    )


def _call(tool: str, args: dict[str, Any], call_id: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name=tool, args=args, tool_call_id=call_id)])


def planning_model(scenario: DemoScenario) -> FunctionModel:
    """Look up the scenario's assembly, then choose it."""
    accession = {"accession": scenario.assembly.accession}

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        called = [
            (part.tool_name, str(part.args))
            for msg in messages
            if isinstance(msg, ModelResponse)
            for part in msg.parts
            if isinstance(part, ToolCallPart)
        ]
        names = {n for n, _ in called}
        if "describe_assembly" not in names:
            return _call("describe_assembly", accession, "p_asm")
        return _call(
            info.output_tools[0].name,
            {
                **accession,
                "rationale": scenario.planner_rationale,
            },
            "p_done",
        )

    return FunctionModel(_fn)


def investigation_model(scenario: DemoScenario) -> FunctionModel:
    """Replay the scenario. If custom labels leave rows out, account for the other groups."""

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        replies = [
            p
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, (ToolReturnPart, RetryPromptPart))
        ]
        finished = {
            p.tool_call_id
            for p in replies
            if isinstance(p, ToolReturnPart) and p.outcome != "retried"
        }
        if scenario.group_statuses and "i_grp" not in finished:
            return _call(
                "group_rows_by_filter", {"statuses": list(scenario.group_statuses)}, "i_grp"
            )
        expanded = "i_extra" in finished
        retry = any(
            p.tool_name == info.output_tools[0].name
            and (isinstance(p, RetryPromptPart) or p.outcome == "retried")
            for p in replies
        )
        other = sorted(ROW_KEYS.difference(scenario.group_statuses))
        if retry and not expanded and other:
            return _call("group_rows_by_filter", {"statuses": other}, "i_extra")
        result: dict[str, Any] = {"summary": [{"group": "all", "check": "outcome"}]}
        for message in messages:
            for part in message.parts:
                if not isinstance(part, UserPromptPart) or not isinstance(part.content, str):
                    continue
                _, marker, context = part.content.rpartition("Working context from the Journey\n")
                if not marker or not (questions := json.loads(context).get("questions")):
                    continue
                if "i_open" not in finished:
                    return _call("load_capability", {"id": "reply_evidence"}, "i_open")
                choices = []
                for question in questions:
                    target = question["target_id"]
                    if target not in finished:
                        return _call("read_reply_evidence", {"target_id": target}, target)
                    choices.append(
                        {
                            "target_id": target,
                            "resolution": "unresolved",
                            "parts": dict.fromkeys(ReplyChoices.model_fields, False),
                        }
                    )
                result["replies"] = choices
                break
        return _call(info.output_tools[0].name, result, "i_revised" if expanded else "i_done")

    return FunctionModel(_fn)


def exploration_model() -> FunctionModel:
    """Follow the scripted question form using the same reader tools and issued references."""

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = next(
            part.content
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        )
        data = ExplorationPromptPayload.model_validate_json(prompt)
        steps = script(data.question, list(data.history), data.previous_target)
        references = []
        called = 0
        for msg in messages:
            for part in msg.parts:
                if isinstance(part, ToolCallPart):
                    called += 1
                    if part.tool_name == "compare_targets" and isinstance(
                        part.args_as_dict().get("scope"), dict
                    ):
                        references.clear()
                if isinstance(part, ToolReturnPart) and isinstance(part.content, dict):
                    result: dict[str, Any] = dict(part.content)
                    if "reference" in result:
                        references.append(result["reference"])
                    if (
                        called == len(steps)
                        and part.tool_name in ("find_targets", "compare_targets")
                        and result.get("groups")
                    ):
                        group = result["groups"][0]
                        fields = asks_for_fields(data.question)
                        if fields and group["count"] >= MAX_ANSWER_CARDS:
                            return _call(
                                info.output_tools[0].name,
                                {"references": [], "reason": "clarify"},
                                "narrow_group",
                            )
                        if group["count"] == 1 or (
                            group["count"] < MAX_ANSWER_CARDS
                            and (fields or "highest" in data.question.lower())
                        ):
                            steps.extend(
                                ("inspect_target", {"target_id": key}) for key in group["first_ids"]
                            )
        if called < len(steps):
            name, args = steps[called]
            if args.get("scope") == "matches" and references:
                args["scope"] = {"reference": references[-1], "group": "matches"}
            return _call(name, args, f"explore_{called}")
        return _call(
            info.output_tools[0].name,
            {
                "references": references[-MAX_ANSWER_CARDS:],
                "reason": None if references else "clarify",
            },
            "explore_done",
        )

    return FunctionModel(_fn)


def reporting_model(scenario: DemoScenario) -> FunctionModel:
    """Select values from the frozen report in the offline scenario."""

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        user_text = ""
        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if (
                        isinstance(part, UserPromptPart)
                        and isinstance(part.content, str)
                        and part.content.startswith("Select highlights from this report packet")
                    ):
                        user_text = part.content
        packet, _ = json.JSONDecoder().raw_decode(user_text.split(":\n", 1)[1])
        choices = [*packet["groups"][:2], *packet["findings"][:2], *packet["exceptions"][:1]]
        return _call(
            info.output_tools[0].name,
            {"highlights": [choice["reference"] for choice in choices]},
            "r_done",
        )

    return FunctionModel(_fn)
