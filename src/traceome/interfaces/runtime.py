"""Wire each run to its stage dependencies and the configured live or demo adapters."""

import asyncio
import functools
import os
import shutil
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    ExitStack,
    asynccontextmanager,
    closing,
    contextmanager,
)
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

from pydantic_ai.models import Model

from traceome import __version__
from traceome.adapters.biotools import PysamBioToolsAdapter
from traceome.adapters.fakes import InMemorySecretStash
from traceome.adapters.galaxy import GalaxyDatacacheAdapter
from traceome.adapters.http import HttpTransport, RateLimiters
from traceome.adapters.llm import build_nebius_model
from traceome.adapters.ncbi import CompositeVariantSourceAdapter, NcbiReferenceAdapter
from traceome.adapters.nebius import (
    NebiusCli,
    NebiusConfig,
    NebiusJobRunner,
    NebiusObjectStore,
    NebiusPriceSource,
    NebiusSecretStash,
)
from traceome.adapters.papers import PaperSourceAdapter
from traceome.adapters.policies import rate_budgets
from traceome.domain.ports import (
    ArtifactStore,
    BioToolsPort,
    ComputeJobPort,
    ComputePricePort,
    JobObservation,
    ObjectStorePort,
    PaperSourcePort,
    ReferenceSourcePort,
    SecretSelectorPort,
    VariantSourcePort,
)
from traceome.domain.vocab import StageName
from traceome.engine.sqlite_store import SqliteJourneyStore
from traceome.engine.store import LocalFileStore
from traceome.interfaces import demo
from traceome.interfaces.bioneb_adoption import discover_legacy, read_legacy_receipt
from traceome.interfaces.commands import DemoScenarioOption, RunMode, RunOptions, SetupStatus
from traceome.observability import configure_observability, reset_observability
from traceome.settings import Settings
from traceome.workflows.coordinator import Coordinator, StageRunners
from traceome.workflows.execution import (
    EXECUTION_FAULT_OPTIONS,
    ExecutionDeps,
    find_prepared_reference,
    find_reuse_pointer,
    local_worker_sha256,
    make_execution_runner,
)
from traceome.workflows.fault_review import FaultOptions
from traceome.workflows.investigation import (
    INVESTIGATION_FAULT_OPTIONS,
    InvestigationDeps,
    make_investigation_runner,
)
from traceome.workflows.planning import PLANNING_FAULT_OPTIONS, PlanningDeps, make_planning_runner
from traceome.workflows.policies import (
    EXECUTION_ESTIMATOR_POLICY,
    INVESTIGATION_POLICY,
    ExecutionEstimatorPolicy,
    InvestigationPolicy,
)
from traceome.workflows.reporting import (
    REPORTING_FAULT_OPTIONS,
    ReportingDeps,
    make_reporting_runner,
)

RuntimeMode = RunMode
HeartbeatObserver = Callable[[JobObservation], None]


ExplorationModelFactory = Callable[[Settings, RunMode], AbstractAsyncContextManager[Model]]


@asynccontextmanager
async def exploration_model(settings: Settings, mode: RunMode) -> AsyncIterator[Model]:
    """Open only the language model, and only for an explicit question."""
    if mode == "demo":
        yield demo.exploration_model()
        return
    model = build_nebius_model(settings)
    try:
        yield model
    finally:
        await model.client.close()


@contextmanager
def run_tracing(settings: Settings) -> Iterator[None]:
    """Keep the agent instrumentation and the run exporter in sync."""
    handle = configure_observability(settings)
    try:
        yield
    finally:
        handle.flush()
        reset_observability()


class RuntimeConfigError(ValueError):
    """A run cannot be wired: a required non-secret setting is missing or contradictory."""


@dataclass(frozen=True, slots=True)
class StageModels:
    """The model each LLM stage uses (one Nebius model in live mode; scripted ones in demo)."""

    planning: Model
    investigation: Model
    reporting: Model


@dataclass(frozen=True, slots=True)
class StageDeps:
    """One run's wired deps for each stage (what ``RuntimeContext.coordinator`` runs)."""

    planning: PlanningDeps
    execution: ExecutionDeps
    investigation: InvestigationDeps
    reporting: ReportingDeps


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """Process-level ports plus the per-run factory that wires them into a ``Coordinator``."""

    mode: RuntimeMode
    bucket: str | None
    storage: ObjectStorePort
    compute: ComputeJobPort
    secrets: SecretSelectorPort
    references: ReferenceSourcePort
    variants: VariantSourcePort
    papers: PaperSourcePort | None
    models: StageModels
    biotools: Callable[[Path], BioToolsPort]
    """Isolate local bioinformatics tools by run."""
    worker_image: str
    secret_env: tuple[tuple[str, str], ...]
    expected_worker_sha256: str | None = None
    local_worker_sha256: str | None = None
    reuse_bucket: str | None = None
    worker_env: tuple[tuple[str, str], ...] = ()
    s3_env: dict[str, str] | None = None
    execution_policy: ExecutionEstimatorPolicy = EXECUTION_ESTIMATOR_POLICY
    investigation_policy: InvestigationPolicy = INVESTIGATION_POLICY
    sleep: Callable[[float], None] = time.sleep
    on_heartbeat: HeartbeatObserver | None = None
    prices: ComputePricePort | None = None
    """Read current rates for the Gate 1 estimate."""

    runner: asyncio.Runner | None = field(default=None, repr=False, compare=False)
    _resources: ExitStack | None = field(default=None, repr=False, compare=False)

    def close(self) -> None:
        if self._resources is not None:
            self._resources.close()

    def stage_deps(
        self,
        store: ArtifactStore,
        *,
        biotools_dir: Path | None = None,
    ) -> StageDeps:
        if self.bucket is None:
            raise RuntimeConfigError("this run has no bucket; Stage 2 needs one")
        resolved_biotools_dir: Path | None = biotools_dir
        if (
            resolved_biotools_dir is None
            and isinstance(store, (LocalFileStore, SqliteJourneyStore))
            and store.run_dir is not None
        ):
            resolved_biotools_dir = store.run_dir / "biotools"
        if resolved_biotools_dir is None:
            raise RuntimeConfigError("biotools_dir is required when store has no run_dir")
        models = self.models
        storage, bucket = self.storage, self.reuse_bucket
        execution = ExecutionDeps(
            compute=self.compute,
            storage=self.storage,
            read_legacy=lambda source: read_legacy_receipt(storage, source),
            secrets=self.secrets,
            bucket=self.bucket,
            worker_image=self.worker_image,
            expected_worker_sha256=self.expected_worker_sha256,
            local_worker_sha256=self.local_worker_sha256,
            env=self.worker_env,
            secret_env=self.secret_env,
            policy=self.execution_policy,
            on_heartbeat=self.on_heartbeat,
            sleep=self.sleep,
        )
        return StageDeps(
            planning=PlanningDeps(
                artifacts=store,
                references=self.references,
                papers=self.papers,
                model=models.planning,
                prepared_lookup=(
                    lambda ref: find_prepared_reference(
                        execution, bucket, ref.accession, ref.companion_fasta_url, ref.companion_md5
                    )
                )
                if bucket
                else None,
                reuse_lookup=(
                    lambda reuse_key, fastqs, ref: (
                        find_reuse_pointer(storage, bucket, reuse_key)
                        or discover_legacy(storage, bucket, reuse_key, fastqs, ref)
                    )
                )
                if bucket
                else None,
                prices=self.prices,
            ),
            execution=execution,
            investigation=InvestigationDeps(
                biotools=self.biotools(resolved_biotools_dir),
                variants=self.variants,
                artifacts=store,
                storage=self.storage,
                papers=self.papers,
                model=models.investigation,
                s3_env=self.s3_env,
                policy=self.investigation_policy,
            ),
            reporting=ReportingDeps(
                artifacts=store,
                model=models.reporting,
                investigation_defaults=self.investigation_policy,
                include_synthesis=True,
            ),
        )

    def coordinator(
        self,
        store: ArtifactStore,
        *,
        biotools_dir: Path | None = None,
    ) -> Coordinator:
        """Wire one run's ``Coordinator`` over ``stage_deps``."""
        deps = self.stage_deps(store, biotools_dir=biotools_dir)
        return Coordinator(
            StageRunners(
                planning=make_planning_runner(deps.planning),
                execution=make_execution_runner(deps.execution),
                investigation=make_investigation_runner(deps.investigation),
                reporting=make_reporting_runner(deps.reporting),
                fault_options=STAGE_FAULT_OPTIONS,
            )
        )


STAGE_FAULT_OPTIONS: Mapping[StageName, FaultOptions] = MappingProxyType(
    {
        "planning": PLANNING_FAULT_OPTIONS,
        "execution": EXECUTION_FAULT_OPTIONS,
        "investigation": INVESTIGATION_FAULT_OPTIONS,
        "reporting": REPORTING_FAULT_OPTIONS,
    }
)


@functools.cache
def _process_rate_limiters(ncbi_keyed: bool) -> RateLimiters:
    """One schedule per upstream rate budget for the whole process (limits are per IP or key)."""
    return RateLimiters(rate_budgets(ncbi_keyed=ncbi_keyed))


def _ncbi_key(settings: Settings) -> str | None:
    return settings.ncbi_api_key.get_secret_value() if settings.ncbi_api_key else None


def _http_transport(settings: Settings) -> HttpTransport:
    return HttpTransport(
        user_agent=settings.http_user_agent,
        rate_limiters=_process_rate_limiters(_ncbi_key(settings) is not None),
    )


def _live(
    settings: Settings,
    bucket: str | None,
    reuse_bucket: str | None,
    on_heartbeat: HeartbeatObserver | None,
) -> RuntimeContext:
    if not settings.worker_image:
        raise RuntimeConfigError("live runs need TRACEOME_WORKER_IMAGE (a pinned worker image)")
    config = NebiusConfig.from_settings(settings)
    cli = NebiusCli(config)
    with ExitStack() as owned:
        loop = owned.enter_context(asyncio.Runner())
        storage = owned.enter_context(closing(NebiusObjectStore(config=config, cli=cli)))
        transport = owned.enter_context(_http_transport(settings))
        model = build_nebius_model(settings)
        owned.callback(lambda: loop.run(model.client.close()))
        ncbi_key = _ncbi_key(settings)
        runtime = RuntimeContext(
            runner=loop,
            mode="live",
            bucket=bucket,
            reuse_bucket=reuse_bucket,
            storage=storage,
            compute=NebiusJobRunner(cli),
            secrets=NebiusSecretStash(cli),
            references=NcbiReferenceAdapter(
                transport, galaxy=GalaxyDatacacheAdapter(transport), ncbi_api_key=ncbi_key
            ),
            variants=CompositeVariantSourceAdapter(transport, ncbi_api_key=ncbi_key),
            papers=PaperSourceAdapter(transport),
            models=StageModels(
                planning=model,
                investigation=model,
                reporting=model,
            ),
            biotools=lambda work_dir: PysamBioToolsAdapter(work_dir=work_dir),
            worker_image=settings.worker_image,
            expected_worker_sha256=settings.worker_sha256,
            local_worker_sha256=local_worker_sha256(),
            secret_env=settings.worker_secret_env(),
            worker_env=(
                ("TRACEOME_NEBIUS_S3_ENDPOINT_URL", settings.nebius_s3_endpoint_url),
                ("TRACEOME_NEBIUS_REGION", settings.nebius_region),
            ),
            s3_env=config.htslib_s3_env(),
            on_heartbeat=on_heartbeat,
            prices=NebiusPriceSource(cli),
        )
        return replace(runtime, _resources=owned.pop_all())


DEMO_OBJECTS_DIR = "demo-objects"
"""Demo runs share this local bucket so a second run can reuse the first result."""


def _demo(
    settings: Settings,
    bucket: str | None,
    reuse_bucket: str | None,
    on_heartbeat: HeartbeatObserver | None,
    scenario_name: str | None,
) -> RuntimeContext:
    if scenario_name is None:
        raise RuntimeConfigError("demo runs need the scenario they replay")
    try:
        scenario = demo.scenario(scenario_name)
    except KeyError as exc:
        raise RuntimeConfigError(str(exc.args[0])) from exc
    storage = demo.DemoObjectStore(settings.resolved_data_dir() / DEMO_OBJECTS_DIR)
    gvcf, tbi = demo.build_demo_gvcf(demo.files_dir(settings), scenario)
    return RuntimeContext(
        mode="demo",
        bucket=bucket,
        reuse_bucket=reuse_bucket,
        storage=storage,
        compute=demo.DemoCompute(
            storage=storage, gvcf_path=gvcf, tbi_path=tbi, timings=scenario.job_timings
        ),
        secrets=InMemorySecretStash({sel: "ACTIVE" for _, sel in demo.DEMO_SECRET_ENV}),
        references=demo.demo_reference_source(scenario),
        variants=demo.demo_variant_source(scenario),
        papers=None,
        models=StageModels(
            planning=demo.planning_model(scenario),
            investigation=demo.investigation_model(scenario),
            reporting=demo.reporting_model(scenario),
        ),
        biotools=lambda work_dir: demo.DemoBioTools(gvcf, work_dir=work_dir),
        worker_image=demo.DEMO_IMAGE,
        secret_env=demo.DEMO_SECRET_ENV,
        execution_policy=demo.DEMO_EXEC_POLICY,
        sleep=lambda _: None,
        on_heartbeat=on_heartbeat,
        prices=demo.DEMO_PRICES,
    )


def build_runtime(
    settings: Settings,
    *,
    mode: RuntimeMode,
    bucket: str | None = None,
    reuse_bucket: str | None = None,
    on_heartbeat: HeartbeatObserver | None = None,
    scenario: str | None = None,
) -> RuntimeContext:
    """Own the clients and ports for one live or recorded run."""
    if mode == "live":
        return _live(settings, bucket, reuse_bucket, on_heartbeat)
    if mode == "demo":
        return _demo(settings, bucket, reuse_bucket, on_heartbeat, scenario)
    raise RuntimeConfigError(f"unknown runtime mode {mode!r}")


def build_run_options(settings: Settings) -> RunOptions:
    """Secret-free environment and scenario options for a start form or ``traceome config``."""
    nebius_api_key_set = settings.nebius_api_key is not None and bool(
        settings.nebius_api_key.get_secret_value().strip()
    )
    s3_credentials_set = bool(
        settings.s3_access_key_id
        and settings.s3_secret_access_key is not None
        and settings.s3_secret_access_key.get_secret_value().strip()
    )
    nebius_cli_available = shutil.which(settings.nebius_cli_executable) is not None
    nebius_cfg_env = os.environ.get("NEBIUS_CONFIG_PATH")
    nebius_profile_configured = (Path.home() / ".nebius" / "config.yaml").is_file() or bool(
        nebius_cfg_env and Path(nebius_cfg_env).is_file()
    )
    worker_image_set = bool(settings.worker_image)
    worker_secret_selectors_set = bool(
        settings.s3_access_key_id_secret_selector and settings.s3_secret_access_key_secret_selector
    )
    setup = SetupStatus(
        nebius_api_key_set=nebius_api_key_set,
        s3_credentials_set=s3_credentials_set,
        nebius_cli_available=nebius_cli_available,
        nebius_profile_configured=nebius_profile_configured,
        worker_image_set=worker_image_set,
        worker_secret_selectors_set=worker_secret_selectors_set,
        live_ready=(
            nebius_api_key_set
            and s3_credentials_set
            and nebius_cli_available
            and nebius_profile_configured
            and worker_image_set
            and worker_secret_selectors_set
        ),
    )
    return RunOptions(
        version=__version__,
        env=settings.env,
        data_dir=str(settings.resolved_data_dir()),
        default_bucket=settings.s3_bucket,
        default_reuse_bucket=settings.default_reuse_bucket,
        worker_image=settings.worker_image,
        default_model_name=settings.default_model_name,
        requested_by=settings.requested_by,
        live_ready=setup.live_ready,
        setup=setup,
        demo_scenarios=tuple(
            DemoScenarioOption(
                name=sc.name,
                source=sc.source,
                sample_id=sc.sample_id,
                research_question=sc.research_question,
                target_count=len(sc.target_hints),
            )
            for sc in demo.scenarios().values()
        ),
        default_demo_scenario=demo.DEFAULT_SCENARIO,
    )
