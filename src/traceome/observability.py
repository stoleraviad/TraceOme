"""Explicit, content-free process spans. A failed sink cannot change a Journey write."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import resource
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, get_args

from traceome.domain.events import JourneyEvent
from traceome.domain.execution import WorkerOperation
from traceome.domain.review import ReviewDestination
from traceome.domain.vocab import (
    JOB_FAILURE_LABELS,
    AgentRole,
    AgentRunOutcome,
    ArtifactAction,
    FaultClass,
    FinishReason,
    JobStatus,
    PauseCause,
    ReviewAction,
    ReviewKind,
    ToolCallStatus,
)
from traceome.settings import Settings

ObservabilityBackend = Literal["none", "logfire", "jsonl", "otlp"]

_JSONL_LOCK = threading.Lock()
_CURRENT: contextvars.ContextVar[SpanHandle | None] = contextvars.ContextVar(
    "traceome_span", default=None
)
_LOG = logging.getLogger(__name__)

_NUMBERS = {
    "attempt",
    "items",
    "max_tokens",
    "byte_count",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "traceome.unmeasured_requests",
    "s3.bytes_sent",
    "s3.bytes_received",
}
_CODES = {
    "traceome.probe": {"miss"},
    "job.operation": set(get_args(WorkerOperation)),
    "job.status": set(get_args(JobStatus)),
    "job.failure_reason": set(JOB_FAILURE_LABELS),
    "s3.operation": {
        "head_object",
        "put_object",
        "upload_part",
        "upload_part_copy",
        "copy_object",
        "get_object",
        "get_object_part",
        "create_multipart_upload",
        "complete_multipart_upload",
        "delete_object",
        "list_objects_v2",
        "get_bucket_lifecycle_configuration",
        "put_bucket_lifecycle_configuration",
    },
    "s3.outcome": {
        "ok",
        "object_missing",
        "storage_access_refused",
        "bucket_missing",
        "upload_not_found",
        "object_content_conflict",
        "transient",
        "exhausted",
        "rejected",
        "semantic",
        "worker_failed",
    },
}
_IDS = {"traceome.run_id", "run_id", "journey_id", "journey.event_id", "journey.journey_id"}
_EVENTS = {
    "AgentRunFinished",
    "AgentRunStarted",
    "CheckBatchRan",
    "ClaimRecorded",
    "ExecutionJobObserved",
    "ExecutionJobRequested",
    "ExecutionJobSubmitted",
    "ExecutionOutputsVerified",
    "ExecutionPlanApproved",
    "ExecutionPreflightVerified",
    "ExecutionProposalCompiled",
    "ExplanatorySynthesisDrafted",
    "ExplanatorySynthesisPublished",
    "ExplanatorySynthesisSkipped",
    "FastqInputsStaged",
    "Gate2NotRequired",
    "GroundedReportPublished",
    "GvcfIndexDownloaded",
    "GvcfObservationTableBuilt",
    "InputsInspected",
    "InvestigationDraftBuilt",
    "InvestigationOutcomeRecorded",
    "ModelRetryScheduled",
    "ModelTurnRecorded",
    "PaperTargetsExtracted",
    "PaperTextExtracted",
    "PreparedReferenceReused",
    "ReferenceSelected",
    "ReportBasisFrozen",
    "ReviewDecisionRecorded",
    "ReviewRequested",
    "RunConfigured",
    "RunRequested",
    "RunStopped",
    "SourceDrifted",
    "TargetListPublished",
    "ToolCallRecorded",
}
_OPERATIONS = {
    "engine.load_journey",
    "journey.event",
    "coordinator.projection",
    "execution.job",
    "run.advance",
    "stage.planning",
    "stage.execution",
    "stage.investigation",
    "stage.reporting",
    "agent.run",
    "adapters.nebius.cli",
    "adapters.nebius.s3",
    "adapters.nebius.s3_put_file",
    "adapters.nebius.s3_get_file",
    "adapters.biotools.bcftools",
    "cli.config",
    "cli.review",
    "cli.report",
    "cli.serve",
    "cli.demo.record",
    "cli.reap",
    "cli.web",
    "cli.run.start",
    "cli.run.resume",
    "cli.run.status",
    "cli.run.feed",
    "cli.run.parent",
    "cli.run.starting-points",
    "cli.run.follow-up",
    "cli.run.briefs",
    "cli.run.entries",
    "cli.run.trace",
}


def _allowed(key: str, value: object) -> bool:
    if key in _NUMBERS:
        return type(value) in (int, float)
    if not isinstance(value, str):
        return False
    if key in _IDS:
        try:
            return str(uuid.UUID(value)) == value
        except ValueError:
            return False
    return value in _CODES.get(key, ())


def _current_rss_mib() -> float:
    """Read current process resident set size (MiB) from ``/proc/self/status`` or ``rusage``."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(int(parts[1]) / 1024.0, 2)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _peak_rss_mib() -> float:
    """Return process high-water mark RSS (MiB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_local_jsonl_span(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _JSONL_LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(line)


@contextlib.contextmanager
def _sink(message: str = "Could not write telemetry") -> Iterator[None]:
    try:
        yield
    # Fault boundary: Optional exporters run after the authoritative write.
    except Exception:  # noqa: BLE001
        _LOG.warning(message)


@dataclass(frozen=True, slots=True)
class ObservabilityHandle:
    backend: ObservabilityBackend
    service_name: str
    jsonl_path: Path | None = None
    system_metrics_enabled: bool = False
    _flusher: Any = None
    _shutdown: Any = None
    tracer: Any = None

    def flush(self) -> None:
        if self._flusher is None:
            return
        message = f"Could not flush telemetry to {self.backend}"
        with _sink(message):
            if self._flusher() is False:
                _LOG.warning(message)


_ACTIVE: ObservabilityHandle | None = None


def configure_observability(settings: Settings) -> ObservabilityHandle:
    """Own a private provider. Never instrument the process-wide HTTP or agent clients."""
    global _ACTIVE
    reset_observability()
    backend = settings.observability_backend
    name = settings.observability_service_name
    environment = settings.observability_environment or settings.env
    path = settings.observability_jsonl_path
    handle = ObservabilityHandle(backend, name, path)
    if backend == "none":
        return handle
    if backend == "jsonl":
        handle = ObservabilityHandle(
            backend, name, path or settings.resolved_data_dir() / "telemetry" / "spans.jsonl"
        )
    elif backend == "logfire":
        import logfire  # type: ignore[import-not-found]

        token = (
            settings.logfire_token.get_secret_value()
            if settings.logfire_token
            else os.environ.get("LOGFIRE_TOKEN")
        )
        client = logfire.configure(
            local=True,
            service_name=name,
            environment=environment,
            token=token or None,
            console=False,
            send_to_logfire="if-token-present",
            add_baggage_to_attributes=False,
            inspect_arguments=False,
        )
        metrics = False
        if settings.observability_system_metrics:
            with _sink():
                client.instrument_system_metrics()
                metrics = True
        handle = ObservabilityHandle(
            backend,
            name,
            path,
            metrics,
            client.force_flush,
            client.shutdown,
            client.config.get_tracer_provider().get_tracer(name),
        )
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # type: ignore[import-not-found]
        from opentelemetry.sdk.resources import Resource  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace import TracerProvider  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace.export import BatchSpanProcessor  # type: ignore[import-not-found]

        provider = TracerProvider(
            resource=Resource({"service.name": name, "deployment.environment": environment}),
            shutdown_on_exit=False,
        )
        exporter = (
            OTLPSpanExporter(endpoint=settings.otlp_endpoint)
            if settings.otlp_endpoint
            else OTLPSpanExporter()
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))
        handle = ObservabilityHandle(
            backend,
            name,
            path,
            _flusher=provider.force_flush,
            _shutdown=provider.shutdown,
            tracer=provider.get_tracer(name),
        )
    _ACTIVE = handle
    return handle


def reset_observability() -> None:
    global _ACTIVE
    previous, _ACTIVE = _ACTIVE, None
    if previous and previous._shutdown:
        with _sink():
            previous._shutdown()


class SpanHandle:
    def __init__(self, *, parent: SpanHandle | None = None) -> None:
        self.attrs: dict[str, Any] = {}
        self.error = False
        self.description: str | None = None
        self.trace_id = parent.trace_id if parent else uuid.uuid4().hex
        self.span_id = uuid.uuid4().hex[:16]
        self.remote: Any = None

    def set(self, **attributes: Any) -> None:
        if self is not _NOOP:
            self.attrs.update({k: v for k, v in attributes.items() if _allowed(k, v)})

    def set_error(self, description: str | None = None) -> None:
        if self is not _NOOP:
            self.error = True
            self.description = description if description in JOB_FAILURE_LABELS.values() else None


_NOOP = SpanHandle()


def set_current_span_attributes(**attributes: Any) -> None:
    if handle := _CURRENT.get():
        handle.set(**attributes)


TRACE_STAGES: frozenset[str] = frozenset(
    {"agent", "planning", "execution", "investigation", "reporting"}
)

TRACE_PAYLOAD_CODES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "stage": TRACE_STAGES,
        "role": frozenset(get_args(AgentRole)),
        "status": frozenset(get_args(ToolCallStatus)) | frozenset(get_args(JobStatus)),
        "outcome": frozenset(get_args(AgentRunOutcome)),
        "kind": frozenset(get_args(ReviewKind)),
        "cause": frozenset(get_args(PauseCause)),
        "finish_reason": frozenset(get_args(FinishReason)),
        "action": frozenset(get_args(ReviewAction)) | frozenset(get_args(ArtifactAction)),
        "destination": frozenset(get_args(ReviewDestination)),
        "fault_class": frozenset(get_args(FaultClass)),
    }
)


def log_event(event: JourneyEvent) -> None:
    """Export only known event types, canonical UUIDs and closed vocabulary codes."""
    if not _ACTIVE or event.event_type not in _EVENTS:
        return
    attrs: dict[str, str | bool] = {"journey.event_type": event.event_type}
    for field, codes in TRACE_PAYLOAD_CODES.items():
        value = event.payload.get(field)
        if field == "cause" and event.event_type == "AgentRunFinished":
            pause = event.payload.get("pause")
            value = pause.get("cause") if isinstance(pause, Mapping) else None
        if isinstance(value, str) and value in codes:
            attrs[f"journey.{field}"] = value
    if isinstance(reused := event.payload.get("reused"), bool):
        attrs["journey.reused"] = reused
    with _span("traceome.journey.event", log=True) as span:
        span.set(**{"journey.event_id": event.event_id, "journey.journey_id": event.journey_id})
        span.attrs.update(attrs)


def traced_span(name: str, **attributes: Any) -> contextlib.AbstractContextManager[SpanHandle]:
    return _span(name, log=False, **attributes)


@contextlib.contextmanager
def _span(name: str, *, log: bool, **attributes: Any) -> Iterator[SpanHandle]:
    active = _ACTIVE
    if not active:
        yield _NOOP
        return
    if not name.startswith("traceome.") or name[9:] not in _OPERATIONS:
        name = "traceome.operation"
    start, wall, cpu = time.time_ns(), time.perf_counter(), time.process_time()
    rss = 0.0 if log else _current_rss_mib()
    parent = _CURRENT.get()
    span = SpanHandle(parent=parent)
    span.set(**attributes)
    if active.tracer:
        with _sink():
            from opentelemetry import trace
            from opentelemetry.context import Context

            context = Context()
            if parent and parent.remote:
                context = trace.set_span_in_context(parent.remote, context)
            span.remote = active.tracer.start_span(name, context=context, start_time=start)
            ctx = span.remote.get_span_context()
            span.trace_id, span.span_id = f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"
    token = _CURRENT.set(span)
    try:
        yield span
    except BaseException:
        span.error = True
        raise
    finally:
        _CURRENT.reset(token)
        duration = round((time.perf_counter() - wall) * 1000, 2)
        if not log:
            end_rss = _current_rss_mib()
            span.attrs.update(
                {
                    "traceome.wall_ms": duration,
                    "traceome.cpu_ms": round((time.process_time() - cpu) * 1000, 2),
                    "traceome.rss_start_mib": rss,
                    "traceome.rss_end_mib": end_rss,
                    "traceome.rss_delta_mib": round(end_rss - rss, 2),
                    "traceome.peak_rss_mib": _peak_rss_mib(),
                }
            )
        if span.remote:
            with _sink():
                from opentelemetry.trace import Status, StatusCode

                try:
                    span.remote.set_attributes(span.attrs)
                    span.remote.set_status(
                        Status(StatusCode.ERROR, span.description)
                        if span.error
                        else Status(StatusCode.OK)
                    )
                finally:
                    span.remote.end()
        if active.jsonl_path and active is _ACTIVE:
            with _sink():
                _write_local_jsonl_span(
                    active.jsonl_path,
                    {
                        "kind": "log" if log else "span",
                        "name": name,
                        "trace_id": span.trace_id,
                        "span_id": span.span_id,
                        "parent_span_id": parent.span_id if parent else None,
                        "start_unix_ns": start,
                        "end_unix_ns": time.time_ns(),
                        "duration_ms": duration,
                        "status": "ERROR" if span.error else "OK",
                        "status_description": span.description,
                        "attributes": span.attrs,
                    },
                )
