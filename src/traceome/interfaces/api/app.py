"""Expose authorized run commands, immutable evidence and resumable events over HTTP."""

import asyncio
import hashlib
import hmac
import re
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Annotated, Final

from fastapi import APIRouter, Depends, FastAPI, File, Header, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError

from traceome import __version__
from traceome.domain.brief import AgentBriefLog
from traceome.domain.exploration import ExplorationAnswer, ExplorationOverview, ExplorationQuestion
from traceome.domain.item_trace import ItemTrace, QuestionIndex
from traceome.domain.lineage import ParentComparison
from traceome.domain.publication import ReportEntryPage
from traceome.engine.persistence import retain_immutable
from traceome.interfaces.api.events import SSE_HEADERS, RunEvents
from traceome.interfaces.api.models import (
    UPLOAD_ID_RE,
    ErrorResponse,
    HealthView,
    JourneyParams,
    PaperUploadView,
    ReportEntryParams,
    ReviewDecisionBody,
    RunStatusEvent,
    StartDemoRunBody,
    TraceParams,
)
from traceome.interfaces.api.runner import (
    RunBusyError,
    RunExecutor,
    build_executor,
)
from traceome.interfaces.commands import (
    ERROR_HTTP_STATUS,
    TERMINAL_RUN_STATES,
    FollowUpCommand,
    FollowUpOptions,
    ReportView,
    RunOptions,
    RunServiceError,
    RunServiceErrorCode,
    RunStatusView,
    RunSummary,
    StartRunCommand,
    validated_run_id,
)
from traceome.interfaces.intake import PAPER_MEDIA_TYPES, read_paper
from traceome.interfaces.journey import JourneyView
from traceome.interfaces.listener import Listener
from traceome.interfaces.runtime import (
    ExplorationModelFactory,
    build_runtime,
    exploration_model,
    run_tracing,
)
from traceome.interfaces.service import RunService, RuntimeFactory
from traceome.settings import Settings
from traceome.workflows.policies import PAPER_INTAKE_POLICY

_ERROR_STATUS: Final[dict[RunServiceErrorCode, int]] = ERROR_HTTP_STATUS

_SAFE_STEM_RE: Final = re.compile(r"[^A-Za-z0-9._-]+")
_UPLOAD_CHUNK_BYTES: Final = 64 * 1024


CanonicalRunId = Annotated[str, Depends(validated_run_id)]


def _no_duplicate_query_params(
    error_code: RunServiceErrorCode, detail: str
) -> Callable[[Request], None]:
    def _check(request: Request) -> None:
        if len(request.query_params.multi_items()) != len(request.query_params):
            raise RunServiceError(error_code, detail)

    return _check


def _check_resumable(service: RunService, run_id: str) -> RunStatusView:
    status = service.get_status(run_id)
    if status.state == "stopped":
        if status.milestones.aborted_receipt and not status.milestones.stopped_event_id:
            return service.resume_run(run_id)
        raise RunServiceError("run_ended", f"run {run_id} has ended; it cannot resume")
    return status


def _sanitize_paper_filename(raw_name: str | None) -> tuple[str, str, str]:
    """Validate extension against ``PAPER_MEDIA_TYPES`` and return ``(safe_stem, suffix, media_type)``."""
    base = Path(raw_name or "").name
    suffix = Path(base).suffix.casefold()
    media_type = PAPER_MEDIA_TYPES.get(suffix)
    if media_type is None:
        allowed = ", ".join(sorted(PAPER_MEDIA_TYPES))
        raise RunServiceError(
            "paper_refused",
            f"unsupported paper extension {suffix!r}; allowed: {allowed}",
        )
    raw_stem = Path(base).stem
    safe_stem = _SAFE_STEM_RE.sub("_", raw_stem).strip("._-")[:80] or "paper"
    return safe_stem, suffix, media_type


def _write_uploaded_paper(
    uploads_dir: Path, safe_stem: str, suffix: str, data: bytes, media_type: str
) -> PaperUploadView:
    digest = hashlib.sha256(data).hexdigest()
    filename = f"{digest}-{safe_stem}{suffix}"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = uploads_dir / filename
    try:
        retain_immutable(dest, data)
    except (ValueError, OSError) as exc:
        raise RunServiceError("paper_refused", "Could not retain the uploaded paper.") from exc
    return PaperUploadView(
        upload_id=filename,
        filename=filename,
        media_type=media_type,
        byte_count=len(data),
        sha256=digest,
    )


def _read_upload(uploads_dir: Path, raw_ref: str) -> tuple[bytes, str]:
    if not UPLOAD_ID_RE.fullmatch(raw_ref):
        raise RunServiceError(
            "paper_refused",
            "HTTP API accepts only paper upload_ids returned by POST /uploads/papers",
        )
    return read_paper(str(uploads_dir / raw_ref), expected=raw_ref.partition("-")[0])


_BEARER_SCHEME = HTTPBearer(auto_error=False)


def _uploads_router(uploads_dir: Path) -> APIRouter:
    router = APIRouter()

    @router.post("/uploads/papers", status_code=201, response_model=PaperUploadView)
    async def upload_paper(file: UploadFile = File(...)) -> PaperUploadView:  # noqa: B008
        safe_stem, suffix, media_type = _sanitize_paper_filename(file.filename)
        limit = PAPER_INTAKE_POLICY.max_paper_bytes
        buf = bytearray()
        try:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > limit:
                    raise RunServiceError(
                        "paper_refused",
                        f"uploaded paper exceeds {limit} byte limit",
                    )
        finally:
            await file.close()
        if not buf:
            raise RunServiceError("paper_refused", "uploaded paper file is empty")
        return await asyncio.to_thread(
            _write_uploaded_paper, uploads_dir, safe_stem, suffix, bytes(buf), media_type
        )

    return router


def _runs_router(service: RunService, runner: RunExecutor) -> APIRouter:
    router = APIRouter()

    async def launch(selection: StartRunCommand | tuple[str, FollowUpCommand]) -> RunStatusView:
        status, created = await asyncio.to_thread(service.launch, selection)
        if created:
            await runner.submit_advance(status.run_id, initial_status=status)
        return status

    async def advance(
        run_id: str, response: Response, act: Callable[[], RunStatusView]
    ) -> RunStatusView:
        status, advanced = await runner.run_and_maybe_advance(
            run_id,
            act,
            should_advance=lambda s: s.state not in TERMINAL_RUN_STATES,
        )
        if not advanced:
            response.status_code = 200
        return status

    @router.get("/options", response_model=RunOptions)
    async def options() -> RunOptions:
        return await asyncio.to_thread(service.list_options)

    @router.get("/runs", response_model=list[RunSummary])
    async def list_runs() -> list[RunSummary]:
        summaries, writers = await runner.snapshot(service.list_runs)
        return [
            summary.validated_copy(update={"active": True})
            if summary.run_id in writers
            else summary
            for summary in summaries
        ]

    @router.post("/runs/demo", status_code=202, response_model=RunStatusView)
    async def start_demo_run(body: StartDemoRunBody | None = None) -> RunStatusView:
        payload = body if body is not None else StartDemoRunBody()
        demo_fields = payload.model_dump(exclude_none=True)
        cmd = await asyncio.to_thread(lambda: service.demo_command(**demo_fields))
        return await launch(cmd)

    @router.post("/runs", status_code=202, response_model=RunStatusView)
    async def start_run(cmd: StartRunCommand) -> RunStatusView:
        return await launch(cmd)

    @router.get("/runs/{run_id}", response_model=RunStatusView)
    async def get_run(canonical: CanonicalRunId, response: Response) -> RunStatusView:
        status, writers = await runner.snapshot(partial(service.get_status, canonical))
        response.headers["X-TraceOme-Active"] = "true" if canonical in writers else "false"
        return status

    @router.post("/runs/{run_id}/resume", status_code=202, response_model=RunStatusView)
    async def resume_run(canonical: CanonicalRunId, response: Response) -> RunStatusView:
        return await advance(canonical, response, partial(_check_resumable, service, canonical))

    @router.post("/runs/{run_id}/reviews", status_code=202, response_model=RunStatusView)
    async def submit_review(
        canonical: CanonicalRunId, body: ReviewDecisionBody, response: Response
    ) -> RunStatusView:
        cmd = body.to_command(canonical)
        return await advance(canonical, response, partial(service.submit_review, cmd, resume=False))

    @router.post("/runs/{run_id}/follow-ups", status_code=202, response_model=RunStatusView)
    async def start_follow_up(canonical: CanonicalRunId, cmd: FollowUpCommand) -> RunStatusView:
        return await launch((canonical, cmd))

    return router


def _reads_router(
    service: RunService,
    runner: RunExecutor,
    *,
    poll_interval: float,
    keepalive_interval: float,
) -> APIRouter:
    router = APIRouter()
    no_dup_journey = Depends(
        _no_duplicate_query_params("invalid_window", "Specify each parameter only once.")
    )
    no_dup_trace = Depends(
        _no_duplicate_query_params("invalid_window", "Specify each trace parameter only once.")
    )
    no_dup_report = Depends(
        _no_duplicate_query_params(
            "invalid_report_page", "Specify each report parameter only once."
        )
    )

    @router.get(
        "/runs/{run_id}/journey",
        response_model=JourneyView,
        dependencies=[no_dup_journey],
    )
    async def journey(
        canonical: CanonicalRunId,
        request: Request,
        params: Annotated[JourneyParams, Query()],
    ) -> Response:
        """Read the recorded run at an event. Replaying never starts or resumes work."""
        try:
            page = params.page_query()
        except ValidationError as exc:
            raise RunServiceError("invalid_report_page", str(exc)) from exc

        def read() -> bytes:
            return (
                service.get_journey(
                    canonical,
                    through=params.through,
                    expand=params.expand,
                    focus=params.focus,
                    report_query=page,
                    basis_digest=params.basis_digest,
                )
                .model_dump_json()
                .encode()
            )

        body, writers = await runner.snapshot(read)
        active = "true" if params.through is None and canonical in writers else "false"
        digest = hashlib.sha256(body)
        digest.update(active.encode())
        tag = f'W/"{digest.hexdigest()}"'
        headers = {"Cache-Control": "no-store", "ETag": tag, "X-TraceOme-Active": active}
        if request.headers.get("If-None-Match") == tag:
            return Response(status_code=304, headers=headers)
        return Response(body, media_type="application/json", headers=headers)

    @router.post(
        "/runs/{run_id}/journey",
        response_model=JourneyView,
        dependencies=[no_dup_journey],
    )
    async def search_journey(
        canonical: CanonicalRunId, request: Request, params: JourneyParams
    ) -> Response:
        return await journey(canonical, request, params)

    @router.get("/runs/{run_id}/parent", response_model=ParentComparison)
    async def get_parent_comparison(
        canonical: CanonicalRunId, response: Response
    ) -> ParentComparison:
        response.headers["Cache-Control"] = "no-store"
        return await asyncio.to_thread(service.get_parent_comparison, canonical)

    @router.get("/runs/{run_id}/follow-ups", response_model=FollowUpOptions)
    async def get_follow_up_options(
        canonical: CanonicalRunId, response: Response
    ) -> FollowUpOptions:
        response.headers["Cache-Control"] = "no-store"
        return await asyncio.to_thread(service.get_follow_up_options, canonical)

    @router.get("/runs/{run_id}/briefs", response_model=AgentBriefLog)
    async def get_agent_briefs(canonical: CanonicalRunId, response: Response) -> AgentBriefLog:
        response.headers["Cache-Control"] = "no-store"
        return await asyncio.to_thread(service.get_agent_briefs, canonical)

    @router.get(
        "/runs/{run_id}/trace",
        response_model=ItemTrace,
        dependencies=[no_dup_trace],
    )
    async def get_item_trace(
        canonical: CanonicalRunId,
        response: Response,
        params: Annotated[TraceParams, Query()],
    ) -> ItemTrace:
        response.headers["Cache-Control"] = "no-store"
        return await asyncio.to_thread(
            service.get_item_trace, canonical, anchor_id=params.anchor_id, claim_id=params.claim_id
        )

    @router.get(
        "/runs/{run_id}/trace/questions",
        response_model=QuestionIndex,
        dependencies=[no_dup_trace],
    )
    async def get_item_questions(
        canonical: CanonicalRunId,
        response: Response,
        params: Annotated[TraceParams, Query()],
    ) -> QuestionIndex:
        trace = await get_item_trace(canonical, response, params)
        return trace.question_index()

    @router.get("/runs/{run_id}/report", response_model=ReportView)
    async def get_report(canonical: CanonicalRunId, response: Response) -> ReportView:
        response.headers["Cache-Control"] = "no-store"
        return await asyncio.to_thread(service.get_report, canonical)

    @router.get(
        "/runs/{run_id}/report/entries",
        response_model=ReportEntryPage,
        dependencies=[no_dup_report],
    )
    async def get_report_entries(
        canonical: CanonicalRunId,
        response: Response,
        params: Annotated[ReportEntryParams, Query()],
    ) -> ReportEntryPage:
        """Explore a frozen report. Group counts ignore pagination and the current axis filter."""
        response.headers["Cache-Control"] = "no-store"
        return await asyncio.to_thread(
            service.get_report_entries,
            canonical,
            anchor_id=params.anchor_id,
            basis_digest=params.basis_digest,
            offset=params.offset,
            limit=params.limit,
            search=params.search,
            filters=params.filters,
        )

    @router.post(
        "/runs/{run_id}/report/entries",
        response_model=ReportEntryPage,
        dependencies=[no_dup_report],
    )
    async def search_entries(
        canonical: CanonicalRunId, response: Response, params: ReportEntryParams
    ) -> ReportEntryPage:
        return await get_report_entries(canonical, response, params)

    @router.get("/runs/{run_id}/artifacts/{artifact_id}")
    async def get_artifact(canonical: CanonicalRunId, artifact_id: str) -> Response:
        ref, data = await asyncio.to_thread(service.resolve_artifact, canonical, artifact_id)
        return Response(
            content=data,
            media_type=ref.media_type,
            headers={
                "X-TraceOme-Artifact-Id": ref.artifact_id,
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.get("/runs/{run_id}/events")
    async def stream_events(
        canonical: CanonicalRunId,
        request: Request,
        levels: Annotated[str, Query()] = "key,step",
        after_seq: Annotated[int | None, Query()] = None,
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> StreamingResponse:
        events = RunEvents(
            service,
            runner,
            canonical,
            levels=levels,
            after_seq=after_seq,
            last_event_id=last_event_id,
        )
        return await events.response(
            request, poll_interval=poll_interval, keepalive_interval=keepalive_interval
        )

    return router


def _exploration_router(service: RunService) -> APIRouter:
    async def _current_edition(request: Request, response: Response) -> None:
        response.headers["Cache-Control"] = "no-store"
        if request.query_params:
            raise RunServiceError(
                "invalid_window", "Explore uses the current closed run. Use Journey for replay."
            )

    router = APIRouter(dependencies=[Depends(_current_edition)])

    @router.get("/runs/{run_id}/exploration", response_model=ExplorationOverview)
    async def get_exploration(canonical: CanonicalRunId) -> ExplorationOverview:
        return await asyncio.to_thread(service.get_exploration, canonical)

    @router.post("/runs/{run_id}/exploration", response_model=ExplorationAnswer)
    async def ask_run(
        canonical: CanonicalRunId, question: ExplorationQuestion
    ) -> ExplorationAnswer:
        return await service.ask_run_async(canonical, question)

    return router


def create_app(
    settings: Settings | None = None,
    *,
    runtime_factory: RuntimeFactory = build_runtime,
    exploration_model_factory: ExplorationModelFactory = exploration_model,
    executor: RunExecutor | None = None,
    poll_interval: float = 0.25,
    keepalive_interval: float = 15.0,
) -> FastAPI:
    """Build the FastAPI control plane over ``RunService`` and ``RunExecutor``."""
    resolved_settings = settings if settings is not None else Settings()
    uploads_dir = resolved_settings.resolved_data_dir() / "uploads" / "papers"
    service = RunService(
        resolved_settings,
        runtime_factory=runtime_factory,
        exploration_model_factory=exploration_model_factory,
        paper_reader=partial(_read_upload, uploads_dir),
    )
    runner: RunExecutor = (
        executor
        if executor is not None
        else build_executor(resolved_settings, runtime_factory=runtime_factory)
    )

    expected_token = (
        resolved_settings.api_token.get_secret_value()
        if resolved_settings.api_token is not None
        else None
    )

    async def _require_api_token(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_BEARER_SCHEME)],
    ) -> None:
        if expected_token is None:
            return
        if (
            credentials is None
            or credentials.scheme.lower() != "bearer"
            or not hmac.compare_digest(credentials.credentials, expected_token)
        ):
            raise RunServiceError("unauthorized", "missing or invalid bearer token")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as resources:
            resources.callback(service.close)
            if resolved_settings.observability_backend != "none":
                resources.enter_context(run_tracing(resolved_settings))
            await runner.startup()
            resources.push_async_callback(runner.shutdown)
            yield

    app = FastAPI(
        title="TraceOme Control Plane",
        version=__version__,
        lifespan=lifespan,
        docs_url=None if expected_token is not None else "/docs",
        redoc_url=None if expected_token is not None else "/redoc",
        openapi_url=None if expected_token is not None else "/openapi.json",
    )

    app.add_middleware(Listener)

    @app.exception_handler(RunServiceError)
    async def _handle_service_error(_request: Request, exc: RunServiceError) -> JSONResponse:
        status_code = ERROR_HTTP_STATUS[exc.code]
        body = ErrorResponse(error=exc.code, detail=exc.detail, reader_usage=exc.reader_usage)
        headers = {"WWW-Authenticate": "Bearer"} if status_code == 401 else None
        return JSONResponse(
            status_code=status_code,
            content=body.model_dump(mode="json"),
            headers=headers,
        )

    @app.exception_handler(RunBusyError)
    async def _handle_busy_error(_request: Request, exc: RunBusyError) -> JSONResponse:
        body = ErrorResponse(error="run_busy", detail=str(exc))
        return JSONResponse(status_code=409, content=body.model_dump(mode="json"))

    @app.get("/health", response_model=HealthView)
    async def health() -> HealthView:
        return HealthView(version=__version__)

    protected = APIRouter(dependencies=[Depends(_require_api_token)])
    protected.include_router(_uploads_router(uploads_dir))
    protected.include_router(_runs_router(service, runner))
    protected.include_router(
        _reads_router(
            service,
            runner,
            poll_interval=poll_interval,
            keepalive_interval=keepalive_interval,
        )
    )
    protected.include_router(_exploration_router(service))
    app.include_router(protected)
    return app


__all__ = [
    "ErrorResponse",
    "HealthView",
    "PaperUploadView",
    "ReviewDecisionBody",
    "RunStatusEvent",
    "SSE_HEADERS",
    "StartDemoRunBody",
    "create_app",
]
