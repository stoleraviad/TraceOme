"""Access a single TraceOme control plane over HTTP and server-sent events."""

import codecs
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import aclosing, asynccontextmanager, contextmanager
from dataclasses import dataclass
from io import IncrementalNewlineDecoder
from typing import Final

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from traceome.domain.activity import FeedItem
from traceome.domain.brief import AgentBriefLog
from traceome.domain.events import ArtifactReference
from traceome.domain.exploration import (
    ExplorationAnswer,
    ExplorationOverview,
    ExplorationQuestion,
    ReaderUsage,
)
from traceome.domain.item_trace import ItemTrace
from traceome.domain.lineage import ParentComparison
from traceome.domain.ports import JobObservation
from traceome.domain.publication import ReportEntryPage
from traceome.domain.vocab import FeedLevel
from traceome.interfaces.api.models import (
    ErrorResponse,
    HealthView,
    JourneyParams,
    PaperUploadView,
    ReportEntryParams,
    ReviewDecisionBody,
    RunStatusEvent,
    StartDemoRunBody,
)
from traceome.interfaces.commands import (
    FollowUpCommand,
    FollowUpOptions,
    ReportView,
    RunOptions,
    RunStatusView,
    RunSummary,
    StartRunCommand,
)
from traceome.interfaces.journey import JOURNEY_PAGE_SIZE, JourneyExpansion, JourneyView

DEFAULT_API_URL: Final = "http://127.0.0.1:8000"


class ApiError(RuntimeError):
    """Structured error returned by the FastAPI control plane."""

    def __init__(
        self, status_code: int, code: str, detail: str, *, reader_usage: ReaderUsage | None = None
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.reader_usage = reader_usage
        super().__init__(f"{status_code} {code}: {detail}")

    @property
    def retry_stream(self) -> bool:
        return self.code != "invalid_response" and (
            self.status_code >= 500 or self.status_code in {408, 429}
        )

    @property
    def is_busy(self) -> bool:
        return self.status_code == 409 and self.code == "run_busy"


@dataclass(frozen=True, slots=True)
class FeedSseEvent:
    """One ``event: feed`` SSE frame carrying a typed ``FeedItem``."""

    item: FeedItem


@dataclass(frozen=True, slots=True)
class HeartbeatSseEvent:
    """One ``event: heartbeat`` SSE frame carrying a Stage 2 ``JobObservation``."""

    observation: JobObservation


@dataclass(frozen=True, slots=True)
class StatusSseEvent:
    """One ``event: status`` SSE frame carrying a ``RunStatusEvent``."""

    event: RunStatusEvent


SseEvent = FeedSseEvent | HeartbeatSseEvent | StatusSseEvent


def _check_run(expected: str, actual: str) -> None:
    if actual != expected:
        raise ApiError(409, "run_changed", "The record is for a different run.")


def parse_sse_frame(event_name: str, data: str, *, run_id: str | None = None) -> SseEvent | None:
    """Parse one complete SSE frame into a typed ``SseEvent`` (ignores unknown/comment frames)."""
    if event_name in {"feed", "feed_update"}:
        return FeedSseEvent(item=FeedItem.model_validate_json(data))
    if event_name == "heartbeat":
        return HeartbeatSseEvent(observation=JobObservation.model_validate_json(data))
    if event_name == "status":
        event = RunStatusEvent.model_validate_json(data)
        if run_id is not None and event.status is not None:
            _check_run(run_id, event.status.run_id)
        return StatusSseEvent(event=event)
    return None


_RUN_SUMMARY_LIST: Final = TypeAdapter(list[RunSummary])
_REPORT_VIEW: Final = TypeAdapter[ReportView](ReportView)


def _active(response: httpx.Response) -> bool:
    return response.headers.get("X-TraceOme-Active", "").lower() == "true"


def _raise_for_api_error(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        err = ErrorResponse.model_validate_json(response.text)
    except ValidationError:
        detail = "The control plane returned an unreadable error."
        raise ApiError(response.status_code, f"http_{response.status_code}", detail) from None
    raise ApiError(response.status_code, err.error, err.detail, reader_usage=err.reader_usage)


@contextmanager
def _control_plane_errors() -> Iterator[None]:
    try:
        yield
    except httpx.HTTPError:
        raise ApiError(
            502, "control_plane_unavailable", "Could not reach the control plane."
        ) from None
    except (UnicodeDecodeError, ValidationError):
        raise ApiError(
            502, "invalid_response", "The control plane returned an unreadable record."
        ) from None


async def _read_json[T](request: Awaitable[httpx.Response], decode: Callable[[bytes], T]) -> T:
    with _control_plane_errors():
        response = await request
        _raise_for_api_error(response)
        return decode(response.content)


@dataclass(frozen=True, slots=True)
class JourneySnapshot:
    view: JourneyView
    active: bool
    tag: str


async def _sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """SSE uses CR, LF and CRLF. Other Unicode separators belong to the field."""
    decoder = IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8-sig")(), translate=True)
    tail = ""
    async for chunk in response.aiter_bytes():
        *lines, tail = (tail + decoder.decode(chunk)).split("\n")
        for line in lines:
            yield line
    for line in (tail + decoder.decode(b"", final=True)).split("\n")[:-1]:
        yield line


class ControlPlaneClient:
    """Async HTTP + SSE client speaking exclusively to ``traceome.interfaces.api``."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        *,
        api_token: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_token}"} if api_token else None
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            transport=transport,
            timeout=timeout,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> HealthView:
        return await _read_json(self._client.get("/health"), HealthView.model_validate_json)

    async def get_options(self) -> RunOptions:
        return await _read_json(self._client.get("/options"), RunOptions.model_validate_json)

    async def _post_status(self, path: str, body: BaseModel) -> RunStatusView:
        return await _read_json(
            self._client.post(
                path,
                content=body.model_dump_json(),
                headers={"Content-Type": "application/json"},
            ),
            RunStatusView.model_validate_json,
        )

    async def list_runs(self) -> list[RunSummary]:
        return await _read_json(self._client.get("/runs"), _RUN_SUMMARY_LIST.validate_json)

    async def start_run(self, cmd: StartRunCommand) -> RunStatusView:
        return await self._post_status("/runs", cmd)

    async def start_demo_run(self, body: StartDemoRunBody | None = None) -> RunStatusView:
        return await self._post_status(
            "/runs/demo", body if body is not None else StartDemoRunBody()
        )

    async def upload_paper(
        self,
        filename: str,
        content: bytes,
        media_type: str = "application/octet-stream",
    ) -> PaperUploadView:
        return await _read_json(
            self._client.post(
                "/uploads/papers",
                files={"file": (filename, content, media_type)},
            ),
            PaperUploadView.model_validate_json,
        )

    async def get_run(self, run_id: str) -> tuple[RunStatusView, bool]:
        with _control_plane_errors():
            resp = await self._client.get(f"/runs/{run_id}")
            _raise_for_api_error(resp)
            active = _active(resp)
            status = RunStatusView.model_validate_json(resp.content)
            _check_run(run_id, status.run_id)
            return status, active

    async def _selection(
        self, path: str, params: JourneyParams | ReportEntryParams, *, known: str | None = None
    ) -> httpx.Response:
        fields = params.model_dump(exclude_defaults=True)
        headers = {"If-None-Match": known} if known else {}
        if params.search:
            return await self._client.post(path, json=fields, headers=headers)
        return await self._client.get(path, params=fields, headers=headers)

    async def get_journey(
        self,
        run_id: str,
        *,
        through: int | None = None,
        known: str | None = None,
        expand: JourneyExpansion | None = None,
        focus: str | None = None,
        report: ReportEntryParams | None = None,
    ) -> JourneySnapshot | None:
        params = JourneyParams(
            through=through, expand=expand, focus=focus, **(report.model_dump() if report else {})
        )
        with _control_plane_errors():
            resp = await self._selection(f"/runs/{run_id}/journey", params, known=known)
            if known and resp.status_code == 304:
                return None
            _raise_for_api_error(resp)
            view = JourneyView.model_validate_json(resp.content)
        if view.request.run_id != run_id or view.through != (
            view.available if through is None else through
        ):
            raise ApiError(409, "journey_changed", "This is a different run or event.")
        stage = view.expanded_stage(expand, focus)
        if (stage == "investigation" and view.trace_available) != (view.trace is not None):
            raise ApiError(409, "trace_changed", "The selected item history is unavailable.")
        if (stage == "reporting" and view.report is not None and view.anchor is not None) != (
            view.entries is not None
        ):
            raise ApiError(409, "report_changed", "The selected report is unavailable.")
        if view.entries:
            self._check_page(
                run_id,
                report
                or ReportEntryParams(anchor_id=view.entries.anchor_id, limit=JOURNEY_PAGE_SIZE),
                view.entries,
            )
        elif report:
            raise ApiError(409, "report_changed", "The selected report is unavailable.")
        tag = resp.headers.get("etag")
        if not tag:
            raise ApiError(502, "invalid_response", "The Journey version is missing.")
        return JourneySnapshot(view, _active(resp), tag)

    async def resume_run(self, run_id: str) -> RunStatusView:
        status = await _read_json(
            self._client.post(f"/runs/{run_id}/resume"), RunStatusView.model_validate_json
        )
        _check_run(run_id, status.run_id)
        return status

    async def submit_review(self, run_id: str, body: ReviewDecisionBody) -> RunStatusView:
        status = await self._post_status(f"/runs/{run_id}/reviews", body)
        _check_run(run_id, status.run_id)
        return status

    async def get_parent_comparison(self, run_id: str) -> ParentComparison:
        comparison = await _read_json(
            self._client.get(f"/runs/{run_id}/parent"), ParentComparison.model_validate_json
        )
        _check_run(run_id, comparison.run_id)
        return comparison

    async def get_follow_up_options(self, run_id: str) -> FollowUpOptions:
        options = await _read_json(
            self._client.get(f"/runs/{run_id}/follow-ups"), FollowUpOptions.model_validate_json
        )
        _check_run(run_id, options.parent_run_id)
        return options

    async def start_follow_up(self, run_id: str, cmd: FollowUpCommand) -> RunStatusView:
        return await self._post_status(f"/runs/{run_id}/follow-ups", cmd)

    async def get_agent_briefs(self, run_id: str) -> AgentBriefLog:
        briefs = await _read_json(
            self._client.get(f"/runs/{run_id}/briefs"), AgentBriefLog.model_validate_json
        )
        _check_run(run_id, briefs.run_id)
        return briefs

    async def get_item_trace(
        self, run_id: str, *, anchor_id: str, claim_id: str | None = None
    ) -> ItemTrace:
        params = {"anchor_id": anchor_id}
        if claim_id is not None:
            params["claim_id"] = claim_id
        trace = await _read_json(
            self._client.get(f"/runs/{run_id}/trace", params=params), ItemTrace.model_validate_json
        )
        if (
            trace.run_id != run_id
            or trace.anchor_id != anchor_id
            or (claim_id is not None and tuple(i.card.claim_id for i in trace.items) != (claim_id,))
        ):
            raise ApiError(
                409, "trace_changed", "The returned history belongs to another selection."
            )
        return trace

    async def get_report_entries(self, run_id: str, params: ReportEntryParams) -> ReportEntryPage:
        page = await _read_json(
            self._selection(f"/runs/{run_id}/report/entries", params),
            ReportEntryPage.model_validate_json,
        )
        self._check_page(run_id, params, page)
        return page

    @staticmethod
    def _check_page(run_id: str, params: ReportEntryParams, page: ReportEntryPage) -> None:
        if (
            page.run_id != run_id
            or page.anchor_id != params.anchor_id
            or page.offset != params.offset
            or page.limit != params.limit
            or page.search != params.search.strip()
            or page.filters != params.filters
            or (params.basis_digest is not None and page.basis_digest != params.basis_digest)
        ):
            raise ApiError(409, "report_changed", "The returned page is for a different selection.")

    async def get_exploration(self, run_id: str) -> ExplorationOverview:
        view = await _read_json(
            self._client.get(f"/runs/{run_id}/exploration"), ExplorationOverview.model_validate_json
        )
        _check_run(run_id, view.run_id)
        return view

    async def ask_run(self, run_id: str, question: ExplorationQuestion) -> ExplorationAnswer:
        answer = await _read_json(
            self._client.post(
                f"/runs/{run_id}/exploration",
                content=question.model_dump_json(),
                headers={"Content-Type": "application/json"},
                timeout=120.0,
            ),
            ExplorationAnswer.model_validate_json,
        )
        _check_run(run_id, answer.run_id)
        if (answer.revision, answer.question) != (question.revision, question.question):
            raise ApiError(
                409, "report_changed", "The answer is for a different question or edition."
            )
        return answer

    async def get_report(self, run_id: str) -> ReportView:
        report = await _read_json(
            self._client.get(f"/runs/{run_id}/report"), _REPORT_VIEW.validate_json
        )
        _check_run(run_id, report.run_id)
        return report

    async def get_artifact(self, run_id: str, reference: ArtifactReference) -> bytes:
        """Only release the complete bytes identified in this run's review."""
        _check_run(run_id, reference.journey_id)
        with _control_plane_errors():
            resp = await self._client.get(f"/runs/{run_id}/artifacts/{reference.artifact_id}")
            _raise_for_api_error(resp)
            media = resp.headers.get("content-type", "").partition(";")[0].strip().lower()
            if (
                resp.headers.get("X-TraceOme-Artifact-Id") != reference.artifact_id
                or media != reference.media_type
                or not reference.matches_bytes(resp.content)
            ):
                raise ApiError(
                    502,
                    "invalid_response",
                    "The downloaded artifact differs from the reviewed reference.",
                )
            return resp.content

    async def stream_events(
        self,
        run_id: str,
        *,
        levels: Sequence[FeedLevel] = ("key", "step", "quiet"),
        after_seq: int = 0,
    ) -> AsyncIterator[SseEvent]:
        """Stream typed ``feed``, ``heartbeat``, and ``status`` events from ``GET /runs/{id}/events``."""
        params: dict[str, str | int] = {"levels": ",".join(levels)}
        if after_seq > 0:
            params["after_seq"] = after_seq
        sse_timeout = httpx.Timeout(connect=10.0, read=None, write=10.0, pool=10.0)
        with _control_plane_errors():
            async with self._client.stream(
                "GET",
                f"/runs/{run_id}/events",
                params=params,
                headers={"Accept": "text/event-stream"},
                timeout=sse_timeout,
            ) as resp:
                if not resp.is_success:
                    await resp.aread()
                    _raise_for_api_error(resp)
                event_name = ""
                data_lines: list[str] = []
                async for raw_line in _sse_lines(resp):
                    if raw_line == "":
                        if event_name and data_lines:
                            parsed = parse_sse_frame(
                                event_name, "\n".join(data_lines), run_id=run_id
                            )
                            if parsed is not None:
                                yield parsed
                        event_name = ""
                        data_lines = []
                        continue
                    if raw_line.startswith(":"):
                        continue
                    if raw_line.startswith("event:"):
                        event_name = raw_line.removeprefix("event:").strip()
                    elif raw_line.startswith("data:"):
                        data_lines.append(raw_line.removeprefix("data:").lstrip(" "))


ClientFactory = Callable[[], ControlPlaneClient]


@asynccontextmanager
async def page_client(factory: ClientFactory) -> AsyncIterator[ControlPlaneClient]:
    with _control_plane_errors():
        async with aclosing(factory()) as client:
            yield client
