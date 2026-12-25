"""FastAPI page handlers. A page can only read the HTTP control plane."""

from importlib import resources
from urllib.parse import urlencode

from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from traceome.domain.activity import GATE_LABELS
from traceome.domain.contracts import is_uuid
from traceome.domain.exploration import CONTEXT_TURNS, MAX_QUESTION_LENGTH, ExplorationQuestion
from traceome.domain.publication import finding_label
from traceome.domain.vocab import UNOBSERVED_KEYS
from traceome.interfaces.api.models import ReportEntryParams
from traceome.interfaces.commands import WEB_ERROR_MESSAGES
from traceome.interfaces.formatting import reader_failure
from traceome.interfaces.web.client import (
    ApiError,
    ClientFactory,
    JourneySnapshot,
    page_client,
)
from traceome.interfaces.web.pages.findings import findings_context
from traceome.interfaces.web.pages.rendering import READ_HEADERS, TEMPLATES, view_fields
from traceome.interfaces.web.pages.selection import investigation, proposed_items, row_number
from traceome.interfaces.web.pages.stages import LEVELS, Navigation, Selection, Stages
from traceome.interfaces.web.view_models import format_locus_metrics

_HEADERS = {
    **READ_HEADERS,
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
        "form-action 'self'; base-uri 'none'; frame-ancestors 'self'"
    ),
    "Vary": "HX-Request, HX-History-Restore-Request",
}
_ASSETS = {
    "htmx-2.0.11.min.js": "static",
    "workspace.js": "static",
    "explore.css": "static",
    "explore.js": "static",
    "findings.css": "templates",
    "workspace.css": "static",
}


def asset(name: str) -> Response:
    if name not in _ASSETS:
        return Response(status_code=404)
    data = resources.files("traceome.interfaces.web").joinpath(_ASSETS[name], name).read_bytes()
    return Response(
        data,
        media_type="text/css" if name.endswith(".css") else "text/javascript",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"},
    )


def _html(name: str, status: int = 200, /, **context: object) -> HTMLResponse:
    return HTMLResponse(TEMPLATES.get_template(name).render(**context), status, headers=_HEADERS)


def _error(exc: Exception, run: str | None = None) -> HTMLResponse:
    code, message = 502, "The control plane could not be reached or returned an unreadable record."
    if isinstance(exc, ApiError):
        code = exc.status_code
        if exc.code in {"run_not_found", "run_unreadable"}:
            run = None
        message = WEB_ERROR_MESSAGES.get(
            exc.code, "The run is unavailable. Check your access and try again."
        )
    return _html("runs.html", code, error=message, run=run, runs=())


async def exploration_browser(
    request: Request, run_id: str, client_factory: ClientFactory
) -> Response:
    """A dedicated page outside Journey replay. Questions travel only in a same-origin JSON body."""
    if not is_uuid(run_id):
        return _error(ApiError(404, "run_not_found", "Invalid address"))
    if request.query_params:
        return _error(
            ApiError(400, "invalid_selection", "Explore requires the current edition."), run_id
        )
    if request.method == "GET":
        try:
            async with page_client(client_factory) as client:
                view = await client.get_exploration(run_id)
        except ApiError as exc:
            return _error(exc, run_id)
        return _html(
            "explore.html",
            view=view,
            run=run_id,
            max_length=MAX_QUESTION_LENGTH,
            context_turns=CONTEXT_TURNS,
        )
    headers = request.headers
    if (
        headers.get("X-TraceOme-Explore") != "1"
        or headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
        or headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json"
    ):
        return Response(status_code=403, headers=_HEADERS)
    try:
        question = ExplorationQuestion.model_validate_json(await request.body())
        async with page_client(client_factory) as client:
            answer = await client.ask_run(run_id, question)
    except ValidationError:
        return JSONResponse(
            {"detail": "Enter one question within the length limit."}, 422, headers=_HEADERS
        )
    except ApiError as exc:
        message = (
            reader_failure(exc.reader_usage)
            if exc.code == "runtime_unavailable"
            else WEB_ERROR_MESSAGES.get(exc.code, "The question could not be answered.")
        )
        return JSONResponse(
            {"detail": message},
            exc.status_code,
            headers=_HEADERS,
        )
    return JSONResponse(
        {**answer.model_dump(mode="json"), "turn": answer.turn.model_dump(mode="json")},
        headers=_HEADERS,
    )


async def runs_browser(request: Request, client_factory: ClientFactory) -> Response:
    params = request.query_params
    if "run" in params:
        run = params["run"]
        if not is_uuid(run):
            return _error(ApiError(404, "run_not_found", "Invalid address"))
        if any(key in params for key in ("anchor", "omitted", "claim")):
            path = "/controls?" + urlencode(params.multi_items())
        else:
            path = f"/workspace/{run}"
            if "event" in params:
                path += "?" + urlencode({"event": params["event"]})
        return RedirectResponse(path, headers=READ_HEADERS)
    try:
        async with page_client(client_factory) as client:
            runs = await client.list_runs()
    except (ApiError, ValidationError) as exc:
        return _error(exc)
    return _html("runs.html", runs=runs, error=None, run=None)


def _desk(snapshot: JourneySnapshot, nav: Navigation) -> dict[str, object]:
    view, sel = snapshot.view, nav.selection
    stages = Stages.resolve(view, sel)
    stage = stages.selected
    if sel.anchor and sel.anchor != view.anchor:
        raise ApiError(409, "trace_changed", "Different review.")
    entries = stages.sections[stage].entries
    reviews = [r for r in view.reviews if r.stage == stage]
    focus = stages.focus
    focused_review = next(
        (
            r
            for r in reviews
            if focus
            and (
                r.request_event_id == focus.event_id
                or (r.receipt and r.receipt.decision_event_id == focus.event_id)
            )
        ),
        None,
    )
    stage_events = {i.event_id for i in entries}
    attempts = (
        [a for a in view.briefs.attempts if a.agent_run_event_id in stage_events]
        if view.briefs
        else []
    )
    gates = [i for i in view.feed.items if i.event_type == "ReviewRequested"]
    selected = stages.sections[stage]
    replay = sel.at is not None
    playing = bool(
        sel.play
        and view.through < view.available
        and view.feed.items[-1].event_type != "ReviewRequested"
    )
    context: dict[str, object] = {
        "view": view,
        "snapshot": snapshot,
        "sel": sel,
        "nav": nav,
        "go": nav.go,
        "here": nav.here,
        "run": nav.run,
        "stage": stage,
        "stages": stages,
        "entries": entries,
        "section": selected,
        "shown": sum(s.visible for s in stages.sections.values()),
        "reviews": reviews,
        "gates": gates,
        "gate_names": GATE_LABELS,
        "levels": LEVELS,
        "focus": focus,
        "focused_review": focused_review,
        "attempts": attempts,
        "req": view.request,
        "plan": view.plan,
        "proposal": view.proposal,
        "replay": replay,
        "playing": playing,
        "watch": not replay and view.state not in ("completed", "stopped"),
        "controls": f"/controls?run={nav.run}&workspace=true"
        + (f"&review={view.pending_event_id}" if view.pending_event_id else ""),
        "window": None,
        "window_nav": nav,
        "unobserved": UNOBSERVED_KEYS,
        "trace": None,
        "page": None,
        "label": finding_label,
        "row_number": row_number,
        "metrics": format_locus_metrics,
        "workspace": True,
    }
    if stage == "planning" and view.proposal:
        context["window"] = proposed_items(view.proposal, sel)
    elif stage == "investigation" and view.trace:
        pinned = Selection.model_validate(
            {**sel.model_dump(), "stage": stage, "anchor": view.trace.anchor_id}
        )
        context["window_nav"] = Navigation(nav.run, pinned)
        context.update(investigation(view.trace, sel))
    elif stage == "reporting" and (page := view.entries):
        params = sel.report or ReportEntryParams(
            anchor_id=page.anchor_id, basis_digest=page.basis_digest, limit=page.limit
        )
        context.update(findings_context(page, params, path_for=nav.report))
    return context


async def workspace_browser(
    request: Request, run_id: str, client_factory: ClientFactory
) -> Response:
    if not is_uuid(run_id):
        return _error(ApiError(404, "run_not_found", "Invalid address"))
    partial = (
        request.headers.get("HX-Request") == "true"
        and request.headers.get("HX-History-Restore-Request") != "true"
    )
    known = None
    try:
        try:
            selection = Selection.parse(await view_fields(request))
        except ValueError as exc:
            raise ApiError(400, "invalid_selection", "Invalid fields.") from exc
        known = (
            request.headers.get("X-Journey-Version") if partial and selection.at is None else None
        )
        async with page_client(client_factory) as client:
            snap = await client.get_journey(
                run_id,
                through=selection.at,
                known=known,
                expand=selection.stage or "current",
                focus=selection.event,
                report=selection.report,
            )
            if snap is None:
                return Response(status_code=204, headers=_HEADERS)
            nav = Navigation(run_id, selection)
            context = _desk(snap, nav)
    except (ApiError, ValidationError) as exc:
        if known and isinstance(exc, ApiError) and exc.code in {"trace_changed", "report_changed"}:
            return Response(status_code=204, headers={**_HEADERS, "HX-Trigger": "journey:changed"})
        has_selection = bool(request.query_params) or request.scope.get("method") == "POST"
        return _error(exc, run_id if has_selection else None)
    response = _html("desk.html" if partial else "workspace.html", **context)
    if partial and request.method == "POST" and not known:
        response.headers["HX-Push-Url"] = nav.here().url
    return response
