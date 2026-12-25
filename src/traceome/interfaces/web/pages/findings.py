"""Stateless HTML reader of one control-plane report selection."""

import secrets
from collections.abc import Callable

from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from traceome.domain.contracts import is_uuid
from traceome.domain.publication import AXIS_LABELS, ReportEntryPage, finding_label
from traceome.domain.vocab import FLAGGED_SECTION, UNOBSERVED_KEYS
from traceome.interfaces.api.models import ReportEntryParams
from traceome.interfaces.commands import WEB_ERROR_MESSAGES
from traceome.interfaces.web.client import (
    ApiError,
    ClientFactory,
    page_client,
)
from traceome.interfaces.web.pages.rendering import READ_HEADERS, TEMPLATES, PageLink, view_fields


def _response(status: int, **context: object) -> HTMLResponse:
    nonce = secrets.token_urlsafe(20)
    policy = (
        f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; "
        "form-action 'self'; base-uri 'none'"
    )
    html = TEMPLATES.get_template("findings.html").render(nonce=nonce, **context)
    return HTMLResponse(
        html, status_code=status, headers={**READ_HEADERS, "Content-Security-Policy": policy}
    )


def findings_context(
    page: ReportEntryPage,
    params: ReportEntryParams,
    *,
    path_for: Callable[[ReportEntryParams], PageLink] | None = None,
) -> dict[str, object]:
    """Both browser views use the exact same report edition and filter semantics."""

    def path(selection: ReportEntryParams) -> PageLink:
        return (
            path_for(selection)
            if path_for
            else PageLink.to(
                f"/reports/{page.run_id}", **selection.model_dump(exclude_defaults=True)
            )
        )

    pinned = params.validated_copy(
        update={"basis_digest": page.basis_digest, "search": page.search}
    )
    base = ReportEntryParams(
        anchor_id=page.anchor_id,
        basis_digest=page.basis_digest,
        limit=page.limit,
        group_by=page.filters.group_by,
    )
    selected = page.filters.choices()

    def link(**changes: object) -> PageLink:
        return path(pinned.validated_copy(update={"offset": 0, **changes}))

    def toggle(value: str) -> PageLink:
        axis = page.filters.group_by
        return link(**{axis: None if selected[axis] == value else value})

    def comparison_group(key: str) -> PageLink:
        return path(base.validated_copy(update={"group_by": "comparison", "comparison": key}))

    def remove(key: str) -> PageLink:
        return link(**{key: None})

    return {
        "workspace": path_for is not None,
        "run": page.run_id,
        "error": None,
        "page": page,
        "rows": zip(page.entries, page.descriptions, strict=True),
        "filters": {key: value for key, value in selected.items() if value is not None},
        "axes": {
            key: title
            for key, title in AXIS_LABELS.items()
            if key != "comparison"
            or (page.context.comparison and page.context.comparison.result)
            or page.filters.comparison
            or page.filters.group_by == "comparison"
        },
        "comparison_group": comparison_group,
        "label": finding_label,
        "flagged_section": FLAGGED_SECTION,
        "unobserved": UNOBSERVED_KEYS,
        "current": selected[page.filters.group_by],
        "link": link,
        "toggle": toggle,
        "remove": remove,
        "reset": path(base),
        "share": pinned.browser_path(page.run_id),
        "search_action": link(search=""),
        "previous": max(0, page.offset - page.limit),
        "last": max(0, (page.matched - 1) // page.limit * page.limit),
    }


async def report_browser(request: Request, run_id: str, client_factory: ClientFactory) -> Response:
    """Open a pinned report or resolve a bare run URL once to its published edition."""
    if not is_uuid(run_id):
        return _response(404, run=None, error="This run address is invalid.")
    try:
        raw = await view_fields(request)
    except ValueError:
        return _response(
            400, run=run_id, error="Use the search form to keep your search text out of links."
        )
    if len(raw.multi_items()) != len(raw):
        return _response(400, run=run_id, error="Specify each filter only once.")
    try:
        params = ReportEntryParams.model_validate(dict(raw)) if raw else None
    except ValidationError:
        return _response(400, run=run_id, error="The report link or one of its filters is invalid.")
    try:
        async with page_client(client_factory) as client:
            if params is None:
                report = await client.get_report(run_id)
                if report.kind != "published" or report.run_id != run_id:
                    return _response(409, run=run_id, error="This run has no published findings.")
                latest = ReportEntryParams(
                    anchor_id=report.report_id, basis_digest=report.basis_digest
                )
                return RedirectResponse(latest.browser_path(run_id), headers=READ_HEADERS)
            page = await client.get_report_entries(run_id, params)
    except ApiError as exc:
        overrides = {
            "invalid_response": "Could not load a verified report. Try again.",
            "report_changed": "This review or report has changed. Reopen it from the run.",
            "report_incomplete": "The saved report could not be verified.",
            "invalid_report_page": "The search or page range is invalid.",
            "report_not_published": "This run has no published findings.",
        }
        message = overrides.get(
            exc.code,
            WEB_ERROR_MESSAGES.get(
                exc.code, "The report is unavailable. Check the run and your access."
            ),
        )
        return _response(exc.status_code, run=run_id, error=message)
    except ValidationError:
        return _response(502, run=run_id, error="Could not load a verified report. Try again.")
    return _response(200, **findings_context(page, params))
