"""Server-rendered read surfaces share strict, escaped HTML templates."""

from dataclasses import dataclass
from urllib.parse import urlencode

from jinja2 import Environment, PackageLoader, StrictUndefined
from starlette.datastructures import QueryParams
from starlette.requests import Request

from traceome.workflows.comparison_text import comparison_lines
from traceome.workflows.evidence import record_details

TEMPLATES = Environment(
    loader=PackageLoader("traceome.interfaces.web", "templates"),
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)
TEMPLATES.globals.update(record_details=record_details, comparison_lines=comparison_lines)
READ_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
}

_PRIVATE_FILTERS = frozenset({"q", "find", "search"})


@dataclass(frozen=True)
class PageLink:
    """Only edition, navigation and structured filters belong in a shareable URL."""

    url: str
    private: dict[str, str]

    @classmethod
    def to(cls, base: str, **fields: object) -> "PageLink":
        query = urlencode(
            {k: v for k, v in fields.items() if k not in _PRIVATE_FILTERS and v is not None}
        )
        return cls(
            base + ("?" + query if query else ""),
            {k: str(v) for k, v in fields.items() if k in _PRIVATE_FILTERS and v},
        )

    def __str__(self) -> str:
        return self.url


async def view_fields(request: Request) -> QueryParams:
    """Selection links can carry extra temporary filters in a form body."""
    params = request.query_params
    if _PRIVATE_FILTERS.intersection(params):
        raise ValueError("Use the search form for private text.")
    if request.scope.get("method") == "POST":
        if (
            request.headers.get("content-type", "").partition(";")[0]
            != "application/x-www-form-urlencoded"
        ):
            raise ValueError("A search requires a form.")
        params = QueryParams(
            [*params.multi_items(), *QueryParams(await request.body()).multi_items()]
        )
    return params
