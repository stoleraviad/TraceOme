"""Bound public-source HTTP requests by host, path, response size, retries and shared rate limits."""

from __future__ import annotations

import logging
import posixpath
import threading
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from urllib.parse import unquote

import httpx

from traceome.adapters.policies import (
    DEFAULT_HTTP_POLICY,
    HTTP_SURFACE_BUDGETS,
    HTTP_SURFACE_OVERRIDES,
    KNOWN_HTTP_SURFACES,
    RATE_BUDGETS,
    HttpSurface,
    HttpSurfacePolicy,
    RateBudget,
    RateBudgetName,
)
from traceome.adapters.retry import call_with_retries, raise_for_retryable_status
from traceome.domain.faults import ProviderError

_SECRET_QUERY_PARAMS = frozenset(
    {
        "api_key",
        "apikey",
        "token",
        "access_token",
        "x-amz-signature",
        "x-amz-credential",
        "x-amz-security-token",
    }
)


@dataclass(frozen=True, slots=True)
class AllowedHost:
    """Allowlisted public bioinformatics or literature host."""

    accept: str | None = None
    path_prefixes: tuple[str, ...] = ("/",)
    allow_plain_http: bool = False


ALLOWED_HOSTS: Mapping[str, AllowedHost] = MappingProxyType(
    {
        "api.ncbi.nlm.nih.gov": AllowedHost("application/json"),
        "ftp.ncbi.nlm.nih.gov": AllowedHost("text/plain"),
        "eutils.ncbi.nlm.nih.gov": AllowedHost(None, ("/entrez/eutils/",)),
        "www.ebi.ac.uk": AllowedHost(
            "application/json",
            ("/eva/webservices/", "/europepmc/webservices/rest/"),
        ),
        "usegalaxy.org": AllowedHost(None, ("/api/tool_data/",)),
        "datacache.galaxyproject.org": AllowedHost(None, ("/",), allow_plain_http=True),
        "biorefdata.s3.ap-southeast-2.amazonaws.com": AllowedHost(None, ("/galaxy/v1/",)),
        "pmc-oa-opendata.s3.amazonaws.com": AllowedHost(None, ("/",)),
    }
)
"""Closed allowlist of public scientific hosts TraceOme may contact over HTTP."""


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Immutable result of one guarded HTTP exchange (with secret query params redacted)."""

    url: str
    status_code: int
    body: bytes
    headers: Mapping[str, str]
    elapsed_ms: int
    attempts: int


def redact_url_secrets(url: str) -> str:
    """Replace sensitive query-parameter values (such as ``api_key``) with ``REDACTED``."""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return url
    if not parsed.params:
        return str(parsed)
    changed = False
    redacted_items: list[tuple[str, str]] = []
    for key, value in parsed.params.multi_items():
        if key.lower() in _SECRET_QUERY_PARAMS:
            redacted_items.append((key, "REDACTED"))
            changed = True
        else:
            redacted_items.append((key, value))
    if not changed:
        return str(parsed)
    return str(parsed.copy_with(params=httpx.QueryParams(tuple(redacted_items))))


def validate_allowed_url(
    url: str,
    *,
    allowed_hosts: Mapping[str, AllowedHost] = ALLOWED_HOSTS,
) -> AllowedHost:
    """Validate ``url`` with ``httpx.URL`` against ``allowed_hosts`` or raise ``ProviderError``."""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        raise ProviderError("rejected", "url_invalid") from None

    hostname = (parsed.host or "").lower()
    if parsed.username or parsed.password or "@" in parsed.netloc.decode("ascii", errors="ignore"):
        raise ProviderError("rejected", "url_credentials_forbidden")
    if parsed.port is not None:
        raise ProviderError("rejected", "url_non_default_port_forbidden", {"host": hostname})
    host_rule = allowed_hosts.get(hostname)
    if host_rule is None:
        raise ProviderError("rejected", "url_host_outside_allowlist", {"host": hostname})
    scheme_ok = parsed.scheme == "https" or (parsed.scheme == "http" and host_rule.allow_plain_http)
    if not scheme_ok:
        raise ProviderError(
            "rejected",
            "url_scheme_forbidden",
            {"host": hostname, "scheme": parsed.scheme},
        )

    raw_path = parsed.raw_path.decode("ascii", errors="ignore").split("?", 1)[0] or "/"
    lower_raw = raw_path.lower()
    if "%25" in lower_raw or "\\" in raw_path or "%5c" in lower_raw or ";" in raw_path:
        raise ProviderError("rejected", "url_path_encoding_forbidden", {"host": hostname})
    decoded_path = unquote(raw_path)
    if ".." in raw_path.split("/") or ".." in decoded_path.split("/") or "\\" in decoded_path:
        raise ProviderError("rejected", "url_path_traversal_forbidden", {"host": hostname})
    normalized = posixpath.normpath(decoded_path)
    if decoded_path.endswith("/") and not normalized.endswith("/"):
        normalized += "/"
    if not any(
        normalized == prefix.rstrip("/") or normalized.startswith(prefix)
        for prefix in host_rule.path_prefixes
    ):
        raise ProviderError("rejected", "url_path_outside_allowlist", {"host": hostname})
    return host_rule


def _clamp_httpx_logger() -> None:
    """Prevent httpx's default INFO logger from emitting full URLs containing E-utils api_key."""
    for name in ("httpx", "httpcore"):
        logger = logging.getLogger(name)
        if logger.level == logging.NOTSET or logger.level < logging.WARNING:
            logger.setLevel(logging.WARNING)


class RateLimiters:
    """Thread-safe minimum-interval spacing, one schedule per rate budget.

    Share one instance between every transport in a process: upstream limits are per IP or key.
    """

    def __init__(
        self,
        budgets: Mapping[RateBudgetName, RateBudget] = RATE_BUDGETS,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._intervals = {name: 1.0 / b.requests_per_second for name, b in budgets.items()}
        self._next_allowed = dict.fromkeys(budgets, 0.0)
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    def acquire(self, surface: HttpSurface) -> None:
        """Wait until ``surface``'s budget allows one more request (surfaces without one pass)."""
        name = HTTP_SURFACE_BUDGETS[surface]
        if name is None:
            return
        with self._lock:
            now = self._clock()
            start = max(now, self._next_allowed[name])
            self._next_allowed[name] = start + self._intervals[name]
        if start > now:
            self._sleep(start - now)


class HttpTransport:
    """Synchronous allowlisted HTTP client driven by ``FailurePolicy`` retries."""

    def __init__(
        self,
        *,
        user_agent: str = "traceome/0.1",
        allowed_hosts: Mapping[str, AllowedHost] = ALLOWED_HOSTS,
        default_policy: HttpSurfacePolicy = DEFAULT_HTTP_POLICY,
        surface_policies: Mapping[HttpSurface, HttpSurfacePolicy] = HTTP_SURFACE_OVERRIDES,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rate_limiters: RateLimiters | None = None,
    ) -> None:
        _clamp_httpx_logger()
        self._rate_limiters = (
            rate_limiters if rate_limiters is not None else RateLimiters(sleep=sleep)
        )
        self._user_agent = user_agent
        self._allowed_hosts = dict(allowed_hosts)
        self._default_policy = default_policy
        self._surface_policies = dict(surface_policies)
        self._sleep = sleep
        self._client = httpx.Client(
            follow_redirects=False,
            transport=transport,
            headers={"User-Agent": user_agent},
        )

    def close(self) -> None:
        """Close the underlying ``httpx.Client``."""
        self._client.close()

    def __enter__(self) -> HttpTransport:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def effective_policy(self, surface: HttpSurface | str) -> HttpSurfacePolicy:
        """Return the effective ``HttpSurfacePolicy`` for ``surface`` (override or default)."""
        if surface in self._surface_policies:
            return self._surface_policies[surface]
        if surface not in KNOWN_HTTP_SURFACES:
            raise ProviderError("rejected", "unknown_http_surface", {"surface": surface})
        return self._default_policy

    def divergent_surfaces(self) -> Mapping[HttpSurface, HttpSurfacePolicy]:
        """Return an immutable view of surfaces explicitly overriding ``default_policy``."""
        return MappingProxyType(dict(self._surface_policies))

    def get(
        self,
        url: str,
        *,
        surface: HttpSurface,
        headers: Mapping[str, str] | None = None,
        accept_statuses: Collection[int] = (),
    ) -> HttpResponse:
        """Execute a guarded GET with host allowlist, byte cap, and ``FailurePolicy`` retries."""
        return self._request(
            "GET",
            url,
            surface=surface,
            headers=headers,
            accept_statuses=accept_statuses,
        )

    def head(
        self,
        url: str,
        *,
        surface: HttpSurface,
        headers: Mapping[str, str] | None = None,
        accept_statuses: Collection[int] = (),
    ) -> HttpResponse:
        """Execute a guarded HEAD with host allowlist and ``FailurePolicy`` retries."""
        return self._request(
            "HEAD",
            url,
            surface=surface,
            headers=headers,
            accept_statuses=accept_statuses,
        )

    def _request(
        self,
        method: str,
        url: str,
        *,
        surface: HttpSurface,
        headers: Mapping[str, str] | None,
        accept_statuses: Collection[int],
    ) -> HttpResponse:
        host_rule = validate_allowed_url(url, allowed_hosts=self._allowed_hosts)
        policy = self.effective_policy(surface)
        merged_headers: dict[str, str] = {}
        if host_rule.accept is not None:
            merged_headers["Accept"] = host_rule.accept
        if headers:
            merged_headers.update(headers)
        accepted = frozenset(accept_statuses)
        safe_url = redact_url_secrets(url)

        def attempt_once(attempt: int) -> HttpResponse:
            self._rate_limiters.acquire(surface)
            started = time.monotonic()
            try:
                with self._client.stream(
                    method,
                    url,
                    headers=merged_headers,
                    timeout=policy.timeout_seconds,
                ) as response:
                    status = response.status_code
                    if 300 <= status < 400:
                        raise ProviderError(
                            "rejected",
                            "http_redirect_refused",
                            {"surface": surface, "status": status},
                        )
                    if status not in accepted:
                        raise_for_retryable_status(
                            response, "http_source_unavailable", {"surface": surface}
                        )
                    if not (200 <= status < 300) and status not in accepted:
                        raise ProviderError(
                            "rejected",
                            f"http_status_{status}",
                            {"surface": surface, "status": status},
                        )

                    body = (
                        b""
                        if method == "HEAD"
                        else _read_bounded_body(
                            response,
                            max_bytes=policy.max_response_bytes,
                            surface=surface,
                        )
                    )
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    lower_headers = MappingProxyType(
                        {k.lower(): v for k, v in response.headers.items()}
                    )
                    return HttpResponse(
                        url=safe_url,
                        status_code=status,
                        body=body,
                        headers=lower_headers,
                        elapsed_ms=elapsed_ms,
                        attempts=attempt,
                    )
            except httpx.DecodingError as exc:
                raise ProviderError(
                    "semantic",
                    f"http_decoding_error: {type(exc).__name__}",
                    {"surface": surface},
                ) from None
            except (httpx.TransportError, httpx.StreamError, httpx.RequestError) as exc:
                raise ProviderError(
                    "transient",
                    f"http_transport_error: {type(exc).__name__}",
                    {"surface": surface, "error_type": type(exc).__name__},
                    source_down=True,
                ) from None

        return call_with_retries(attempt_once, policy=policy.failure_policy, sleep=self._sleep)


def _read_bounded_body(
    response: httpx.Response,
    *,
    max_bytes: int,
    surface: str,
) -> bytes:
    content_length = response.headers.get("content-length")
    if content_length is not None and content_length.isdigit() and int(content_length) > max_bytes:
        raise ProviderError(
            "rejected",
            "response_exceeds_byte_cap",
            {"surface": surface, "max_bytes": max_bytes},
        )
    buf = bytearray()
    for chunk in response.iter_bytes():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ProviderError(
                "rejected",
                "response_exceeds_byte_cap",
                {"surface": surface, "max_bytes": max_bytes},
            )
    return bytes(buf)
