"""Unit tests for shared guarded HttpTransport (allowlist, byte cap, FailurePolicy retry)."""

from __future__ import annotations

import logging

import httpx
import pytest

from traceome.adapters.http import (
    DEFAULT_HTTP_POLICY,
    HTTP_SURFACE_OVERRIDES,
    HttpSurfacePolicy,
    HttpTransport,
    RateLimiters,
    redact_url_secrets,
    validate_allowed_url,
)
from traceome.adapters.policies import HttpSurface, rate_budgets
from traceome.domain.faults import FailurePolicy, ProviderError


@pytest.mark.parametrize(
    "url",
    [
        "https://api.ncbi.nlm.nih.gov/datasets/v2/taxonomy/taxon/9606",
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=assembly",
        "https://www.ebi.ac.uk/eva/webservices/rest/v2/variants/rs123",
        "https://www.ebi.ac.uk/eva/webservices",  # exact prefix boundary without trailing slash
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=BRCA1",
        "http://datacache.galaxyproject.org/indexes/all_fasta.loc",
        "https://pmc-oa-opendata.s3.amazonaws.com/?list-type=2",
    ],
)
def test_validate_allowed_url_accepts_allowlisted_hosts(url: str) -> None:
    host = validate_allowed_url(url)
    assert host.path_prefixes


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com/datasets/v2",
        "http://api.ncbi.nlm.nih.gov/datasets/v2",  # plain HTTP disallowed on NCBI
        "https://www.ebi.ac.uk/other/service",  # outside allowed path prefix
        "https://www.ebi.ac.uk/eva/webservicesX/foo",  # prefix boundary trick
        "https://user:pass@api.ncbi.nlm.nih.gov/datasets/v2",  # embedded credentials
        "https://api.ncbi.nlm.nih.gov:8443/datasets/v2",  # non-standard port
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/../../secret",  # path traversal
        "https://www.ebi.ac.uk/eva/webservices/%252e%252e/europe",  # double-encoded traversal
        "https://usegalaxy.org/api/tool_data/x\\..\\admin",  # backslash segment
        "https://www.ebi.ac.uk/eva/webservices/;foo/bar",  # matrix parameter
        "ftp://ftp.ncbi.nlm.nih.gov/genomes/all",  # non-http(s) scheme
    ],
)
def test_validate_allowed_url_refuses_disallowed_urls(url: str) -> None:
    with pytest.raises(ProviderError) as exc_info:
        validate_allowed_url(url)
    assert exc_info.value.fault_class == "rejected"


def test_http_transport_refuses_redirects() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://evil.example.com/steal"})

    with (
        HttpTransport(transport=httpx.MockTransport(handler), sleep=lambda _: None) as client,
        pytest.raises(ProviderError) as exc_info,
    ):
        client.get(
            "https://api.ncbi.nlm.nih.gov/datasets/v2/genome",
            surface="ncbi_datasets",
        )
    assert exc_info.value.fault_class == "rejected"
    assert "redirect" in exc_info.value.detail


def test_http_transport_enforces_streaming_byte_cap() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 1024)

    policy = HttpSurfacePolicy(max_response_bytes=100)
    with (
        HttpTransport(
            transport=httpx.MockTransport(handler),
            default_policy=policy,
            surface_policies={},
            sleep=lambda _: None,
        ) as client,
        pytest.raises(ProviderError) as exc_info,
    ):
        client.get(
            "https://api.ncbi.nlm.nih.gov/datasets/v2/genome",
            surface="ncbi_datasets",
        )
    assert exc_info.value.fault_class == "rejected"
    assert "byte" in exc_info.value.detail


def test_http_transport_retries_transient_statuses_and_honors_retry_after() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, text="rate limited")
        if calls == 2:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"ok": True})

    policy = HttpSurfacePolicy(
        failure_policy=FailurePolicy(retry_attempts=3, backoff_seconds=0.5, max_backoff_seconds=5.0)
    )
    with HttpTransport(
        transport=httpx.MockTransport(handler),
        default_policy=policy,
        surface_policies={},
        sleep=sleeps.append,
        rate_limiters=RateLimiters(sleep=lambda _: None),
    ) as client:
        response = client.get(
            "https://api.ncbi.nlm.nih.gov/datasets/v2/genome",
            surface="ncbi_datasets",
        )
    assert response.status_code == 200
    assert response.attempts == 3
    assert sleeps == [3.0, 1.0]


def test_http_transport_exhausts_retries() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    exhaust_policy = HttpSurfacePolicy(
        failure_policy=FailurePolicy(retry_attempts=2, backoff_seconds=0.1, max_backoff_seconds=1.0)
    )
    with (
        HttpTransport(
            transport=httpx.MockTransport(handler),
            default_policy=exhaust_policy,
            surface_policies={},
            sleep=lambda _: None,
        ) as client,
        pytest.raises(ProviderError) as exc_info,
    ):
        client.get("https://api.ncbi.nlm.nih.gov/datasets/v2/genome", surface="ncbi_datasets")
    assert exc_info.value.fault_class == "exhausted"
    assert exc_info.value.source_down is True


def test_http_transport_classifies_decoding_and_network_errors() -> None:
    calls = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, content=b"recovered")

    with HttpTransport(
        transport=httpx.MockTransport(flaky_handler), sleep=lambda _: None
    ) as client:
        resp = client.get(
            "https://api.ncbi.nlm.nih.gov/datasets/v2/genome",
            surface="ncbi_datasets",
        )
    assert resp.body == b"recovered"
    assert resp.attempts == 2

    def bad_gzip_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-valid-gzip", headers={"Content-Encoding": "gzip"})

    with (
        HttpTransport(
            transport=httpx.MockTransport(bad_gzip_handler), sleep=lambda _: None
        ) as client,
        pytest.raises(ProviderError) as decode_exc,
    ):
        client.get("https://api.ncbi.nlm.nih.gov/datasets/v2/genome", surface="ncbi_datasets")
    assert decode_exc.value.fault_class == "semantic"
    assert "decoding" in decode_exc.value.detail


def test_http_transport_redacts_api_key_in_response_url_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression test for B7: E-utils api_key must never leak in HttpResponse.url or logs."""
    secret_key = "SUPER-SECRET-NCBI-KEY-98765"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("api_key") == secret_key
        return httpx.Response(200, json={"ok": True})

    with (
        caplog.at_level(logging.INFO),
        HttpTransport(transport=httpx.MockTransport(handler), sleep=lambda _: None) as client,
    ):
        resp = client.get(
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=assembly&api_key={secret_key}",
            surface="ncbi_eutils",
        )
    assert secret_key not in resp.url
    assert "api_key=REDACTED" in resp.url
    assert secret_key not in caplog.text
    assert redact_url_secrets("https://api.ncbi.nlm.nih.gov/datasets/v2/genome") == (
        "https://api.ncbi.nlm.nih.gov/datasets/v2/genome"
    )


def test_http_transport_accept_statuses_head_and_sparse_surface_policy() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"Content-Length": "42"})
        return httpx.Response(404, json={"message": "not found"})

    with HttpTransport(transport=httpx.MockTransport(handler), sleep=lambda _: None) as client:
        assert client.effective_policy("ncbi_datasets") == DEFAULT_HTTP_POLICY
        with pytest.raises(ProviderError) as unknown_err:
            client.effective_policy("unlisted_surface")
        assert unknown_err.value.fault_class == "rejected"
        assert unknown_err.value.detail == "unknown_http_surface"
        assert (
            client.effective_policy("ncbi_assembly_report")
            == HTTP_SURFACE_OVERRIDES["ncbi_assembly_report"]
        )
        assert "ncbi_assembly_report" in client.divergent_surfaces()

        resp404 = client.get(
            "https://www.ebi.ac.uk/eva/webservices/rest/v2/variants/rs0",
            surface="eva_variant",
            accept_statuses=(404,),
        )
        assert resp404.status_code == 404

        head_resp = client.head(
            "http://datacache.galaxyproject.org/indexes/hg38.fa",
            surface="galaxy_prebuilt_index",
        )
        assert head_resp.status_code == 200 and head_resp.headers["content-length"] == "42"


def test_http_surface_registry_has_no_dead_overrides_and_covers_all_adapters() -> None:
    """Every override in policies.py must be an active surface used in src/traceome/adapters/."""
    import re
    from pathlib import Path

    from traceome.adapters.policies import KNOWN_HTTP_SURFACES

    adapters_dir = Path("src/traceome/adapters")
    used_surfaces: set[str] = set()
    for py_file in adapters_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        used_surfaces.update(re.findall(r'surface="([a-z0-9_]+)"', text))

    assert used_surfaces, "expected at least one HTTP surface in src/traceome/adapters"
    assert used_surfaces <= KNOWN_HTTP_SURFACES
    assert set(HTTP_SURFACE_OVERRIDES) <= used_surfaces


_SURFACE_URLS: dict[HttpSurface, str] = {
    "ncbi_variation": "https://api.ncbi.nlm.nih.gov/variation/v0/spdi/x/contextual",
    "ncbi_eutils": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
    "eva_variant": "https://www.ebi.ac.uk/eva/webservices/identifiers/v1/x",
    "europe_pmc_search": "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
    "paper_document": "https://pmc-oa-opendata.s3.amazonaws.com/x",
}


@pytest.mark.parametrize(
    ("surfaces", "ncbi_keyed", "waits"),
    [
        # NCBI surfaces share one 3 req/s budget; waits are each request's reserved slot.
        (("ncbi_variation", "ncbi_eutils", "ncbi_variation"), False, [1 / 3, 2 / 3]),
        (("ncbi_variation", "ncbi_variation"), True, [0.1]),
        (("ncbi_variation", "eva_variant", "europe_pmc_search"), False, []),
        (("paper_document", "paper_document"), False, []),
    ],
)
def test_http_transport_spaces_requests_by_the_surface_rate_budget(
    surfaces: tuple[HttpSurface, ...], ncbi_keyed: bool, waits: list[float]
) -> None:
    slept: list[float] = []
    limiters = RateLimiters(
        rate_budgets(ncbi_keyed=ncbi_keyed), clock=lambda: 100.0, sleep=slept.append
    )
    with HttpTransport(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"{}")),
        rate_limiters=limiters,
    ) as client:
        for surface in surfaces:
            client.get(_SURFACE_URLS[surface], surface=surface)
    assert slept == pytest.approx(waits)
