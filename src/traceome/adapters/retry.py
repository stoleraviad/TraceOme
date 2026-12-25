"""Retry adapter calls according to their declared failure policy."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import httpx
from pydantic import JsonValue

from traceome.domain.faults import (
    HTTP_STATUS_FAULTS,
    FailurePolicy,
    ProviderError,
    RetryWindow,
)


def call_with_retries[T](
    attempt_once: Callable[[int], T],
    *,
    policy: FailurePolicy,
    sleep: Callable[[float], None],
) -> T:
    """Call ``attempt_once(attempt)`` until it returns or ``policy`` allows no further attempt.

    Only a ``transient`` ``ProviderError`` is tried again. When its attempts or waiting time run
    out it is raised as ``exhausted``. Pass only calls that are safe to repeat (ADR 0017).
    """
    window = RetryWindow(policy)
    attempt = 1
    while True:
        try:
            return attempt_once(attempt)
        except ProviderError as error:
            if error.fault_class != "transient":
                raise
            wait = window.next_wait(error.fault, retry_after=error.retry_after)
            if wait is None:
                raise ProviderError(
                    "exhausted",
                    error.code or error.detail,
                    {**error.evidence, "attempts": attempt},
                    source_down=True,
                    fault=error.fault,
                    retry_after=error.retry_after,
                ) from None
        sleep(wait)
        attempt += 1


def raise_for_retryable_status(
    response: httpx.Response,
    detail: str,
    evidence: Mapping[str, JsonValue] | None = None,
) -> None:
    """Raise a ``transient`` ``ProviderError`` when ``response``'s status is worth another attempt."""
    fault = HTTP_STATUS_FAULTS.get(response.status_code)
    if fault is None:
        return
    raise ProviderError(
        "transient",
        detail,
        {**(evidence or {}), "status": response.status_code},
        source_down=True,
        fault=fault,
        retry_after=_retry_after_seconds(response),
    )


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """``Retry-After`` in seconds; the HTTP-date form is ignored."""
    try:
        return float(response.headers.get("retry-after", "").strip())
    except ValueError:
        return None
