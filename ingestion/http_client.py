"""Simple JSON HTTP client helpers."""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import urlopen


class HttpClientError(RuntimeError):
    """Raised when HTTP requests fail."""


class HttpClientHttpError(HttpClientError):
    """Raised when HTTP responses are non-successful."""

    def __init__(self, message: str, *, status_code: int, retryable: bool) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def _env_float(name: str, default: float) -> float:
    """Read float environment variable with fallback."""

    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_int(name: str, default: int) -> int:
    """Read integer environment variable with fallback."""

    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def _retry_sleep(attempt: int, backoff_s: float) -> None:
    """Sleep with deterministic exponential backoff."""

    time.sleep(backoff_s * (2**attempt))


def _diagnostic_url(request_url: str) -> str:
    """Return a URL safe for exceptions and logs by omitting query values."""

    parsed = urlsplit(request_url)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _is_retryable_http_error(exc: HTTPError) -> bool:
    """Return True when HTTP status is generally transient."""

    return exc.code == 429 or exc.code >= 500


def get_json(
    url: str,
    params: dict[str, Any] | None = None,
    timeout_s: float | None = None,
    max_retries: int | None = None,
    retry_backoff_s: float | None = None,
) -> Any:
    """Fetch and decode JSON from an HTTP GET endpoint.

    Args:
        url: Base URL.
        params: Optional query params.
        timeout_s: Socket timeout in seconds.
        max_retries: Number of retries after first request failure.
        retry_backoff_s: Base backoff in seconds used between retries.

    Returns:
        Parsed JSON payload.

    Raises:
        HttpClientError: If request fails or payload is invalid JSON.
    """

    query = urlencode(params or {})
    request_url = f"{url}?{query}" if query else url
    diagnostic_url = _diagnostic_url(request_url)
    timeout_value = timeout_s if timeout_s is not None else _env_float("DEPTH_HTTP_TIMEOUT_S", 8.0)
    retries = max_retries if max_retries is not None else _env_int("DEPTH_HTTP_MAX_RETRIES", 5)
    backoff = retry_backoff_s if retry_backoff_s is not None else _env_float("DEPTH_HTTP_RETRY_BACKOFF_S", 0.5)

    for attempt in range(retries + 1):
        try:
            with urlopen(request_url, timeout=timeout_value) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw)
        except HTTPError as exc:
            if _is_retryable_http_error(exc) and attempt < retries:
                _retry_sleep(attempt=attempt, backoff_s=backoff)
                continue
            raise HttpClientHttpError(
                f"HTTP error {exc.code} for {diagnostic_url}",
                status_code=exc.code,
                retryable=_is_retryable_http_error(exc),
            ) from exc
        except URLError as exc:
            if attempt < retries:
                _retry_sleep(attempt=attempt, backoff_s=backoff)
                continue
            raise HttpClientError(f"Connection error for {diagnostic_url}: {exc.reason}") from exc
        except ConnectionError as exc:
            if attempt < retries:
                _retry_sleep(attempt=attempt, backoff_s=backoff)
                continue
            raise HttpClientError(f"Connection error for {diagnostic_url}: {exc}") from exc
        except TimeoutError as exc:
            if attempt < retries:
                _retry_sleep(attempt=attempt, backoff_s=backoff)
                continue
            raise HttpClientError(f"Connection timeout for {diagnostic_url}") from exc
        except json.JSONDecodeError as exc:
            raise HttpClientError(f"Invalid JSON from {diagnostic_url}") from exc

    raise HttpClientError(f"Connection error for {diagnostic_url}: max retries exceeded")
