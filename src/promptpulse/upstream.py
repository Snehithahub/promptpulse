"""HTTP client for OpenAI-compatible upstreams: model routing, timeouts, retries with backoff."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from promptpulse.config import Settings, UpstreamConfig
from promptpulse.telemetry import Telemetry

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_propagator = TraceContextTextMapPropagator()


class UpstreamError(Exception):
    """An upstream failure that should be reported to the client with `status_code`."""

    def __init__(self, status_code: int, message: str, body: Any = None, kind: str = "upstream"):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.body = body
        self.kind = kind


@dataclass
class UpstreamResult:
    data: dict[str, Any]
    upstream: str
    attempts: int


def _decode_body(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode(errors="replace")[:2000]


class UpstreamClient:
    def __init__(
        self,
        settings: Settings,
        telemetry: Telemetry,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._telemetry = telemetry
        self._upstreams = settings.all_upstreams
        self._sleep = sleep
        timeout = httpx.Timeout(
            connect=settings.upstream_connect_timeout_s,
            read=settings.upstream_read_timeout_s,
            write=settings.upstream_read_timeout_s,
            pool=settings.upstream_connect_timeout_s,
        )
        self._client = httpx.AsyncClient(
            timeout=timeout,
            transport=transport,
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def resolve(self, model: str) -> UpstreamConfig:
        for upstream in self._upstreams:
            if any(fnmatch.fnmatchcase(model, pattern) for pattern in upstream.models):
                return upstream
        raise UpstreamError(400, f"no upstream configured for model {model!r}", kind="routing")

    def _headers(self, upstream: UpstreamConfig) -> dict[str, str]:
        headers = {"content-type": "application/json"}
        if upstream.api_key is not None:
            key = upstream.api_key.get_secret_value()
            if upstream.auth_header == "api-key":
                headers["api-key"] = key
            else:
                headers["authorization"] = f"Bearer {key}"
        _propagator.inject(headers)
        return headers

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        s = self._settings
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), s.upstream_backoff_max_s)
            except ValueError:
                pass
        delay = min(s.upstream_backoff_max_s, s.upstream_backoff_base_s * (2**attempt))
        return delay * random.uniform(0.5, 1.0)

    async def _send(
        self, method: str, path: str, model: str, payload: dict[str, Any] | None, stream: bool
    ) -> tuple[httpx.Response, UpstreamConfig, int]:
        """Send with retries. Returns a response with a non-error status (body unread if stream)."""
        upstream = self.resolve(model)
        url = upstream.base_url.rstrip("/") + path
        max_retries = self._settings.upstream_max_retries
        attempt = 0
        while True:
            request = self._client.build_request(
                method, url, json=payload, headers=self._headers(upstream)
            )
            retry_after: str | None = None
            try:
                response = await self._client.send(request, stream=stream)
            except httpx.TimeoutException as exc:
                error = UpstreamError(
                    504, f"upstream timed out: {type(exc).__name__}", kind="timeout"
                )
            except httpx.TransportError as exc:
                error = UpstreamError(
                    502, f"upstream unreachable: {type(exc).__name__}", kind="network"
                )
            else:
                if response.status_code < 400:
                    return response, upstream, attempt + 1
                raw = await response.aread()
                await response.aclose()
                error = UpstreamError(
                    response.status_code,
                    f"upstream returned HTTP {response.status_code}",
                    body=_decode_body(raw),
                    kind="http",
                )
                retry_after = response.headers.get("retry-after")
                if response.status_code not in RETRYABLE_STATUS:
                    raise error
            if attempt >= max_retries:
                raise error
            delay = self._backoff(attempt, retry_after)
            self._telemetry.upstream_retries.add(
                1, {"upstream": upstream.name, "reason": str(error.status_code)}
            )
            log.warning(
                "upstream retry",
                extra={"attempt": attempt + 1, "delay_s": round(delay, 3), "reason": error.message},
            )
            await self._sleep(delay)
            attempt += 1

    async def post_json(self, path: str, model: str, payload: dict[str, Any]) -> UpstreamResult:
        response, upstream, attempts = await self._send("POST", path, model, payload, stream=False)
        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamError(502, "upstream returned invalid JSON", kind="protocol") from exc
        return UpstreamResult(data=data, upstream=upstream.name, attempts=attempts)

    async def get_json(self, path: str, model: str = "*") -> UpstreamResult:
        response, upstream, attempts = await self._send("GET", path, model, None, stream=False)
        return UpstreamResult(data=response.json(), upstream=upstream.name, attempts=attempts)

    @asynccontextmanager
    async def stream(
        self, path: str, model: str, payload: dict[str, Any]
    ) -> AsyncIterator[tuple[httpx.Response, str]]:
        """Open a streaming response. Retries only happen before the first byte is returned."""
        response, upstream, _ = await self._send("POST", path, model, payload, stream=True)
        try:
            yield response, upstream.name
        finally:
            await response.aclose()
