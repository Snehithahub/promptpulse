"""Request handling for /v1/chat/completions and /v1/embeddings: cache, upstream, telemetry."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx
from fastapi import BackgroundTasks
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from redis.exceptions import RedisError

from promptpulse.background import BackgroundProcessor, WorkItem
from promptpulse.cache.policy import CacheDecision, decide
from promptpulse.cache.semantic import LookupResult, SemanticCache
from promptpulse.config import Settings
from promptpulse.models import ChatCompletionRequest, EmbeddingRequest
from promptpulse.pricing import PriceTable
from promptpulse.telemetry import Telemetry
from promptpulse.tracestore import TraceRecord
from promptpulse.upstream import UpstreamClient, UpstreamError

log = logging.getLogger(__name__)

CACHE_HEADER = "x-promptpulse-cache"
TRACE_HEADER = "x-promptpulse-trace-id"
IDEMPOTENCY_TTL_S = 600
IDEMPOTENCY_PENDING_TTL_S = 120
_propagator = TraceContextTextMapPropagator()


def error_response(
    status: int, message: str, err_type: str, code: str | None = None
) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": err_type, "code": code}}, status_code=status
    )


def _upstream_error_response(exc: UpstreamError) -> JSONResponse:
    message = exc.message
    if isinstance(exc.body, dict) and isinstance(exc.body.get("error"), dict):
        message = f"{message}: {exc.body['error'].get('message', '')}".rstrip(": ")
    return error_response(exc.status_code, message, "upstream_error", exc.kind)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


@dataclass
class Ctx:
    """Per-request bookkeeping shared by the cached, non-streaming and streaming paths."""

    tenant: str
    request: ChatCompletionRequest
    span: Span
    otel_ctx: Context
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started: float = field(default_factory=time.perf_counter)
    cache_status: str = "bypass"
    lookup: LookupResult | None = None
    decision: CacheDecision | None = None


class ChatProxy:
    def __init__(
        self,
        settings: Settings,
        telemetry: Telemetry,
        upstream: UpstreamClient,
        cache: SemanticCache | None,
        prices: PriceTable,
        background: BackgroundProcessor,
    ) -> None:
        self.settings = settings
        self.t = telemetry
        self.upstream = upstream
        self.cache = cache
        self.prices = prices
        self.background = background

    # ---------- shared helpers ----------

    def _headers(self, ctx: Ctx, **extra: str) -> dict[str, str]:
        headers = {CACHE_HEADER: ctx.cache_status, TRACE_HEADER: ctx.trace_id}
        if ctx.lookup is not None and ctx.lookup.similarity is not None:
            headers["x-promptpulse-cache-similarity"] = f"{ctx.lookup.similarity:.4f}"
        if ctx.lookup is not None and ctx.lookup.entry is not None:
            headers["x-promptpulse-cache-kind"] = ctx.lookup.kind or ""
            if ctx.lookup.entry.source_trace_id:
                headers["x-promptpulse-cache-source"] = ctx.lookup.entry.source_trace_id
        return headers | extra

    def _should_judge(self, req: ChatCompletionRequest) -> bool:
        if not self.settings.judge_enabled or self.background.judge is None:
            return False
        if req.promptpulse is not None and req.promptpulse.judge is not None:
            return req.promptpulse.judge
        return random.random() < self.settings.judge_sample_rate

    def _finish(
        self,
        ctx: Ctx,
        status: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        response_text: str | None = None,
        ttft_s: float | None = None,
        error: str | None = None,
        model: str | None = None,
    ) -> None:
        """Record metrics, close the span and queue the trace for storage and scoring."""
        latency = time.perf_counter() - ctx.started
        req = ctx.request
        model = model or req.model
        base = {"tenant": ctx.tenant, "model": req.model}
        self.t.in_flight.add(-1, {"endpoint": "chat"})
        self.t.requests.add(
            1, base | {"endpoint": "chat", "status_code": str(status), "cache": ctx.cache_status}
        )
        self.t.request_duration.record(
            latency,
            base
            | {"endpoint": "chat", "cache": ctx.cache_status, "stream": str(req.stream).lower()},
        )
        if ttft_s is not None:
            self.t.ttft.record(ttft_s, base | {"cache": ctx.cache_status})
        cost: float | None = None
        if ctx.cache_status == "hit" and ctx.lookup and ctx.lookup.entry:
            entry = ctx.lookup.entry
            saved = entry.prompt_tokens + entry.completion_tokens
            self.t.tokens_saved.add(saved, base)
            saved_cost = self.prices.cost(req.model, entry.prompt_tokens, entry.completion_tokens)
            if saved_cost:
                self.t.cost_saved.add(saved_cost, base)
            cost = 0.0
        elif status < 400:
            self.t.tokens.add(prompt_tokens, base | {"type": "prompt"})
            self.t.tokens.add(completion_tokens, base | {"type": "completion"})
            cost = self.prices.cost(req.model, prompt_tokens, completion_tokens)
            if cost is not None:
                self.t.cost.add(cost, base)
            else:
                self.t.errors.add(1, base | {"type": "unpriced_model"})
        if status >= 400:
            self.t.errors.add(1, base | {"type": f"http_{status}"})

        span = ctx.span
        span.set_attribute("http.response.status_code", status)
        span.set_attribute("promptpulse.cache", ctx.cache_status)
        span.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", completion_tokens)
        if model:
            span.set_attribute("gen_ai.response.model", model)
        if cost is not None:
            span.set_attribute("promptpulse.cost_usd", cost)
        if status >= 400:
            span.set_status(Status(StatusCode.ERROR, error or f"HTTP {status}"))
        span.end()

        opts = req.promptpulse
        store = self.settings.store_content
        record = TraceRecord(
            id=ctx.trace_id,
            tenant=ctx.tenant,
            model=req.model,
            endpoint="chat",
            stream=req.stream,
            status_code=status,
            cache=ctx.cache_status,
            cache_kind=ctx.lookup.kind if ctx.lookup else None,
            cache_similarity=ctx.lookup.similarity if ctx.lookup else None,
            cache_source_trace_id=(
                ctx.lookup.entry.source_trace_id if ctx.lookup and ctx.lookup.entry else None
            ),
            latency_ms=round(latency * 1000, 3),
            ttft_ms=round(ttft_s * 1000, 3) if ttft_s is not None else None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            otel_trace_id=format(span.get_span_context().trace_id, "032x"),
            request=req.upstream_payload() if store else None,
            response_text=response_text if store else None,
            contexts=opts.contexts if opts and store else None,
            reference=opts.reference if opts and store else None,
            error=error,
        )
        judge = status < 400 and bool(response_text) and store and self._should_judge(req)
        self.background.submit(WorkItem(record, judge, ctx.otel_ctx))
        log.info(
            "chat completion",
            extra={
                "trace": ctx.trace_id, "tenant": ctx.tenant, "model": req.model,
                "status": status, "cache": ctx.cache_status, "latency_ms": record.latency_ms,
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            },
        )  # fmt: skip

    # ---------- chat completions ----------

    async def chat(
        self,
        req: ChatCompletionRequest,
        tenant: str,
        headers: dict[str, str],
        background_tasks: BackgroundTasks,
    ) -> Response:
        parent = _propagator.extract(headers)
        span = self.t.tracer.start_span(
            "POST /v1/chat/completions", context=parent, kind=SpanKind.SERVER
        )
        ctx = Ctx(tenant, req, span, trace.set_span_in_context(span, parent))
        self.t.in_flight.add(1, {"endpoint": "chat"})
        span.set_attribute("promptpulse.tenant", tenant)
        span.set_attribute("promptpulse.trace_id", ctx.trace_id)
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.request.model", req.model)
        span.set_attribute("promptpulse.stream", req.stream)
        if req.temperature is not None:
            span.set_attribute("gen_ai.request.temperature", req.temperature)

        try:
            hit = await self._cache_lookup(ctx, headers)
            if hit is not None:
                return hit
            if req.stream:
                return await self._stream(ctx)
            return await self._non_stream(ctx, headers, background_tasks)
        except UpstreamError as exc:
            self._finish(ctx, exc.status_code, error=exc.message)
            return _upstream_error_response(exc)
        except Exception as exc:
            log.exception("unhandled proxy error", extra={"trace": ctx.trace_id})
            span.record_exception(exc)
            self._finish(ctx, 500, error=type(exc).__name__)
            return error_response(500, "internal proxy error", "internal_error")

    async def _cache_lookup(self, ctx: Ctx, headers: dict[str, str]) -> Response | None:
        bypass = headers.get(CACHE_HEADER, "").lower() in ("bypass", "off", "no-store")
        decision = decide(ctx.request, ctx.tenant, self.settings, client_bypass=bypass)
        ctx.decision = decision
        if self.cache is None or not decision.cacheable:
            ctx.span.set_attribute("promptpulse.cache.bypass_reason", decision.reason or "no_cache")
            self.t.cache_lookups.add(
                1,
                {"tenant": ctx.tenant, "model": ctx.request.model, "result": "bypass",
                 "kind": decision.reason or "no_cache"},
            )  # fmt: skip
            return None
        with self.t.tracer.start_as_current_span(
            "promptpulse.cache.lookup", context=ctx.otel_ctx
        ) as s:
            try:
                ctx.lookup = await self.cache.lookup(decision, ctx.tenant, ctx.request.model)
            except (RedisError, OSError) as exc:  # fail open: a cache outage must not fail requests
                log.warning("cache lookup failed", extra={"error": str(exc)})
                self.t.errors.add(
                    1, {"tenant": ctx.tenant, "model": ctx.request.model, "type": "cache"}
                )
                s.record_exception(exc)
                ctx.decision = CacheDecision(False, "cache_error")
                return None
            s.set_attribute("promptpulse.cache.hit", ctx.lookup.hit)
            if ctx.lookup.kind:
                s.set_attribute("promptpulse.cache.kind", ctx.lookup.kind)
            if ctx.lookup.similarity is not None:
                s.set_attribute("promptpulse.cache.similarity", ctx.lookup.similarity)
        ctx.cache_status = "hit" if ctx.lookup.hit else "miss"
        if not ctx.lookup.hit:
            return None
        return self._serve_cached(ctx)

    def _serve_cached(self, ctx: Ctx) -> Response:
        assert ctx.lookup is not None and ctx.lookup.entry is not None
        cached = json.loads(json.dumps(ctx.lookup.entry.response))
        cached["id"] = f"chatcmpl-ppcache-{ctx.trace_id[:24]}"
        cached["created"] = int(time.time())
        # No tokens were billed for this response; savings are reported as metrics.
        cached["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        text = cached["choices"][0]["message"].get("content") or ""
        if not ctx.request.stream:
            self._finish(ctx, 200, response_text=text)
            return JSONResponse(cached, headers=self._headers(ctx))

        stream_opts = (ctx.request.model_extra or {}).get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage"))

        async def replay() -> AsyncIterator[bytes]:
            base = {k: cached[k] for k in ("id", "created", "model")} | {
                "object": "chat.completion.chunk"
            }
            first = True
            pieces = [text[i : i + 48] for i in range(0, len(text), 48)] or [""]
            for piece in pieces:
                delta = {"content": piece} | ({"role": "assistant"} if first else {})
                first = False
                chunk = base | {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            final = base | {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(final)}\n\n".encode()
            if include_usage:
                usage_chunk = base | {"choices": [], "usage": cached["usage"]}
                yield f"data: {json.dumps(usage_chunk)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        self._finish(ctx, 200, response_text=text, ttft_s=time.perf_counter() - ctx.started)
        return StreamingResponse(
            replay(), media_type="text/event-stream", headers=self._headers(ctx)
        )

    async def _store_in_cache(
        self, ctx: Ctx, response: dict[str, Any], prompt_tokens: int, completion_tokens: int
    ) -> None:
        if self.cache is None or ctx.decision is None or not ctx.decision.cacheable:
            return
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        if (
            choice.get("finish_reason") != "stop"
            or message.get("tool_calls")
            or not message.get("content")
        ):
            return
        with self.t.tracer.start_as_current_span(
            "promptpulse.cache.store", context=ctx.otel_ctx
        ) as s:
            try:
                await self.cache.store_response(
                    ctx.decision, ctx.tenant, ctx.request.model, response, prompt_tokens,
                    completion_tokens, ctx.trace_id, ctx.lookup.vector if ctx.lookup else None,
                )  # fmt: skip
            except (RedisError, OSError) as exc:
                log.warning("cache store failed", extra={"error": str(exc)})
                self.t.errors.add(
                    1, {"tenant": ctx.tenant, "model": ctx.request.model, "type": "cache"}
                )
                s.record_exception(exc)

    async def _non_stream(
        self, ctx: Ctx, headers: dict[str, str], background_tasks: BackgroundTasks
    ) -> Response:
        idem_key = headers.get("idempotency-key")
        store = self.cache.store if self.cache is not None else None
        idem_slot = None
        if idem_key and store is not None:
            idem_slot = f"i:{ctx.tenant}:{hashlib.sha256(idem_key.encode()).hexdigest()}"
            existing = await store.kv_get(idem_slot)
            if existing == "pending" or (
                existing is None
                and not await store.kv_set(idem_slot, "pending", IDEMPOTENCY_PENDING_TTL_S, nx=True)
            ):
                self._finish(ctx, 409, error="idempotency_conflict")
                return error_response(
                    409, "a request with this Idempotency-Key is in progress", "conflict"
                )
            if existing is not None:
                self._finish(ctx, 200, response_text=None)
                return JSONResponse(
                    json.loads(existing),
                    headers=self._headers(ctx, **{"x-promptpulse-idempotent-replay": "true"}),
                )

        payload = ctx.request.upstream_payload()
        with self.t.tracer.start_as_current_span(
            "promptpulse.upstream", context=ctx.otel_ctx, kind=SpanKind.CLIENT
        ) as s:
            s.set_attribute("gen_ai.request.model", ctx.request.model)
            started = time.perf_counter()
            try:
                result = await self.upstream.post_json(
                    "/chat/completions", ctx.request.model, payload
                )
            except UpstreamError as exc:
                self.t.upstream_duration.record(
                    time.perf_counter() - started, {"model": ctx.request.model, "outcome": "error"}
                )
                s.set_status(Status(StatusCode.ERROR, exc.message))
                if idem_slot and store is not None:
                    await store.kv_delete(idem_slot)  # nothing was produced: allow a retry
                raise
            self.t.upstream_duration.record(
                time.perf_counter() - started,
                {"model": ctx.request.model, "outcome": "ok", "upstream": result.upstream},
            )
            s.set_attribute("promptpulse.upstream.name", result.upstream)
            s.set_attribute("promptpulse.upstream.attempts", result.attempts)

        data = result.data
        usage = data.get("usage") or {}
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        if not usage:
            prompt_tokens = _estimate_tokens(json.dumps(payload.get("messages", [])))
            completion_tokens = _estimate_tokens(text)
            ctx.span.set_attribute("promptpulse.usage_estimated", True)
        if idem_slot and store is not None:
            await store.kv_set(idem_slot, json.dumps(data), IDEMPOTENCY_TTL_S)
        background_tasks.add_task(self._store_in_cache, ctx, data, prompt_tokens, completion_tokens)
        self._finish(ctx, 200, prompt_tokens, completion_tokens, text, model=data.get("model"))
        return JSONResponse(data, headers=self._headers(ctx))

    async def _stream(self, ctx: Ctx) -> Response:
        payload = ctx.request.upstream_payload()
        client_opts = payload.get("stream_options") or {}
        client_wants_usage = bool(client_opts.get("include_usage"))
        if self.settings.request_stream_usage and not client_wants_usage:
            payload["stream_options"] = client_opts | {"include_usage": True}

        stack = AsyncExitStack()
        upstream_span = self.t.tracer.start_span(
            "promptpulse.upstream", context=ctx.otel_ctx, kind=SpanKind.CLIENT
        )
        started = time.perf_counter()
        try:
            with trace.use_span(upstream_span, end_on_exit=False):
                response, upstream_name = await stack.enter_async_context(
                    self.upstream.stream("/chat/completions", ctx.request.model, payload)
                )
        except BaseException as exc:
            upstream_span.set_status(Status(StatusCode.ERROR, str(exc)[:200]))
            upstream_span.end()
            self.t.upstream_duration.record(
                time.perf_counter() - started, {"model": ctx.request.model, "outcome": "error"}
            )
            await stack.aclose()
            raise
        upstream_span.set_attribute("promptpulse.upstream.name", upstream_name)

        async def relay() -> AsyncIterator[bytes]:
            parts: list[str] = []
            usage: dict[str, Any] = {}
            finish_reason = None
            model = None
            ttft: float | None = None
            status, error, completed = 200, None, False
            try:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        completed = True
                        yield b"data: [DONE]\n\n"
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        yield f"data: {data}\n\n".encode()
                        continue
                    model = chunk.get("model") or model
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            if ttft is None:
                                ttft = time.perf_counter() - ctx.started
                            parts.append(delta["content"])
                        finish_reason = choices[0].get("finish_reason") or finish_reason
                    elif chunk.get("usage") and not client_wants_usage:
                        continue  # usage-only chunk we requested for accounting
                    yield f"data: {data}\n\n".encode()
            except httpx.HTTPError as exc:
                status, error = 502, f"upstream stream interrupted: {type(exc).__name__}"
                err = {"error": {"message": error, "type": "upstream_error", "code": "stream"}}
                yield f"data: {json.dumps(err)}\n\n".encode()
            finally:
                # Shielded: on client disconnect the task is cancelled, but cleanup must still run.
                with anyio.CancelScope(shield=True):
                    await stack.aclose()
                elapsed = time.perf_counter() - started
                upstream_span.set_attribute("promptpulse.upstream.duration_s", elapsed)
                upstream_span.end()
                self.t.upstream_duration.record(
                    elapsed,
                    {"model": ctx.request.model, "outcome": "ok" if status == 200 else "error"},
                )
                text = "".join(parts)
                if not completed and status == 200:
                    status, error = 499, "client disconnected or stream ended early"
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                if not usage:
                    prompt_tokens = _estimate_tokens(json.dumps(payload.get("messages", [])))
                    completion_tokens = _estimate_tokens(text)
                self._finish(
                    ctx, status, prompt_tokens, completion_tokens, text, ttft, error, model
                )
            if completed:
                assembled = {
                    "id": f"chatcmpl-ppstream-{ctx.trace_id[:24]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model or ctx.request.model,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": finish_reason}
                    ],
                }  # fmt: skip
                await self._store_in_cache(ctx, assembled, prompt_tokens, completion_tokens)

        return StreamingResponse(
            relay(), media_type="text/event-stream", headers=self._headers(ctx)
        )

    # ---------- embeddings ----------

    async def embeddings(
        self, req: EmbeddingRequest, tenant: str, headers: dict[str, str]
    ) -> Response:
        parent = _propagator.extract(headers)
        started = time.perf_counter()
        base = {"tenant": tenant, "model": req.model}
        with self.t.tracer.start_as_current_span(
            "POST /v1/embeddings", context=parent, kind=SpanKind.SERVER
        ) as span:
            span.set_attribute("promptpulse.tenant", tenant)
            span.set_attribute("gen_ai.operation.name", "embeddings")
            span.set_attribute("gen_ai.request.model", req.model)
            try:
                result = await self.upstream.post_json(
                    "/embeddings", req.model, req.model_dump(exclude_unset=True)
                )
            except UpstreamError as exc:
                span.set_status(Status(StatusCode.ERROR, exc.message))
                self.t.requests.add(
                    1,
                    base
                    | {
                        "endpoint": "embeddings",
                        "status_code": str(exc.status_code),
                        "cache": "bypass",
                    },
                )
                self.t.errors.add(1, base | {"type": f"http_{exc.status_code}"})
                return _upstream_error_response(exc)
            tokens = int((result.data.get("usage") or {}).get("prompt_tokens") or 0)
            span.set_attribute("gen_ai.usage.input_tokens", tokens)
        latency = time.perf_counter() - started
        self.t.requests.add(
            1, base | {"endpoint": "embeddings", "status_code": "200", "cache": "bypass"}
        )
        self.t.request_duration.record(
            latency, base | {"endpoint": "embeddings", "cache": "bypass", "stream": "false"}
        )
        self.t.tokens.add(tokens, base | {"type": "prompt"})
        cost = self.prices.cost(req.model, tokens, 0)
        if cost is not None:
            self.t.cost.add(cost, base)
        return JSONResponse(result.data)
