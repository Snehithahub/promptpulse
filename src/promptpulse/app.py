"""FastAPI application factory and routes."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST

from promptpulse import __version__
from promptpulse.auth import Authenticator, Principal
from promptpulse.background import BackgroundProcessor
from promptpulse.cache.embedder import Embedder, FastEmbedEmbedder, HashEmbedder, UpstreamEmbedder
from promptpulse.cache.semantic import SemanticCache
from promptpulse.cache.store import CacheStore, MemoryCacheStore, RedisCacheStore
from promptpulse.config import Settings, get_settings
from promptpulse.judge.judge import Judge
from promptpulse.judge.llm import ChatLLM, OpenAICompatibleChat
from promptpulse.models import (
    ChatCompletionRequest,
    EmbeddingRequest,
    ScoreOut,
    TraceDetail,
    TraceList,
    TraceSummary,
)
from promptpulse.pricing import PriceTable
from promptpulse.proxy import ChatProxy, _upstream_error_response, error_response
from promptpulse.telemetry import Telemetry
from promptpulse.tracestore import ScoreRecord, TraceRecord, TraceStore
from promptpulse.upstream import UpstreamClient, UpstreamError

log = logging.getLogger(__name__)


@dataclass
class Overrides:
    """Injection points for tests and the benchmark; production builds everything from Settings."""

    telemetry: Telemetry | None = None
    upstream_transport: httpx.AsyncBaseTransport | None = None
    cache_store: CacheStore | None = None
    embedder: Embedder | None = None
    judge_llm: ChatLLM | None = None
    sleep: Callable[[float], Awaitable[None]] | None = None


def _principal(request: Request) -> Principal:
    authenticator: Authenticator = request.app.state.auth
    return authenticator(request)


# Module level so FastAPI can resolve the (postponed) annotation in route signatures.
Auth = Annotated[Principal, Depends(_principal)]


def _build_embedder(settings: Settings, upstream: UpstreamClient) -> Embedder:
    if settings.embedder == "hash":
        return HashEmbedder()
    if settings.embedder == "upstream":
        return UpstreamEmbedder(upstream, settings.upstream_embedding_model)
    return FastEmbedEmbedder(settings.embedding_model)


def _build_judge_llm(settings: Settings) -> ChatLLM | None:
    base_url, api_key, model = settings.judge_settings
    if not (settings.judge_enabled and base_url and model):
        return None
    return OpenAICompatibleChat(
        base_url, api_key.get_secret_value() if api_key else None, model, settings.judge_timeout_s
    )


def _scores_map(scores: list[ScoreRecord]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for s in scores:  # later scores (e.g. a re-run) override earlier ones
        out[s.metric if s.scorer == "judge" else f"ragas_{s.metric}"] = s.score
    return out


def _summary(t: TraceRecord, scores: list[ScoreRecord]) -> TraceSummary:
    return TraceSummary(
        id=t.id, created_at=t.created_at, tenant=t.tenant, model=t.model, endpoint=t.endpoint,
        stream=t.stream, status_code=t.status_code, cache=t.cache, cache_kind=t.cache_kind,
        cache_similarity=t.cache_similarity, latency_ms=t.latency_ms, ttft_ms=t.ttft_ms,
        prompt_tokens=t.prompt_tokens, completion_tokens=t.completion_tokens, cost_usd=t.cost_usd,
        otel_trace_id=t.otel_trace_id, scores=_scores_map(scores),
    )  # fmt: skip


def create_app(settings: Settings | None = None, overrides: Overrides | None = None) -> FastAPI:
    settings = settings or get_settings()
    o = overrides or Overrides()
    telemetry = o.telemetry or Telemetry(settings.service_name, settings.otlp_endpoint)
    upstream_kwargs = {"transport": o.upstream_transport} | ({"sleep": o.sleep} if o.sleep else {})
    upstream = UpstreamClient(settings, telemetry, **upstream_kwargs)

    cache: SemanticCache | None = None
    if settings.cache_enabled:
        store = o.cache_store or (
            MemoryCacheStore() if settings.cache_backend == "memory"
            else RedisCacheStore(settings.redis_url)
        )  # fmt: skip
        cache = SemanticCache(
            store,
            o.embedder or _build_embedder(settings, upstream),
            telemetry,
            settings.cache_similarity_threshold,
            settings.cache_ttl_s,
            settings.cache_semantic,
        )

    judge_llm = o.judge_llm or _build_judge_llm(settings)
    judge = None
    if judge_llm is not None and settings.judge_enabled:
        judge = Judge(
            judge_llm,
            json_mode=settings.judge_json_mode,
            on_usage=lambda u: telemetry.judge_tokens.add(
                u.prompt_tokens + u.completion_tokens, {"model": judge_llm.model}
            ),
        )
    trace_store = TraceStore(settings.db_path)
    background = BackgroundProcessor(
        trace_store, judge, telemetry, settings.queue_size, settings.judge_concurrency
    )
    proxy = ChatProxy(
        settings,
        telemetry,
        upstream,
        cache,
        PriceTable.from_file(settings.pricing_file),
        background,
    )
    auth = Authenticator(settings)
    ready = {"cache": cache is None, "db": False}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await trace_store.open()
        ready["db"] = True
        await background.start()
        if cache is not None:
            try:
                await cache.setup()
                ready["cache"] = True
            except Exception:
                proxy.cache = None
                log.exception("cache setup failed; requests will bypass the cache until restart")
        log.info("promptpulse started", extra={"version": __version__, "cache": ready["cache"]})
        try:
            yield
        finally:
            await background.stop()
            await upstream.aclose()
            if cache is not None:
                await cache.store.aclose()
            if isinstance(judge_llm, OpenAICompatibleChat):
                await judge_llm.aclose()
            await trace_store.close()
            telemetry.shutdown()

    app = FastAPI(
        title="PromptPulse",
        version=__version__,
        description="OpenAI-compatible LLM gateway with semantic caching, telemetry and "
        "LLM-as-a-Judge quality scoring.",
        lifespan=lifespan,
    )
    app.state.telemetry = telemetry
    app.state.background = background
    app.state.cache = cache
    app.state.proxy = proxy
    app.state.auth = auth
    app.state.trace_store = trace_store

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return error_response(400, f"invalid request: {loc} {first.get('msg', '')}".strip(),
                              "invalid_request_error", "validation")  # fmt: skip

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException) -> JSONResponse:
        err_type = "authentication_error" if exc.status_code == 401 else "invalid_request_error"
        return error_response(exc.status_code, str(exc.detail), err_type)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest, request: Request, principal: Auth, tasks: BackgroundTasks
    ) -> Response:
        return await proxy.chat(body, principal.tenant, dict(request.headers), tasks)

    @app.post("/v1/embeddings")
    async def embeddings(body: EmbeddingRequest, request: Request, principal: Auth) -> Response:
        return await proxy.embeddings(body, principal.tenant, dict(request.headers))

    @app.get("/v1/models")
    async def models(_: Auth) -> Response:
        try:
            result = await upstream.get_json("/models")
        except UpstreamError as exc:
            return _upstream_error_response(exc)
        return JSONResponse(result.data)

    @app.delete("/v1/cache")
    async def flush_cache(principal: Auth) -> dict[str, int | str]:
        if cache is None:
            return {"tenant": principal.tenant, "deleted": 0}
        deleted = await cache.store.flush_tenant(principal.tenant)
        log.info("cache flushed", extra={"tenant": principal.tenant, "deleted": deleted})
        return {"tenant": principal.tenant, "deleted": deleted}

    @app.get("/traces", response_model=TraceList)
    async def list_traces(
        principal: Auth,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
        model: str | None = None,
        cache_status: Annotated[str | None, Query(alias="cache")] = None,
        tenant: str | None = None,
    ) -> TraceList:
        # Tenants only ever see their own traces; the admin key may filter by any tenant.
        scope = tenant if principal.is_admin else principal.tenant
        traces = await trace_store.list_traces(scope, limit, offset, model, cache_status)
        scores = await trace_store.scores_for([t.id for t in traces])
        return TraceList(
            items=[_summary(t, scores.get(t.id, [])) for t in traces], limit=limit, offset=offset
        )

    @app.get("/traces/{trace_id}", response_model=TraceDetail)
    async def get_trace(trace_id: str, principal: Auth) -> TraceDetail:
        t = await trace_store.get_trace(trace_id, None if principal.is_admin else principal.tenant)
        if t is None:
            raise HTTPException(404, "trace not found")
        scores = (await trace_store.scores_for([t.id])).get(t.id, [])
        return TraceDetail(
            **_summary(t, scores).model_dump(),
            request=t.request, response_text=t.response_text, contexts=t.contexts,
            reference=t.reference, error=t.error, cache_source_trace_id=t.cache_source_trace_id,
            score_details=[
                ScoreOut(metric=s.metric, score=s.score, reason=s.reason, scorer=s.scorer,
                         judge_model=s.judge_model, error=s.error, created_at=s.created_at)
                for s in scores
            ],
        )  # fmt: skip

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        checks: dict[str, str] = {"db": "ok" if ready["db"] else "starting"}
        if cache is not None:
            try:
                await cache.store.ping()
                checks["redis"] = "ok"
            except Exception as exc:
                checks["redis"] = f"error: {type(exc).__name__}"
            checks["cache_index"] = "ok" if ready["cache"] else "not ready"
        ok = all(v == "ok" for v in checks.values())
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(telemetry.prometheus_text(), media_type=CONTENT_TYPE_LATEST)

    return app
