"""Run PromptPulse and the MOCK upstream in one process (no sockets, no Redis).

Used by the offline benchmarks and the tests. Both apps talk through `httpx.ASGITransport`, so
measured latency is the proxy's own work plus the mock's simulated (asyncio.sleep) latency.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI

from promptpulse.app import Overrides, create_app
from promptpulse.cache.embedder import Embedder, FastEmbedEmbedder, HashEmbedder
from promptpulse.cache.store import MemoryCacheStore
from promptpulse.config import Settings
from promptpulse.judge.llm import ChatLLM
from promptpulse.mock_upstream import MockConfig, create_mock_app

PROXY_URL = "http://promptpulse.local"
MOCK_URL = "http://mock-upstream.local"


@dataclass
class InProcessStack:
    app: FastAPI
    mock: FastAPI
    client: httpx.AsyncClient  # PromptPulse's OpenAI-compatible API (base URL .../v1)
    root: httpx.AsyncClient  # PromptPulse's own endpoints (/traces, /metrics, /healthz)
    direct: httpx.AsyncClient  # talks to the mock upstream, bypassing PromptPulse


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "LLM_PROVIDER": "mock",
        "LLM_BASE_URL": f"{MOCK_URL}/v1",
        "LLM_MODEL": "mock-llm",
        "PROMPTPULSE_REQUIRE_AUTH": False,
        "PROMPTPULSE_DB_PATH": ":memory:",
        "PROMPTPULSE_CACHE_BACKEND": "memory",
        "PROMPTPULSE_EMBEDDER": "hash",
        "PROMPTPULSE_JUDGE_ENABLED": False,
        "PROMPTPULSE_UPSTREAM_BACKOFF_BASE_S": 0.0,
        "PROMPTPULSE_LOG_LEVEL": "WARNING",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


def build_embedder(name: str, model: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    return FastEmbedEmbedder(model) if name == "fastembed" else HashEmbedder()


@asynccontextmanager
async def in_process_stack(
    settings: Settings | None = None,
    mock_config: MockConfig | None = None,
    embedder: Embedder | None = None,
    judge_llm: ChatLLM | None = None,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
    **overrides: Any,
) -> AsyncIterator[InProcessStack]:
    settings = settings or make_settings()
    mock = create_mock_app(mock_config or MockConfig(latency_scale=0.0, seed=0))
    overrides.setdefault("cache_store", MemoryCacheStore() if settings.cache_enabled else None)
    o = Overrides(
        upstream_transport=upstream_transport or httpx.ASGITransport(app=mock),
        embedder=embedder or HashEmbedder(),
        judge_llm=judge_llm,
        **overrides,
    )
    app = create_app(settings, o)
    timeout = httpx.Timeout(120.0)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=f"{PROXY_URL}/v1", timeout=timeout
        ) as client,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=PROXY_URL, timeout=timeout
        ) as root,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock), base_url=f"{MOCK_URL}/v1", timeout=timeout
        ) as direct,
    ):
        yield InProcessStack(app, mock, client, root, direct)
