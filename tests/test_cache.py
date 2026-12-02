"""Cache policy (what may be cached, and under which scope), the semantic cache and the
in-memory store."""

from __future__ import annotations

import numpy as np
import pytest
from tests.conftest import chat_body, completion

from promptpulse.cache.embedder import HashEmbedder
from promptpulse.cache.policy import decide, message_text, normalise_query
from promptpulse.cache.semantic import SemanticCache
from promptpulse.cache.store import CacheEntry, MemoryCacheStore
from promptpulse.inprocess import make_settings
from promptpulse.models import ChatCompletionRequest, ChatMessage
from promptpulse.telemetry import Telemetry

SETTINGS = make_settings()


def req(**kw) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(chat_body() | kw)


# ---------- policy ----------


def test_decision_for_plain_request() -> None:
    d = decide(req(), "t", SETTINGS)
    assert d.cacheable and d.query_text == "How do I issue a refund?"
    assert len(d.scope) == 64 and len(d.exact_key) == 64


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"temperature": 0.7}, "temperature"),
        ({"n": 3}, "n_gt_1"),
        ({"functions": [{"name": "f"}]}, "tools"),
        (
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]},
            "last_message_not_user",
        ),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
            "multimodal",
        ),
        ({"messages": [{"role": "user", "content": "   "}]}, "empty_query"),
    ],
)
def test_uncacheable_reasons(kw, reason) -> None:
    d = decide(req(**kw), "t", SETTINGS)
    assert not d.cacheable and d.reason == reason


def test_cache_with_tools_can_be_enabled() -> None:
    s = make_settings(PROMPTPULSE_CACHE_WITH_TOOLS=True)
    assert decide(req(tools=[{"type": "function"}]), "t", s).cacheable


def test_scope_ignores_stream_and_user_but_not_answer_params() -> None:
    base = decide(req(), "t", SETTINGS)
    assert decide(req(stream=True, user="u1"), "t", SETTINGS).exact_key == base.exact_key
    assert decide(req(max_tokens=5), "t", SETTINGS).scope != base.scope
    assert decide(req(response_format={"type": "json_object"}), "t", SETTINGS).scope != base.scope
    assert decide(req(), "other-tenant", SETTINGS).scope != base.scope
    assert decide(req(model="m2"), "t", SETTINGS).scope != base.scope


def test_text_parts_are_joined() -> None:
    m = ChatMessage(
        role="user", content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    )
    assert message_text(m) == "a\nb"
    assert normalise_query(" a \n\t b ") == "a b"


# ---------- semantic cache + memory store ----------


def entry(tenant="t", scope="s", query="q", created_at=0.0) -> CacheEntry:
    return CacheEntry(tenant, scope, "m", query, completion("cached"), 10, 5, created_at, "tr1")


async def test_exact_then_semantic_then_miss() -> None:
    store = MemoryCacheStore()
    cache = SemanticCache(store, HashEmbedder(), Telemetry(), threshold=0.8, ttl_s=60)
    await cache.setup()
    d = decide(req(), "t", SETTINGS)
    assert not (await cache.lookup(d, "t", "mock-llm")).hit
    await cache.store_response(d, "t", "mock-llm", completion("x"), 10, 5, "tr1")

    exact = await cache.lookup(d, "t", "mock-llm")
    assert exact.kind == "exact" and exact.similarity == 1.0

    near = decide(
        req(
            messages=[
                {"role": "system", "content": "You are a support assistant."},
                {"role": "user", "content": "how do i issue a refund"},
            ]
        ),
        "t",
        SETTINGS,
    )
    sem = await cache.lookup(near, "t", "mock-llm")
    assert sem.kind == "semantic" and sem.similarity is not None and sem.similarity >= 0.8
    assert sem.entry is not None and sem.entry.source_trace_id == "tr1"

    far = decide(
        req(
            messages=[
                {"role": "system", "content": "You are a support assistant."},
                {"role": "user", "content": "Why did my settlement fail?"},
            ]
        ),
        "t",
        SETTINGS,
    )
    miss = await cache.lookup(far, "t", "mock-llm")
    assert not miss.hit and miss.vector is not None  # vector reused when the miss is stored


async def test_exact_only_mode_never_embeds() -> None:
    class Exploding(HashEmbedder):
        async def embed(self, text: str) -> np.ndarray:
            raise AssertionError("must not embed")

    cache = SemanticCache(MemoryCacheStore(), Exploding(), Telemetry(), 0.9, 60, semantic=False)
    d = decide(req(), "t", SETTINGS)
    assert not (await cache.lookup(d, "t", "m")).hit
    await cache.store_response(d, "t", "m", completion(), 1, 1, None)
    assert (await cache.lookup(d, "t", "m")).kind == "exact"


async def test_memory_store_scope_tenant_and_ttl() -> None:
    now = [100.0]
    store = MemoryCacheStore(clock=lambda: now[0])
    v = HashEmbedder().embed_sync("hello world")
    await store.put("k", entry(), v, ttl_s=10)
    assert await store.get_exact("t", "k") is not None
    assert await store.get_exact("other", "k") is None
    assert [e.query for e, _ in await store.search("t", "s", v)] == ["q"]
    assert await store.search("t", "other-scope", v) == []
    assert await store.search("other", "s", v) == []
    now[0] = 110.0  # expires exactly at put + ttl
    assert await store.get_exact("t", "k") is None
    assert await store.search("t", "s", v) == []


async def test_memory_store_ttl_with_clock_starting_at_zero() -> None:
    # CI runners can be freshly booted: monotonic time may start near zero.
    now = [0.0]
    store = MemoryCacheStore(clock=lambda: now[0])
    await store.put("k", entry(), None, ttl_s=5)
    assert await store.get_exact("t", "k") is not None
    assert await store.kv_set("i", "pending", 5, nx=True)
    assert not await store.kv_set("i", "again", 5, nx=True)
    now[0] = 5.0
    assert await store.get_exact("t", "k") is None
    assert await store.kv_get("i") is None
    assert await store.kv_set("i", "fresh", 5, nx=True)


async def test_flush_tenant_only_touches_that_tenant() -> None:
    store = MemoryCacheStore()
    v = HashEmbedder().embed_sync("x")
    await store.put("a", entry("t1"), v, 60)
    await store.put("b", entry("t2"), v, 60)
    assert await store.flush_tenant("t1") >= 1
    assert await store.get_exact("t1", "a") is None
    assert await store.get_exact("t2", "b") is not None


def test_hash_embedder_is_normalised_and_deterministic() -> None:
    e = HashEmbedder()
    a, b = e.embed_sync("refund status"), e.embed_sync("refund status")
    assert np.allclose(a, b) and abs(float(np.linalg.norm(a)) - 1.0) < 1e-5
    assert float(np.dot(a, e.embed_sync("settlement failed"))) < 0.5
    assert not e.embed_sync("").any()


def test_cache_entry_roundtrip() -> None:
    e = entry()
    assert CacheEntry.from_json(e.to_json()) == e
