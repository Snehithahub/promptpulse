"""RedisCacheStore against a real Redis 8 (vector search with an HNSW index).

docker compose up -d redis
PROMPTPULSE_TEST_REDIS_URL=redis://localhost:8512/0 uv run pytest -m redis
"""

from __future__ import annotations

import os
import uuid

import pytest

from promptpulse.cache.embedder import HashEmbedder
from promptpulse.cache.semantic import SemanticCache
from promptpulse.cache.store import CacheEntry, RedisCacheStore
from promptpulse.telemetry import Telemetry

URL = os.environ.get("PROMPTPULSE_TEST_REDIS_URL")
pytestmark = [
    pytest.mark.redis,
    pytest.mark.skipif(not URL, reason="set PROMPTPULSE_TEST_REDIS_URL"),
]

EMB = HashEmbedder()


@pytest.fixture
async def store():
    # Redis only indexes db 0; a unique key prefix per test keeps runs independent.
    s = RedisCacheStore(URL or "", index_prefix=f"pptest{uuid.uuid4().hex[:8]}")
    await s.setup(EMB.dim)
    yield s
    for tenant in ("t1", "t2"):
        await s.flush_tenant(tenant)
    await s._redis.ft(s._index).dropindex(delete_documents=True)
    await s.aclose()


def entry(tenant: str, scope: str, query: str) -> CacheEntry:
    return CacheEntry(
        tenant, scope, "m", query, {"choices": [{"message": {"content": query}}]}, 10, 5, 1.0, "tr"
    )


async def test_exact_get_put_and_ttl(store: RedisCacheStore) -> None:
    await store.put("k1", entry("t1", "s", "hello"), None, ttl_s=60)
    got = await store.get_exact("t1", "k1")
    assert got is not None and got.query == "hello"
    assert await store.get_exact("t2", "k1") is None
    ttl = await store._redis.ttl(f"{store._prefix}:x:t1:k1")
    assert 0 < ttl <= 60


async def test_knn_search_is_scoped_by_tenant_and_scope(store: RedisCacheStore) -> None:
    q = "how do i issue a refund"
    await store.put("a", entry("t1", "s1", q), EMB.embed_sync(q), 60)
    await store.put("b", entry("t2", "s1", q), EMB.embed_sync(q), 60)
    await store.put("c", entry("t1", "s2", q), EMB.embed_sync(q), 60)
    await store.put(
        "d", entry("t1", "s1", "settlement failed"), EMB.embed_sync("settlement failed"), 60
    )
    hits = await store.search("t1", "s1", EMB.embed_sync("how do I issue a refund?"))
    assert hits[0][0].query == q
    assert hits[0][1] == pytest.approx(1.0, abs=1e-4)
    assert all(e.tenant == "t1" and e.scope == "s1" for e, _ in hits)


async def test_flush_and_idempotency_keys(store: RedisCacheStore) -> None:
    await store.put("a", entry("t1", "s", "x"), EMB.embed_sync("x"), 60)
    assert await store.flush_tenant("t1") == 2  # exact key + vector hash
    assert await store.get_exact("t1", "a") is None
    assert await store.kv_set("i:t1:k", "pending", 30, nx=True)
    assert not await store.kv_set("i:t1:k", "other", 30, nx=True)
    await store.kv_delete("i:t1:k")
    assert await store.kv_get("i:t1:k") is None


async def test_semantic_cache_on_redis(store: RedisCacheStore) -> None:
    from tests.conftest import chat_body, completion

    from promptpulse.cache.policy import decide
    from promptpulse.inprocess import make_settings
    from promptpulse.models import ChatCompletionRequest

    cache = SemanticCache(store, EMB, Telemetry(), threshold=0.8, ttl_s=60)
    s = make_settings()
    d1 = decide(ChatCompletionRequest.model_validate(chat_body("How do I issue a refund")), "t1", s)
    await cache.store_response(d1, "t1", "m", completion("cached"), 10, 5, "tr1")
    d2 = decide(
        ChatCompletionRequest.model_validate(chat_body("how do i issue a refund?")), "t1", s
    )
    hit = await cache.lookup(d2, "t1", "m")
    assert hit.kind == "semantic" and hit.entry is not None
    assert hit.entry.source_trace_id == "tr1"


async def test_setup_is_idempotent(store: RedisCacheStore) -> None:
    await store.setup(EMB.dim)  # index already exists: no error
    assert await store.ping()
