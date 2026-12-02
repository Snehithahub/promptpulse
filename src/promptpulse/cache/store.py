"""Cache storage backends: Redis 8 (vector search with an HNSW index) and in-memory.

Key layout (tenant names are restricted to [a-z0-9_-]):
  pp:x:{tenant}:{exact_key}  string  exact-match entry (JSON)
  pp:s:{tenant}:{exact_key}  hash    semantic entry: tenant, scope, created_at, entry, embedding
  pp:i:{tenant}:{key_hash}   string  idempotency record
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
import redis.asyncio as aioredis
from redis.commands.search.field import NumericField, TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError


@dataclass
class CacheEntry:
    tenant: str
    scope: str
    model: str
    query: str
    response: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    created_at: float
    source_trace_id: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> CacheEntry:
        return cls(**json.loads(raw))


class CacheStore(Protocol):
    async def setup(self, dim: int) -> None: ...

    async def ping(self) -> bool: ...

    async def get_exact(self, tenant: str, key: str) -> CacheEntry | None: ...

    async def search(
        self, tenant: str, scope: str, vector: np.ndarray, k: int = 3
    ) -> list[tuple[CacheEntry, float]]: ...

    async def put(
        self, key: str, entry: CacheEntry, vector: np.ndarray | None, ttl_s: int
    ) -> None: ...

    async def flush_tenant(self, tenant: str) -> int: ...

    async def kv_get(self, key: str) -> str | None: ...

    async def kv_set(self, key: str, value: str, ttl_s: int, nx: bool = False) -> bool: ...

    async def kv_delete(self, key: str) -> None: ...

    async def aclose(self) -> None: ...


def _tag(value: str) -> str:
    """Escape a value for a RediSearch TAG query."""
    return "".join(f"\\{c}" if not c.isalnum() and c != "_" else c for c in value)


class RedisCacheStore:
    def __init__(self, url: str, index_prefix: str = "pp") -> None:
        self._redis = aioredis.from_url(url, decode_responses=False)
        self._prefix = index_prefix
        self._index = ""

    async def setup(self, dim: int) -> None:
        self._index = f"{self._prefix}:idx:sem:v1:{dim}"
        try:
            await self._redis.ft(self._index).info()
            return
        except ResponseError:
            pass
        schema = (
            TagField("tenant"),
            TagField("scope"),
            NumericField("created_at"),
            VectorField(
                "embedding",
                "HNSW",
                {"TYPE": "FLOAT32", "DIM": dim, "DISTANCE_METRIC": "COSINE",
                 "M": 16, "EF_CONSTRUCTION": 200},
            ),
        )  # fmt: skip
        definition = IndexDefinition(prefix=[f"{self._prefix}:s:"], index_type=IndexType.HASH)
        try:
            await self._redis.ft(self._index).create_index(schema, definition=definition)
        except ResponseError as exc:  # another replica created it concurrently
            if "already exists" not in str(exc).lower():
                raise

    async def ping(self) -> bool:
        return bool(await self._redis.ping())

    async def get_exact(self, tenant: str, key: str) -> CacheEntry | None:
        raw = await self._redis.get(f"{self._prefix}:x:{tenant}:{key}")
        if raw is None:
            return None
        entry = CacheEntry.from_json(raw)
        return entry if entry.tenant == tenant else None

    async def search(
        self, tenant: str, scope: str, vector: np.ndarray, k: int = 3
    ) -> list[tuple[CacheEntry, float]]:
        query = (
            Query(
                f"(@tenant:{{{_tag(tenant)}}} @scope:{{{_tag(scope)}}})"
                f"=>[KNN {k} @embedding $vec AS dist]"
            )
            .sort_by("dist")
            .return_fields("entry", "dist")
            .paging(0, k)
            .dialect(2)
        )
        result = await self._redis.ft(self._index).search(
            query, query_params={"vec": vector.astype(np.float32).tobytes()}
        )
        hits = []
        for doc in result.docs:
            entry = CacheEntry.from_json(doc.entry)
            # Defence in depth: the scope already includes the tenant, and the query filters on it.
            if entry.tenant != tenant or entry.scope != scope:
                continue
            hits.append((entry, 1.0 - float(doc.dist)))
        return hits

    async def put(self, key: str, entry: CacheEntry, vector: np.ndarray | None, ttl_s: int) -> None:
        payload = entry.to_json()
        pipe = self._redis.pipeline(transaction=False)
        pipe.set(f"{self._prefix}:x:{entry.tenant}:{key}", payload, ex=ttl_s)
        if vector is not None:
            skey = f"{self._prefix}:s:{entry.tenant}:{key}"
            pipe.hset(
                skey,
                mapping={
                    "tenant": entry.tenant,
                    "scope": entry.scope,
                    "created_at": entry.created_at,
                    "entry": payload,
                    "embedding": vector.astype(np.float32).tobytes(),
                },
            )
            pipe.expire(skey, ttl_s)
        await pipe.execute()

    async def flush_tenant(self, tenant: str) -> int:
        deleted = 0
        for kind in ("x", "s"):
            batch = []
            async for key in self._redis.scan_iter(
                match=f"{self._prefix}:{kind}:{tenant}:*", count=500
            ):
                batch.append(key)
                if len(batch) >= 500:
                    deleted += await self._redis.delete(*batch)
                    batch.clear()
            if batch:
                deleted += await self._redis.delete(*batch)
        return deleted

    async def kv_get(self, key: str) -> str | None:
        raw = await self._redis.get(f"{self._prefix}:{key}")
        return raw.decode() if raw is not None else None

    async def kv_set(self, key: str, value: str, ttl_s: int, nx: bool = False) -> bool:
        return bool(await self._redis.set(f"{self._prefix}:{key}", value, ex=ttl_s, nx=nx))

    async def kv_delete(self, key: str) -> None:
        await self._redis.delete(f"{self._prefix}:{key}")

    async def aclose(self) -> None:
        await self._redis.aclose()


class MemoryCacheStore:
    """Single-process store with the same semantics as Redis. For tests and local dev."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._exact: dict[tuple[str, str], tuple[CacheEntry, float]] = {}
        self._vectors: dict[tuple[str, str], tuple[CacheEntry, np.ndarray, float]] = {}
        self._kv: dict[str, tuple[str, float]] = {}

    async def setup(self, dim: int) -> None:
        return None

    async def ping(self) -> bool:
        return True

    def _alive(self, expires_at: float) -> bool:
        return self._clock() < expires_at

    async def get_exact(self, tenant: str, key: str) -> CacheEntry | None:
        item = self._exact.get((tenant, key))
        if item is None or not self._alive(item[1]):
            self._exact.pop((tenant, key), None)
            return None
        return item[0]

    async def search(
        self, tenant: str, scope: str, vector: np.ndarray, k: int = 3
    ) -> list[tuple[CacheEntry, float]]:
        scored = [
            (entry, float(np.dot(vec, vector)))
            for (t, _), (entry, vec, expires) in self._vectors.items()
            if t == tenant and entry.scope == scope and self._alive(expires)
        ]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]

    async def put(self, key: str, entry: CacheEntry, vector: np.ndarray | None, ttl_s: int) -> None:
        expires = self._clock() + ttl_s
        self._exact[(entry.tenant, key)] = (entry, expires)
        if vector is not None:
            self._vectors[(entry.tenant, key)] = (entry, vector, expires)

    async def flush_tenant(self, tenant: str) -> int:
        doomed = [k for k in self._exact if k[0] == tenant] + [
            k for k in self._vectors if k[0] == tenant
        ]
        for k in doomed:
            self._exact.pop(k, None)
            self._vectors.pop(k, None)
        return len(doomed)

    async def kv_get(self, key: str) -> str | None:
        item = self._kv.get(key)
        if item is None or not self._alive(item[1]):
            return None
        return item[0]

    async def kv_set(self, key: str, value: str, ttl_s: int, nx: bool = False) -> bool:
        if nx and await self.kv_get(key) is not None:
            return False
        self._kv[key] = (value, self._clock() + ttl_s)
        return True

    async def kv_delete(self, key: str) -> None:
        self._kv.pop(key, None)

    async def aclose(self) -> None:
        return None
