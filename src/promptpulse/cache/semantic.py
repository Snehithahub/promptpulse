"""Semantic cache: exact-match fast path, then nearest-neighbour search within the request scope."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from promptpulse.cache.embedder import Embedder
from promptpulse.cache.policy import CacheDecision
from promptpulse.cache.store import CacheEntry, CacheStore
from promptpulse.telemetry import Telemetry

log = logging.getLogger(__name__)


@dataclass
class LookupResult:
    entry: CacheEntry | None
    kind: Literal["exact", "semantic"] | None = None
    similarity: float | None = None
    vector: np.ndarray | None = None  # reused when the miss is later stored

    @property
    def hit(self) -> bool:
        return self.entry is not None


class SemanticCache:
    def __init__(
        self,
        store: CacheStore,
        embedder: Embedder,
        telemetry: Telemetry,
        threshold: float,
        ttl_s: int,
        semantic: bool = True,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.semantic = semantic
        self._telemetry = telemetry

    async def setup(self) -> None:
        await self.embedder.warmup()
        await self.store.setup(self.embedder.dim)

    async def lookup(self, decision: CacheDecision, tenant: str, model: str) -> LookupResult:
        attrs = {"tenant": tenant, "model": model}
        entry = await self.store.get_exact(tenant, decision.exact_key)
        if entry is not None:
            self._telemetry.cache_lookups.add(1, attrs | {"result": "hit", "kind": "exact"})
            return LookupResult(entry, "exact", 1.0)
        if not self.semantic:
            self._telemetry.cache_lookups.add(1, attrs | {"result": "miss", "kind": "exact"})
            return LookupResult(None)

        vector = await self.embedder.embed(decision.query_text)
        candidates = await self.store.search(tenant, decision.scope, vector)
        best = max(candidates, key=lambda c: c[1], default=None)
        if best is not None:
            self._telemetry.cache_similarity.record(best[1], attrs)
        if best is not None and best[1] >= self.threshold:
            self._telemetry.cache_lookups.add(1, attrs | {"result": "hit", "kind": "semantic"})
            return LookupResult(best[0], "semantic", best[1], vector)
        self._telemetry.cache_lookups.add(1, attrs | {"result": "miss", "kind": "semantic"})
        return LookupResult(None, similarity=best[1] if best else None, vector=vector)

    async def store_response(
        self,
        decision: CacheDecision,
        tenant: str,
        model: str,
        response: dict[str, Any],
        prompt_tokens: int,
        completion_tokens: int,
        source_trace_id: str | None,
        vector: np.ndarray | None = None,
    ) -> None:
        if self.semantic and vector is None:
            vector = await self.embedder.embed(decision.query_text)
        entry = CacheEntry(
            tenant=tenant,
            scope=decision.scope,
            model=model,
            query=decision.query_text,
            response=response,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            created_at=time.time(),
            source_trace_id=source_trace_id,
        )
        await self.store.put(
            decision.exact_key, entry, vector if self.semantic else None, self.ttl_s
        )
