"""Text embedders used for semantic cache lookups. All return L2-normalised float32 vectors."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import re
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from promptpulse.upstream import UpstreamClient


class Embedder(Protocol):
    name: str
    dim: int

    async def warmup(self) -> None: ...

    async def embed(self, text: str) -> np.ndarray: ...


def _normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed (no API cost). Inference runs in a worker thread."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.name = f"fastembed:{model_name}"
        self._model_name = model_name
        self._model = None
        self.dim = 0

    def _load(self) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(self._model_name)
        self.dim = len(next(iter(self._model.embed(["warmup"]))))

    async def warmup(self) -> None:
        if self._model is None:
            await asyncio.to_thread(self._load)

    def _embed_sync(self, text: str) -> np.ndarray:
        assert self._model is not None
        return _normalise(next(iter(self._model.embed([text]))))

    async def embed(self, text: str) -> np.ndarray:
        await self.warmup()
        return await asyncio.to_thread(self._embed_sync, text)


class HashEmbedder:
    """Deterministic bag-of-words/bigram hashing embedder. Offline fallback and test double;
    it captures lexical overlap only, so use fastembed for real paraphrase matching."""

    _token = re.compile(r"[a-z0-9]+")

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hash:{dim}"
        self.dim = dim

    async def warmup(self) -> None:
        return None

    def embed_sync(self, text: str) -> np.ndarray:
        tokens = self._token.findall(text.lower())
        features = tokens + [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0 if digest[4] & 1 else -1.0
        return _normalise(vec)

    async def embed(self, text: str) -> np.ndarray:
        return self.embed_sync(text)


class UpstreamEmbedder:
    """Embeddings from the upstream provider's /embeddings endpoint (costs tokens)."""

    def __init__(self, client: UpstreamClient, model: str) -> None:
        self.name = f"upstream:{model}"
        self._client = client
        self._model = model
        self.dim = 0

    async def warmup(self) -> None:
        if not self.dim:
            self.dim = len(await self.embed("warmup"))

    async def embed(self, text: str) -> np.ndarray:
        result = await self._client.post_json(
            "/embeddings", self._model, {"model": self._model, "input": text}
        )
        return _normalise(np.array(result.data["data"][0]["embedding"], dtype=np.float32))
