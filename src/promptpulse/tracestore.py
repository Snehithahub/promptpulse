"""SQLite storage for request traces and quality scores."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    tenant TEXT NOT NULL,
    model TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    stream INTEGER NOT NULL,
    status_code INTEGER NOT NULL,
    cache TEXT NOT NULL,
    cache_kind TEXT,
    cache_similarity REAL,
    cache_source_trace_id TEXT,
    latency_ms REAL NOT NULL,
    ttft_ms REAL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL,
    otel_trace_id TEXT,
    request_json TEXT,
    response_text TEXT,
    contexts_json TEXT,
    reference TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS ix_traces_tenant_created ON traces (tenant, created_at DESC);
CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL REFERENCES traces (id),
    metric TEXT NOT NULL,
    score REAL,
    reason TEXT,
    scorer TEXT NOT NULL,
    judge_model TEXT,
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_scores_trace ON scores (trace_id);
"""


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass
class TraceRecord:
    id: str
    tenant: str
    model: str
    endpoint: str
    stream: bool
    status_code: int
    cache: str
    latency_ms: float
    created_at: str = field(default_factory=utcnow)
    cache_kind: str | None = None
    cache_similarity: float | None = None
    cache_source_trace_id: str | None = None
    ttft_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None
    otel_trace_id: str | None = None
    request: dict[str, Any] | None = None
    response_text: str | None = None
    contexts: list[str] | None = None
    reference: str | None = None
    error: str | None = None

    @property
    def question(self) -> str:
        """Text of the last user message, used by the judge."""
        for msg in reversed((self.request or {}).get("messages", [])):
            if msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, list):
                    return "\n".join(
                        str(p.get("text", "")) for p in content if p.get("type") == "text"
                    )
                return str(content or "")
        return ""


@dataclass
class ScoreRecord:
    trace_id: str
    metric: str
    score: float | None
    scorer: str
    reason: str | None = None
    judge_model: str | None = None
    error: str | None = None
    created_at: str = field(default_factory=utcnow)


_TRACE_COLUMNS = (
    "id, created_at, tenant, model, endpoint, stream, status_code, cache, cache_kind, "
    "cache_similarity, cache_source_trace_id, latency_ms, ttft_ms, prompt_tokens, "
    "completion_tokens, cost_usd, otel_trace_id, request_json, response_text, contexts_json, "
    "reference, error"
)


class TraceStore:
    def __init__(self, path: str) -> None:
        self._path = path
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> None:
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._db.executescript(SCHEMA)
        await self._db.commit()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("TraceStore is not open")
        return self._db

    async def ping(self) -> bool:
        await self.db.execute("SELECT 1")
        return True

    async def insert_trace(self, t: TraceRecord) -> None:
        await self.db.execute(
            f"INSERT OR REPLACE INTO traces ({_TRACE_COLUMNS}) "  # noqa: S608 - constant columns
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                t.id, t.created_at, t.tenant, t.model, t.endpoint, int(t.stream), t.status_code,
                t.cache, t.cache_kind, t.cache_similarity, t.cache_source_trace_id, t.latency_ms,
                t.ttft_ms, t.prompt_tokens, t.completion_tokens, t.cost_usd, t.otel_trace_id,
                json.dumps(t.request) if t.request is not None else None, t.response_text,
                json.dumps(t.contexts) if t.contexts is not None else None, t.reference, t.error,
            ),
        )  # fmt: skip
        await self.db.commit()

    async def insert_scores(self, scores: list[ScoreRecord]) -> None:
        await self.db.executemany(
            "INSERT INTO scores (trace_id, metric, score, reason, scorer, judge_model, error, "
            "created_at) VALUES (?,?,?,?,?,?,?,?)",
            [
                (s.trace_id, s.metric, s.score, s.reason, s.scorer, s.judge_model, s.error,
                 s.created_at)
                for s in scores
            ],
        )  # fmt: skip
        await self.db.commit()

    @staticmethod
    def _to_record(row: aiosqlite.Row) -> TraceRecord:
        return TraceRecord(
            id=row["id"],
            created_at=row["created_at"],
            tenant=row["tenant"],
            model=row["model"],
            endpoint=row["endpoint"],
            stream=bool(row["stream"]),
            status_code=row["status_code"],
            cache=row["cache"],
            cache_kind=row["cache_kind"],
            cache_similarity=row["cache_similarity"],
            cache_source_trace_id=row["cache_source_trace_id"],
            latency_ms=row["latency_ms"],
            ttft_ms=row["ttft_ms"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            cost_usd=row["cost_usd"],
            otel_trace_id=row["otel_trace_id"],
            request=json.loads(row["request_json"]) if row["request_json"] else None,
            response_text=row["response_text"],
            contexts=json.loads(row["contexts_json"]) if row["contexts_json"] else None,
            reference=row["reference"],
            error=row["error"],
        )

    async def list_traces(
        self,
        tenant: str | None,
        limit: int = 50,
        offset: int = 0,
        model: str | None = None,
        cache: str | None = None,
        with_contexts: bool = False,
    ) -> list[TraceRecord]:
        clauses, params = [], []
        if tenant is not None:
            clauses.append("tenant = ?")
            params.append(tenant)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if cache is not None:
            clauses.append("cache = ?")
            params.append(cache)
        if with_contexts:
            clauses.append("contexts_json IS NOT NULL AND response_text IS NOT NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cursor = await self.db.execute(
            f"SELECT {_TRACE_COLUMNS} FROM traces {where} "  # noqa: S608 - parameterised filters
            "ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return [self._to_record(r) for r in await cursor.fetchall()]

    async def get_trace(self, trace_id: str, tenant: str | None) -> TraceRecord | None:
        sql = f"SELECT {_TRACE_COLUMNS} FROM traces WHERE id = ?"  # noqa: S608
        params: tuple[Any, ...] = (trace_id,)
        if tenant is not None:
            sql += " AND tenant = ?"
            params += (tenant,)
        cursor = await self.db.execute(sql, params)
        row = await cursor.fetchone()
        return self._to_record(row) if row else None

    async def scores_for(self, trace_ids: list[str]) -> dict[str, list[ScoreRecord]]:
        if not trace_ids:
            return {}
        marks = ",".join("?" * len(trace_ids))
        cols = "trace_id, metric, score, reason, scorer, judge_model, error, created_at"
        sql = f"SELECT {cols} FROM scores WHERE trace_id IN ({marks}) ORDER BY id"  # noqa: S608
        cursor = await self.db.execute(sql, trace_ids)
        out: dict[str, list[ScoreRecord]] = {}
        for r in await cursor.fetchall():
            out.setdefault(r["trace_id"], []).append(ScoreRecord(**dict(r)))
        return out
