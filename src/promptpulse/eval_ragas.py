"""Batch evaluation with Ragas over stored traces or a JSONL dataset.

    python -m promptpulse.eval_ragas --source db --limit 50 --write-db
    python -m promptpulse.eval_ragas --source jsonl --path data/eval_sample.jsonl

JSONL rows: {"user_input": str, "response": str, "retrieved_contexts": [str], "reference": str?}

Metrics (Ragas collections API): Faithfulness and ContextRecall (LLM), AnswerRelevancy (LLM +
embeddings; embeddings come from local fastembed so they cost nothing). The judge LLM is taken
from PROMPTPULSE_JUDGE_* or LLM_* settings.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from promptpulse.config import get_settings
from promptpulse.tracestore import ScoreRecord, TraceStore

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_recall")


@dataclass
class Sample:
    user_input: str
    response: str
    retrieved_contexts: list[str] = field(default_factory=list)
    reference: str | None = None
    trace_id: str | None = None


@dataclass
class SampleResult:
    sample: Sample
    scores: dict[str, float | None]
    errors: dict[str, str] = field(default_factory=dict)


def load_jsonl(path: str | Path) -> list[Sample]:
    samples = []
    for i, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("user_input") or not row.get("response"):
            raise ValueError(f"line {i}: user_input and response are required")
        samples.append(
            Sample(
                user_input=row["user_input"],
                response=row["response"],
                retrieved_contexts=list(row.get("retrieved_contexts") or []),
                reference=row.get("reference"),
                trace_id=row.get("trace_id"),
            )
        )
    return samples


async def load_db(store: TraceStore, limit: int, tenant: str | None) -> list[Sample]:
    traces = await store.list_traces(tenant, limit=limit, with_contexts=True)
    return [
        Sample(t.question, t.response_text or "", t.contexts or [], t.reference, t.id)
        for t in traces
        if t.status_code < 400 and t.question and t.response_text
    ]


def fastembed_ragas_embeddings(model_name: str) -> Any:
    """Ragas embedding adapter over the same local fastembed model the cache uses."""
    from ragas.embeddings.base import BaseRagasEmbedding

    from promptpulse.cache.embedder import FastEmbedEmbedder

    class FastEmbedRagasEmbeddings(BaseRagasEmbedding):
        def __init__(self) -> None:
            super().__init__()
            self._inner = FastEmbedEmbedder(model_name)

        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            if self._inner.dim == 0:
                self._inner._load()
            return self._inner._embed_sync(text).tolist()

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return (await self._inner.embed(text)).tolist()

    return FastEmbedRagasEmbeddings()


def build_metrics(
    llm: Any, embeddings: Any, names: tuple[str, ...] = RAGAS_METRICS
) -> dict[str, Any]:
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    factories = {
        "faithfulness": lambda: Faithfulness(llm=llm),
        "answer_relevancy": lambda: AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_recall": lambda: ContextRecall(llm=llm),
    }
    return {name: factories[name]() for name in names}


def default_llm() -> Any:
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    settings = get_settings()
    base_url, api_key, model = settings.judge_settings
    if not (base_url and model):
        raise SystemExit("configure LLM_* or PROMPTPULSE_JUDGE_* to run Ragas")
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key.get_secret_value() if api_key else "not-needed",
        max_retries=3,
    )
    return llm_factory(model, provider="openai", client=client)


async def _score_one(metrics: dict[str, Any], s: Sample) -> SampleResult:
    result = SampleResult(s, {})
    for name, metric in metrics.items():
        kwargs: dict[str, Any] = {"user_input": s.user_input, "response": s.response}
        if name in ("faithfulness", "context_recall"):
            if not s.retrieved_contexts or (name == "context_recall" and not s.reference):
                continue
            kwargs["retrieved_contexts"] = s.retrieved_contexts
        if name == "context_recall":
            kwargs = {k: v for k, v in kwargs.items() if k != "response"} | {
                "reference": s.reference
            }
        try:
            value = (await metric.ascore(**kwargs)).value
            result.scores[name] = None if value is None or math.isnan(value) else float(value)
        except Exception as exc:
            result.scores[name] = None
            result.errors[name] = f"{type(exc).__name__}: {exc}"[:300]
    return result


async def evaluate_samples(
    samples: list[Sample], metrics: dict[str, Any], concurrency: int = 4
) -> list[SampleResult]:
    sem = asyncio.Semaphore(concurrency)

    async def run(s: Sample) -> SampleResult:
        async with sem:
            return await _score_one(metrics, s)

    return await asyncio.gather(*(run(s) for s in samples))


def summarise(results: list[SampleResult]) -> dict[str, dict[str, float | int | None]]:
    summary: dict[str, dict[str, float | int | None]] = {}
    names = sorted({n for r in results for n in r.scores})
    for name in names:
        values = [r.scores[name] for r in results if r.scores.get(name) is not None]
        summary[name] = {
            "mean": round(statistics.fmean(values), 4) if values else None,
            "n": len(values),
            "errors": sum(1 for r in results if name in r.errors),
        }
    return summary


async def store_results(store: TraceStore, results: list[SampleResult], model: str | None) -> int:
    records = [
        ScoreRecord(r.sample.trace_id, name, score, "ragas", None, model, r.errors.get(name))
        for r in results
        if r.sample.trace_id
        for name, score in r.scores.items()
    ]
    if records:
        await store.insert_scores(records)
    return len(records)


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    store = TraceStore(args.db or settings.db_path)
    await store.open()
    try:
        if args.source == "jsonl":
            samples = load_jsonl(args.path)[: args.limit]
        else:
            samples = await load_db(store, args.limit, args.tenant)
        if not samples:
            raise SystemExit("no samples to evaluate (DB traces need contexts and stored content)")
        llm = default_llm()
        embeddings = fastembed_ragas_embeddings(settings.embedding_model)
        metrics = build_metrics(llm, embeddings, tuple(args.metrics.split(",")))
        results = await evaluate_samples(samples, metrics, args.concurrency)
        written = (
            await store_results(store, results, settings.judge_settings[2]) if args.write_db else 0
        )
    finally:
        await store.close()
    report = {
        "source": args.source,
        "judge_model": settings.judge_settings[2],
        "judge_base_url": settings.judge_settings[0],
        "samples": len(results),
        "summary": summarise(results),
        "scores_written_to_db": written,
        "results": [asdict(r) for r in results],
    }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Ragas metrics over traces or a dataset")
    parser.add_argument("--source", choices=["db", "jsonl"], default="db")
    parser.add_argument("--path", help="JSONL dataset (with --source jsonl)")
    parser.add_argument("--db", help="SQLite path (defaults to PROMPTPULSE_DB_PATH)")
    parser.add_argument("--tenant")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--metrics", default=",".join(RAGAS_METRICS))
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--write-db", action="store_true", help="store scores as scorer='ragas'")
    parser.add_argument("--out", default="results/ragas_report.json")
    args = parser.parse_args(argv)
    if args.source == "jsonl" and not args.path:
        parser.error("--path is required with --source jsonl")
    report = asyncio.run(main_async(args))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
