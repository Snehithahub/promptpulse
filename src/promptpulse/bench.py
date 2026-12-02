"""Cache benchmark: replay a workload of repeated and paraphrased queries with the cache off,
then on, and report latency percentiles, tokens, cost and hit rate.

    python -m promptpulse.bench --base-url http://localhost:8510/v1 --api-key pp-demo-key \\
        --model llama-3.1-8b-instant --label live-groq

Latency is measured by the client (wall clock per request). The "cache off" pass sends
`x-promptpulse-cache: bypass`; before the "cache on" pass the tenant's cache is flushed, so the
run starts cold. Cache precision is checked by mapping every hit back (via the
`x-promptpulse-cache-source` header) to the intent of the request that populated the entry.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import httpx

from promptpulse.pricing import PriceTable

DEFAULT_SYSTEM = (
    "You are a concise support assistant for a payments platform. Answer the merchant's "
    "question in 3-5 sentences."
)


@dataclass
class Query:
    intent: str
    text: str


@dataclass
class Sample:
    intent: str
    latency_s: float
    status: int
    cache: str
    kind: str | None
    prompt_tokens: int
    completion_tokens: int
    trace_id: str | None
    source_trace_id: str | None


@dataclass
class PassReport:
    name: str
    requests: int
    errors: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    wall_s: float
    throughput_rps: float
    prompt_tokens: int
    completion_tokens: int
    est_cost_usd: float | None
    hit_rate: float
    exact_hits: int
    semantic_hits: int
    hit_latency_p50_ms: float | None = None
    miss_latency_p50_ms: float | None = None
    wrong_intent_hits: int = 0
    unverified_hits: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0-100), same definition as numpy's default."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def load_intents(path: str | None = None) -> list[dict[str, Any]]:
    raw = (
        Path(path).read_text()
        if path
        else resources.files("promptpulse").joinpath("data/workload.jsonl").read_text()
    )
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def build_workload(
    intents: list[dict[str, Any]], n: int, seed: int = 7, zipf_s: float = 1.0
) -> list[Query]:
    """Draw `n` queries: intents follow a Zipf popularity curve (a few questions dominate, as
    in real support traffic); the phrasing within an intent is uniform over its paraphrases."""
    rng = random.Random(seed)
    order = intents[:]
    rng.shuffle(order)  # which intents are popular is random but fixed by the seed
    weights = [1 / (rank**zipf_s) for rank in range(1, len(order) + 1)]
    picks = rng.choices(order, weights=weights, k=n)
    return [Query(p["intent"], rng.choice(p["queries"])) for p in picks]


async def _one(
    client: httpx.AsyncClient,
    q: Query,
    model: str,
    system: str,
    bypass: bool,
    max_tokens: int,
) -> Sample:
    headers = {"x-promptpulse-cache": "bypass"} if bypass else {}
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": q.text}],
    }
    started = time.perf_counter()
    try:
        resp = await client.post("/chat/completions", json=body, headers=headers)
        status = resp.status_code
    except httpx.HTTPError:
        return Sample(q.intent, time.perf_counter() - started, 599, "error", None, 0, 0, None, None)
    latency = time.perf_counter() - started
    usage = (resp.json().get("usage") or {}) if status == 200 else {}
    return Sample(
        intent=q.intent,
        latency_s=latency,
        status=status,
        cache=resp.headers.get("x-promptpulse-cache", "unknown"),
        kind=resp.headers.get("x-promptpulse-cache-kind"),
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        trace_id=resp.headers.get("x-promptpulse-trace-id"),
        source_trace_id=resp.headers.get("x-promptpulse-cache-source"),
    )


async def run_pass(
    client: httpx.AsyncClient,
    workload: list[Query],
    name: str,
    model: str,
    system: str,
    bypass: bool,
    concurrency: int,
    max_tokens: int,
    rps: float | None,
    prices: PriceTable,
) -> tuple[PassReport, list[Sample]]:
    sem = asyncio.Semaphore(concurrency)
    samples: list[Sample | None] = [None] * len(workload)
    interval = 1 / rps if rps else 0.0
    started = time.perf_counter()

    async def worker(i: int, q: Query) -> None:
        if interval:
            await asyncio.sleep(max(0.0, started + i * interval - time.perf_counter()))
        async with sem:
            samples[i] = await _one(client, q, model, system, bypass, max_tokens)

    # Requests are issued in workload order (bounded concurrency), so a cache entry written by
    # one request is visible to later ones, as in production.
    await asyncio.gather(*(worker(i, q) for i, q in enumerate(workload)))
    wall = time.perf_counter() - started
    done = [s for s in samples if s is not None]
    ok = [s for s in done if s.status == 200]
    lat = [s.latency_s * 1000 for s in ok]
    hits = [s for s in ok if s.cache == "hit"]
    misses = [s for s in ok if s.cache != "hit"]
    intent_of = {s.trace_id: s.intent for s in ok if s.trace_id}
    wrong = sum(
        1
        for s in hits
        if s.source_trace_id in intent_of and intent_of[s.source_trace_id] != s.intent
    )
    unverified = sum(1 for s in hits if s.source_trace_id not in intent_of)
    pt = sum(s.prompt_tokens for s in ok)
    ct = sum(s.completion_tokens for s in ok)
    report = PassReport(
        name=name,
        requests=len(done),
        errors=len(done) - len(ok),
        p50_ms=round(percentile(lat, 50), 1),
        p95_ms=round(percentile(lat, 95), 1),
        p99_ms=round(percentile(lat, 99), 1),
        mean_ms=round(statistics.fmean(lat), 1) if lat else float("nan"),
        wall_s=round(wall, 2),
        throughput_rps=round(len(ok) / wall, 2) if wall else 0.0,
        prompt_tokens=pt,
        completion_tokens=ct,
        est_cost_usd=prices.cost(model, pt, ct),
        hit_rate=round(len(hits) / len(ok), 4) if ok else 0.0,
        exact_hits=sum(1 for s in hits if s.kind == "exact"),
        semantic_hits=sum(1 for s in hits if s.kind == "semantic"),
        hit_latency_p50_ms=round(percentile([s.latency_s * 1000 for s in hits], 50), 1)
        if hits
        else None,
        miss_latency_p50_ms=(
            round(percentile([s.latency_s * 1000 for s in misses], 50), 1) if misses else None
        ),
        wrong_intent_hits=wrong,
        unverified_hits=unverified,
    )
    return report, done


def _pct_change(before: float, after: float) -> float | None:
    return round((before - after) / before * 100, 1) if before else None


def render_markdown(meta: dict[str, Any], off: PassReport | None, on: PassReport | None) -> str:
    def cost(r: PassReport) -> str:
        return f"{r.est_cost_usd:.6f}" if r.est_cost_usd is not None else "n/a"

    def hits(r: PassReport) -> str:
        return f"{r.hit_rate:.1%} (exact {r.exact_hits}, semantic {r.semantic_hits})"

    def split(r: PassReport) -> str:
        return f"{r.hit_latency_p50_ms} / {r.miss_latency_p50_ms}"

    rows = [
        ("Requests (errors)", lambda r: f"{r.requests} ({r.errors})"),
        ("P50 latency (ms)", lambda r: f"{r.p50_ms}"),
        ("P95 latency (ms)", lambda r: f"{r.p95_ms}"),
        ("P99 latency (ms)", lambda r: f"{r.p99_ms}"),
        ("Mean latency (ms)", lambda r: f"{r.mean_ms}"),
        ("P50 latency hits / misses (ms)", split),
        ("Throughput (req/s)", lambda r: f"{r.throughput_rps}"),
        ("Prompt + completion tokens", lambda r: f"{r.prompt_tokens} + {r.completion_tokens}"),
        ("Estimated cost (USD)", cost),
        ("Cache hit rate", hits),
        ("Hits served for a different intent", lambda r: f"{r.wrong_intent_hits}"),
    ]
    passes = [p for p in (off, on) if p is not None]
    lines = [
        f"### Benchmark: {meta['label']}",
        "",
        f"- Model: `{meta['model']}` via `{meta['base_url']}`",
        f"- Workload: {meta['requests']} requests drawn from {meta['intents']} intents "
        f"({meta['unique_queries']} unique phrasings), Zipf s={meta['zipf_s']}, "
        f"seed={meta['seed']}, concurrency={meta['concurrency']}",
        f"- Date: {meta['date']}",
        "",
        "| Metric | " + " | ".join(p.name for p in passes) + " |",
        "|---|" + "---|" * len(passes),
    ]
    lines += [f"| {label} | " + " | ".join(fn(p) for p in passes) + " |" for label, fn in rows]
    if off and on:
        tokens_off = off.prompt_tokens + off.completion_tokens
        tokens_on = on.prompt_tokens + on.completion_tokens
        lines += [
            "",
            f"- P50 latency change: {_pct_change(off.p50_ms, on.p50_ms)}% lower with cache",
            f"- P95 latency change: {_pct_change(off.p95_ms, on.p95_ms)}% lower with cache",
            f"- Upstream tokens change: {_pct_change(tokens_off, tokens_on)}% fewer",
        ]
    return "\n".join(lines) + "\n"


async def _run_passes(
    client: httpx.AsyncClient, workload: list[Query], args: argparse.Namespace, prices: PriceTable
) -> tuple[PassReport | None, PassReport | None]:
    common = dict(
        model=args.model, system=args.system, concurrency=args.concurrency,
        max_tokens=args.max_tokens, rps=args.rps, prices=prices,
    )  # fmt: skip
    off = on = None
    if args.mode in ("both", "off"):
        off, _ = await run_pass(client, workload, "cache off", bypass=True, **common)
    if args.mode in ("both", "on"):
        flushed = await client.delete("/cache")
        flushed.raise_for_status()
        on, _ = await run_pass(client, workload, "cache on", bypass=False, **common)
    return off, on


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    intents = load_intents(args.workload)
    workload = build_workload(intents, args.requests, args.seed, args.zipf_s)
    prices = PriceTable.from_file(os.environ.get("PROMPTPULSE_PRICING_FILE"))
    if args.in_process:
        from promptpulse.inprocess import build_embedder, in_process_stack, make_settings
        from promptpulse.mock_upstream import MockConfig

        settings = make_settings(
            PROMPTPULSE_EMBEDDER=args.embedder,
            PROMPTPULSE_CACHE_SIMILARITY_THRESHOLD=args.threshold,
        )
        mock = MockConfig(latency_scale=args.mock_latency_scale, seed=args.seed)
        async with in_process_stack(
            settings, mock, embedder=build_embedder(args.embedder, settings.embedding_model)
        ) as stack:
            off, on = await _run_passes(stack.client, workload, args, prices)
        base_url = f"in-process (embedder={args.embedder}, threshold={args.threshold})"
    else:
        headers = {"authorization": f"Bearer {args.api_key}"} if args.api_key else {}
        timeout = httpx.Timeout(120.0, connect=10.0)
        limits = httpx.Limits(max_connections=args.concurrency * 2)
        async with httpx.AsyncClient(
            base_url=args.base_url.rstrip("/"), headers=headers, timeout=timeout, limits=limits
        ) as client:
            off, on = await _run_passes(client, workload, args, prices)
        base_url = args.base_url
    meta = {
        "label": args.label,
        "model": args.model,
        "base_url": base_url,
        "requests": args.requests,
        "intents": len(intents),
        "unique_queries": len({q.text for q in workload}),
        "zipf_s": args.zipf_s,
        "seed": args.seed,
        "concurrency": args.concurrency,
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    result = {
        "meta": meta,
        "cache_off": asdict(off) if off else None,
        "cache_on": asdict(on) if on else None,
        "markdown": render_markdown(meta, off, on),
    }
    if off and on:
        result["p95_reduction_pct"] = _pct_change(off.p95_ms, on.p95_ms)
        result["p50_reduction_pct"] = _pct_change(off.p50_ms, on.p50_ms)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="PromptPulse semantic cache benchmark")
    p.add_argument(
        "--base-url", default=os.environ.get("PROMPTPULSE_BENCH_URL", "http://localhost:8510/v1")
    )
    p.add_argument("--api-key", default=os.environ.get("PROMPTPULSE_BENCH_KEY"))
    p.add_argument("--model", default=os.environ.get("LLM_MODEL", "mock-llm"))
    p.add_argument("--label", default="run")
    p.add_argument("--workload", help="JSONL of {intent, queries[]} (default: bundled workload)")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--rps", type=float, help="cap request rate (for rate-limited free tiers)")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--zipf-s", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--mode", choices=["both", "off", "on"], default="both")
    p.add_argument("--out", help="write JSON (and .md next to it)")
    p.add_argument(
        "--in-process",
        action="store_true",
        help="run PromptPulse and the MOCK upstream in this process (memory cache, no Redis)",
    )
    p.add_argument("--embedder", choices=["hash", "fastembed"], default="hash")
    p.add_argument("--threshold", type=float, default=0.90, help="semantic similarity threshold")
    p.add_argument(
        "--mock-latency-scale", type=float, default=1.0, help="scale the mock's simulated latency"
    )
    args = p.parse_args(argv)
    result = asyncio.run(main_async(args))
    print(result["markdown"])
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        out.with_suffix(".md").write_text(result["markdown"])


if __name__ == "__main__":
    main()
