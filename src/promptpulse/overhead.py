"""Per-call overhead of the proxy, measured in-process against a zero-latency MOCK upstream.

    python -m promptpulse.overhead --requests 1000 --out results/overhead.json

Each mode sends sequential requests and records client-side wall time per call:
  direct          straight to the mock upstream (the baseline)
  proxy_no_trace  through PromptPulse with the cache bypassed and a no-op tracer
  proxy           through PromptPulse with the cache bypassed (spans, metrics, trace row)
  proxy_miss      cache on, every query new: exact lookup, embed, vector search, store
  proxy_hit       cache on, the same query repeated: served from the cache

Overhead is reported as the difference of medians against `direct`. Both apps run on one
event loop over httpx.ASGITransport, so socket and serialisation costs of a real deployment
are not included.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from opentelemetry.trace import NoOpTracer

from promptpulse.bench import percentile
from promptpulse.inprocess import in_process_stack, make_settings
from promptpulse.mock_upstream import MockConfig
from promptpulse.telemetry import Telemetry

MODES = ("direct", "proxy_no_trace", "proxy", "proxy_miss", "proxy_hit")


def _body(text: str) -> dict[str, Any]:
    return {
        "model": "mock-llm",
        "temperature": 0,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": text}],
    }


async def _time_calls(
    client: httpx.AsyncClient, n: int, make_text: Callable[[int], str], headers: dict[str, str]
) -> list[float]:
    out = []
    for i in range(n):
        started = time.perf_counter()
        resp = await client.post("/chat/completions", json=_body(make_text(i)), headers=headers)
        out.append((time.perf_counter() - started) * 1000)
        resp.raise_for_status()
    return out


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(percentile(values, 50), 3),
        "p95_ms": round(percentile(values, 95), 3),
        "p99_ms": round(percentile(values, 99), 3),
        "mean_ms": round(sum(values) / len(values), 3),
    }


async def measure(requests: int, warmup: int) -> dict[str, Any]:
    mock = MockConfig(latency_scale=0.0, seed=1, min_tokens=40, max_tokens=41)
    bypass = {"x-promptpulse-cache": "bypass"}
    results: dict[str, dict[str, float]] = {}

    for mode in MODES:
        telemetry = Telemetry()
        if mode == "proxy_no_trace":
            telemetry.tracer = NoOpTracer()  # type: ignore[assignment]
        async with in_process_stack(make_settings(), mock, telemetry=telemetry) as stack:
            client = stack.direct if mode == "direct" else stack.client
            headers = bypass if mode in ("direct", "proxy", "proxy_no_trace") else {}
            if mode == "proxy_hit":
                text: Callable[[int], str] = lambda _: "How long does a refund take?"  # noqa: E731
            else:
                text = lambda i: f"How long does refund number {i} take?"  # noqa: E731
            await _time_calls(client, warmup, lambda i: f"warmup {i}", headers)
            if mode == "proxy_hit":
                await client.post("/chat/completions", json=_body(text(0)))
            results[mode] = _stats(await _time_calls(client, requests, text, headers))
            await stack.app.state.background.drain()

    base = results["direct"]["p50_ms"]
    return {
        "requests_per_mode": requests,
        "warmup_per_mode": warmup,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "modes": results,
        "p50_overhead_vs_direct_ms": {
            m: round(results[m]["p50_ms"] - base, 3) for m in MODES if m != "direct"
        },
        "tracing_p50_ms": round(
            results["proxy"]["p50_ms"] - results["proxy_no_trace"]["p50_ms"], 3
        ),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="PromptPulse per-call overhead (in-process)")
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--out")
    args = p.parse_args(argv)
    result = asyncio.run(measure(args.requests, args.warmup))
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
