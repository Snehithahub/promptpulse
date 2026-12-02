"""Trace store, background queue, the replay benchmark, the MOCK upstream, overhead tool and
structured logging."""

from __future__ import annotations

import argparse
import json
import logging

import pytest
from tests.conftest import metric

from promptpulse import bench, overhead
from promptpulse.background import BackgroundProcessor, WorkItem
from promptpulse.judge.parsing import RelevanceOutput, parse_output
from promptpulse.logging_setup import JsonFormatter
from promptpulse.mock_upstream import MockConfig, MockLLM
from promptpulse.telemetry import Telemetry
from promptpulse.tracestore import ScoreRecord, TraceRecord, TraceStore


def record(i: int, tenant: str = "t", **kw) -> TraceRecord:
    return TraceRecord(
        id=f"tr{i}",
        tenant=tenant,
        model="m",
        endpoint="chat",
        stream=False,
        status_code=200,
        cache="miss",
        latency_ms=1.0,
        created_at=f"2026-01-01T00:00:{i:02d}",
        **kw,
    )


@pytest.fixture
async def store():
    s = TraceStore(":memory:")
    await s.open()
    yield s
    await s.close()


# ---------- trace store ----------


async def test_trace_roundtrip_and_ordering(store: TraceStore) -> None:
    req = {"messages": [{"role": "user", "content": [{"type": "text", "text": "q?"}]}]}
    await store.insert_trace(record(1, request=req, contexts=["c"], cost_usd=0.01))
    await store.insert_trace(record(2, tenant="u"))
    got = await store.get_trace("tr1", "t")
    assert got is not None and got.request == req and got.contexts == ["c"]
    assert got.question == "q?"
    assert await store.get_trace("tr1", "u") is None  # tenant scoped
    assert [t.id for t in await store.list_traces(None)] == ["tr2", "tr1"]
    assert [t.id for t in await store.list_traces(None, with_contexts=True)] == []


async def test_scores_grouped_by_trace(store: TraceStore) -> None:
    await store.insert_trace(record(1))
    await store.insert_scores(
        [
            ScoreRecord("tr1", "faithfulness", 0.5, "judge"),
            ScoreRecord("tr1", "faithfulness", None, "ragas", error="x"),
        ]
    )
    scores = await store.scores_for(["tr1", "missing"])
    assert [s.scorer for s in scores["tr1"]] == ["judge", "ragas"]
    assert await store.scores_for([]) == {}


async def test_store_must_be_open() -> None:
    with pytest.raises(RuntimeError):
        await TraceStore(":memory:").insert_trace(record(1))


# ---------- background queue ----------


async def test_full_queue_drops_and_counts(store: TraceStore) -> None:
    t = Telemetry()
    bg = BackgroundProcessor(store, None, t, queue_size=10)
    accepted = [bg.submit(WorkItem(record(i), judge=False)) for i in range(12)]
    assert accepted.count(False) == 2
    assert metric(t.prometheus_text().decode(), "promptpulse_queue_dropped_total") == 2
    await bg.start()
    await bg.drain()
    await bg.stop()
    assert len(await store.list_traces(None)) == 10


async def test_worker_survives_a_failing_item(store: TraceStore) -> None:
    t = Telemetry()
    bg = BackgroundProcessor(store, None, t)
    await bg.start()
    bad = record(1)
    bad.request = {"x": object()}  # not JSON serialisable
    bg.submit(WorkItem(bad, judge=False))
    bg.submit(WorkItem(record(2), judge=False))
    await bg.drain()
    await bg.stop()
    assert [x.id for x in await store.list_traces(None)] == ["tr2"]
    assert metric(t.prometheus_text().decode(), "promptpulse_errors_total", type="background") == 1


# ---------- benchmark ----------


def test_percentile_matches_numpy_linear() -> None:
    import numpy as np

    values = [5.0, 1.0, 9.0, 3.0, 7.0, 2.0]
    for q in (0, 50, 95, 99, 100):
        assert bench.percentile(values, q) == pytest.approx(float(np.percentile(values, q)))
    assert bench.percentile([], 50) != bench.percentile([], 50)  # nan


def test_workload_is_deterministic_and_skewed() -> None:
    intents = bench.load_intents()
    assert len(intents) == 30
    a = bench.build_workload(intents, 300, seed=3)
    b = bench.build_workload(intents, 300, seed=3)
    assert a == b
    counts: dict[str, int] = {}
    for q in a:
        counts[q.intent] = counts.get(q.intent, 0) + 1
    top = max(counts.values())
    assert top > 300 / 30 * 3  # Zipf: the top intent is far above uniform


def _args(**kw) -> argparse.Namespace:
    defaults = dict(
        workload=None,
        requests=40,
        seed=7,
        zipf_s=1.0,
        in_process=True,
        embedder="hash",
        threshold=0.9,
        mock_latency_scale=0.0,
        model="mock-llm",
        system=bench.DEFAULT_SYSTEM,
        concurrency=1,
        max_tokens=64,
        rps=None,
        mode="both",
        label="test",
        base_url="",
        api_key=None,
    )
    return argparse.Namespace(**(defaults | kw))


async def test_in_process_benchmark_end_to_end() -> None:
    result = await bench.main_async(_args())
    off, on = result["cache_off"], result["cache_on"]
    assert off["hit_rate"] == 0.0 and off["errors"] == 0
    # sequential replay: every repeat of an exact phrasing must hit
    workload = bench.build_workload(bench.load_intents(), 40, 7)
    repeats = len(workload) - len({q.text for q in workload})
    assert on["exact_hits"] == repeats
    assert on["wrong_intent_hits"] == 0 and on["unverified_hits"] == 0
    assert (
        on["prompt_tokens"] + on["completion_tokens"]
        < off["prompt_tokens"] + off["completion_tokens"]
    )
    assert "| Cache hit rate |" in result["markdown"]


async def test_overhead_tool_runs() -> None:
    result = await overhead.measure(requests=5, warmup=1)
    assert set(result["modes"]) == set(overhead.MODES)
    assert all(m["p50_ms"] > 0 for m in result["modes"].values())


# ---------- mock upstream ----------


def test_mock_answers_are_deterministic_and_judge_json_parses() -> None:
    llm = MockLLM(MockConfig(seed=1, judge_malformed_rate=0.0))
    assert llm.answer("q1") == llm.answer("q1")
    assert llm.answer("q1") != llm.answer("q2")
    out = llm.judge("PromptPulse-Judge\nMetric: answer_relevance.", "QUESTION: x")
    assert 3 <= parse_output(out, RelevanceOutput).rating <= 5


def test_mock_latency_scale_zero() -> None:
    assert MockLLM(MockConfig(latency_scale=0.0, seed=1)).ttft() == 0.0


# ---------- logging ----------


def test_json_log_lines_carry_extra_fields() -> None:
    rec = logging.LogRecord(
        "promptpulse.proxy", logging.INFO, __file__, 1, "chat completion", None, None
    )
    rec.tenant = "acme"
    rec.latency_ms = 12.5
    line = json.loads(JsonFormatter().format(rec))
    assert line["msg"] == "chat completion" and line["level"] == "info"
    assert line["tenant"] == "acme" and line["latency_ms"] == 12.5
