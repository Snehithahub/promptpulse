"""Batch-evaluation helpers that do not need Ragas or an LLM: dataset loading, metric argument
selection, summaries and writing scores back to the trace store."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptpulse import eval_ragas
from promptpulse.tracestore import TraceRecord, TraceStore

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "ragas_sample.jsonl"


def test_sample_dataset_loads() -> None:
    samples = eval_ragas.load_jsonl(SAMPLE)
    assert len(samples) == 5
    assert all(s.user_input and s.response and s.retrieved_contexts for s in samples)


def test_rows_without_required_fields_are_rejected(tmp_path) -> None:
    f = tmp_path / "bad.jsonl"
    f.write_text('{"user_input": "q"}\n')
    with pytest.raises(ValueError, match="line 1"):
        eval_ragas.load_jsonl(f)


class _Metric:
    def __init__(self, value: float | None = None, fail: bool = False) -> None:
        self.value, self.fail, self.calls = value, fail, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("judge exploded")
        return type("R", (), {"value": self.value})()


async def test_metric_arguments_and_skips() -> None:
    faith, recall, rel = _Metric(0.5), _Metric(1.0), _Metric(float("nan"))
    metrics = {"faithfulness": faith, "context_recall": recall, "answer_relevancy": rel}
    with_all = eval_ragas.Sample("q", "a", ["c"], "ref", "tr1")
    no_ref = eval_ragas.Sample("q", "a", ["c"], None)
    r1, r2 = await eval_ragas.evaluate_samples([with_all, no_ref], metrics)
    assert r1.scores == {"faithfulness": 0.5, "context_recall": 1.0, "answer_relevancy": None}
    assert "context_recall" not in r2.scores  # no reference -> metric not applicable
    assert recall.calls[0] == {"user_input": "q", "retrieved_contexts": ["c"], "reference": "ref"}
    assert faith.calls[0]["response"] == "a"


async def test_errors_are_captured_and_summarised(tmp_path) -> None:
    metrics = {"faithfulness": _Metric(fail=True), "answer_relevancy": _Metric(0.8)}
    results = await eval_ragas.evaluate_samples(
        [eval_ragas.Sample("q", "a", ["c"], None, "tr1")], metrics
    )
    summary = eval_ragas.summarise(results)
    assert summary["faithfulness"] == {"mean": None, "n": 0, "errors": 1}
    assert summary["answer_relevancy"]["mean"] == 0.8

    store = TraceStore(str(tmp_path / "t.db"))
    await store.open()
    await store.insert_trace(TraceRecord("tr1", "t", "m", "chat", False, 200, "miss", 1.0))
    assert await eval_ragas.store_results(store, results, "judge-m") == 2
    rows = (await store.scores_for(["tr1"]))["tr1"]
    await store.close()
    assert {r.scorer for r in rows} == {"ragas"}
    assert next(r for r in rows if r.metric == "faithfulness").error.startswith("RuntimeError")
