"""Off-hot-path work: persisting traces and scoring sampled ones with the judge."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass

from opentelemetry import trace
from opentelemetry.context import Context

from promptpulse.judge.judge import Judge, JudgeInput
from promptpulse.telemetry import Telemetry
from promptpulse.tracestore import ScoreRecord, TraceRecord, TraceStore

log = logging.getLogger(__name__)


@dataclass
class WorkItem:
    trace: TraceRecord
    judge: bool
    parent: Context | None = None


class BackgroundProcessor:
    def __init__(
        self,
        store: TraceStore,
        judge: Judge | None,
        telemetry: Telemetry,
        queue_size: int = 2000,
        concurrency: int = 2,
    ) -> None:
        self.store = store
        self.judge = judge
        self._telemetry = telemetry
        self._queue: asyncio.Queue[WorkItem] = asyncio.Queue(maxsize=queue_size)
        self._concurrency = concurrency
        self._tasks: list[asyncio.Task[None]] = []

    def submit(self, item: WorkItem) -> bool:
        try:
            self._queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            self._telemetry.dropped.add(1, {"queue": "background"})
            log.warning("background queue full, dropping trace", extra={"trace": item.trace.id})
            return False

    async def start(self) -> None:
        self._tasks = [asyncio.create_task(self._run()) for _ in range(self._concurrency)]

    async def drain(self) -> None:
        await self._queue.join()

    async def stop(self, timeout_s: float = 10.0) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._queue.join(), timeout_s)
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _run(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                await self.process(item)
            except Exception:
                log.exception("background processing failed", extra={"trace": item.trace.id})
                self._telemetry.errors.add(1, {"type": "background"})
            finally:
                self._queue.task_done()

    async def process(self, item: WorkItem) -> None:
        await self.store.insert_trace(item.trace)
        if item.judge and self.judge is not None:
            await self.score(item.trace, item.parent)

    async def score(self, t: TraceRecord, parent: Context | None = None) -> list[ScoreRecord]:
        assert self.judge is not None
        tracer = self._telemetry.tracer
        with tracer.start_as_current_span("promptpulse.judge", context=parent) as span:
            span.set_attribute("promptpulse.trace_id", t.id)
            span.set_attribute("promptpulse.judge.model", self.judge.model)
            results = await self.judge.score(
                JudgeInput(t.question, t.response_text or "", t.contexts, t.reference)
            )
            records = []
            for r in results:
                outcome = "ok" if r.score is not None else ("error" if r.error else "skipped")
                if r.error and r.error.startswith("parse_error"):
                    outcome = "parse_error"
                self._telemetry.judge_evaluations.add(1, {"metric": r.metric, "outcome": outcome})
                if r.score is not None:
                    span.set_attribute(f"promptpulse.score.{r.metric}", r.score)
                    self._telemetry.quality_score.record(
                        r.score,
                        {
                            "metric": r.metric,
                            "tenant": t.tenant,
                            "model": t.model,
                            "cache": t.cache,
                        },
                    )
                if r.error:
                    span.set_status(trace.Status(trace.StatusCode.ERROR, r.error[:200]))
                records.append(
                    ScoreRecord(
                        trace_id=t.id,
                        metric=r.metric,
                        score=r.score,
                        scorer="judge",
                        reason=r.reason,
                        judge_model=self.judge.model,
                        error=r.error,
                    )
                )
        if records:
            await self.store.insert_scores(records)
        return records
