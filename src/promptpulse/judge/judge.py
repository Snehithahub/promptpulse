"""LLM-as-a-Judge metrics: Faithfulness, Answer Relevance and Context Recall (all 0-1)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from promptpulse.judge import prompts
from promptpulse.judge.llm import ChatLLM, LLMError
from promptpulse.judge.parsing import (
    ContextRecallOutput,
    FaithfulnessOutput,
    JudgeParseError,
    RelevanceOutput,
    parse_output,
)
from promptpulse.models import Usage

log = logging.getLogger(__name__)

METRICS = ("faithfulness", "answer_relevance", "context_recall")


@dataclass
class JudgeScore:
    metric: str
    score: float | None
    reason: str | None = None
    error: str | None = None  # "parse_error: ..." or "llm_error: ..."


@dataclass
class JudgeInput:
    question: str
    answer: str
    contexts: list[str] | None = None
    reference: str | None = None


class Judge:
    def __init__(
        self,
        llm: ChatLLM,
        json_mode: bool = True,
        parse_attempts: int = 2,
        on_usage: Callable[[Usage], None] | None = None,
    ) -> None:
        self.llm = llm
        self.json_mode = json_mode
        self.parse_attempts = parse_attempts
        self.on_usage = on_usage

    @property
    def model(self) -> str:
        return self.llm.model

    def applicable(self, item: JudgeInput) -> list[str]:
        metrics = []
        if item.question and item.answer:
            metrics.append("answer_relevance")
            if item.contexts:
                metrics.append("faithfulness")
                if item.reference:
                    metrics.append("context_recall")
        return metrics

    async def _ask[T: BaseModel](self, system: str, user: str, schema: type[T]) -> T:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_error: JudgeParseError | None = None
        for _ in range(self.parse_attempts):
            result = await self.llm.complete(messages, json_mode=self.json_mode)
            if self.on_usage is not None:
                self.on_usage(result.usage)
            try:
                return parse_output(result.text, schema)
            except JudgeParseError as exc:
                last_error = exc
                messages += [
                    {"role": "assistant", "content": result.text[:4000]},
                    {"role": "user", "content": prompts.RETRY_SUFFIX},
                ]
        assert last_error is not None
        raise last_error

    async def faithfulness(self, item: JudgeInput) -> JudgeScore:
        out = await self._ask(
            prompts.FAITHFULNESS,
            prompts.faithfulness_user(item.question, item.contexts or [], item.answer),
            FaithfulnessOutput,
        )
        if not out.claims:
            return JudgeScore("faithfulness", None, "answer makes no factual claims")
        supported = sum(c.supported for c in out.claims)
        unsupported = [c.claim for c in out.claims if not c.supported][:3]
        reason = f"{supported}/{len(out.claims)} claims supported by context"
        if unsupported:
            reason += "; unsupported: " + " | ".join(unsupported)
        return JudgeScore("faithfulness", supported / len(out.claims), reason)

    async def answer_relevance(self, item: JudgeInput) -> JudgeScore:
        out = await self._ask(
            prompts.ANSWER_RELEVANCE,
            prompts.answer_relevance_user(item.question, item.answer),
            RelevanceOutput,
        )
        score = 0.0 if out.noncommittal else (out.rating - 1) / 4
        return JudgeScore("answer_relevance", score, out.reason)

    async def context_recall(self, item: JudgeInput) -> JudgeScore:
        out = await self._ask(
            prompts.CONTEXT_RECALL,
            prompts.context_recall_user(item.question, item.contexts or [], item.reference or ""),
            ContextRecallOutput,
        )
        if not out.statements:
            return JudgeScore("context_recall", None, "reference produced no statements")
        attributed = sum(s.attributed for s in out.statements)
        return JudgeScore(
            "context_recall",
            attributed / len(out.statements),
            f"{attributed}/{len(out.statements)} reference statements found in context",
        )

    async def score(self, item: JudgeInput) -> list[JudgeScore]:
        """Run every applicable metric. Failures become scores with `error` set, never raise."""
        scorers = {
            "faithfulness": self.faithfulness,
            "answer_relevance": self.answer_relevance,
            "context_recall": self.context_recall,
        }
        results = []
        for metric in self.applicable(item):
            try:
                results.append(await scorers[metric](item))
            except JudgeParseError as exc:
                log.warning("judge parse error", extra={"metric": metric, "error": str(exc)})
                results.append(JudgeScore(metric, None, error=f"parse_error: {exc}"))
            except (LLMError, KeyError, ValueError) as exc:
                log.warning("judge call failed", extra={"metric": metric, "error": str(exc)})
                results.append(JudgeScore(metric, None, error=f"llm_error: {exc}"))
        return results
