"""Judge-output robustness check over a labelled corpus of raw judge replies.

    python -m promptpulse.judge.parse_eval --out results/judge_parse_eval.json

Each case is a raw reply text for one metric, labelled with the expected outcome:
`score` (parsed, with the expected 0-1 score), `no_score` (valid but nothing to score) or
`reject` (must become a parse error, never a score). Every case runs through the real `Judge`
scoring path with a scripted LLM that returns the text, with no parse retry.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections import Counter
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from promptpulse.judge.judge import Judge, JudgeInput, JudgeScore
from promptpulse.judge.llm import ChatResult
from promptpulse.models import Usage


@dataclass
class Case:
    id: str
    metric: str
    text: str
    expect: str  # "score" | "no_score" | "reject"
    score: float | None


class _FixedReply:
    model = "scripted"

    def __init__(self, text: str) -> None:
        self.text = text

    async def complete(self, messages: list[dict[str, str]], json_mode: bool) -> ChatResult:
        return ChatResult(self.text, Usage(), self.model)


def load_cases(path: str | None = None) -> list[Case]:
    raw = (
        Path(path).read_text()
        if path
        else resources.files("promptpulse").joinpath("data/judge_outputs.jsonl").read_text()
    )
    return [Case(**json.loads(line)) for line in raw.splitlines() if line.strip()]


async def run_case(case: Case) -> JudgeScore:
    """Score through `Judge.score`, which turns parse and LLM errors into error rows."""
    judge = Judge(_FixedReply(case.text), parse_attempts=1)
    results = await judge.score(JudgeInput("question", "answer", ["context"], "reference"))
    return next(r for r in results if r.metric == case.metric)


def outcome_ok(case: Case, result: JudgeScore) -> bool:
    if case.expect == "reject":
        return result.score is None and bool(result.error)
    if case.expect == "no_score":
        return result.score is None and result.error is None
    return (
        result.score is not None
        and case.score is not None
        and math.isclose(result.score, case.score, abs_tol=1e-6)
    )


async def evaluate(cases: list[Case]) -> dict[str, Any]:
    rows = []
    for case in cases:
        result = await run_case(case)
        rows.append({"id": case.id, "expect": case.expect, "ok": outcome_ok(case, result),
                     "score": result.score, "error": result.error})  # fmt: skip
    by_expect: Counter[str] = Counter(c.expect for c in cases)
    ok_by_expect: Counter[str] = Counter(r["expect"] for r in rows if r["ok"])
    wrong_scores = sum(1 for r in rows if r["expect"] == "reject" and r["score"] is not None)
    return {
        "cases": len(cases),
        "correct": sum(r["ok"] for r in rows),
        "by_expected_outcome": {k: f"{ok_by_expect[k]}/{n}" for k, n in sorted(by_expect.items())},
        "malformed_replies_scored_anyway": wrong_scores,
        "failures": [r for r in rows if not r["ok"]],
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Judge output parsing robustness")
    p.add_argument("--cases", help="JSONL corpus (default: bundled data/judge_outputs.jsonl)")
    p.add_argument("--out")
    args = p.parse_args(argv)
    report = asyncio.run(evaluate(load_cases(args.cases)))
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
