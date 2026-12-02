"""LLM-as-a-Judge: metric maths with a scripted judge, retries on bad output, failure handling,
tolerant parsing, the HTTP judge client, and judge scores landing on stored traces."""

from __future__ import annotations

import json

import httpx
import pytest
from tests.conftest import ScriptedLLM, chat_body, metric

from promptpulse.judge import prompts
from promptpulse.judge.judge import Judge, JudgeInput
from promptpulse.judge.llm import LLMError, OpenAICompatibleChat
from promptpulse.judge.parse_eval import evaluate, load_cases
from promptpulse.judge.parsing import (
    FaithfulnessOutput,
    JudgeParseError,
    RelevanceOutput,
    extract_json_object,
    parse_output,
)
from promptpulse.models import Usage

FULL = JudgeInput(
    "How long do refunds take?",
    "Refunds take 5-7 days.",
    ["Refunds: 5-7 days."],
    "Refunds take 5 to 7 working days.",
)
FAITH = json.dumps(
    {
        "claims": [
            {"claim": "a", "supported": True},
            {"claim": "b", "supported": False},
            {"claim": "c", "supported": True},
            {"claim": "d", "supported": True},
        ]
    }
)
REL = json.dumps({"reason": "ok", "rating": 4, "noncommittal": False})
RECALL = json.dumps(
    {
        "statements": [
            {"statement": "a", "attributed": True},
            {"statement": "b", "attributed": False},
        ]
    }
)


def _by_metric(llm: ScriptedLLM) -> None:
    """Make the scripted judge answer by metric, whatever the call order."""

    async def complete(messages, json_mode):
        llm.calls.append(messages)
        system = messages[0]["content"]
        text = (
            FAITH if "faithfulness" in system else REL if "answer_relevance" in system else RECALL
        )
        from promptpulse.judge.llm import ChatResult

        return ChatResult(text, llm.usage, llm.model)

    llm.complete = complete  # type: ignore[method-assign]


# ---------- metrics ----------


async def test_scores_computed_in_code_from_structured_verdicts() -> None:
    llm = ScriptedLLM()
    _by_metric(llm)
    scores = {s.metric: s for s in await Judge(llm).score(FULL)}
    assert scores["faithfulness"].score == 0.75
    assert scores["faithfulness"].reason.startswith("3/4 claims supported")
    assert "unsupported: b" in scores["faithfulness"].reason
    assert scores["answer_relevance"].score == 0.75  # (4 - 1) / 4
    assert scores["context_recall"].score == 0.5
    assert all(s.error is None for s in scores.values())


def test_applicable_metrics_depend_on_inputs() -> None:
    j = Judge(ScriptedLLM())
    assert j.applicable(JudgeInput("q", "a")) == ["answer_relevance"]
    assert j.applicable(JudgeInput("q", "a", ["c"])) == ["answer_relevance", "faithfulness"]
    assert j.applicable(FULL) == ["answer_relevance", "faithfulness", "context_recall"]
    assert j.applicable(JudgeInput("", "a", ["c"], "r")) == []


async def test_prompts_carry_the_inputs_and_json_mode() -> None:
    seen = {}

    class Spy(ScriptedLLM):
        async def complete(self, messages, json_mode):
            seen["json_mode"] = json_mode
            return await super().complete(messages, json_mode)

    llm = Spy(replies=[REL])
    await Judge(llm, json_mode=False).answer_relevance(FULL)
    system, user = llm.calls[0][0]["content"], llm.calls[0][1]["content"]
    assert system == prompts.ANSWER_RELEVANCE
    assert "How long do refunds take?" in user and "Refunds take 5-7 days." in user
    assert seen["json_mode"] is False


async def test_noncommittal_answer_scores_zero() -> None:
    llm = ScriptedLLM(replies=[json.dumps({"rating": 5, "noncommittal": True})])
    assert (await Judge(llm).answer_relevance(FULL)).score == 0.0


async def test_no_claims_means_no_score_not_zero() -> None:
    llm = ScriptedLLM(replies=['{"claims": []}'])
    s = await Judge(llm).faithfulness(FULL)
    assert s.score is None and s.error is None


# ---------- failure paths ----------


async def test_bad_output_is_retried_with_a_correction_prompt() -> None:
    usage: list[Usage] = []
    llm = ScriptedLLM(replies=["Sure! The answer is relevant.", REL])
    s = await Judge(llm, on_usage=usage.append).answer_relevance(FULL)
    assert s.score == 0.75
    assert len(llm.calls) == 2 and len(usage) == 2
    retry = llm.calls[1]
    assert retry[-2] == {"role": "assistant", "content": "Sure! The answer is relevant."}
    assert retry[-1]["content"] == prompts.RETRY_SUFFIX


async def test_persistent_bad_output_becomes_parse_error_not_score() -> None:
    llm = ScriptedLLM(default="no json here")
    [s] = await Judge(llm).score(JudgeInput("q", "a"))
    assert s.score is None and s.error.startswith("parse_error")
    assert len(llm.calls) == 2  # parse_attempts


async def test_llm_failure_is_recorded_per_metric() -> None:
    llm = ScriptedLLM(replies=[LLMError("judge LLM HTTP 500"), FAITH])
    scores = {s.metric: s for s in await Judge(llm).score(JudgeInput("q", "a", ["c"]))}
    assert scores["answer_relevance"].error.startswith("llm_error")
    assert scores["faithfulness"].score == 0.75  # one failure does not sink the others


# ---------- parsing ----------


def test_parse_corpus_all_cases_pass() -> None:
    """The labelled corpus in data/judge_outputs.jsonl (also run by `parse_eval`)."""
    import asyncio

    report = asyncio.run(evaluate(load_cases()))
    assert report["failures"] == []
    assert report["malformed_replies_scored_anyway"] == 0


@pytest.mark.parametrize(
    "text",
    ['{"rating": true}', '{"rating": "excellent"}', '{"rating": null}'],
)
def test_ratings_that_are_not_numbers_are_rejected(text) -> None:
    with pytest.raises(JudgeParseError):
        parse_output(text, RelevanceOutput)


def test_extract_handles_nested_braces_and_escapes() -> None:
    text = 'noise {"a": "x } y", "b": {"c": "\\"}"}} trailing {"d": 1}'
    assert extract_json_object(text) == {"a": "x } y", "b": {"c": '"}'}}


def test_parse_error_message_counts_schema_errors() -> None:
    with pytest.raises(JudgeParseError, match="does not match schema"):
        parse_output('{"claims": [{"claim": "a"}]}', FaithfulnessOutput)


# ---------- HTTP judge client ----------


def _ok(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "j",
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
    )


async def test_http_client_retries_429_and_sends_json_mode() -> None:
    sent, sleeps = [], []
    script = [httpx.Response(429), httpx.ConnectError("x"), _ok(REL)]

    def handler(request):
        sent.append(json.loads(request.content))
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def fake_sleep(d):
        sleeps.append(d)

    chat = OpenAICompatibleChat(
        "http://judge/v1", "k", "j", transport=httpx.MockTransport(handler), sleep=fake_sleep
    )
    result = await chat.complete([{"role": "user", "content": "hi"}], json_mode=True)
    await chat.aclose()
    assert result.text == REL and result.usage.total_tokens == 5
    assert len(sleeps) == 2
    assert sent[0]["response_format"] == {"type": "json_object"} and sent[0]["temperature"] == 0


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(400, text="bad request"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, content=b"not json"),
    ],
    ids=["client_error", "no_choices", "not_json"],
)
async def test_http_client_errors_raise_llm_error(response) -> None:
    async def no_sleep(_):
        return None

    chat = OpenAICompatibleChat(
        "http://judge/v1",
        None,
        "j",
        transport=httpx.MockTransport(lambda r: response),
        sleep=no_sleep,
    )
    with pytest.raises(LLMError):
        await chat.complete([{"role": "user", "content": "hi"}], json_mode=False)


async def test_http_client_gives_up_after_max_retries() -> None:
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ReadTimeout("slow")

    async def no_sleep(_):
        return None

    chat = OpenAICompatibleChat(
        "http://judge/v1",
        None,
        "j",
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
    )
    with pytest.raises(LLMError, match="unreachable"):
        await chat.complete([], json_mode=False)
    assert len(calls) == 3


# ---------- judge in the request pipeline ----------


async def test_sampled_traces_get_scores_and_metrics(make_stack) -> None:
    llm = ScriptedLLM()
    _by_metric(llm)
    async with make_stack(
        judge_llm=llm, PROMPTPULSE_JUDGE_ENABLED=True, PROMPTPULSE_JUDGE_SAMPLE_RATE=0.0
    ) as s:
        body = chat_body(
            promptpulse={
                "contexts": ["Refunds: 5-7 days."],
                "reference": "5 to 7 days",
                "judge": True,
            }
        )
        r = await s.client.post("/chat/completions", json=body)
        not_forced = await s.client.post("/chat/completions", json=chat_body("other question"))
        await s.app.state.background.drain()
        detail = (await s.root.get(f"/traces/{r.headers['x-promptpulse-trace-id']}")).json()
        other = (await s.root.get(f"/traces/{not_forced.headers['x-promptpulse-trace-id']}")).json()
        text = (await s.root.get("/metrics")).text
    assert detail["scores"] == {
        "answer_relevance": 0.75,
        "faithfulness": 0.75,
        "context_recall": 0.5,
    }
    assert {d["judge_model"] for d in detail["score_details"]} == {"scripted-judge"}
    assert other["scores"] == {}  # sample rate 0 and not forced
    assert metric(text, "promptpulse_judge_evaluations_total", outcome="ok") == 3
    assert metric(text, "promptpulse_judge_tokens_total") == 3 * 60
    assert metric(text, "promptpulse_quality_score_count", metric="faithfulness") == 1


async def test_judge_parse_failures_are_stored_as_errors(make_stack) -> None:
    llm = ScriptedLLM(default="I cannot produce JSON")
    async with make_stack(
        judge_llm=llm, PROMPTPULSE_JUDGE_ENABLED=True, PROMPTPULSE_JUDGE_SAMPLE_RATE=1.0
    ) as s:
        r = await s.client.post("/chat/completions", json=chat_body())
        await s.app.state.background.drain()
        detail = (await s.root.get(f"/traces/{r.headers['x-promptpulse-trace-id']}")).json()
        text = (await s.root.get("/metrics")).text
    [row] = detail["score_details"]
    assert row["score"] is None and row["error"].startswith("parse_error")
    assert metric(text, "promptpulse_judge_evaluations_total", outcome="parse_error") == 1


async def test_no_content_storage_means_no_judging(make_stack) -> None:
    llm = ScriptedLLM(default=REL)
    async with make_stack(
        judge_llm=llm,
        PROMPTPULSE_JUDGE_ENABLED=True,
        PROMPTPULSE_JUDGE_SAMPLE_RATE=1.0,
        PROMPTPULSE_STORE_CONTENT=False,
    ) as s:
        r = await s.client.post("/chat/completions", json=chat_body())
        await s.app.state.background.drain()
        detail = (await s.root.get(f"/traces/{r.headers['x-promptpulse-trace-id']}")).json()
    assert llm.calls == []
    assert detail["request"] is None and detail["response_text"] is None
