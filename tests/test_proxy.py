"""End-to-end proxy behaviour through the FastAPI app: pass-through, tracing, cost accounting,
cache hits and bypasses, streaming, upstream failures and idempotency."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from tests.conftest import ScriptedUpstream, chat_body, completion, metric

from promptpulse.cache.store import MemoryCacheStore
from promptpulse.inprocess import InProcessStack, in_process_stack, make_settings


async def _traces(stack: InProcessStack, **params: Any) -> list[dict[str, Any]]:
    await stack.app.state.background.drain()
    resp = await stack.root.get("/traces", params=params)
    resp.raise_for_status()
    return resp.json()["items"]


async def _metrics(stack: InProcessStack) -> str:
    return (await stack.root.get("/metrics")).text


def _sse_events(text: str) -> list[Any]:
    out = []
    for line in text.splitlines():
        if line.startswith("data: "):
            data = line[6:]
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


# ---------- pass-through and tracing ----------


async def test_non_stream_passthrough_records_trace_tokens_and_cost(stack: InProcessStack) -> None:
    resp = await stack.client.post("/chat/completions", json=chat_body())
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"].startswith("[mock answer to: How do I issue")
    assert resp.headers["x-promptpulse-cache"] == "miss"
    trace_id = resp.headers["x-promptpulse-trace-id"]

    [t] = await _traces(stack)
    assert t["id"] == trace_id
    assert t["status_code"] == 200 and t["cache"] == "miss"
    assert t["prompt_tokens"] == body["usage"]["prompt_tokens"]
    assert t["completion_tokens"] == body["usage"]["completion_tokens"]
    # mock-llm is priced at 0.15 / 0.60 USD per 1M tokens
    expected = (t["prompt_tokens"] * 0.15 + t["completion_tokens"] * 0.60) / 1_000_000
    assert t["cost_usd"] == pytest.approx(expected)
    assert len(t["otel_trace_id"]) == 32

    detail = (await stack.root.get(f"/traces/{trace_id}")).json()
    assert detail["request"]["messages"][-1]["content"] == "How do I issue a refund?"
    assert "promptpulse" not in detail["request"]
    assert detail["response_text"] == body["choices"][0]["message"]["content"]


async def test_promptpulse_options_are_not_sent_upstream(make_stack, scripted) -> None:
    async with make_stack() as s:
        body = chat_body(promptpulse={"contexts": ["ctx"], "reference": "ref"}, max_tokens=50)
        assert (await s.client.post("/chat/completions", json=body)).status_code == 200
    [sent] = scripted.bodies()
    assert "promptpulse" not in sent
    assert sent["max_tokens"] == 50


async def test_metrics_count_requests_tokens_cost(stack: InProcessStack) -> None:
    for _ in range(3):
        await stack.client.post(
            "/chat/completions", json=chat_body(), headers={"x-promptpulse-cache": "bypass"}
        )
    text = await _metrics(stack)
    assert metric(text, "promptpulse_requests_total", cache="bypass", status_code="200") == 3
    assert metric(text, "promptpulse_tokens_total", type="completion") > 0
    assert metric(text, "promptpulse_cost_usd_total") > 0
    assert metric(text, "promptpulse_request_duration_seconds_count") == 3
    assert metric(text, "promptpulse_requests_in_flight") == 0


async def test_missing_usage_is_estimated(make_stack, scripted: ScriptedUpstream) -> None:
    scripted.script.append(httpx.Response(200, json=completion("x" * 400, usage=False)))
    async with make_stack() as s:
        await s.client.post("/chat/completions", json=chat_body())
        [t] = await _traces(s)
    assert t["completion_tokens"] == 100  # len/4 heuristic
    assert t["prompt_tokens"] > 0


async def test_unpriced_model_has_no_cost_and_is_flagged(make_stack, scripted) -> None:
    async with make_stack() as s:
        await s.client.post("/chat/completions", json=chat_body() | {"model": "my-private-model"})
        [t] = await _traces(s)
        text = await _metrics(s)
    assert t["cost_usd"] is None
    assert metric(text, "promptpulse_errors_total", type="unpriced_model") == 1


# ---------- cache ----------


async def test_repeat_is_an_exact_hit_with_zero_billed_tokens(make_stack, scripted) -> None:
    async with make_stack() as s:
        first = await s.client.post("/chat/completions", json=chat_body())
        second = await s.client.post("/chat/completions", json=chat_body())
        traces = await _traces(s)
        text = await _metrics(s)
    assert len(scripted.requests) == 1
    assert second.headers["x-promptpulse-cache"] == "hit"
    assert second.headers["x-promptpulse-cache-kind"] == "exact"
    assert second.headers["x-promptpulse-cache-source"] == first.headers["x-promptpulse-trace-id"]
    assert second.json()["choices"] == first.json()["choices"]
    assert second.json()["usage"]["total_tokens"] == 0
    assert second.json()["id"] != first.json()["id"]
    hit = next(t for t in traces if t["cache"] == "hit")
    assert hit["cost_usd"] == 0.0 and hit["prompt_tokens"] == 0
    assert metric(text, "promptpulse_cache_tokens_saved_total") == 120
    assert metric(text, "promptpulse_cache_cost_saved_usd_total") == pytest.approx(
        (100 * 0.15 + 20 * 0.60) / 1_000_000
    )


async def test_whitespace_differences_still_hit(make_stack, scripted) -> None:
    async with make_stack() as s:
        await s.client.post("/chat/completions", json=chat_body("How do I   issue a refund?"))
        r = await s.client.post("/chat/completions", json=chat_body("  How do I issue a refund? "))
    assert r.headers["x-promptpulse-cache"] == "hit"


async def test_semantic_hit_for_near_duplicate(make_stack, scripted) -> None:
    async with make_stack(PROMPTPULSE_CACHE_SIMILARITY_THRESHOLD=0.8) as s:
        await s.client.post(
            "/chat/completions", json=chat_body("How do I issue a refund to a customer")
        )
        r = await s.client.post(
            "/chat/completions", json=chat_body("how do i issue a refund to a customer?!")
        )
        r2 = await s.client.post(
            "/chat/completions", json=chat_body("What is the settlement cycle?")
        )
    assert r.headers["x-promptpulse-cache"] == "hit"
    assert r.headers["x-promptpulse-cache-kind"] == "semantic"
    assert float(r.headers["x-promptpulse-cache-similarity"]) >= 0.8
    assert r2.headers["x-promptpulse-cache"] == "miss"


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other-model"},
        {"temperature": 0.2},
        {"max_tokens": 10},
        {
            "messages": [
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "How do I issue a refund?"},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a support assistant."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "How do I issue a refund?"},
            ]
        },
    ],
    ids=["model", "temperature", "params", "system_prompt", "history"],
)
async def test_answer_changing_fields_never_share_an_entry(make_stack, scripted, change) -> None:
    async with make_stack(PROMPTPULSE_CACHE_SIMILARITY_THRESHOLD=0.0) as s:
        await s.client.post("/chat/completions", json=chat_body())
        r = await s.client.post("/chat/completions", json=chat_body() | change)
    assert r.headers["x-promptpulse-cache"] == "miss"
    assert len(scripted.requests) == 2


async def test_tenants_are_isolated(make_stack, scripted) -> None:
    async with make_stack() as s:
        await s.client.post(
            "/chat/completions", json=chat_body(), headers={"x-promptpulse-tenant": "acme"}
        )
        r = await s.client.post(
            "/chat/completions", json=chat_body(), headers={"x-promptpulse-tenant": "globex"}
        )
        acme = (await s.root.get("/traces", headers={"x-promptpulse-tenant": "acme"})).json()
    assert r.headers["x-promptpulse-cache"] == "miss"
    assert {t["tenant"] for t in acme["items"]} == {"acme"}


@pytest.mark.parametrize(
    ("extra", "headers", "reason"),
    [
        ({"temperature": 0.9}, {}, "temperature"),
        ({"temperature": None}, {}, "temperature"),  # omitted -> provider default 1.0
        ({}, {"x-promptpulse-cache": "bypass"}, "client_bypass"),
        ({"n": 2}, {}, "n_gt_1"),
        (
            {"tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]},
            {},
            "tools",
        ),
    ],
)
async def test_uncacheable_requests_bypass(make_stack, scripted, extra, headers, reason) -> None:
    body = chat_body() | extra
    if extra.get("temperature", 0) is None:
        body.pop("temperature")
    async with make_stack() as s:
        for _ in range(2):
            r = await s.client.post("/chat/completions", json=body, headers=headers)
            assert r.headers["x-promptpulse-cache"] == "bypass"
        text = await _metrics(s)
    assert len(scripted.requests) == 2
    assert metric(text, "promptpulse_cache_lookups_total", result="bypass", kind=reason) == 2


@pytest.mark.parametrize(
    "reply",
    [
        completion("cut off", finish_reason="length"),
        completion(
            None,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        ),
        completion("", finish_reason="stop"),
    ],
    ids=["truncated", "tool_calls", "empty"],
)
async def test_incomplete_answers_are_not_cached(make_stack, scripted, reply) -> None:
    scripted.script.append(httpx.Response(200, json=reply))
    async with make_stack() as s:
        await s.client.post("/chat/completions", json=chat_body())
        r = await s.client.post("/chat/completions", json=chat_body())
    assert r.headers["x-promptpulse-cache"] == "miss"
    assert r.json()["choices"][0]["message"]["content"] == "answer #2"


async def test_upstream_errors_are_not_cached(make_stack, scripted) -> None:
    scripted.script.append(httpx.Response(400, json={"error": {"message": "bad"}}))
    async with make_stack() as s:
        assert (await s.client.post("/chat/completions", json=chat_body())).status_code == 400
        r = await s.client.post("/chat/completions", json=chat_body())
    assert r.status_code == 200 and r.headers["x-promptpulse-cache"] == "miss"


async def test_flush_invalidates_so_no_stale_answer(make_stack, scripted) -> None:
    async with make_stack() as s:
        first = await s.client.post("/chat/completions", json=chat_body())
        assert (await s.client.post("/chat/completions", json=chat_body())).headers[
            "x-promptpulse-cache"
        ] == "hit"
        flushed = (await s.client.delete("/cache")).json()
        after = await s.client.post("/chat/completions", json=chat_body())
    assert flushed["deleted"] >= 1
    assert after.headers["x-promptpulse-cache"] == "miss"
    assert first.json()["choices"][0]["message"]["content"] == "answer #1"
    assert after.json()["choices"][0]["message"]["content"] == "answer #2"


async def test_ttl_expiry_goes_back_upstream(scripted) -> None:
    now = [0.0]
    store = MemoryCacheStore(clock=lambda: now[0])
    async with in_process_stack(
        make_settings(PROMPTPULSE_CACHE_TTL_S=60), upstream_transport=scripted.transport
    ) as s:
        s.app.state.cache.store = store
        s.app.state.proxy.cache.store = store
        await s.client.post("/chat/completions", json=chat_body())
        now[0] = 59.0
        assert (await s.client.post("/chat/completions", json=chat_body())).headers[
            "x-promptpulse-cache"
        ] == "hit"
        now[0] = 61.0
        r = await s.client.post("/chat/completions", json=chat_body())
    assert r.headers["x-promptpulse-cache"] == "miss"
    assert r.json()["choices"][0]["message"]["content"] == "answer #2"


class _BrokenStore(MemoryCacheStore):
    async def get_exact(self, tenant: str, key: str):  # type: ignore[override]
        raise RedisConnectionError("redis down")

    async def put(self, *args: Any, **kwargs: Any) -> None:
        raise RedisConnectionError("redis down")


async def test_cache_outage_fails_open(scripted) -> None:
    async with in_process_stack(
        make_settings(), upstream_transport=scripted.transport, cache_store=_BrokenStore()
    ) as s:
        r = await s.client.post("/chat/completions", json=chat_body())
        text = await _metrics(s)
    assert r.status_code == 200
    assert r.headers["x-promptpulse-cache"] == "bypass"
    assert metric(text, "promptpulse_errors_total", type="cache") == 1


async def test_cache_disabled(make_stack, scripted) -> None:
    async with make_stack(PROMPTPULSE_CACHE_ENABLED=False) as s:
        await s.client.post("/chat/completions", json=chat_body())
        r = await s.client.post("/chat/completions", json=chat_body())
        ready = (await s.root.get("/readyz")).json()
    assert r.headers["x-promptpulse-cache"] == "bypass"
    assert ready == {"ready": True, "checks": {"db": "ok"}}


# ---------- streaming ----------


async def test_stream_relay_caches_and_replays(stack: InProcessStack) -> None:
    body = chat_body("stream this please", stream=True)
    first = await stack.client.post("/chat/completions", json=body)
    events = _sse_events(first.text)
    assert events[-1] == "[DONE]"
    text = "".join(
        e["choices"][0]["delta"].get("content", "") for e in events[:-1] if e.get("choices")
    )
    assert text.startswith("[mock answer to: stream this please]")
    # PromptPulse asked the upstream for usage but the client did not, so it is not forwarded.
    assert not any(e.get("usage") for e in events[:-1])

    second = await stack.client.post("/chat/completions", json=body)
    assert second.headers["x-promptpulse-cache"] == "hit"
    replay = _sse_events(second.text)
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in replay[:-1]) == text
    assert replay[-2]["choices"][0]["finish_reason"] == "stop"

    traces = await _traces(stack)
    miss = next(t for t in traces if t["cache"] == "miss")
    assert miss["stream"] and miss["completion_tokens"] > 0 and miss["ttft_ms"] is not None


async def test_stream_forwards_usage_when_client_asks(stack: InProcessStack) -> None:
    body = chat_body("usage please", stream=True, stream_options={"include_usage": True})
    events = _sse_events((await stack.client.post("/chat/completions", json=body)).text)
    usage = [e for e in events[:-1] if e.get("usage")]
    assert usage and usage[0]["usage"]["completion_tokens"] > 0


class _BrokenStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        chunk = {"choices": [{"index": 0, "delta": {"content": "partial "}}], "model": "m"}
        yield f"data: {json.dumps(chunk)}\n\n".encode()
        raise httpx.ReadError("connection reset")


async def test_stream_interrupted_mid_way(make_stack, scripted) -> None:
    scripted.script.append(
        httpx.Response(200, stream=_BrokenStream(), headers={"content-type": "text/event-stream"})
    )
    async with make_stack() as s:
        r = await s.client.post("/chat/completions", json=chat_body(stream=True))
        events = _sse_events(r.text)
        [t] = await _traces(s)
        again = await s.client.post("/chat/completions", json=chat_body(stream=True))
    assert events[-1]["error"]["code"] == "stream"
    assert t["status_code"] == 502
    assert again.headers["x-promptpulse-cache"] == "miss"  # partial answer was not cached


# ---------- upstream failures ----------


async def test_retry_then_success(make_stack, scripted) -> None:
    scripted.script += [httpx.Response(503), httpx.Response(429, headers={"retry-after": "2"})]

    cm = make_stack()
    async with cm as s:
        r = await s.client.post("/chat/completions", json=chat_body())
        text = await _metrics(s)
    assert r.status_code == 200
    assert len(scripted.requests) == 3
    assert cm.sleeps[1] == 2.0  # Retry-After honoured
    assert metric(text, "promptpulse_upstream_retries_total") == 2


async def test_retries_exhausted_returns_upstream_status(make_stack, scripted) -> None:
    scripted.script += [
        lambda _: httpx.Response(503, json={"error": {"message": "overloaded"}})
    ] * 3
    async with make_stack(PROMPTPULSE_UPSTREAM_MAX_RETRIES=2) as s:
        r = await s.client.post("/chat/completions", json=chat_body())
        [summary] = await _traces(s)
        t = (await s.root.get(f"/traces/{summary['id']}")).json()
    assert r.status_code == 503
    assert r.json()["error"] == {
        "message": "upstream returned HTTP 503: overloaded",
        "type": "upstream_error",
        "code": "http",
    }
    assert t["status_code"] == 503 and t["error"].startswith("upstream returned")
    assert t["cost_usd"] is None


async def test_client_errors_are_not_retried(make_stack, scripted) -> None:
    scripted.script.append(httpx.Response(401, json={"error": {"message": "bad key"}}))
    async with make_stack() as s:
        r = await s.client.post("/chat/completions", json=chat_body())
    assert r.status_code == 401 and len(scripted.requests) == 1


async def test_timeout_maps_to_504(make_stack, scripted) -> None:
    scripted.script += [httpx.ReadTimeout("slow")] * 3
    async with make_stack() as s:
        r = await s.client.post("/chat/completions", json=chat_body())
        text = await _metrics(s)
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "timeout"
    assert len(scripted.requests) == 3
    assert metric(text, "promptpulse_errors_total", type="http_504") == 1


async def test_connect_error_maps_to_502(make_stack, scripted) -> None:
    scripted.script += [httpx.ConnectError("refused")] * 3
    async with make_stack() as s:
        r = await s.client.post("/chat/completions", json=chat_body(stream=True))
    assert r.status_code == 502 and r.json()["error"]["code"] == "network"


async def test_invalid_json_from_upstream(make_stack, scripted) -> None:
    scripted.script.append(httpx.Response(200, content=b"<html>oops</html>"))
    async with make_stack() as s:
        r = await s.client.post("/chat/completions", json=chat_body())
    assert r.status_code == 502 and r.json()["error"]["code"] == "protocol"


async def test_unrouted_model_is_400(make_stack) -> None:
    upstreams = [{"name": "a", "base_url": "http://a/v1", "models": ["gpt-*"]}]
    async with make_stack(
        PROMPTPULSE_UPSTREAMS=upstreams, LLM_BASE_URL="", LLM_PROVIDER="custom", LLM_MODEL="x"
    ) as s:
        r = await s.client.post("/chat/completions", json=chat_body())
    assert r.status_code == 400 and r.json()["error"]["code"] == "routing"


async def test_validation_errors_are_openai_shaped(stack: InProcessStack) -> None:
    r = await stack.client.post("/chat/completions", json={"model": "m", "messages": []})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    r = await stack.client.post("/chat/completions", json=chat_body(temperature=5))
    assert r.status_code == 400


# ---------- idempotency ----------


async def test_idempotency_key_replays_without_second_upstream_call(make_stack, scripted) -> None:
    headers = {"idempotency-key": "order-42", "x-promptpulse-cache": "bypass"}
    async with make_stack() as s:
        a = await s.client.post("/chat/completions", json=chat_body(), headers=headers)
        b = await s.client.post("/chat/completions", json=chat_body(), headers=headers)
    assert len(scripted.requests) == 1
    assert b.headers["x-promptpulse-idempotent-replay"] == "true"
    assert a.json() == b.json()


async def test_idempotency_in_progress_conflict(make_stack, scripted) -> None:
    async with make_stack() as s:
        store = s.app.state.cache.store
        import hashlib

        slot = f"i:default:{hashlib.sha256(b'k1').hexdigest()}"
        await store.kv_set(slot, "pending", 60)
        r = await s.client.post(
            "/chat/completions", json=chat_body(), headers={"idempotency-key": "k1"}
        )
    assert r.status_code == 409 and r.json()["error"]["type"] == "conflict"


async def test_idempotency_key_released_after_failure(make_stack, scripted) -> None:
    scripted.script.append(httpx.Response(400, json={"error": {"message": "bad"}}))
    headers = {"idempotency-key": "k2", "x-promptpulse-cache": "bypass"}
    async with make_stack() as s:
        assert (
            await s.client.post("/chat/completions", json=chat_body(), headers=headers)
        ).status_code == 400
        retry = await s.client.post("/chat/completions", json=chat_body(), headers=headers)
    assert retry.status_code == 200 and len(scripted.requests) == 2


# ---------- other endpoints ----------


async def test_embeddings_and_models_passthrough(stack: InProcessStack) -> None:
    r = await stack.client.post(
        "/embeddings", json={"model": "text-embedding-3-small", "input": ["a", "b"]}
    )
    assert r.status_code == 200 and len(r.json()["data"]) == 2
    models = await stack.client.get("/models")
    assert models.json()["data"][0]["id"] == "mock-llm"
    text = await _metrics(stack)
    assert metric(text, "promptpulse_requests_total", endpoint="embeddings") == 1


async def test_health_and_readiness(stack: InProcessStack) -> None:
    assert (await stack.root.get("/healthz")).json()["status"] == "ok"
    ready = await stack.root.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["checks"] == {"db": "ok", "redis": "ok", "cache_index": "ok"}


async def test_trace_filters_and_404(stack: InProcessStack) -> None:
    await stack.client.post("/chat/completions", json=chat_body())
    await stack.client.post("/chat/completions", json=chat_body())
    assert len(await _traces(stack, cache="hit")) == 1
    assert len(await _traces(stack, model="nope")) == 0
    assert (await stack.root.get("/traces/does-not-exist")).status_code == 404
