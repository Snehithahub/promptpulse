"""End-to-end checks against a running `docker compose` stack (MOCK upstream, Redis 8,
fastembed, Jaeger, Prometheus).

    cp .env.example .env && docker compose up -d --build --wait
    PROMPTPULSE_E2E_URL=http://localhost:8510 uv run pytest -m docker
"""

from __future__ import annotations

import os
import time
import uuid

import httpx
import pytest

URL = os.environ.get("PROMPTPULSE_E2E_URL")
pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(not URL, reason="set PROMPTPULSE_E2E_URL to run docker tests"),
]

KEY = {"authorization": "Bearer pp-demo-key"}
ADMIN = {"authorization": "Bearer change-me-admin"}


@pytest.fixture(scope="module")
def http():
    with httpx.Client(base_url=URL or "", timeout=60) as client:
        yield client


def _wait_for(fn, timeout_s: float = 20.0):
    deadline = time.perf_counter() + timeout_s
    while True:
        value = fn()
        if value or time.perf_counter() > deadline:
            return value
        time.sleep(0.5)


def test_probes(http: httpx.Client) -> None:
    assert http.get("/healthz").json()["status"] == "ok"
    ready = http.get("/readyz").json()
    assert ready == {"ready": True, "checks": {"db": "ok", "redis": "ok", "cache_index": "ok"}}


def test_auth_required(http: httpx.Client) -> None:
    assert http.post("/v1/chat/completions", json={}).status_code == 401


def test_chat_trace_cache_judge_and_metrics(http: httpx.Client) -> None:
    question = f"How do I issue a refund for order {uuid.uuid4().hex[:8]}?"
    body = {
        "model": "mock-llm",
        "temperature": 0,
        "messages": [{"role": "user", "content": question}],
        "promptpulse": {
            "contexts": ["Refunds are issued from the dashboard."],
            "reference": "Use the dashboard.",
            "judge": True,
        },
    }
    first = http.post("/v1/chat/completions", json=body, headers=KEY)
    assert first.status_code == 200 and first.headers["x-promptpulse-cache"] == "miss"
    second = _wait_for(
        lambda: (
            (r := http.post("/v1/chat/completions", json=body, headers=KEY)).headers[
                "x-promptpulse-cache"
            ]
            == "hit"
            and r
        )
    )
    assert second, "second identical request was not served from the cache"
    assert second.json()["usage"]["total_tokens"] == 0

    trace_id = first.headers["x-promptpulse-trace-id"]
    detail = _wait_for(
        lambda: (d := http.get(f"/traces/{trace_id}", headers=KEY).json()).get("scores") and d
    )
    assert detail["status_code"] == 200 and detail["cost_usd"] > 0
    assert set(detail["scores"]) == {"answer_relevance", "faithfulness", "context_recall"}
    assert (
        http.get(
            f"/traces/{trace_id}", headers={"authorization": "Bearer pp-team-b-key"}
        ).status_code
        == 404
    )
    assert http.get(f"/traces/{trace_id}", headers=ADMIN).status_code == 200

    metrics = http.get("/metrics").text
    assert "promptpulse_requests_total" in metrics
    assert "promptpulse_cache_tokens_saved_total" in metrics


def test_streaming(http: httpx.Client) -> None:
    body = {
        "model": "mock-llm",
        "temperature": 0,
        "stream": True,
        "messages": [{"role": "user", "content": f"stream {uuid.uuid4().hex[:6]}"}],
    }
    with http.stream("POST", "/v1/chat/completions", json=body, headers=KEY) as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]" and len(lines) > 3
