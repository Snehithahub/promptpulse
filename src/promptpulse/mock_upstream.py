"""MOCK OpenAI-compatible upstream for demos, tests and the benchmark. NOT a real model.

It simulates hosted-LLM latency (log-normal time to first token plus a fixed decode rate),
returns deterministic placeholder answers, answers PromptPulse-Judge prompts with plausible
JSON, and answers tool-calling requests with arguments generated from the tool's JSON schema
(enough for Ragas/instructor plumbing to run; the resulting scores are meaningless).

Run: uvicorn promptpulse.mock_upstream:app --port 8511
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from promptpulse.judge.parsing import extract_json_object

_WORDS = (
    "the account settings page lets you update this option and changes apply immediately "
    "for most users while some requests need a verification step before they complete you "
    "can also contact support if the steps above do not resolve the issue in your region"
).split()


@dataclass
class MockConfig:
    ttft_median_s: float = 0.45
    ttft_sigma: float = 0.35
    tokens_per_s: float = 80.0
    min_tokens: int = 60
    max_tokens: int = 220
    latency_scale: float = 1.0
    failure_rate: float = 0.0
    judge_malformed_rate: float = 0.05
    seed: int | None = None

    @classmethod
    def from_env(cls) -> MockConfig:
        def f(name: str, default: float) -> float:
            return float(os.environ.get(name, default))

        seed = os.environ.get("MOCK_SEED")
        return cls(
            ttft_median_s=f("MOCK_TTFT_MEDIAN_S", 0.45),
            ttft_sigma=f("MOCK_TTFT_SIGMA", 0.35),
            tokens_per_s=f("MOCK_TOKENS_PER_S", 80.0),
            min_tokens=int(f("MOCK_MIN_TOKENS", 60)),
            max_tokens=int(f("MOCK_MAX_TOKENS", 220)),
            latency_scale=f("MOCK_LATENCY_SCALE", 1.0),
            failure_rate=f("MOCK_FAILURE_RATE", 0.0),
            judge_malformed_rate=f("MOCK_JUDGE_MALFORMED_RATE", 0.05),
            seed=int(seed) if seed else None,
        )


def _h(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def _text(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content or "")


def fake_from_schema(
    schema: dict[str, Any], defs: dict[str, Any] | None = None, rng: random.Random | None = None
) -> Any:
    """Generate a value that validates against a (pydantic-style) JSON schema."""
    defs = defs if defs is not None else schema.get("$defs", {})
    rng = rng or random.Random(0)
    if "$ref" in schema:
        return fake_from_schema(defs[schema["$ref"].split("/")[-1]], defs, rng)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"] or schema[key]
            return fake_from_schema(options[0], defs, rng)
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    kind = schema.get("type", "object")
    if kind == "object":
        props = schema.get("properties", {})
        return {name: fake_from_schema(sub, defs, rng) for name, sub in props.items()}
    if kind == "array":
        return [
            fake_from_schema(schema.get("items", {}), defs, rng) for _ in range(rng.randint(1, 3))
        ]
    if kind == "integer":
        return int(schema["minimum"]) if "minimum" in schema else int(rng.random() < 0.75)
    if kind == "number":
        return float(schema.get("minimum", 0.0)) + rng.random()
    if kind == "boolean":
        return rng.random() < 0.75
    return f"mock statement {rng.randint(1, 99)}"


class MockLLM:
    def __init__(self, config: MockConfig) -> None:
        self.cfg = config
        self.rng = random.Random(config.seed)

    def ttft(self) -> float:
        mu = math.log(max(self.cfg.ttft_median_s, 1e-6))
        return self.rng.lognormvariate(mu, self.cfg.ttft_sigma) * self.cfg.latency_scale

    def answer(self, question: str) -> tuple[str, int]:
        h = _h(question)
        n = self.cfg.min_tokens + h % max(1, self.cfg.max_tokens - self.cfg.min_tokens)
        words = [_WORDS[(h + i * 7) % len(_WORDS)] for i in range(n)]
        return f"[mock answer to: {question.strip()}] " + " ".join(words) + ".", n

    def judge(self, system: str, user: str) -> str:
        h = _h(user)
        frac = (h % 1000) / 1000
        if "Metric: faithfulness" in system:
            n = 3 + h % 3
            payload: dict[str, Any] = {
                "claims": [
                    {"claim": f"mock claim {i + 1}", "supported": ((h >> i) % 10) < 8,
                     "reason": "mock verdict"}
                    for i in range(n)
                ]
            }  # fmt: skip
        elif "Metric: answer_relevance" in system:
            payload = {"reason": "mock rating", "rating": 3 + h % 3, "noncommittal": False}
        else:
            n = 2 + h % 3
            payload = {
                "statements": [
                    {"statement": f"mock statement {i + 1}", "attributed": ((h >> i) % 10) < 7,
                     "reason": "mock verdict"}
                    for i in range(n)
                ]
            }  # fmt: skip
        text = json.dumps(payload)
        if frac < self.cfg.judge_malformed_rate / 2:
            return "I think the answer is fine overall."  # unparseable on purpose
        if frac < self.cfg.judge_malformed_rate:
            return f"```json\n{text[:-1]},}}\n```"  # fenced with a trailing comma: repairable
        return text


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def create_mock_app(config: MockConfig | None = None) -> FastAPI:
    llm = MockLLM(config or MockConfig.from_env())
    cfg = llm.cfg
    app = FastAPI(title="PromptPulse MOCK upstream (not a real LLM)")
    headers = {"x-mock-upstream": "true"}

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "mock": "true"}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "mock-llm", "object": "model", "owned_by": "mock"}],
        }

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> JSONResponse:
        body = await request.json()
        inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
        data = []
        for i, text in enumerate(inputs):
            rng = np.random.default_rng(_h(str(text)) % (2**32))
            vec = rng.standard_normal(384).astype(np.float32)
            data.append(
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": (vec / np.linalg.norm(vec)).tolist(),
                }
            )
        tokens = sum(len(str(t)) // 4 + 1 for t in inputs)
        return JSONResponse(
            {"object": "list", "data": data, "model": body["model"], "usage": _usage(tokens, 0)},
            headers=headers,
        )

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        body = await request.json()
        if cfg.failure_rate and llm.rng.random() < cfg.failure_rate:
            return JSONResponse(
                {"error": {"message": "mock overloaded", "type": "server_error"}},
                503,
                headers=headers,
            )
        messages = body.get("messages", [])
        prompt_tokens = sum(len(_text(m.get("content"))) // 4 + 4 for m in messages)
        system = next((_text(m["content"]) for m in messages if m.get("role") == "system"), "")
        user = next(
            (_text(m["content"]) for m in reversed(messages) if m.get("role") == "user"), ""
        )
        model = body.get("model", "mock-llm")
        cid = f"chatcmpl-mock-{uuid.uuid4().hex[:20]}"
        created = int(time.time())

        tool_calls = None
        tools = body.get("tools") or []
        if tools:
            fn = tools[0]["function"]
            args = fake_from_schema(fn.get("parameters", {}), rng=random.Random(_h(user)))
            call = {"name": fn["name"], "arguments": json.dumps(args)}
            tool_calls = [
                {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": call}
            ]
            content, n_out, delay = None, 30, llm.ttft() * 0.5
        elif "following json_schema:" in system:  # instructor JSON mode (used by Ragas)
            schema = extract_json_object(system.split("following json_schema:", 1)[1])
            content = json.dumps(fake_from_schema(schema, rng=random.Random(_h(user))))
            n_out, delay = len(content) // 4, llm.ttft() * 0.5
        elif "PromptPulse-Judge" in system:
            content = llm.judge(system, user)
            n_out, delay = len(content) // 4, llm.ttft() * 0.5
        else:
            content, n_out = llm.answer(user)
            delay = llm.ttft()
        decode_s = n_out / cfg.tokens_per_s * cfg.latency_scale

        message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        finish = "tool_calls" if tool_calls else "stop"

        if not body.get("stream"):
            await asyncio.sleep(delay + decode_s)
            return JSONResponse(
                {"id": cid, "object": "chat.completion", "created": created, "model": model,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                 "usage": _usage(prompt_tokens, n_out)},
                headers=headers,
            )  # fmt: skip

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        async def events() -> AsyncIterator[bytes]:
            base = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
            }
            await asyncio.sleep(delay)
            words = (content or "").split(" ")
            per_chunk = 4
            for i in range(0, len(words), per_chunk):
                piece = " ".join(words[i : i + per_chunk]) + (
                    " " if i + per_chunk < len(words) else ""
                )
                delta = {"content": piece} | ({"role": "assistant"} if i == 0 else {})
                chunk = base | {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
                await asyncio.sleep(decode_s * per_chunk / max(1, len(words)))
            done = base | {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
            yield f"data: {json.dumps(done)}\n\n".encode()
            if include_usage:
                usage_chunk = base | {"choices": [], "usage": _usage(prompt_tokens, n_out)}
                yield f"data: {json.dumps(usage_chunk)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    return app


app = create_mock_app()
