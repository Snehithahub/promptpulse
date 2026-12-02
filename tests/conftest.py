"""Shared fixtures. Everything runs in-process: the MOCK upstream (or a scripted httpx transport)
stands in for the LLM provider, the cache is in memory and the trace store is SQLite :memory:."""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from promptpulse.inprocess import InProcessStack, in_process_stack, make_settings
from promptpulse.judge.llm import ChatResult
from promptpulse.models import Usage
from promptpulse.telemetry import Telemetry

# Keep the developer's shell (or a CI runner) from leaking provider settings into tests.
for _name in list(os.environ):
    if (
        _name.startswith(("LLM_", "PROMPTPULSE_", "OTEL_"))
        and not _name.startswith("PROMPTPULSE_TEST_")
        and _name != "PROMPTPULSE_E2E_URL"
    ):
        del os.environ[_name]


def chat_body(text: str = "How do I issue a refund?", **extra: Any) -> dict[str, Any]:
    return {
        "model": "mock-llm",
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "You are a support assistant."},
            {"role": "user", "content": text},
        ],
        **extra,
    }


def completion(
    content: str | None = "An answer.",
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    finish_reason: str = "stop",
    model: str = "mock-llm",
    usage: bool = True,
    **message_extra: Any,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, **message_extra},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage:
        data["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    return data


Reply = httpx.Response | Exception | Callable[[httpx.Request], httpx.Response]


@dataclass
class ScriptedUpstream:
    """An httpx transport that replays a script of responses (or raises exceptions).

    When the script runs out, it answers with a fresh completion `answer #<n>`, so a test can
    tell whether a response came from the upstream or from the cache.
    """

    script: list[Reply] = field(default_factory=list)
    requests: list[httpx.Request] = field(default_factory=list)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.content]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            if callable(item) and not isinstance(item, httpx.Response):
                return item(request)
            return item
        return httpx.Response(200, json=completion(f"answer #{len(self.requests)}"))

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


@dataclass
class ScriptedLLM:
    """Judge LLM double: returns queued replies and records the prompts it saw."""

    replies: list[str | Exception] = field(default_factory=list)
    default: str | None = None
    model: str = "scripted-judge"
    calls: list[list[dict[str, str]]] = field(default_factory=list)
    usage: Usage = field(
        default_factory=lambda: Usage(prompt_tokens=50, completion_tokens=10, total_tokens=60)
    )

    async def complete(self, messages: list[dict[str, str]], json_mode: bool) -> ChatResult:
        self.calls.append([dict(m) for m in messages])
        if self.replies:
            item = self.replies.pop(0)
        elif self.default is not None:
            item = self.default
        else:
            raise AssertionError("ScriptedLLM ran out of replies")
        if isinstance(item, Exception):
            raise item
        return ChatResult(item, self.usage, self.model)


_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)$")


def metric(text: str, name: str, **labels: str) -> float:
    """Sum of all Prometheus samples called `name` whose labels include `labels`."""
    total = 0.0
    for line in text.splitlines():
        m = _SAMPLE.match(line)
        if not m or m.group(1) != name:
            continue
        got = dict(re.findall(r'(\w+)="([^"]*)"', m.group(2) or ""))
        if all(got.get(k) == v for k, v in labels.items()):
            total += float(m.group(3))
    return total


@pytest.fixture
def scripted() -> ScriptedUpstream:
    return ScriptedUpstream()


@pytest.fixture
async def stack() -> AsyncIterator[InProcessStack]:
    """PromptPulse in front of the MOCK upstream (zero simulated latency)."""
    async with in_process_stack(make_settings()) as s:
        yield s


@pytest.fixture
def make_stack(scripted: ScriptedUpstream) -> Callable[..., Any]:
    """Factory: a stack against the scripted upstream, with settings overrides."""

    def make(judge_llm: Any = None, telemetry: Telemetry | None = None, **settings: Any) -> Any:
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        cm = in_process_stack(
            make_settings(**settings),
            upstream_transport=scripted.transport,
            judge_llm=judge_llm,
            telemetry=telemetry,
            sleep=fake_sleep,
        )
        cm.sleeps = sleeps  # type: ignore[attr-defined]
        return cm

    return make
