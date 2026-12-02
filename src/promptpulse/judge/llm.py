"""Minimal OpenAI-compatible chat client used by the judge (talks to the provider directly,
so judge traffic is never counted as tenant traffic)."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from promptpulse.models import Usage

RETRYABLE = {408, 429, 500, 502, 503, 504}


@dataclass
class ChatResult:
    text: str
    usage: Usage
    model: str


class ChatLLM(Protocol):
    model: str

    async def complete(self, messages: list[dict[str, str]], json_mode: bool) -> ChatResult: ...


class LLMError(Exception):
    pass


class OpenAICompatibleChat:
    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        headers = {"content-type": "application/json"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(timeout=timeout_s, headers=headers, transport=transport)
        self._max_retries = max_retries
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(self, messages: list[dict[str, str]], json_mode: bool) -> ChatResult:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client.post(self._url, json=payload)
            except httpx.TransportError as exc:
                if attempt == self._max_retries:
                    raise LLMError(f"judge LLM unreachable: {type(exc).__name__}") from exc
            else:
                if resp.status_code < 400:
                    try:
                        data = resp.json()
                        text = data["choices"][0]["message"].get("content") or ""
                    except (ValueError, KeyError, IndexError, TypeError) as exc:
                        raise LLMError("judge LLM returned a malformed response") from exc
                    usage = Usage.model_validate(data.get("usage") or {})
                    return ChatResult(text=text, usage=usage, model=data.get("model", self.model))
                if resp.status_code not in RETRYABLE or attempt == self._max_retries:
                    raise LLMError(f"judge LLM HTTP {resp.status_code}: {resp.text[:300]}")
            await self._sleep(min(10.0, 0.5 * 2**attempt) * random.uniform(0.5, 1.0))
        raise LLMError("unreachable")
