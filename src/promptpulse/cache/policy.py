"""Decides whether a request may use the cache and computes its scope and exact-match key."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from promptpulse.config import Settings
from promptpulse.models import ChatCompletionRequest, ChatMessage

# Request fields that do not change the answer and so are excluded from the scope.
_NON_SEMANTIC_FIELDS = {
    "messages", "model", "temperature", "stream", "stream_options", "user", "metadata", "store",
}  # fmt: skip
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class CacheDecision:
    cacheable: bool
    reason: str | None = None
    scope: str = ""
    exact_key: str = ""
    query_text: str = ""


def _sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def message_text(message: ChatMessage) -> str | None:
    """Plain text of a message, or None if it has non-text parts (images, audio)."""
    content = message.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part.get("type") != "text":
            return None
        parts.append(str(part.get("text", "")))
    return "\n".join(parts)


def normalise_query(text: str) -> str:
    return _WS.sub(" ", text).strip()


def decide(
    request: ChatCompletionRequest, tenant: str, settings: Settings, client_bypass: bool = False
) -> CacheDecision:
    if not settings.cache_enabled:
        return CacheDecision(False, "disabled")
    if client_bypass:
        return CacheDecision(False, "client_bypass")
    if (request.tools or request.functions) and not settings.cache_with_tools:
        return CacheDecision(False, "tools")
    temperature = (
        request.temperature
        if request.temperature is not None
        else settings.cache_assumed_temperature
    )
    if temperature > settings.cache_max_temperature:
        return CacheDecision(False, "temperature")
    if request.n is not None and request.n > 1:
        return CacheDecision(False, "n_gt_1")
    last = request.messages[-1]
    if last.role != "user":
        return CacheDecision(False, "last_message_not_user")
    query = message_text(last)
    if query is None:
        return CacheDecision(False, "multimodal")
    query = normalise_query(query)
    if not query:
        return CacheDecision(False, "empty_query")

    system, history = [], []
    for msg in request.messages[:-1]:
        text = message_text(msg)
        if text is None:
            return CacheDecision(False, "multimodal")
        bucket = system if msg.role in ("system", "developer") else history
        bucket.append(msg.model_dump(exclude_unset=True) | {"content": text})
    params = {k: v for k, v in request.upstream_payload().items() if k not in _NON_SEMANTIC_FIELDS}
    scope = _sha(
        {
            "tenant": tenant,
            "model": request.model,
            "system": _sha(system),
            "history": _sha(history),
            "temperature": round(temperature, 2),
            "params": _sha(params),
        }
    )
    return CacheDecision(True, None, scope, _sha([scope, query]), query)
