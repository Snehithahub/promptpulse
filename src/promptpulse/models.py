"""Pydantic models at the HTTP boundary.

Request models allow extra fields because the proxy must forward provider-specific parameters
it does not know about. PromptPulse's own options travel in a namespaced `promptpulse` field
that is stripped before the request goes upstream.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None


class PromptPulseOptions(BaseModel):
    """Per-request options. Send with the OpenAI SDK as `extra_body={"promptpulse": {...}}`."""

    model_config = ConfigDict(extra="forbid")

    contexts: list[str] | None = Field(None, description="Retrieved contexts used for the answer")
    reference: str | None = Field(None, description="Optional ground-truth answer")
    judge: bool | None = Field(None, description="Force (true) or skip (false) quality scoring")


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1, max_length=200)
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = Field(None, ge=0, le=2)
    n: int | None = Field(None, ge=1, le=16)
    tools: list[dict[str, Any]] | None = None
    functions: list[dict[str, Any]] | None = None
    promptpulse: PromptPulseOptions | None = None

    def upstream_payload(self) -> dict[str, Any]:
        return self.model_dump(exclude_unset=True, exclude={"promptpulse"})


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1, max_length=200)
    input: str | list[str] | list[int] | list[list[int]]


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ErrorBody(BaseModel):
    message: str
    type: str
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class ScoreOut(BaseModel):
    metric: str
    score: float | None
    reason: str | None = None
    scorer: str
    judge_model: str | None = None
    error: str | None = None
    created_at: str


class TraceSummary(BaseModel):
    id: str
    created_at: str
    tenant: str
    model: str
    endpoint: str
    stream: bool
    status_code: int
    cache: Literal["hit", "miss", "bypass"]
    cache_kind: str | None = None
    cache_similarity: float | None = None
    latency_ms: float
    ttft_ms: float | None = None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    otel_trace_id: str | None = None
    scores: dict[str, float | None] = Field(default_factory=dict)


class TraceDetail(TraceSummary):
    request: dict[str, Any] | None = None
    response_text: str | None = None
    contexts: list[str] | None = None
    reference: str | None = None
    error: str | None = None
    cache_source_trace_id: str | None = None
    score_details: list[ScoreOut] = Field(default_factory=list)


class TraceList(BaseModel):
    items: list[TraceSummary]
    limit: int
    offset: int
