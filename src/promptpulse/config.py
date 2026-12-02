"""Typed configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["groq", "gemini", "openai", "azure", "mock", "custom"]

# Default base URLs for OpenAI-compatible providers. Azure needs the resource name,
# so it must be given explicitly via LLM_BASE_URL (".../openai/v1").
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
    },
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "azure": {"base_url": "", "model": "gpt-4o-mini"},
    "mock": {"base_url": "http://localhost:8511/v1", "model": "mock-llm"},
    "custom": {"base_url": "", "model": ""},
}

TENANT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")


class UpstreamConfig(BaseModel):
    """One OpenAI-compatible upstream. `models` are glob patterns routed to it."""

    name: str
    base_url: str
    api_key: SecretStr | None = None
    auth_header: Literal["authorization", "api-key"] = "authorization"
    models: list[str] = Field(default_factory=lambda: ["*"])


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    # Upstream LLM (shared names across the portfolio projects).
    llm_provider: Provider = Field("groq", alias="LLM_PROVIDER")
    llm_base_url: str | None = Field(None, alias="LLM_BASE_URL")
    llm_api_key: SecretStr | None = Field(None, alias="LLM_API_KEY")
    llm_model: str | None = Field(None, alias="LLM_MODEL")
    # Extra upstreams as a JSON list of UpstreamConfig; matched before the default one.
    upstreams: list[UpstreamConfig] = Field(default_factory=list, alias="PROMPTPULSE_UPSTREAMS")

    upstream_connect_timeout_s: float = Field(5.0, alias="PROMPTPULSE_UPSTREAM_CONNECT_TIMEOUT_S")
    upstream_read_timeout_s: float = Field(60.0, alias="PROMPTPULSE_UPSTREAM_READ_TIMEOUT_S")
    upstream_max_retries: int = Field(2, ge=0, le=10, alias="PROMPTPULSE_UPSTREAM_MAX_RETRIES")
    upstream_backoff_base_s: float = Field(0.5, alias="PROMPTPULSE_UPSTREAM_BACKOFF_BASE_S")
    upstream_backoff_max_s: float = Field(8.0, alias="PROMPTPULSE_UPSTREAM_BACKOFF_MAX_S")
    request_stream_usage: bool = Field(True, alias="PROMPTPULSE_REQUEST_STREAM_USAGE")

    # Auth / tenancy. Keys map client API key -> tenant name.
    tenant_keys: dict[str, str] = Field(default_factory=dict, alias="PROMPTPULSE_TENANT_KEYS")
    admin_key: SecretStr | None = Field(None, alias="PROMPTPULSE_ADMIN_KEY")
    require_auth: bool = Field(True, alias="PROMPTPULSE_REQUIRE_AUTH")
    default_tenant: str = Field("default", alias="PROMPTPULSE_DEFAULT_TENANT")

    # Semantic cache.
    redis_url: str = Field("redis://localhost:8512/0", alias="PROMPTPULSE_REDIS_URL")
    cache_enabled: bool = Field(True, alias="PROMPTPULSE_CACHE_ENABLED")
    cache_backend: Literal["redis", "memory"] = Field("redis", alias="PROMPTPULSE_CACHE_BACKEND")
    cache_similarity_threshold: float = Field(
        0.90, ge=0.0, le=1.0, alias="PROMPTPULSE_CACHE_SIMILARITY_THRESHOLD"
    )
    cache_ttl_s: int = Field(86_400, ge=1, alias="PROMPTPULSE_CACHE_TTL_S")
    cache_max_temperature: float = Field(0.5, alias="PROMPTPULSE_CACHE_MAX_TEMPERATURE")
    # Temperature assumed when the request omits it (OpenAI's default is 1.0).
    cache_assumed_temperature: float = Field(1.0, alias="PROMPTPULSE_CACHE_ASSUMED_TEMPERATURE")
    cache_with_tools: bool = Field(False, alias="PROMPTPULSE_CACHE_WITH_TOOLS")
    cache_semantic: bool = Field(True, alias="PROMPTPULSE_CACHE_SEMANTIC")
    embedder: Literal["fastembed", "upstream", "hash"] = Field(
        "fastembed", alias="PROMPTPULSE_EMBEDDER"
    )
    embedding_model: str = Field("BAAI/bge-small-en-v1.5", alias="PROMPTPULSE_EMBEDDING_MODEL")
    upstream_embedding_model: str = Field(
        "text-embedding-3-small", alias="PROMPTPULSE_UPSTREAM_EMBEDDING_MODEL"
    )

    # Quality scoring (LLM-as-a-Judge). Judge LLM defaults to the LLM_* upstream.
    judge_enabled: bool = Field(True, alias="PROMPTPULSE_JUDGE_ENABLED")
    judge_sample_rate: float = Field(0.1, ge=0.0, le=1.0, alias="PROMPTPULSE_JUDGE_SAMPLE_RATE")
    judge_base_url: str | None = Field(None, alias="PROMPTPULSE_JUDGE_BASE_URL")
    judge_api_key: SecretStr | None = Field(None, alias="PROMPTPULSE_JUDGE_API_KEY")
    judge_model: str | None = Field(None, alias="PROMPTPULSE_JUDGE_MODEL")
    judge_json_mode: bool = Field(True, alias="PROMPTPULSE_JUDGE_JSON_MODE")
    judge_concurrency: int = Field(2, ge=1, le=32, alias="PROMPTPULSE_JUDGE_CONCURRENCY")
    judge_timeout_s: float = Field(60.0, alias="PROMPTPULSE_JUDGE_TIMEOUT_S")

    # Trace storage.
    db_path: str = Field("data/promptpulse.db", alias="PROMPTPULSE_DB_PATH")
    store_content: bool = Field(True, alias="PROMPTPULSE_STORE_CONTENT")
    queue_size: int = Field(2000, ge=10, alias="PROMPTPULSE_QUEUE_SIZE")

    # Telemetry.
    service_name: str = Field("promptpulse", alias="OTEL_SERVICE_NAME")
    otlp_endpoint: str | None = Field(None, alias="OTEL_EXPORTER_OTLP_ENDPOINT")
    pricing_file: str | None = Field(None, alias="PROMPTPULSE_PRICING_FILE")

    log_level: str = Field("INFO", alias="PROMPTPULSE_LOG_LEVEL")
    log_json: bool = Field(True, alias="PROMPTPULSE_LOG_JSON")
    host: str = Field("0.0.0.0", alias="PROMPTPULSE_HOST")  # noqa: S104 - container default
    port: int = Field(8510, alias="PROMPTPULSE_PORT")

    @field_validator(
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        "judge_base_url",
        "judge_api_key",
        "judge_model",
        "admin_key",
        "otlp_endpoint",
        "pricing_file",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, v: object) -> object:
        """`KEY=` in a .env file means "not set", not an empty string."""
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("tenant_keys")
    @classmethod
    def _check_tenants(cls, v: dict[str, str]) -> dict[str, str]:
        for tenant in v.values():
            if not TENANT_RE.match(tenant):
                raise ValueError(f"invalid tenant name {tenant!r}: use [a-z0-9_-], max 63 chars")
        return v

    @model_validator(mode="after")
    def _apply_preset(self) -> Settings:
        preset = PROVIDER_PRESETS[self.llm_provider]
        if not self.llm_base_url:
            self.llm_base_url = preset["base_url"] or None
        if not self.llm_model:
            self.llm_model = preset["model"] or None
        if not TENANT_RE.match(self.default_tenant):
            raise ValueError("invalid PROMPTPULSE_DEFAULT_TENANT")
        return self

    @property
    def default_upstream(self) -> UpstreamConfig | None:
        if not self.llm_base_url:
            return None
        return UpstreamConfig(
            name=self.llm_provider,
            base_url=self.llm_base_url,
            api_key=self.llm_api_key,
            auth_header="api-key" if self.llm_provider == "azure" else "authorization",
        )

    @property
    def all_upstreams(self) -> list[UpstreamConfig]:
        default = self.default_upstream
        return [*self.upstreams, *([default] if default else [])]

    @property
    def judge_settings(self) -> tuple[str | None, SecretStr | None, str | None]:
        return (
            self.judge_base_url or self.llm_base_url,
            self.judge_api_key or self.llm_api_key,
            self.judge_model or self.llm_model,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
