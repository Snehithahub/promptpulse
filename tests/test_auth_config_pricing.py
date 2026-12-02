"""Authentication and tenancy, typed settings and provider presets, and the price table."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError
from tests.conftest import chat_body

from promptpulse.config import Settings
from promptpulse.inprocess import in_process_stack, make_settings
from promptpulse.pricing import ModelPrice, PriceTable

KEYS = {"pp-acme-key": "acme", "pp-globex-key": "globex"}


def _auth_settings(**extra):
    return make_settings(
        PROMPTPULSE_REQUIRE_AUTH=True,
        PROMPTPULSE_TENANT_KEYS=KEYS,
        PROMPTPULSE_ADMIN_KEY="pp-admin",
        **extra,
    )


# ---------- auth ----------


async def test_missing_or_wrong_key_is_401() -> None:
    async with in_process_stack(_auth_settings()) as s:
        r = await s.client.post("/chat/completions", json=chat_body())
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
        r = await s.client.post(
            "/chat/completions", json=chat_body(), headers={"authorization": "Bearer nope"}
        )
        assert r.status_code == 401
        assert (await s.root.get("/traces")).status_code == 401
        # probes stay open for orchestrators
        assert (await s.root.get("/healthz")).status_code == 200


async def test_tenant_comes_from_key_not_header() -> None:
    async with in_process_stack(_auth_settings()) as s:
        acme = {"authorization": "Bearer pp-acme-key"}
        globex = {"x-api-key": "pp-globex-key"}
        await s.client.post(
            "/chat/completions", json=chat_body(), headers=acme | {"x-promptpulse-tenant": "globex"}
        )
        await s.client.post("/chat/completions", json=chat_body("other"), headers=globex)
        await s.app.state.background.drain()
        mine = (await s.root.get("/traces", headers=acme)).json()["items"]
        other = (await s.root.get("/traces", headers=globex)).json()["items"]
        # a tenant cannot read another tenant's trace, even with its id
        forbidden = await s.root.get(f"/traces/{other[0]['id']}", headers=acme)
        everything = await s.root.get("/traces", headers={"authorization": "Bearer pp-admin"})
        admin_filtered = await s.root.get(
            "/traces", params={"tenant": "globex"}, headers={"authorization": "Bearer pp-admin"}
        )
    assert [t["tenant"] for t in mine] == ["acme"]
    assert [t["tenant"] for t in other] == ["globex"]
    assert forbidden.status_code == 404
    assert len(everything.json()["items"]) == 2
    assert [t["tenant"] for t in admin_filtered.json()["items"]] == ["globex"]


async def test_cache_is_scoped_per_tenant_key() -> None:
    async with in_process_stack(_auth_settings()) as s:
        await s.client.post(
            "/chat/completions", json=chat_body(), headers={"authorization": "Bearer pp-acme-key"}
        )
        r = await s.client.post(
            "/chat/completions", json=chat_body(), headers={"authorization": "Bearer pp-globex-key"}
        )
        flushed = await s.client.delete("/cache", headers={"authorization": "Bearer pp-globex-key"})
    assert r.headers["x-promptpulse-cache"] == "miss"
    assert flushed.json()["tenant"] == "globex"


async def test_invalid_tenant_header_rejected_in_open_mode() -> None:
    async with in_process_stack(make_settings()) as s:
        r = await s.client.post(
            "/chat/completions", json=chat_body(), headers={"x-promptpulse-tenant": "../etc"}
        )
    assert r.status_code == 400


# ---------- config ----------


def test_provider_presets_fill_base_url_and_model() -> None:
    s = Settings(_env_file=None, LLM_PROVIDER="groq")
    assert s.llm_base_url == "https://api.groq.com/openai/v1"
    assert s.llm_model == "llama-3.3-70b-versatile"
    g = Settings(_env_file=None, LLM_PROVIDER="gemini")
    assert g.llm_base_url == "https://generativelanguage.googleapis.com/v1beta/openai"


def test_explicit_values_override_preset() -> None:
    s = Settings(_env_file=None, LLM_PROVIDER="groq", LLM_MODEL="llama-3.1-8b-instant")
    assert s.llm_model == "llama-3.1-8b-instant"


def test_azure_uses_api_key_header_and_needs_base_url() -> None:
    s = Settings(_env_file=None, LLM_PROVIDER="azure")
    assert s.default_upstream is None  # no resource URL -> nothing to route to
    s = Settings(
        _env_file=None,
        LLM_PROVIDER="azure",
        LLM_BASE_URL="https://r.openai.azure.com/openai/v1",
        LLM_API_KEY="k",
    )
    assert s.default_upstream is not None and s.default_upstream.auth_header == "api-key"


def test_judge_falls_back_to_llm_settings() -> None:
    s = Settings(_env_file=None, LLM_PROVIDER="groq", LLM_API_KEY="k")
    base, key, model = s.judge_settings
    assert base == s.llm_base_url and key is not None and model == s.llm_model
    s = Settings(_env_file=None, LLM_PROVIDER="groq", PROMPTPULSE_JUDGE_MODEL="judge-x")
    assert s.judge_settings[2] == "judge-x"


def test_env_json_values_are_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROMPTPULSE_TENANT_KEYS", json.dumps({"k1": "team-a"}))
    monkeypatch.setenv(
        "PROMPTPULSE_UPSTREAMS",
        json.dumps([{"name": "oai", "base_url": "https://api.openai.com/v1", "models": ["gpt-*"]}]),
    )
    s = Settings(_env_file=None)
    assert s.tenant_keys == {"k1": "team-a"}
    assert [u.name for u in s.all_upstreams] == ["oai", "groq"]


def test_bad_tenant_names_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, PROMPTPULSE_TENANT_KEYS={"k": "Bad Tenant!"})
    with pytest.raises(ValidationError):
        Settings(_env_file=None, PROMPTPULSE_CACHE_SIMILARITY_THRESHOLD=1.5)


def test_secrets_are_not_printed() -> None:
    s = Settings(_env_file=None, LLM_API_KEY="sk-very-secret")
    assert "sk-very-secret" not in repr(s)


# ---------- pricing ----------


def test_cost_math() -> None:
    prices = PriceTable({"m": ModelPrice(input_per_million=1.0, output_per_million=2.0)})
    assert prices.cost("m", 1_000_000, 500_000) == pytest.approx(2.0)
    assert prices.cost("m", 0, 0) == 0.0
    assert prices.cost("unknown", 10, 10) is None


def test_lookup_handles_dated_versions_and_prefixes() -> None:
    prices = PriceTable()
    assert prices.lookup("gpt-4o-mini-2024-07-18") == prices.lookup("gpt-4o-mini")
    assert prices.lookup("models/gemini-2.5-flash") == prices.lookup("gemini-2.5-flash")
    # longest prefix wins: gpt-4o-mini must not be priced as gpt-4o
    assert prices.lookup("gpt-4o-mini-x") != prices.lookup("gpt-4o")
    assert prices.lookup("GPT-4O") == prices.lookup("gpt-4o")


def test_pricing_file_overrides_and_extends(tmp_path) -> None:
    f = tmp_path / "prices.json"
    f.write_text(
        json.dumps(
            {
                "gpt-4o": {"input_per_million": 9, "output_per_million": 9},
                "in-house": {"input_per_million": 0.01, "output_per_million": 0.02},
            }
        )
    )
    prices = PriceTable.from_file(str(f))
    assert prices.cost("gpt-4o", 1_000_000, 0) == pytest.approx(9)
    assert prices.cost("in-house", 1_000_000, 1_000_000) == pytest.approx(0.03)
    assert prices.cost("gpt-4o-mini", 1_000_000, 0) == pytest.approx(0.15)


def test_negative_prices_rejected(tmp_path) -> None:
    f = tmp_path / "prices.json"
    f.write_text(json.dumps({"x": {"input_per_million": -1, "output_per_million": 0}}))
    with pytest.raises(ValidationError):
        PriceTable.from_file(str(f))


def test_blank_env_values_mean_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "PROMPTPULSE_JUDGE_BASE_URL"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    s = Settings(_env_file=None)
    assert s.llm_base_url == "https://api.groq.com/openai/v1"
    assert s.llm_api_key is None and s.judge_settings[0] == s.llm_base_url
