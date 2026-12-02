"""Per-model price table and cost estimation (USD per 1M tokens)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class ModelPrice(BaseModel):
    input_per_million: float = Field(ge=0)
    output_per_million: float = Field(ge=0)


# List prices in USD per 1M tokens. Check the provider's pricing page before relying on
# them and override with PROMPTPULSE_PRICING_FILE. "mock-llm" is priced like a small
# hosted model so the demo dashboards show non-zero cost; it is not a real model.
DEFAULT_PRICES: dict[str, ModelPrice] = {
    "llama-3.3-70b-versatile": ModelPrice(input_per_million=0.59, output_per_million=0.79),
    "llama-3.1-8b-instant": ModelPrice(input_per_million=0.05, output_per_million=0.08),
    "gemini-2.5-flash": ModelPrice(input_per_million=0.30, output_per_million=2.50),
    "gemini-2.5-flash-lite": ModelPrice(input_per_million=0.10, output_per_million=0.40),
    "gemini-2.5-pro": ModelPrice(input_per_million=1.25, output_per_million=10.00),
    "gpt-4o-mini": ModelPrice(input_per_million=0.15, output_per_million=0.60),
    "gpt-4o": ModelPrice(input_per_million=2.50, output_per_million=10.00),
    "gpt-4.1-mini": ModelPrice(input_per_million=0.40, output_per_million=1.60),
    "gpt-4.1": ModelPrice(input_per_million=2.00, output_per_million=8.00),
    "text-embedding-3-small": ModelPrice(input_per_million=0.02, output_per_million=0.0),
    "mock-llm": ModelPrice(input_per_million=0.15, output_per_million=0.60),
}


class PriceTable:
    def __init__(self, prices: dict[str, ModelPrice] | None = None) -> None:
        self._prices = {k.lower(): v for k, v in (prices or DEFAULT_PRICES).items()}

    @classmethod
    def from_file(cls, path: str | None) -> PriceTable:
        prices = dict(DEFAULT_PRICES)
        if path:
            raw = json.loads(Path(path).read_text())
            prices.update({k: ModelPrice.model_validate(v) for k, v in raw.items()})
        return cls(prices)

    def lookup(self, model: str) -> ModelPrice | None:
        """Exact match first, then the longest known prefix (handles dated model versions)."""
        name = model.lower().removeprefix("models/")
        if name in self._prices:
            return self._prices[name]
        matches = [k for k in self._prices if name.startswith(k)]
        return self._prices[max(matches, key=len)] if matches else None

    def cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
        """Estimated USD cost, or None if the model is not in the table."""
        price = self.lookup(model)
        if price is None:
            return None
        return (
            prompt_tokens * price.input_per_million + completion_tokens * price.output_per_million
        ) / 1_000_000
