"""Demo traffic generator: keeps a steady mix of requests flowing through the proxy so the
Grafana dashboards have data. Used by the `demo` compose profile against the MOCK upstream.

    python -m promptpulse.loadgen --base-url http://localhost:8510/v1 --rps 2
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random

import httpx

from promptpulse.bench import DEFAULT_SYSTEM, build_workload, load_intents

log = logging.getLogger("promptpulse.loadgen")


def _contexts(intent: str) -> list[str]:
    topic = intent.replace("_", " ")
    return [
        f"Help centre article on {topic}: merchants can manage {topic} from the dashboard.",
        f"Policy note on {topic}: processing times depend on the bank and the payment method.",
    ]


async def _send(client: httpx.AsyncClient, key: str, model: str, intent: str, text: str) -> None:
    rng = random.random()
    body: dict = {
        "model": model,
        "temperature": 0.9 if rng < 0.1 else 0,  # ~10% are not cacheable (high temperature)
        "stream": rng > 0.75,
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM},
            {"role": "user", "content": text},
        ],
        "promptpulse": {
            "contexts": _contexts(intent),
            "reference": f"The answer explains {intent.replace('_', ' ')} for merchants.",
        },
    }
    try:
        resp = await client.post(
            "/chat/completions", json=body, headers={"authorization": f"Bearer {key}"}
        )
        if body["stream"]:
            await resp.aread()
    except httpx.HTTPError as exc:
        log.warning("request failed: %s", type(exc).__name__)


async def run(args: argparse.Namespace) -> None:
    keys = [k.strip() for k in args.api_keys.split(",") if k.strip()]
    intents = load_intents()
    async with httpx.AsyncClient(base_url=args.base_url.rstrip("/"), timeout=120) as client:
        tasks: set[asyncio.Task[None]] = set()
        round_no = 0
        while args.rounds == 0 or round_no < args.rounds:
            for q in build_workload(intents, 100, seed=round_no):
                task = asyncio.create_task(
                    _send(client, random.choice(keys), args.model, q.intent, q.text)
                )
                tasks.add(task)
                task.add_done_callback(tasks.discard)
                await asyncio.sleep(random.expovariate(args.rps))
            round_no += 1
        await asyncio.gather(*tasks)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description="PromptPulse demo traffic generator")
    p.add_argument(
        "--base-url", default=os.environ.get("LOADGEN_BASE_URL", "http://localhost:8510/v1")
    )
    p.add_argument("--api-keys", default=os.environ.get("LOADGEN_API_KEYS", "pp-demo-key"))
    p.add_argument("--model", default=os.environ.get("LOADGEN_MODEL", "mock-llm"))
    p.add_argument("--rps", type=float, default=float(os.environ.get("LOADGEN_RPS", "2")))
    p.add_argument("--rounds", type=int, default=int(os.environ.get("LOADGEN_ROUNDS", "0")))
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
