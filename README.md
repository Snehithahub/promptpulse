# PromptPulse

An OpenAI-compatible LLM gateway that records the cost, latency and token use of every call with OpenTelemetry, scores answer quality with an LLM judge (faithfulness, answer relevance, context recall), and caches responses by exact match and by embedding similarity. It ships with a replay benchmark that measures what the cache actually saves on a workload of repeated and paraphrased questions.

## The problem and who has it

**Who:** teams that run LLM features in production (support bots, RAG assistants, internal copilots) and own their cost and reliability: the platform or ML engineers who get asked "why did the bill double?", "why is it slow today?" and "did the new prompt make answers worse?".

**Why it is hard today:**

- **Cost and latency are scattered.** Each service calls the provider directly. Token counts sit in response bodies that nobody keeps, provider dashboards show one account's total, and nobody can split spend by team, model or feature.
- **Quality is invisible.** Latency and errors are easy to graph. Whether answers are still grounded in the retrieved context after a prompt or model change is not, unless someone samples traffic and grades it.
- **Caching is a guess.** Support traffic repeats itself, so caching looks free. But a cache that serves an answer for a *different* question is worse than no cache, and the hit rate a semantic cache really gets depends on the embedding model and the threshold. Teams rarely measure either.

PromptPulse sits between applications and the LLM provider. Applications change only their base URL and API key. Everything that passes through is traced, priced, optionally scored and, where it is safe, cached.

## What it does

| concern | what PromptPulse does |
|---|---|
| **Proxy** | `POST /v1/chat/completions` (streaming and non-streaming), `POST /v1/embeddings` and `GET /v1/models`, OpenAI wire format. Requests are routed to an upstream by model-name glob (`PROMPTPULSE_UPSTREAMS`), with a default upstream from `LLM_*`. Presets for Groq, Gemini (OpenAI-compatible endpoint), OpenAI and Azure OpenAI (`api-key` header). Unknown request fields are forwarded untouched. |
| **Reliability** | Separate connect and read timeouts, retries with jittered exponential backoff on 408/409/425/429/5xx and network errors, `Retry-After` honoured (capped). Streams are retried only before the first byte. Upstream failures come back as OpenAI-shaped errors with a stable `code` (`timeout`, `network`, `http`, `protocol`, `routing`). An `Idempotency-Key` header makes a non-streaming request safe to retry: a repeat replays the stored response, a concurrent repeat gets 409, and a failed attempt releases the key. |
| **Tracing** | One OpenTelemetry span per request, with child spans for the cache lookup, the upstream call, the cache write and the judge run. Spans carry GenAI semantic-convention attributes (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, ...) plus tenant, cache status and cost. W3C `traceparent` is accepted from clients and propagated upstream. Spans are exported over OTLP (Jaeger in the compose stack). |
| **Metrics** | Prometheus metrics on `/metrics`: requests by status and cache status, end-to-end and upstream latency histograms, time to first token for streams, in-flight requests, retries, tokens by type, estimated spend (USD), tokens and spend saved by the cache, cache lookups by result, best semantic similarity, errors by type, judge scores and judge token spend. A provisioned Grafana dashboard shows them. |
| **Cost accounting** | Spend is estimated from the provider's `usage` block and a per-model price table (USD per 1M input and output tokens; longest-prefix match so dated model versions resolve; override or extend with `PROMPTPULSE_PRICING_FILE`). Streams ask the upstream for a usage chunk (`stream_options.include_usage`) and strip it again if the client did not ask for it. If the provider sends no usage, tokens are estimated (characters / 4) and the span is flagged `promptpulse.usage_estimated`. Unpriced models record `cost_usd = null` and an `unpriced_model` error, never a silent zero. |
| **Trace store** | Every request is written (off the hot path, through a bounded queue) to SQLite: tenant, model, status, cache status and similarity, latency, TTFT, tokens, cost, OTel trace id, and optionally the request, the answer, the retrieved contexts and a reference answer. `GET /traces` and `GET /traces/{id}` return them with their quality scores. `PROMPTPULSE_STORE_CONTENT=false` keeps metadata only. |
| **Quality scoring** | A sampled fraction of traffic (`PROMPTPULSE_JUDGE_SAMPLE_RATE`, or per request with `promptpulse.judge: true`) is scored in the background by an LLM judge. **Faithfulness**: the judge splits the answer into claims and marks each as supported or not by the contexts; the score is the supported fraction. **Answer relevance**: a 1-5 rubric rating mapped to 0-1, forced to 0 when the answer is noncommittal. **Context recall**: the judge splits the reference answer into statements and marks each as attributable to the contexts or not. The judge returns structured verdicts; the scores are computed in code. Judge output is parsed tolerantly (code fences, surrounding prose, trailing commas, Python literals, "yes"/"no", "4/5") and anything that still does not fit the schema is stored as a `parse_error`, never as a score. One retry with a correction prompt is made first. |
| **Batch evaluation** | `python -m promptpulse.eval_ragas` runs the Ragas implementations of the same three metrics over stored traces or a JSONL file and can write the scores back next to the judge's (`scorer = 'ragas'`), so the two can be compared. |
| **Cache** | Exact match first (SHA-256 of the scope and the whitespace-normalised last user message), then nearest-neighbour search on an embedding of that message, restricted to the same *scope*. The scope is a hash of tenant, model, system prompt, earlier turns, temperature and every other answer-changing parameter (`max_tokens`, `response_format`, `tools`, ...). Only requests with temperature at most 0.5 (an omitted temperature counts as the provider default 1.0), `n = 1`, no tools (configurable), a text-only last user turn are cached, and only complete answers (`finish_reason = "stop"`, non-empty, no tool calls). Backends: Redis 8 (HNSW vector index, cosine) or in-memory. Embedders: local `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX, no API cost), the upstream `/embeddings` endpoint, or a deterministic hashing embedder for tests. Entries expire after `PROMPTPULSE_CACHE_TTL_S`; `DELETE /v1/cache` flushes a tenant. A Redis outage fails open (requests go upstream and an error is counted). Clients can opt out per request with `x-promptpulse-cache: bypass`. |
| **Tenancy and auth** | Client API keys map to tenants. A tenant sees only its own traces and cache entries. An admin key can read across tenants. Keys are looked up by SHA-256 digest; the admin key is compared in constant time. |
| **Ops** | Typed settings (pydantic-settings), JSON logs with the OTel trace id, `/healthz` and `/readyz` (DB, Redis, cache index), a non-root Docker image with the embedding model baked in, health checks. |

## Architecture

```mermaid
flowchart LR
    APP[Applications<br/>OpenAI SDK / curl] -- "Bearer tenant key<br/>/v1/chat/completions" --> AUTH

    subgraph PP[PromptPulse :8510]
        AUTH[Auth: key to tenant] --> POL[Cache policy<br/>cacheable? scope + exact key]
        POL --> LOOK[Cache lookup<br/>exact, then KNN in scope]
        LOOK -- hit --> RESP[Response<br/>JSON or replayed SSE]
        LOOK -- miss / bypass --> UP[Upstream client<br/>routing, timeouts, retries]
        UP --> RESP
        UP -. "complete answer" .-> STORE[Cache write]
        RESP --> FIN[Finish: metrics, span,<br/>cost from price table]
        FIN --> Q[[Bounded queue]]
        Q --> BG[Background workers]
        BG --> J[LLM judge<br/>faithfulness, relevance,<br/>context recall]
    end

    UP --> LLM[LLM provider<br/>Groq / Gemini / OpenAI / Azure<br/>or MOCK :8511]
    J --> LLM
    LOOK <--> R[(Redis 8<br/>exact keys + HNSW index)]
    STORE --> R
    EMB[fastembed<br/>bge-small, local ONNX] --- LOOK
    BG --> DB[(SQLite<br/>traces + scores)]
    FIN -- OTLP spans --> JA[Jaeger :8515]
    PR[Prometheus :8513] -- scrape /metrics --> PP
    GR[Grafana :8514] --> PR
    EV[eval_ragas<br/>batch Ragas scoring] --> DB
    BE[bench.py<br/>replay benchmark] --> APP
```

Code map (`src/promptpulse/`):

| module | what it does |
|---|---|
| `app.py` | FastAPI app factory, routes, lifespan, `Overrides` injection points for tests |
| `proxy.py` | the request path: cache lookup, upstream call (JSON and streaming), cache write, idempotency, metrics, span and trace record |
| `upstream.py` | httpx client for OpenAI-compatible upstreams: model routing, timeouts, retries with backoff, trace-context propagation |
| `cache/policy.py` | which requests may be cached, and their scope and exact key |
| `cache/semantic.py`, `cache/store.py`, `cache/embedder.py` | exact + semantic lookup; Redis 8 and in-memory stores; fastembed, upstream and hashing embedders |
| `judge/` | judge prompts, the metric maths, tolerant output parsing, a small OpenAI-compatible judge client, and `parse_eval` (parsing robustness check) |
| `background.py`, `tracestore.py` | bounded queue and workers; SQLite traces and scores |
| `telemetry.py`, `logging_setup.py` | OTel tracer and meter (Prometheus reader, OTLP span exporter), JSON logs |
| `pricing.py`, `auth.py`, `config.py`, `models.py` | price table, tenant auth, typed settings with provider presets, boundary models |
| `bench.py`, `overhead.py`, `threshold_report.py`, `eval_ragas.py` | replay benchmark, per-call overhead, similarity-threshold analysis, Ragas batch evaluation |
| `mock_upstream.py`, `inprocess.py`, `loadgen.py` | the MOCK upstream with simulated latency, an in-process stack for tests and offline benchmarks, demo traffic |
| `data/workload.jsonl` | 30 payments-support intents with 100 hand-written phrasings (2-4 paraphrases each), used by the benchmark |

## Quickstart

### Docker

```bash
cp .env.example .env
docker compose up -d --build --wait
```

| service | host port | what it is |
|---|---|---|
| `promptpulse` | **8510** | the gateway. OpenAI-compatible API under `/v1`, plus `/traces`, `/metrics`, `/healthz`, `/readyz`, `/docs`. SQLite lives on the `promptpulse-data` volume. |
| `mock-llm` | **8511** | the MOCK upstream (see below). The default `.env` points the gateway and the judge at it, so the stack runs with no API key. |
| `redis` | 127.0.0.1:**8512** | Redis 8.2 with the query engine (vector search) |
| `prometheus` | **8513** | scrapes `promptpulse:8510/metrics` every 5 s |
| `grafana` | **8514** | dashboard *PromptPulse: LLM cost, latency and quality* (anonymous read access; admin password from `GRAFANA_ADMIN_PASSWORD`) |
| `jaeger` | **8515** | trace UI; PromptPulse exports spans to it over OTLP/HTTP on the compose network |

To fill the dashboards with traffic: `docker compose --profile demo up -d` starts `loadgen`, which sends a steady mix of cacheable, uncacheable and streaming requests with contexts and references. Stop everything with `docker compose down -v`.

**The MOCK upstream is not a model.** It returns deterministic placeholder text, simulates hosted-LLM latency (log-normal time to first token, median 0.45 s, then 80 tokens/s for 60-220 tokens), answers judge prompts with plausible JSON (5% of them malformed on purpose), and supports streaming, embeddings and tool calls. It exists so the whole pipeline can be run and measured without a key. Any quality score produced against it is meaningless.

**Using a real provider:** in `.env`, set `LLM_PROVIDER=groq`, `LLM_API_KEY=gsk_...` and empty `LLM_BASE_URL=` and `LLM_MODEL=` (the preset fills them in), then `docker compose up -d`.

### Local (uv)

```bash
uv sync --extra dev
docker compose up -d redis                       # or set PROMPTPULSE_CACHE_BACKEND=memory
uv run uvicorn promptpulse.mock_upstream:app --port 8511 &   # optional MOCK upstream
cp .env.example .env    # then set LLM_BASE_URL=http://localhost:8511/v1 and
                        # PROMPTPULSE_REDIS_URL=redis://localhost:8512/0 for a local run
uv run promptpulse      # http://localhost:8510
```

The first start with `PROMPTPULSE_EMBEDDER=fastembed` downloads the embedding model (about 67 MB) into `FASTEMBED_CACHE_PATH`. `PROMPTPULSE_EMBEDDER=hash` needs no download but only matches near-identical wording.

## Configuration

All settings are environment variables (or `.env`), typed and validated at startup. `.env.example` lists them with comments. The main groups:

- **Upstream:** `LLM_PROVIDER` (`groq`, `gemini`, `openai`, `azure`, `mock`, `custom`), `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`; extra upstreams routed by model glob in `PROMPTPULSE_UPSTREAMS` (JSON list); timeouts, retry count and backoff.
- **Tenants:** `PROMPTPULSE_TENANT_KEYS` (JSON `{"key": "tenant"}`), `PROMPTPULSE_ADMIN_KEY`, `PROMPTPULSE_REQUIRE_AUTH`.
- **Cache:** backend, semantic on/off, embedder and model, similarity threshold (default 0.90), TTL, maximum temperature, whether tool requests may be cached.
- **Judge:** enabled, sample rate, its own base URL / key / model (defaults to the `LLM_*` upstream; a stronger judge than the serving model is better), JSON mode, concurrency, timeout.
- **Storage and telemetry:** SQLite path, whether to store prompts and answers, queue size, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME`, `PROMPTPULSE_PRICING_FILE`, log level and format.

Redis must be at least 8.0 (or Redis Stack) and the cache must use database 0, because the query engine only indexes db 0.

**Getting a free Groq key:** sign up at https://console.groq.com, open *API Keys* and choose *Create API Key*. Put `LLM_PROVIDER=groq` and `LLM_API_KEY=gsk_...` in `.env`. The preset uses `https://api.groq.com/openai/v1` with `llama-3.3-70b-versatile`; set `LLM_MODEL=llama-3.1-8b-instant` for higher free-tier rate limits. For Gemini, use `LLM_PROVIDER=gemini` with a Google AI Studio key; for Azure OpenAI, set `LLM_PROVIDER=azure`, `LLM_BASE_URL=https://<resource>.openai.azure.com/openai/v1` and `LLM_MODEL=<deployment>`.

**Prices** in `src/promptpulse/pricing.py` are list prices at the time of writing and change often. Check the provider's pricing page and override them with a JSON file:

```json
{"llama-3.3-70b-versatile": {"input_per_million": 0.59, "output_per_million": 0.79}}
```

## API examples (curl)

```bash
K='Authorization: Bearer pp-demo-key'

# 1. a chat completion; the response headers say what PromptPulse did
curl -si localhost:8510/v1/chat/completions -H "$K" -H 'Content-Type: application/json' -d '{
  "model": "mock-llm", "temperature": 0,
  "messages": [{"role": "user", "content": "How long does a refund take?"}]}' \
  | grep -i '^x-promptpulse'
# x-promptpulse-cache: miss
# x-promptpulse-trace-id: 0c2e...

# 2. the same request again: served from the cache, usage reported as 0 billed tokens
#    x-promptpulse-cache: hit, x-promptpulse-cache-kind: exact, x-promptpulse-cache-source: 0c2e...

# 3. RAG request with contexts and a reference, forced through the judge
curl -s localhost:8510/v1/chat/completions -H "$K" -H 'Content-Type: application/json' -d '{
  "model": "mock-llm", "temperature": 0,
  "messages": [{"role": "user", "content": "Can I refund part of a payment?"}],
  "promptpulse": {"contexts": ["Partial refunds are supported up to the captured amount."],
                  "reference": "Yes, up to the captured amount.", "judge": true}}' | jq .usage

# 4. traces and scores (a tenant sees only its own)
curl -s "localhost:8510/traces?limit=5&cache=miss" -H "$K" | jq '.items[] | {id, latency_ms, cost_usd, scores}'
curl -s localhost:8510/traces/<trace-id> -H "$K" | jq '.score_details'

# 5. streaming
curl -sN localhost:8510/v1/chat/completions -H "$K" -H 'Content-Type: application/json' \
  -d '{"model": "mock-llm", "stream": true, "temperature": 0,
       "messages": [{"role": "user", "content": "When do I get my settlements?"}]}'

# 6. skip the cache for one request; make a request safe to retry
curl -s ... -H 'x-promptpulse-cache: bypass'
curl -s ... -H 'Idempotency-Key: order-1234-summary'

# 7. flush this tenant's cache; metrics; probes
curl -s -X DELETE localhost:8510/v1/cache -H "$K"
curl -s localhost:8510/metrics | grep promptpulse_cost
curl -s localhost:8510/readyz
```

With the OpenAI Python SDK, only the base URL and key change; PromptPulse options go in `extra_body`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8510/v1", api_key="pp-demo-key")
resp = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    temperature=0,
    messages=[{"role": "user", "content": "How long does a refund take?"}],
    extra_body={"promptpulse": {"contexts": ["Refunds take 5-7 working days."], "judge": True}},
)
```

Errors use the OpenAI shape: `{"error": {"message", "type", "code"}}`, with 400 for invalid requests and unrouted models, 401 for bad keys, 409 for an idempotency key that is in progress, and the upstream's status (or 502/504) for upstream failures.

## Results (measured)

All numbers below were measured on the development laptop (Intel Core i5-1335U, 12 threads, Python 3.12, Docker Compose v5.1) on 2026-12-02. Raw outputs are in `results/`. **No real LLM was called for any of them. Wherever latency appears, the LLM latency was simulated by the MOCK upstream** (log-normal time to first token with a 0.45 s median, then 80 tokens/s), so the absolute latencies say nothing about any real provider. What they do show is how much of that latency, and of the token spend, the cache removes on this workload.

### Cache replay benchmark (Docker stack, simulated LLM latency)

`uv run python -m promptpulse.bench --base-url http://localhost:8510/v1 --api-key pp-demo-key --model mock-llm --requests 300 --concurrency 4 --out results/bench_docker_mock.json`

The full Docker stack: PromptPulse with Redis 8 (HNSW index), fastembed `BAAI/bge-small-en-v1.5`, similarity threshold 0.90, real HTTP. The workload is 300 requests drawn from the 30 bundled intents with Zipf popularity (s = 1.0, seed 7), which gave 79 distinct phrasings. The same 300 requests were sent twice at concurrency 4: once with `x-promptpulse-cache: bypass`, then again after flushing the tenant's cache, so the second pass starts cold. Latency is client-side wall time per request.

| | cache off | cache on |
|---|---:|---:|
| P50 latency | 1963 ms | 5.1 ms |
| P95 latency | 3226 ms | 2804 ms |
| P99 latency | 3371 ms | 3243 ms |
| Mean latency | 2104 ms | 548 ms |
| P50 of hits / of misses | n/a / 1963 ms | 3.9 ms / 2060 ms |
| Throughput | 1.89 req/s | 7.17 req/s |
| Upstream tokens (prompt + completion) | 13,962 + 39,068 | 3,469 + 9,990 |
| Estimated spend (mock-llm priced at 0.15 / 0.60 USD per 1M) | 0.0255 USD | 0.0065 USD |
| Cache hit rate | 0% | **74.7%** (187 exact, 37 semantic) |
| Hits answered with a different intent's response | | **0 of 224** |

How to read it:
- **Upstream tokens fell by 74.6%** and **P50 latency by 99.7%**, because three quarters of the requests never reached the upstream. A hit costs about 4 ms at the median (exact-key read, or embedding plus a KNN query in Redis).
- **P95 fell only 13.1%.** At a 75% hit rate the slowest 5% of requests are still misses, so the tail is the upstream's tail. A cache does not fix tail latency unless the hit rate is above 95%.
- **Most hits are exact repeats.** With 79 distinct phrasings in 300 requests, at most 221 requests can be repeats of an earlier phrasing; 187 were served as exact hits. The others were either in flight at the same time as their first copy (the cache is written after the response), or matched semantically, because a phrasing whose first occurrence was itself a semantic hit is never stored under its own key. Semantic matching produced 37 hits in total. Every hit was traced back (via `x-promptpulse-cache-source`) to the request that populated the entry, and none came from a different intent.
- The hit rate depends almost entirely on how often the workload repeats itself. This workload is synthetic and Zipf-skewed by design.

### Similarity threshold analysis (no LLM involved)

`uv run python -m promptpulse.threshold_report` embeds all 100 phrasings in the workload with bge-small and compares every pair: 120 same-intent (paraphrase) pairs and 4,830 different-intent pairs.

| threshold | paraphrase pairs that would match | different-intent pairs that would match |
|---:|---:|---:|
| 0.80 | 63.3% | 26 |
| 0.85 | 33.3% | 3 |
| 0.88 | 21.7% | 1 |
| **0.90 (default)** | **11.7%** | **0** |
| 0.92 | 5.0% | 0 |
| 0.95 | 0.8% | 0 |

The median paraphrase pair scores 0.82, while the closest different-intent pair scores 0.895 ("What paperwork is required to activate my merchant account?" against "When will my merchant account be activated?"). So with this embedding model there is no threshold that catches most paraphrases without also serving wrong answers. This is why the default is 0.90 and why most of the benchmark's hits are exact. A stronger embedding model, or a re-ranking check before serving a semantic hit, is the way to raise semantic recall (roadmap).

### Per-call overhead (in-process, zero-latency MOCK)

`uv run python -m promptpulse.overhead --requests 1000 --warmup 50` sends 1,000 sequential requests per mode, with PromptPulse and the MOCK upstream on one event loop over `httpx.ASGITransport` (the mock's simulated latency is set to zero). This measures PromptPulse's own processing (validation, routing, cache policy, spans, metrics, queueing the trace row), not network hops. It uses the in-memory cache and the hashing embedder, not Redis or fastembed. Two runs back to back:

| mode | p50 run 1 | p50 run 2 | p95 run 1 | p95 run 2 |
|---|---:|---:|---:|---:|
| direct to the mock (baseline) | 0.24 ms | 0.24 ms | 0.38 ms | 0.34 ms |
| through PromptPulse, cache bypassed, tracing off | 1.39 ms | 1.53 ms | 2.46 ms | 2.59 ms |
| through PromptPulse, cache bypassed | 1.60 ms | 1.89 ms | 3.12 ms | 2.79 ms |
| through PromptPulse, cache miss (lookup, embed, store) | 3.61 ms | 3.26 ms | 5.11 ms | 6.38 ms |
| through PromptPulse, cache hit | 1.09 ms | 1.18 ms | 1.43 ms | 2.25 ms |

So the proxy adds about **1.4-1.6 ms at the median** per call on this machine, of which **OpenTelemetry tracing is about 0.2-0.35 ms**. A cache miss adds roughly another 1.5-2 ms for the lookup and the write. These are small against LLM latencies of hundreds of milliseconds, but they are single-client, in-process numbers: throughput under concurrency and the cost of the extra network hop were not measured.

### Judge output parsing

`uv run python -m promptpulse.judge.parse_eval` runs 40 labelled raw judge replies (`src/promptpulse/data/judge_outputs.jsonl`) through the real scoring path with a scripted judge: 23 that must parse to a known score (fenced JSON, prose around the JSON, trailing commas, Python literals, "yes"/"no", "4/5", "3.4", alias field names, braces inside strings), 2 valid replies with nothing to score, and 15 that must be rejected (truncated JSON, prose only, empty, a top-level array, missing fields, "maybe", single-quoted pseudo-JSON, a wrong schema, a boolean rating).

- **40/40 cases** end in the expected outcome, and **no malformed reply produces a score.**
- The first run found a real bug: `{"rating": true}` was coerced by pydantic to 1 and stored as a relevance score of 0.0. Boolean ratings are now rejected.
- The corpus was written together with the parser, so this is a regression check for known failure modes, not an estimate of how often an unknown judge model will produce unparseable output.

### Tests and live checks

- `uv run pytest`: **115 passed** offline in about 2 s; 9 more are skipped without services.
- The 5 Redis tests (`-m redis`) passed against the compose Redis 8.2.2, and the 4 Docker tests (`-m docker`) passed against the running stack: probes, 401 without a key, a chat request that misses, then hits the cache with 0 billed tokens, is stored with cost and three judge scores (from the MOCK judge, so the values are meaningless), is invisible to another tenant and visible to the admin key, plus a streamed response.
- `uv run ruff check .` and `uv run ruff format --check .` report no issues.
- In the running stack, Prometheus showed the `promptpulse` target up, Grafana loaded the provisioned 14-panel dashboard, and Jaeger received spans from service `promptpulse`.
- The Ragas batch evaluation (`eval_ragas`, Ragas 0.4.4) ran end to end against the MOCK upstream on `examples/ragas_sample.jsonl` (5 samples, 3 metrics, no errors). This only shows the plumbing works; the scores are meaningless and are not reported.

### Results: pending a live run

There was no working LLM key on the build machine, so none of the following has been measured:

- **The cache benchmark against a real model** (latency distribution, real token counts, real spend):
  ```bash
  # .env: LLM_PROVIDER=groq, LLM_API_KEY=gsk_..., LLM_BASE_URL= , LLM_MODEL=llama-3.1-8b-instant
  docker compose up -d --build --wait
  uv run python -m promptpulse.bench --base-url http://localhost:8510/v1 --api-key pp-demo-key \
      --model llama-3.1-8b-instant --requests 200 --concurrency 2 --rps 0.5 \
      --label live-groq --out results/bench_live_groq.json
  ```
- **The judge on real answers, and its agreement with Ragas** on the same traces:
  ```bash
  # same .env; optionally PROMPTPULSE_JUDGE_MODEL=llama-3.3-70b-versatile
  docker compose --profile demo up -d            # loadgen sends requests with contexts + references
  # after a few minutes:
  docker compose cp promptpulse:/app/data/promptpulse.db data/live.db
  LLM_PROVIDER=groq LLM_API_KEY=gsk_... uv run --extra eval python -m promptpulse.eval_ragas \
      --source db --db data/live.db --limit 50 --write-db --out results/ragas_live.json
  ```
  Then compare `scorer = 'judge'` and `scorer = 'ragas'` rows per trace in `data/live.db`.
- **Judge parse-failure rate for a given judge model**: the `promptpulse_judge_evaluations_total{outcome="parse_error"}` metric during the run above.

## Tests and evaluation

```bash
uv sync --extra dev
uv run pytest                     # offline: no keys, no network, no services
uv run ruff check . && uv run ruff format --check .

# Redis 8 store tests (vector index, KNN, TTL, flush)
docker compose up -d redis
PROMPTPULSE_TEST_REDIS_URL=redis://localhost:8512/0 uv run pytest -m redis

# against the Docker stack
docker compose up -d --build --wait
PROMPTPULSE_E2E_URL=http://localhost:8510 uv run pytest -m docker

# measurements (see Results)
uv run python -m promptpulse.judge.parse_eval
uv run python -m promptpulse.overhead --requests 1000
uv run python -m promptpulse.threshold_report
uv run python -m promptpulse.bench --base-url http://localhost:8510/v1 --api-key pp-demo-key --requests 300
uv run python -m promptpulse.bench --in-process --requests 300      # no Docker, memory cache
```

What the suite covers:

- **Proxy, through the real FastAPI app** (in-process, against the MOCK upstream or a scripted httpx transport): pass-through and header handling; trace records, token and cost accounting, estimated usage, unpriced models; Prometheus counters and histograms.
- **Cache correctness:** exact and semantic hits; whitespace normalisation; misses whenever model, temperature, parameters, system prompt or history differ; tenant isolation; every bypass reason; truncated, tool-call, empty and error responses never cached; flush and TTL expiry return a fresh upstream answer (no stale answers); a cache outage fails open; streaming responses cached and replayed as SSE.
- **Failure paths:** retry then success, `Retry-After`, retries exhausted, no retry on 4xx, timeouts (504), connection errors (502), invalid JSON, a stream cut mid-way (502 trace, partial answer not cached), unroutable models, validation errors; idempotency replay, in-progress conflict and release after failure.
- **Judge:** metric maths with a scripted judge, the correction retry, persistent bad output stored as `parse_error`, judge LLM failures per metric, the parsing corpus, the HTTP judge client's retries and error handling, scores and judge metrics landing on stored traces, no judging when content storage is off.
- **Auth and config:** tenant from key (header ignored), cross-tenant trace access, admin scope, provider presets, Azure header, blank env values, JSON env values, secrets not in `repr`; price-table lookup and override.
- **Storage, queue, tools:** SQLite round trips, a full background queue drops and counts, a failing item does not kill the worker; the benchmark end to end in-process (every repeated phrasing must hit, no wrong-intent hits); the overhead tool; Ragas helper functions with stub metrics.
- **Redis** (marker `redis`) and **Docker** (marker `docker`) tests, skipped unless their environment variables are set.

## CI

`.github/workflows/ci.yml` runs on every push and pull request:

1. **test:** `uv sync --frozen --extra dev`, `ruff check`, `ruff format --check`, `pytest` with a Redis 8.2 service container (so the `redis` tests run), then the judge parsing check and a short overhead run.
2. **e2e:** `docker compose up -d --build --wait` with `.env.example` (MOCK upstream), the `docker` tests, then `docker compose down -v`.

CI needs no LLM key.

## Design decisions and trade-offs

- **A gateway, not an SDK wrapper.** Applications in any language get tracing, cost and caching by changing a base URL. The price is a network hop and one more service to run. The in-process overhead is measured above; the network hop is not.
- **Scores are computed in code, not asked for.** The judge returns per-claim or per-statement verdicts and a 1-5 rating; the fractions are computed by PromptPulse. Asking a model for "a faithfulness score from 0 to 1" gives poorly calibrated numbers and no way to see why. The reasons (for example the unsupported claims) are stored with each score.
- **A parse failure is not a low score.** Malformed judge output becomes a `parse_error` row and an `outcome="parse_error"` metric. Treating it as 0 would make a flaky judge look like a quality regression.
- **Judging is sampled and off the hot path.** Scoring costs one to three judge calls per sampled request. It runs in background workers behind a bounded queue; when the queue is full, items are dropped and counted rather than slowing down traffic.
- **The cache scope is conservative.** Anything that can change the answer is part of the scope hash, so a semantic match can only ever be between two last-user-messages in otherwise identical requests. This gives up hits (for example the same question with a different `max_tokens`) to rule out a class of wrong answers.
- **The threshold is set from data, high by default.** On the bundled workload, bge-small puts some different-intent pairs at 0.85-0.895 similarity while most paraphrase pairs sit below 0.90 (see Results). The default 0.90 had zero cross-intent matches in that analysis but catches few paraphrases. Lowering it buys hit rate at the cost of serving wrong answers; the benchmark's wrong-intent counter is there to measure exactly that on your own workload.
- **Local embeddings.** fastembed runs bge-small on CPU inside the gateway, so lookups cost no API calls and no data leaves the host. An upstream embedding model is one setting away when better paraphrase recall is worth the cost.
- **Fail open on the cache, fail closed on auth.** A Redis outage sends traffic upstream (counted as an error). A missing or unknown key is a 401.
- **SQLite for traces.** One file, WAL mode, writes batched off the request path. It is enough for one gateway replica and for the evaluation workflow; several replicas need a shared database (roadmap).
- **Metrics in process memory.** The OTel Prometheus reader keeps metrics per process, so the server runs one uvicorn worker per container and scales with replicas.

## Limitations

- **No live-LLM numbers yet.** Every latency and cache number above uses the MOCK upstream with simulated latency. Real providers have different latency distributions, rate limits and token counts.
- **Judge quality is unvalidated.** The judge has not been compared with human labels or with Ragas on real answers (see pending results). Small judge models are known to be lenient on faithfulness.
- **The workload is small and hand-written:** 30 intents and 100 phrasings in one domain. Hit rates on real traffic depend on how often users repeat themselves.
- **Semantic matching uses only the last user message** (inside a scope that includes the earlier turns), and the default embedding model is English-only.
- **Prices are a static table** and must be kept current. Costs are estimates from token counts, not invoices.
- **Idempotency covers non-streaming requests** and needs the cache store (Redis or memory) to be enabled.
- **Single-replica storage:** SQLite traces and per-process metrics. The cache in Redis is shared across replicas.
- **No PII redaction** of stored prompts and answers; use `PROMPTPULSE_STORE_CONTENT=false` where that matters.

## Roadmap

1. A live run against Groq: the cache benchmark, the judge on real answers, and judge-versus-Ragas agreement (commands above).
2. A small human-labelled set to calibrate the judge, and judge-versus-judge agreement across models.
3. Postgres for traces and scores, for multiple replicas and longer retention.
4. Per-tenant budgets and rate limits, with alerts on spend and on quality-score drops.
5. Threshold tuning per scope from logged near-misses, and an optional re-ranking check before serving a semantic hit.
6. PII redaction before traces are stored.

## License

MIT. See [LICENSE](LICENSE).
