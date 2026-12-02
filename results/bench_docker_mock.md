### Benchmark: docker-mock-fastembed-0.90

- Model: `mock-llm` via `http://localhost:8510/v1`
- Workload: 300 requests drawn from 30 intents (79 unique phrasings), Zipf s=1.0, seed=7, concurrency=4
- Date: 2026-12-02 12:32:38 IST

| Metric | cache off | cache on |
|---|---|---|
| Requests (errors) | 300 (0) | 300 (0) |
| P50 latency (ms) | 1963.4 | 5.1 |
| P95 latency (ms) | 3225.9 | 2803.9 |
| P99 latency (ms) | 3370.8 | 3242.9 |
| Mean latency (ms) | 2103.7 | 547.7 |
| P50 latency hits / misses (ms) | None / 1963.4 | 3.9 / 2059.5 |
| Throughput (req/s) | 1.89 | 7.17 |
| Prompt + completion tokens | 13962 + 39068 | 3469 + 9990 |
| Estimated cost (USD) | 0.025535 | 0.006514 |
| Cache hit rate | 0.0% (exact 0, semantic 0) | 74.7% (exact 187, semantic 37) |
| Hits served for a different intent | 0 | 0 |

- P50 latency change: 99.7% lower with cache
- P95 latency change: 13.1% lower with cache
- Upstream tokens change: 74.6% fewer
