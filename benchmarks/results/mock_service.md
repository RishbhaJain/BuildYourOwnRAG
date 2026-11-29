# Mock service benchmark

This benchmark separates full mocked pipeline orchestration from warm-cache serving. It does not represent live model or OpenRouter latency.

| Mode | Requests | p50 latency | p95 latency | Throughput | Provider calls |
|---|---:|---:|---:|---:|---:|
| Cache bypassed | 1000 | 3.494 ms | 4.118 ms | 284.72 req/s | 1000 |
| Warm cache | 1000 | 3.475 ms | 4.496 ms | 278.30 req/s | 0 |
