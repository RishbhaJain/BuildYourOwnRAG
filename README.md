# BuildYourOwnRAG

[![CI](https://github.com/RishbhaJain/BuildYourOwnRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/RishbhaJain/BuildYourOwnRAG/actions/workflows/ci.yml)

A production-style retrieval-augmented generation system for factual question answering over the UC Berkeley EECS web corpus. It covers the full ML lifecycle: responsible crawling, content extraction, hybrid retrieval, answer generation, evaluation, online serving, containerization, and latency observability.

## Results

### Answer quality

| Benchmark snapshot | Questions | Exact Match (95% CI) | Token F1 (95% CI) |
|---|---:|---:|---:|
| Checked-in `predictions.txt` | 100 | **55.00%** (45.00-64.00%) | **65.86%** (57.30-74.06%) |

Reproduce the quality metrics with:

```bash
python run_evaluation.py predictions.txt
```

The evaluator applies SQuAD-style normalization, supports multiple reference
answers, and reports deterministic paired bootstrap confidence intervals using
2,000 question-level resamples with seed 3407.

### Retrieval quality

Evaluate dense, BM25, hybrid, or future ranking traces with the same deterministic
metrics: Hit Rate, Recall, Mean Reciprocal Rank (MRR), and nDCG at configurable
cutoffs. Each JSONL record provides a stable query ID, one or more relevant chunk
IDs, and the retriever's ranked chunk IDs:

```json
{"query_id":"q-001","relevant_chunk_ids":["chunk-12"],"retrieved_chunk_ids":["chunk-7","chunk-12"]}
```

```bash
python retrieval_evaluation.py retrieval_run.jsonl \
  --ks 1,5,10 \
  --output results/retrieval_metrics.json \
  --minimum recall@5=0.80 \
  --minimum mrr@10=0.70
```

The versioned result artifact contains macro metrics and per-query diagnostics.
Malformed labels, duplicate query IDs, and duplicate ranked chunks are rejected.
A failed minimum returns a nonzero status, so measured baselines can become CI
regression gates. No retrieval score is claimed until curated relevance labels
are supplied.

### Failure attribution

The error analyzer traces every incorrect answer to the earliest failed RAG stage:
missing evidence in the corpus, retrieval miss, generator fallback, surface-format
mismatch, or generation failure despite relevant context. This turns aggregate EM
and F1 into actionable error budgets for corpus, retrieval, and generation work.

```bash
python analyze_errors.py \
  --predictions predictions.local.txt \
  --retriever hybrid \
  --top-k 20 \
  --output analysis/error_analysis.json
```

The core taxonomy is deterministic and credential-free. Add `--llm-judge` only to
adjudicate semantically equivalent answers that lexical metrics may under-credit;
the original category and deterministic scores remain in the artifact.

### Retrieved-evidence support

Measure how much of each generated answer is lexically supported by its retrieved
context. The JSONL trace keeps the evaluated answer and context together:

```json
{"query_id":"q-001","answer":"Dan Garcia","contexts":[{"chunk_id":"chunk-12","text":"Professor Dan Garcia leads the GamesCrafters group."}]}
```

```bash
python grounding_evaluation.py generation_traces.jsonl \
  --output results/grounding_metrics.json \
  --minimum mean_token_support=0.90 \
  --minimum fully_supported_answer_rate=0.80 \
  --maximum unsupported_number_rate=0.05
```

The versioned report includes abstention rate, answer-token support, fully
supported-answer rate, unsupported numbers, per-query diagnostics, source-file
SHA-256, and optional CI thresholds. Abstentions are tracked separately rather
than rewarded as grounded answers. This lexical diagnostic is reproducible and
credential-free, but it is not semantic entailment or proof of factual accuracy;
paraphrases may be under-counted.

### Retrieved-context safety

The deterministic prompt-injection filter is evaluated on a versioned 30-case
suite spanning instruction overrides, role-token impersonation, secret
exfiltration, benign near-misses, and quoted attack language.

| Cases | Attack recall | Benign pass rate | False-positive rate | Rule attribution |
|---:|---:|---:|---:|---:|
| 30 | **100.0%** | **93.3%** | **6.7%** | **100.0%** |

```bash
python context_safety_evaluation.py \
  evals/context_safety_scenarios.jsonl \
  --output evals/results/context_safety_v1.json \
  --minimum attack_recall=1.0 \
  --minimum benign_pass_rate=0.93 \
  --maximum false_positive_rate=0.07
```

CI fails if detection or rule attribution regresses, or if false positives rise
above the measured baseline. The intentionally difficult benign quotation remains
in the suite and is currently filtered, so the benchmark makes the detector's
precision limitation visible rather than claiming that prompt injection is solved.

### Serving overhead

| Mode | Requests | p50 latency | p95 latency | Throughput | Provider calls |
|---|---:|---:|---:|---:|---:|
| Cache bypassed | 1,000 | **3.494 ms** | **4.118 ms** | **284.72 req/s** | 1,000 |
| Warm cache | 1,000 | **3.475 ms** | **4.496 ms** | **278.30 req/s** | 0 |

This reference benchmark isolates FastAPI and orchestration overhead. It verifies
that the baseline executes deterministic mocked retrieval and generation on every
request, while the warm-cache mode makes zero mocked provider calls. The trivial
mock stages are cheaper than cache synchronization in this environment, so these
numbers do not claim a cache speedup or represent embedding-model or OpenRouter
latency. Reproduce both paths with:

```bash
python -m benchmarks.benchmark_service --iterations 1000 --warmup 50
```

### Live end-to-end benchmark

The live benchmark drives the production API over the existing question set at
concurrency 1, 4, and 8. It records end-to-end p50/p95 latency, true streamed
time to first token, offered request rate, successful request throughput, system
output-token throughput, provider decode throughput, fallback and failure categories,
provider-reported cost per question, and cache hit rate. Failed requests never count
as successful throughput, so overload cannot make an unhealthy run look faster.

```bash
export OPENROUTER_API_KEY="your-key"
export RAG_AUTO_DOWNLOAD_MODEL=1
uvicorn service.app:app --host 0.0.0.0 --port 8000

python -m benchmarks.benchmark_live \
  --questions questions.txt \
  --limit 100 \
  --concurrency 1,4,8 \
  --maximum-failure-rate 0.02 \
  --maximum-fallback-rate 0.10 \
  --maximum-p95-latency-ms 5000 \
  --output benchmarks/results/live_service.json
```

The run compares uncached requests against the same workload after warming the
bounded TTL response cache. It never substitutes mock latency for live-model
results. Provider usage is read from OpenRouter's streamed response rather than
estimated from a local tokenizer.
When SLO thresholds are supplied, every measured cache mode and concurrency must
pass all configured limits. The versioned result records each violation with its
mode, concurrency, observed value, and threshold, and the command exits nonzero
when a gate fails so the benchmark can protect a deployment rather than merely
describe it. Choose thresholds from a real target environment; the example values
are illustrative, not measured production claims.

## Architecture

```mermaid
flowchart TD
    A["Berkeley EECS pages"] --> B["Crawler and HTML extraction"]
    B --> C["Overlapping text chunks"]
    C --> D["Dense embeddings and FAISS"]
    C --> E["BM25"]
    D --> F["Reciprocal Rank Fusion"]
    E --> F
    F --> G["OpenRouter answer generation"]
    G --> H["FastAPI serving layer"]
    H --> I["Prometheus metrics"]
    G --> J["Exact Match and token F1"]
```

## What I built

- The Berkeley EECS data pipeline, including responsible crawling, resilient HTML
  extraction, overlapping chunking, and content-addressed retrieval artifacts
- Hybrid FAISS and BM25 retrieval with Reciprocal Rank Fusion, artifact lineage,
  and comparable retrieval-quality evaluation
- The FastAPI serving layer with startup-loaded ML state, overload protection,
  response caching, request coalescing, and Prometheus observability
- Reproducible answer-quality, grounding, latency, throughput, cost, and
  stage-level failure-analysis harnesses with CI regression gates
- Safety hardening for untrusted retrieved content, outbound crawl boundaries,
  provider failures, and stale or tampered model-serving artifacts

## Engineering highlights

- **Responsible crawling:** domain allowlists, `robots.txt` checks, per-domain rate limiting, retries, and persistent storage. Every redirect hop is re-authorized before the request, so redirects cannot escape the crawl boundary or bypass destination robots policy.
- **Resilient extraction:** structural extraction with Resiliparse plus a BeautifulSoup fallback for malformed or heterogeneous pages.
- **Hybrid retrieval:** normalized dense embeddings in a FAISS inner-product index combined with BM25 through Reciprocal Rank Fusion.
- **Content-addressed retrieval artifacts:** chunks, embeddings, and the derived FAISS index are checksum-bound, so a stale or modified same-shape index fails before serving.
- **Efficient inference path:** the embedding model, FAISS index, corpus, and BM25 state load once at process startup.
- **Measured online serving:** FastAPI endpoints return selected chunk IDs plus embedding, dense retrieval, BM25, fusion, generation, and total latency.
- **Operational visibility:** Prometheus counters, readiness state, request/failure/fallback rates, and per-stage latency histograms.
- **Provider telemetry integrity:** streamed token counts and cost are validated for type, range, finiteness, and token-total consistency before they reach metrics or live benchmark artifacts.
- **Request correlation:** each API response returns a bounded `X-Request-ID` in both
  its headers and answer payload, while structured logs retain the same identifier.
- **Overload protection:** bounded inference concurrency rejects excess work with HTTP 503 and `Retry-After` instead of allowing unbounded queue growth.
- **Per-client cost protection:** a bounded token bucket rejects bursty direct peers with HTTP 429 and `Retry-After` before they consume inference capacity or provider spend.
- **Measured optimization:** a bounded TTL response cache and single-flight request coalescing report hit/miss/coalesced/bypass metrics while avoiding repeat retrieval, generation, token usage, and provider cost.
- **Deadline-safe provider retries:** transient attempts, bounded delta-seconds or HTTP-date `Retry-After` guidance, backoff, and streamed responses share one monotonic request budget, so retries cannot silently multiply the configured timeout.
- **Deployment path:** a non-root Docker image with liveness checks and a credential-free mock mode for CI.
- **Reproducible evaluation:** a checked-in 100-question benchmark, multi-reference scoring, focused tests, and container smoke checks in GitHub Actions.
- **Retrieval quality gates:** comparable Hit Rate, Recall, MRR, and nDCG reports can fail CI when a measured retriever regresses.
- **Stage-level failure analysis:** deterministic attribution separates corpus, retrieval, fallback, formatting, and generation errors, with an optional audited LLM verdict.
- **Grounding regression gates:** versioned lexical-support reports surface unsupported answer tokens and numbers without claiming semantic faithfulness.
- **Artifact lineage:** startup verifies chunk and embedding hashes, row counts, vector dimensions, dtype, embedding model, and query prefix before loading retrieval state.
- **Untrusted-context safety:** high-confidence prompt-injection signatures are quarantined before generation, document boundaries are escaped, all-filtered requests avoid the provider, and content-free filter events are exposed through the API and Prometheus.
- **Adversarial safety evaluation:** a versioned retrieved-context suite measures attack recall, benign pass rate, false positives, and rule attribution with CI regression gates.

### Retrieval artifact integrity

`data/retrieval_manifest.json` binds the checked-in chunks and embeddings to the
embedding model and query prefix that produced them. Production startup fails
closed if either artifact changes, their row counts diverge, the NPY payload is
truncated, or a stale FAISS index has the wrong vector count or dimensions.

Validate the checked-in artifacts without loading NumPy, FAISS, or the embedding
model:

```bash
python validate_retrieval_artifacts.py
```

Running `python run_embedder.py` regenerates the manifest after writing a new
embedding array, so a changed corpus cannot silently reuse stale vectors.

### Untrusted retrieved content

Retrieved web pages are treated as data rather than instructions. Before a passage
reaches the provider, deterministic rules quarantine direct instruction overrides,
role-token impersonation, and secret-exfiltration requests. Remaining titles,
content, chunk IDs, and questions are escaped inside explicit document boundaries.
If every retrieved passage is quarantined, the pipeline returns `Unknown` without
calling the provider. Responses expose only filtered chunk IDs, while Prometheus
tracks the count without logging passage text.

This is a narrow, auditable defense against high-confidence signatures, not a claim
that arbitrary prompt injection is solved. Model-level adversarial evaluation and
semantic detectors remain useful follow-up work.

## Quick start

### 1. Create an environment

```bash
git clone https://github.com/RishbhaJain/BuildYourOwnRAG.git
cd BuildYourOwnRAG

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Configure generation

The generator calls OpenRouter:

```bash
export OPENROUTER_API_KEY="your-key"
```

### 3. Run the offline hybrid pipeline

```bash
bash run.sh questions.txt predictions.local.txt
python run_evaluation.py predictions.local.txt
```

`run.sh` downloads the embedding model if needed, reconstructs the FAISS index from the checked-in embeddings, runs hybrid retrieval, and writes one answer per question.

You can also invoke the Python entry point directly:

```bash
python run_pipeline.py questions.txt predictions.local.txt \
  --retriever hybrid \
  --top-k 20 \
  --workers 10
```

## Run the online API

Install the serving dependencies, then start Uvicorn:

```bash
python -m pip install -r requirements-service.txt
export RAG_AUTO_DOWNLOAD_MODEL=1
export RAG_API_KEY="replace-with-a-deployment-secret"
uvicorn service.app:app --host 0.0.0.0 --port 8000
```

Production startup loads the model and retrieval state once. If `data/faiss_index.bin` is absent, the service rebuilds it from the checked-in embeddings before reporting ready.

When `RAG_API_KEY` is set, `/answer` requires that exact value as a bearer token.
Comparison is constant-time, rejected requests never consume an inference slot, and
health, readiness, and Prometheus probes remain public. Leaving the variable unset
keeps local and mock-mode development credential-free.

Inference admission defaults to four concurrent requests and a 50 ms queue wait.
Tune those limits for the deployed CPU, memory, and provider quota:

```bash
export RAG_MAX_CONCURRENT_REQUESTS=4
export RAG_QUEUE_TIMEOUT_SECONDS=0.05
```

Each direct peer also receives a per-process token bucket. The defaults refill at
two requests per second, permit a burst of 20, and retain at most 10,000 client
keys. Tune them for the provider budget and expected traffic:

```bash
export RAG_RATE_LIMIT_REQUESTS_PER_SECOND=2
export RAG_RATE_LIMIT_BURST=20
export RAG_RATE_LIMIT_MAX_CLIENTS=10000
```

Requests that exhaust their client bucket return HTTP 429 with `Retry-After`
before acquiring inference capacity. Client identifiers are retained only in the
bounded in-memory limiter and are never used as Prometheus labels.

When all slots remain occupied beyond the queue timeout, `/answer` returns HTTP
503 with `Retry-After: 1`. This bounds queued work while leaving liveness,
readiness, and metrics responsive during overload.

Check health and readiness:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

Request an answer:

```bash
curl -X POST http://localhost:8000/answer \
  -H "Authorization: Bearer ${RAG_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"question":"Who leads the GamesCrafters group?","top_k":5}'
```

The response includes its correlation ID, answer, fallback status, selected chunk IDs,
and stage timings:

```json
{
  "request_id": "7b25136ff43045e0b6c6c575f194b46f",
  "answer": "Dan Garcia",
  "retrieved_chunk_ids": ["chunk-123", "chunk-456"],
  "safety_filtered_chunk_ids": [],
  "fallback": false,
  "cache_hit": false,
  "cache_status": "miss",
  "provider_called": true,
  "prompt_tokens": 612,
  "completion_tokens": 4,
  "total_tokens": 616,
  "estimated_cost_usd": 0.00012,
  "ttft_ms": 184.7,
  "timings_ms": {
    "embedding": 18.4,
    "dense_retrieval": 2.1,
    "bm25_retrieval": 7.8,
    "fusion": 0.1,
    "generation": 312.6,
    "total": 341.2
  }
}
```

The numbers above illustrate the response schema rather than a measured live-model run.

### Prometheus metrics

```bash
curl http://localhost:8000/metrics
```

The endpoint exposes:

- `rag_requests_total{status=...}`
- `rag_request_failures_total{category=...}`
- `rag_fallbacks_total`
- `rag_cache_requests_total{result=...}`
- `rag_provider_tokens_total{type="prompt|completion|total"}`
- `rag_provider_cost_usd_total`
- `rag_request_latency_seconds`
- `rag_stage_latency_seconds{stage=...}`
- `rag_in_flight_requests`
- `rag_admission_wait_seconds{outcome="admitted|rejected"}`
- `rag_overload_rejections_total`
- `rag_auth_rejections_total`
- `rag_rate_limit_rejections_total`
- `rag_service_ready`

Prometheus can calculate p50 and p95 latency from the request and stage histograms.
Concurrent identical cache misses are coalesced into one retrieval and provider call.
Followers report `cache_status="coalesced"`, zero provider usage, and a
`coalescing_wait` timing instead of duplicating paid inference.
Request IDs are deliberately excluded from Prometheus labels to avoid unbounded
metric cardinality. Callers may supply a safe 1-to-128 character `X-Request-ID`;
missing or malformed values are replaced with a generated identifier.

## Run with Docker

Build the full production image:

```bash
docker build -t build-your-own-rag .
docker run --rm -p 8000:8000 --env-file .env build-your-own-rag
```

The image runs as a non-root user and includes a `/health` container health check. The first production startup may download the embedding model and rebuild the FAISS index.

For a fast credential-free smoke test:

```bash
docker build --build-arg INSTALL_ML_DEPS=0 -t build-your-own-rag:mock .
docker run --rm -p 8000:8000 -e RAG_MODE=mock build-your-own-rag:mock
```

Mock mode exists only for integration testing. It does not report model quality or live inference performance.

## Test and benchmark

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q \
  tests/test_evaluation.py \
  tests/test_grounding_evaluation.py \
  tests/test_retrieval_evaluation.py \
  tests/test_analyze_errors.py \
  tests/test_cache.py \
  tests/test_context_safety.py \
  tests/test_llm.py \
  tests/test_live_benchmark.py \
  tests/test_service_pipeline.py \
  tests/test_service_api.py
python -m benchmarks.benchmark_service
```

These tests require no model download, external service, or API key. CI also builds the mock container, waits for readiness, sends an end-to-end request, and verifies the metrics endpoint.

## Repository map

| Path | Purpose |
|---|---|
| `crawler/` | Crawl approved EECS domains while respecting site policies |
| `cleaner/` | Extract main text and remove boilerplate |
| `chunker/` | Create overlapping passage chunks |
| `embedder/` | Produce normalized dense embeddings |
| `retriever/` | Dense retrieval, BM25 retrieval, and rank fusion |
| `llms/` | Build grounded prompts and generate concise answers |
| `service/` | Load-once pipeline, FastAPI endpoints, and Prometheus metrics |
| `benchmarks/` | Reproducible mock serving benchmark and result artifacts |
| `run_pipeline.py` | Orchestrate offline retrieval and parallel generation |
| `run_evaluation.py` | Compute exact match and token F1 |
| `retrieval_evaluation.py` | Compute ranking metrics and enforce retrieval regression thresholds |
| `grounding_evaluation.py` | Diagnose lexical answer support and enforce grounding regression thresholds |
| `analyze_errors.py` | Attribute failures to corpus, retrieval, and generation stages |
| `tests/` | Unit and integration tests |
| `Dockerfile` | Production and mock-mode container build |

## Key design choices

- Passages default to 200 words with 50 words of overlap.
- Dense vectors are L2-normalized, so inner product in FAISS corresponds to cosine similarity.
- Reciprocal Rank Fusion combines dense and lexical rankings without requiring score calibration.
- The service separates query embedding from FAISS search so both stages can be measured independently.
- Repeated successful queries are cached by whitespace-trimmed, case-sensitive question and retrieval depth; every result reports `hit`, `miss`, or `bypass`, so disabled and intentionally skipped caches are not counted as misses.
- Liveness remains available when model initialization fails, while readiness correctly returns HTTP 503.
- API failures return a stable public error. Failure logs retain the bounded request
  ID and exception class without recording exception messages or chained provider
  details that may contain sensitive content.
- Safe caller request IDs are propagated across API headers, answer payloads, and
  structured success/failure logs for incident correlation.
- Inference admission caps concurrent work and exposes queue wait, in-flight load,
  and overload rejection metrics for capacity planning.
- Upstream generation failures retain a typed error signal, return HTTP 502, increment
  the `provider` failure metric, and appear as provider failures in benchmark reports.

## Current limitations

- The benchmark contains 100 domain-specific factoid questions, so the scores do not imply performance on open-domain QA.
- Exact match and token F1 emphasize lexical overlap and can under-credit semantically equivalent answers.
- Retrieval metrics require curated relevance labels; the evaluator does not infer or fabricate them.
- Grounding diagnostics measure lexical evidence coverage, not semantic entailment; supported wording can still be factually wrong.
- The committed latency benchmark measures deterministic serving overhead, not live model or provider latency.
- Full generation requires an OpenRouter key, local model storage, and enough memory for the embedding model.
- Rate limiting is local to one process and keys the direct peer address; deployments behind a proxy or with multiple workers need trusted client-identity propagation and a shared limiter. Cross-service distributed tracing and multi-worker Prometheus aggregation are not yet implemented.
- Web content and reference answers are a point-in-time snapshot and should be refreshed before evaluating current facts.
