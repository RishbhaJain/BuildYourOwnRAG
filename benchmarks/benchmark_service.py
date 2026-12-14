"""Compare cache-bypassed and warm-cache FastAPI serving overhead."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from fastapi.testclient import TestClient

from service.app import create_app
from service.pipeline import build_mock_pipeline


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _measure_mode(
    client: TestClient,
    *,
    iterations: int,
    warmup: int,
    use_cache: bool,
    mode: str,
    expected_cache_status: str,
    expected_provider_called: bool,
) -> dict:
    request = {
        "question": "What is the measured serving overhead?",
        "top_k": 2,
        "use_cache": use_cache,
    }
    latencies_ms: list[float] = []
    cache_status_counts: dict[str, int] = {}
    provider_calls = 0

    for _ in range(warmup):
        response = client.post("/answer", json=request)
        response.raise_for_status()

    run_started = time.perf_counter()
    for _ in range(iterations):
        started = time.perf_counter()
        response = client.post("/answer", json=request)
        response.raise_for_status()
        latencies_ms.append((time.perf_counter() - started) * 1_000)
        payload = response.json()
        cache_status = payload["cache_status"]
        cache_status_counts[cache_status] = cache_status_counts.get(cache_status, 0) + 1
        provider_calls += int(payload["provider_called"])
    elapsed = time.perf_counter() - run_started

    if cache_status_counts != {expected_cache_status: iterations}:
        raise RuntimeError(
            f"{mode} exercised unexpected cache paths: {cache_status_counts}"
        )
    expected_provider_calls = iterations if expected_provider_called else 0
    if provider_calls != expected_provider_calls:
        raise RuntimeError(
            f"{mode} made {provider_calls} provider calls; "
            f"expected {expected_provider_calls}"
        )

    return {
        "mode": mode,
        "p50_latency_ms": round(percentile(latencies_ms, 0.50), 3),
        "p95_latency_ms": round(percentile(latencies_ms, 0.95), 3),
        "throughput_requests_per_second": round(iterations / elapsed, 2),
        "cache_status_counts": cache_status_counts,
        "provider_calls": provider_calls,
    }


def run_benchmark(iterations: int, warmup: int) -> dict:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must not be negative")

    benchmark_requests = 2 * (iterations + warmup)
    app = create_app(
        build_mock_pipeline,
        rate_limit_requests_per_second=1,
        rate_limit_burst=benchmark_requests,
        rate_limit_max_clients=1,
    )
    with TestClient(app) as client:
        baseline = _measure_mode(
            client,
            iterations=iterations,
            warmup=warmup,
            use_cache=False,
            mode="baseline_cache_bypassed",
            expected_cache_status="bypass",
            expected_provider_called=True,
        )
        optimized = _measure_mode(
            client,
            iterations=iterations,
            warmup=warmup,
            use_cache=True,
            mode="optimized_warm_cache",
            expected_cache_status="hit",
            expected_provider_called=False,
        )

    return {
        "schema_version": 2,
        "configuration": (
            "FastAPI TestClient with deterministic mocked retrieval and generation; "
            "the rate-limit bucket is pre-sized to the declared benchmark workload"
        ),
        "iterations_per_mode": iterations,
        "warmup_requests_per_mode": warmup,
        "results": [baseline, optimized],
    }


def render_markdown(result: dict) -> str:
    rows = []
    labels = {
        "baseline_cache_bypassed": "Cache bypassed",
        "optimized_warm_cache": "Warm cache",
    }
    for mode in result["results"]:
        rows.append(
            f"| {labels[mode['mode']]} | {result['iterations_per_mode']} | "
            f"{mode['p50_latency_ms']:.3f} ms | "
            f"{mode['p95_latency_ms']:.3f} ms | "
            f"{mode['throughput_requests_per_second']:.2f} req/s | "
            f"{mode['provider_calls']} |"
        )
    return (
        "# Mock service benchmark\n\n"
        "This benchmark separates full mocked pipeline orchestration from warm-cache "
        "serving. It does not represent live model or OpenRouter latency.\n\n"
        "| Mode | Requests | p50 latency | p95 latency | Throughput | Provider calls |\n"
        "|---|---:|---:|---:|---:|---:|\n" + "\n".join(rows) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
    )
    args = parser.parse_args()

    result = run_benchmark(args.iterations, args.warmup)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "mock_service.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "mock_service.md").write_text(
        render_markdown(result),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
