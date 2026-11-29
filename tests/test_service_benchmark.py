import pytest

from benchmarks.benchmark_service import render_markdown, run_benchmark


def test_mock_benchmark_separates_pipeline_and_cache_paths():
    result = run_benchmark(iterations=5, warmup=1)

    assert result["schema_version"] == 2
    assert result["iterations_per_mode"] == 5
    assert result["warmup_requests_per_mode"] == 1

    modes = {mode["mode"]: mode for mode in result["results"]}
    assert modes["baseline_cache_bypassed"]["cache_status_counts"] == {"bypass": 5}
    assert modes["baseline_cache_bypassed"]["provider_calls"] == 5
    assert modes["optimized_warm_cache"]["cache_status_counts"] == {"hit": 5}
    assert modes["optimized_warm_cache"]["provider_calls"] == 0
    for mode in modes.values():
        assert mode["p50_latency_ms"] > 0
        assert mode["p95_latency_ms"] >= mode["p50_latency_ms"]
        assert mode["throughput_requests_per_second"] > 0

    markdown = render_markdown(result)
    assert "Cache bypassed" in markdown
    assert "Warm cache" in markdown
    assert "Provider calls" in markdown


@pytest.mark.parametrize(
    ("iterations", "warmup", "message"),
    [
        (0, 1, "iterations must be at least 1"),
        (1, -1, "warmup must not be negative"),
    ],
)
def test_mock_benchmark_rejects_invalid_workloads(iterations, warmup, message):
    with pytest.raises(ValueError, match=message):
        run_benchmark(iterations=iterations, warmup=warmup)
