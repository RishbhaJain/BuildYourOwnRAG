from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from llms.llm_pipeline import ProviderGenerationError
from service.app import create_app
from service.pipeline import RAGResult, build_mock_pipeline


def test_health_readiness_answer_and_metrics():
    with TestClient(create_app(build_mock_pipeline)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready"}

        response = client.post(
            "/answer",
            json={"question": "What does the service return?", "top_k": 2},
        )
        assert response.status_code == 200
        payload = response.json()
        assert response.headers["X-Request-ID"] == payload["request_id"]
        assert len(payload["request_id"]) == 32
        assert payload["answer"] == "Mock answer"
        assert payload["fallback"] is False
        assert payload["cache_hit"] is False
        assert payload["cache_status"] == "miss"
        assert payload["provider_called"] is True
        assert payload["safety_filtered_chunk_ids"] == []
        assert payload["retrieved_chunk_ids"] == [
            "mock-dense-1",
            "mock-sparse-1",
        ]
        assert set(payload["timings_ms"]) == {
            "embedding",
            "dense_retrieval",
            "bm25_retrieval",
            "fusion",
            "generation",
            "cache_lookup",
            "total",
        }

        cached = client.post(
            "/answer",
            json={"question": "What does the service return?", "top_k": 2},
        ).json()
        assert cached["cache_hit"] is True
        assert cached["cache_status"] == "hit"
        assert cached["provider_called"] is False
        assert cached["estimated_cost_usd"] == 0.0
        assert set(cached["timings_ms"]) == {"cache_lookup", "total"}

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert 'rag_requests_total{status="success"} 2.0' in metrics.text
        assert 'rag_stage_latency_seconds_count{stage="embedding"} 1.0' in metrics.text
        assert 'rag_cache_requests_total{result="miss"} 1.0' in metrics.text
        assert 'rag_cache_requests_total{result="hit"} 1.0' in metrics.text
        assert "rag_service_ready 1.0" in metrics.text


def test_safe_caller_request_id_is_correlated_across_response_and_logs(caplog):
    request_id = "client.trace:request-42"
    with (
        caplog.at_level("INFO", logger="service.app"),
        TestClient(create_app(build_mock_pipeline)) as client,
    ):
        response = client.post(
            "/answer",
            headers={"X-Request-ID": request_id},
            json={"question": "test"},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == request_id
    assert response.json()["request_id"] == request_id
    completed = next(
        record
        for record in caplog.records
        if record.message == "RAG answer request completed."
    )
    assert completed.request_id == request_id
    assert completed.cache_status == "miss"
    assert completed.provider_called is True
    assert completed.retrieved_chunks == 2
    assert completed.elapsed_ms >= 0


def test_malformed_caller_request_id_is_replaced():
    with TestClient(create_app(build_mock_pipeline)) as client:
        response = client.post(
            "/answer",
            headers={"X-Request-ID": "unsafe id with spaces"},
            json={"question": "test"},
        )

    generated = response.headers["X-Request-ID"]
    assert generated != "unsafe id with spaces"
    assert len(generated) == 32
    assert response.json()["request_id"] == generated


def test_bearer_auth_rejects_unauthorized_inference_without_using_capacity():
    with TestClient(
        create_app(build_mock_pipeline, api_key="deployment-secret")
    ) as client:
        for authorization in (None, "Basic deployment-secret", "Bearer wrong-secret"):
            headers = {"Authorization": authorization} if authorization else {}
            response = client.post(
                "/answer",
                headers=headers,
                json={"question": "protected question"},
            )
            assert response.status_code == 401
            assert response.json() == {"detail": "Invalid or missing bearer token"}
            assert response.headers["WWW-Authenticate"] == "Bearer"

        metrics = client.get("/metrics").text
        assert "rag_auth_rejections_total 3.0" in metrics
        assert "rag_in_flight_requests 0.0" in metrics


def test_bearer_auth_from_environment_allows_exact_token_and_leaves_probes_public(
    monkeypatch,
):
    monkeypatch.setenv("RAG_API_KEY", "deployment-secret")
    with TestClient(create_app(build_mock_pipeline)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/metrics").status_code == 200

        response = client.post(
            "/answer",
            headers={"Authorization": "Bearer deployment-secret"},
            json={"question": "authorized question"},
        )

    assert response.status_code == 200
    assert response.json()["answer"] == "Mock answer"


def test_bearer_auth_configuration_rejects_surrounding_whitespace():
    with pytest.raises(ValueError, match="surrounding whitespace"):
        create_app(build_mock_pipeline, api_key=" secret ")


def test_per_client_rate_limit_rejects_before_inference_capacity():
    app = create_app(
        build_mock_pipeline,
        rate_limit_requests_per_second=1,
        rate_limit_burst=1,
        rate_limit_max_clients=10,
    )

    with TestClient(app) as client:
        assert client.post("/answer", json={"question": "first"}).status_code == 200
        rejected = client.post("/answer", json={"question": "second"})
        metrics = client.get("/metrics").text

    assert rejected.status_code == 429
    assert rejected.json() == {"detail": "RAG request rate limit exceeded"}
    assert rejected.headers["Retry-After"] == "1"
    assert "rag_rate_limit_rejections_total 1.0" in metrics
    assert 'rag_requests_total{status="rate_limited"} 1.0' in metrics
    assert "rag_in_flight_requests 0.0" in metrics


def test_whitespace_question_is_rejected():
    with TestClient(create_app(build_mock_pipeline)) as client:
        response = client.post("/answer", json={"question": "   "})
        assert response.status_code == 422


def test_failed_startup_keeps_liveness_endpoint_available(caplog):
    def fail_to_load():
        raise RuntimeError("model unavailable: secret-startup-path")

    with (
        caplog.at_level("ERROR", logger="service.app"),
        TestClient(create_app(fail_to_load)) as client,
    ):
        assert client.get("/health").status_code == 200
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "reason": "RuntimeError",
    }
    assert "secret-startup-path" not in caplog.text
    failed = next(
        record
        for record in caplog.records
        if record.message == "RAG pipeline failed to initialize."
    )
    assert failed.error_type == "RuntimeError"
    assert failed.exc_info is None


def test_inference_failure_is_counted_without_leaking_exception_details(caplog):
    class BrokenPipeline:
        def answer(self, question, top_k, use_cache):
            raise RuntimeError("secret backend detail")

    request_id = "failed-request-7"
    with (
        caplog.at_level("ERROR", logger="service.app"),
        TestClient(create_app(lambda: BrokenPipeline())) as client,
    ):
        response = client.post(
            "/answer",
            headers={"X-Request-ID": request_id},
            json={"question": "test"},
        )
        metrics = client.get("/metrics").text
        assert 'rag_request_failures_total{category="internal"} 1.0' in metrics

    assert response.status_code == 500
    assert response.json() == {"detail": "RAG inference failed"}
    assert response.headers["X-Request-ID"] == request_id
    failed = [
        record
        for record in caplog.records
        if record.message == "RAG answer request failed."
    ]
    assert any(record.request_id == request_id for record in failed)
    assert all(record.error_type == "RuntimeError" for record in failed)
    assert all(record.exc_info is None for record in failed)
    assert "secret backend detail" not in caplog.text


def test_provider_failure_returns_bad_gateway_and_is_counted_separately(caplog):
    class ProviderFailurePipeline:
        def answer(self, question, top_k, use_cache):
            raise ProviderGenerationError("private provider detail")

    with (
        caplog.at_level("ERROR", logger="service.app"),
        TestClient(create_app(lambda: ProviderFailurePipeline())) as client,
    ):
        response = client.post("/answer", json={"question": "test"})
        metrics = client.get("/metrics").text

    assert response.status_code == 502
    assert response.json() == {"detail": "LLM provider failed"}
    assert 'rag_requests_total{status="error"} 1.0' in metrics
    assert 'rag_request_failures_total{category="provider"} 1.0' in metrics
    assert "private provider detail" not in caplog.text
    failed = next(
        record
        for record in caplog.records
        if record.message == "LLM provider failed during RAG inference."
    )
    assert failed.error_type == "ProviderGenerationError"
    assert failed.exc_info is None


def test_provider_total_tokens_are_exposed_in_metrics():
    class TelemetryPipeline:
        def answer(self, question, top_k, use_cache):
            return RAGResult(
                answer="Measured answer",
                retrieved_chunk_ids=[],
                timings_seconds={"generation": 0.01, "total": 0.02},
                fallback=False,
                prompt_tokens=11,
                completion_tokens=7,
                total_tokens=18,
            )

    with TestClient(create_app(lambda: TelemetryPipeline())) as client:
        response = client.post(
            "/answer",
            json={"question": "test", "use_cache": False},
        )
        assert response.status_code == 200
        metrics = client.get("/metrics").text
        assert 'rag_provider_tokens_total{type="prompt"} 11.0' in metrics
        assert 'rag_provider_tokens_total{type="completion"} 7.0' in metrics
        assert 'rag_provider_tokens_total{type="total"} 18.0' in metrics


def test_context_safety_quarantine_is_exposed_without_content():
    class SafetyPipeline:
        def answer(self, question, top_k, use_cache):
            return RAGResult(
                answer="Safe answer",
                retrieved_chunk_ids=["safe"],
                timings_seconds={"generation": 0.01, "total": 0.02},
                fallback=False,
                safety_filtered_chunk_ids=("hostile",),
                context_budget_dropped_chunk_ids=("overflow",),
            )

    with TestClient(create_app(lambda: SafetyPipeline())) as client:
        response = client.post("/answer", json={"question": "test"})
        assert response.status_code == 200
        assert response.json()["safety_filtered_chunk_ids"] == ["hostile"]
        assert response.json()["context_budget_dropped_chunk_ids"] == ["overflow"]
        metrics = client.get("/metrics").text
        assert "rag_context_safety_filtered_chunks_total 1.0" in metrics
        assert "rag_context_budget_dropped_chunks_total 1.0" in metrics


def test_overload_is_rejected_without_starting_extra_inference():
    class BlockingPipeline:
        def __init__(self):
            self.entered = Event()
            self.release = Event()
            self.calls = 0

        def answer(self, question, top_k, use_cache):
            self.calls += 1
            self.entered.set()
            assert self.release.wait(timeout=2)
            return RAGResult(
                answer="Completed answer",
                retrieved_chunk_ids=[],
                timings_seconds={"generation": 0.01, "total": 0.02},
                fallback=False,
            )

    pipeline = BlockingPipeline()
    app = create_app(
        lambda: pipeline,
        max_concurrent_requests=1,
        queue_timeout_seconds=0.01,
    )

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(client.post, "/answer", json={"question": "first"})
        assert pipeline.entered.wait(timeout=1)

        overloaded = client.post("/answer", json={"question": "second"})
        assert overloaded.status_code == 503
        assert overloaded.json() == {"detail": "RAG service is at capacity"}
        assert overloaded.headers["Retry-After"] == "1"
        assert pipeline.calls == 1

        busy_metrics = client.get("/metrics").text
        assert "rag_in_flight_requests 1.0" in busy_metrics
        assert "rag_overload_rejections_total 1.0" in busy_metrics
        assert 'rag_requests_total{status="overloaded"} 1.0' in busy_metrics
        assert (
            'rag_admission_wait_seconds_count{outcome="rejected"} 1.0' in busy_metrics
        )

        pipeline.release.set()
        assert first.result(timeout=1).status_code == 200
        assert "rag_in_flight_requests 0.0" in client.get("/metrics").text


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_concurrent_requests": 0}, "must be at least 1"),
        ({"queue_timeout_seconds": -0.1}, "must not be negative"),
        ({"rate_limit_requests_per_second": 0}, "must be positive"),
        ({"rate_limit_burst": 0}, "positive integer"),
        ({"rate_limit_max_clients": 0}, "positive integer"),
    ],
)
def test_invalid_admission_configuration_fails_fast(kwargs, message):
    with pytest.raises(ValueError, match=message):
        create_app(build_mock_pipeline, **kwargs)
