"""Prometheus instrumentation for the online RAG service."""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class ServiceMetrics:
    """Own a per-application registry to keep tests and workers isolated."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "rag_requests_total",
            "RAG answer requests by outcome.",
            ("status",),
            registry=self.registry,
        )
        self.failures = Counter(
            "rag_request_failures_total",
            "RAG answer requests that raised an exception by failure category.",
            ("category",),
            registry=self.registry,
        )
        self.fallbacks = Counter(
            "rag_fallbacks_total",
            "RAG answers that returned the fallback value.",
            registry=self.registry,
        )
        self.cache_requests = Counter(
            "rag_cache_requests_total",
            "RAG requests by cache outcome.",
            ("result",),
            registry=self.registry,
        )
        self.provider_tokens = Counter(
            "rag_provider_tokens_total",
            "Provider tokens consumed by type.",
            ("type",),
            registry=self.registry,
        )
        self.provider_cost = Counter(
            "rag_provider_cost_usd_total",
            "Provider-reported generation cost in US dollars.",
            registry=self.registry,
        )
        self.context_safety_filtered = Counter(
            "rag_context_safety_filtered_chunks_total",
            "Retrieved chunks quarantined by deterministic context-safety rules.",
            registry=self.registry,
        )
        self.context_budget_dropped = Counter(
            "rag_context_budget_dropped_chunks_total",
            "Retrieved chunks omitted to keep provider context within budget.",
            registry=self.registry,
        )
        self.overload_rejections = Counter(
            "rag_overload_rejections_total",
            "RAG requests rejected because inference capacity was exhausted.",
            registry=self.registry,
        )
        self.auth_rejections = Counter(
            "rag_auth_rejections_total",
            "RAG inference requests rejected by bearer-token authentication.",
            registry=self.registry,
        )
        self.rate_limit_rejections = Counter(
            "rag_rate_limit_rejections_total",
            "RAG inference requests rejected by per-client rate limiting.",
            registry=self.registry,
        )
        self.in_flight_requests = Gauge(
            "rag_in_flight_requests",
            "RAG answer requests currently holding an inference-capacity slot.",
            registry=self.registry,
        )
        self.admission_wait = Histogram(
            "rag_admission_wait_seconds",
            "Time spent waiting for an inference-capacity slot.",
            ("outcome",),
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
            registry=self.registry,
        )
        self.request_latency = Histogram(
            "rag_request_latency_seconds",
            "End-to-end latency for answer requests.",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
            registry=self.registry,
        )
        self.stage_latency = Histogram(
            "rag_stage_latency_seconds",
            "Latency for individual RAG pipeline stages.",
            ("stage",),
            buckets=(
                0.001,
                0.0025,
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1,
                2.5,
                5,
                10,
            ),
            registry=self.registry,
        )
        self.ready = Gauge(
            "rag_service_ready",
            "Whether the production pipeline completed startup.",
            registry=self.registry,
        )
        self.ready.set(0)

    def set_ready(self, is_ready: bool) -> None:
        self.ready.set(1 if is_ready else 0)

    def observe_admission(self, wait_seconds: float, admitted: bool) -> None:
        outcome = "admitted" if admitted else "rejected"
        self.admission_wait.labels(outcome=outcome).observe(wait_seconds)
        if admitted:
            self.in_flight_requests.inc()
        else:
            self.requests.labels(status="overloaded").inc()
            self.overload_rejections.inc()

    def observe_request_finished(self) -> None:
        self.in_flight_requests.dec()

    def observe_auth_rejection(self) -> None:
        self.auth_rejections.inc()

    def observe_rate_limit_rejection(self) -> None:
        self.requests.labels(status="rate_limited").inc()
        self.rate_limit_rejections.inc()

    def observe_success(
        self,
        timings: dict[str, float],
        fallback: bool,
        request_elapsed_seconds: float,
        cache_result: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        total_tokens: int | None,
        estimated_cost_usd: float | None,
        safety_filtered_chunks: int = 0,
        context_budget_dropped_chunks: int = 0,
    ) -> None:
        self.requests.labels(status="success").inc()
        self.request_latency.observe(request_elapsed_seconds)
        for stage, seconds in timings.items():
            if stage != "total":
                self.stage_latency.labels(stage=stage).observe(seconds)
        if fallback:
            self.fallbacks.inc()
        self.cache_requests.labels(result=cache_result).inc()
        if prompt_tokens:
            self.provider_tokens.labels(type="prompt").inc(prompt_tokens)
        if completion_tokens:
            self.provider_tokens.labels(type="completion").inc(completion_tokens)
        if total_tokens:
            self.provider_tokens.labels(type="total").inc(total_tokens)
        if estimated_cost_usd:
            self.provider_cost.inc(estimated_cost_usd)
        if safety_filtered_chunks:
            self.context_safety_filtered.inc(safety_filtered_chunks)
        if context_budget_dropped_chunks:
            self.context_budget_dropped.inc(context_budget_dropped_chunks)

    def observe_failure(self, elapsed_seconds: float, category: str) -> None:
        self.requests.labels(status="error").inc()
        self.failures.labels(category=category).inc()
        self.request_latency.observe(elapsed_seconds)

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
