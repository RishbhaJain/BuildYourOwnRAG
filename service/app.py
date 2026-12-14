"""FastAPI application for online hybrid RAG inference."""

from __future__ import annotations

import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from llms.llm_pipeline import ProviderGenerationError
from service.admission import RequestAdmissionController
from service.auth import BearerTokenAuthenticator
from service.metrics import ServiceMetrics
from service.pipeline import RAGPipeline, create_pipeline_from_environment
from service.rate_limit import TokenBucketRateLimiter

logger = logging.getLogger(__name__)
PipelineFactory = Callable[[], RAGPipeline]
REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


def resolve_request_id(candidate: str | None) -> str:
    """Preserve safe caller IDs and replace malformed values with a local UUID."""
    if candidate and REQUEST_ID_PATTERN.fullmatch(candidate):
        return candidate
    return uuid4().hex


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=50)
    use_cache: bool = True

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must contain non-whitespace text")
        return value


class AnswerResponse(BaseModel):
    request_id: str
    answer: str
    retrieved_chunk_ids: list[str]
    fallback: bool
    timings_ms: dict[str, float]
    cache_hit: bool
    cache_status: Literal["hit", "miss", "coalesced", "bypass"]
    provider_called: bool
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: float | None
    ttft_ms: float | None
    safety_filtered_chunk_ids: tuple[str, ...]
    context_budget_dropped_chunk_ids: tuple[str, ...]


def create_app(
    pipeline_factory: PipelineFactory = create_pipeline_from_environment,
    *,
    max_concurrent_requests: int | None = None,
    queue_timeout_seconds: float | None = None,
    api_key: str | None = None,
    rate_limit_requests_per_second: float | None = None,
    rate_limit_burst: int | None = None,
    rate_limit_max_clients: int | None = None,
) -> FastAPI:
    metrics = ServiceMetrics()
    max_concurrent_requests = (
        max_concurrent_requests
        if max_concurrent_requests is not None
        else int(os.getenv("RAG_MAX_CONCURRENT_REQUESTS", "4"))
    )
    queue_timeout_seconds = (
        queue_timeout_seconds
        if queue_timeout_seconds is not None
        else float(os.getenv("RAG_QUEUE_TIMEOUT_SECONDS", "0.05"))
    )
    admission = RequestAdmissionController(
        max_concurrent_requests=max_concurrent_requests,
        queue_timeout_seconds=queue_timeout_seconds,
    )
    configured_api_key = api_key if api_key is not None else os.getenv("RAG_API_KEY")
    authenticator = BearerTokenAuthenticator(configured_api_key)
    rate_limiter = TokenBucketRateLimiter(
        requests_per_second=(
            rate_limit_requests_per_second
            if rate_limit_requests_per_second is not None
            else float(os.getenv("RAG_RATE_LIMIT_REQUESTS_PER_SECOND", "2"))
        ),
        burst=(
            rate_limit_burst
            if rate_limit_burst is not None
            else int(os.getenv("RAG_RATE_LIMIT_BURST", "20"))
        ),
        max_clients=(
            rate_limit_max_clients
            if rate_limit_max_clients is not None
            else int(os.getenv("RAG_RATE_LIMIT_MAX_CLIENTS", "10000"))
        ),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = None
        app.state.startup_error = None
        try:
            app.state.pipeline = await run_in_threadpool(pipeline_factory)
            metrics.set_ready(True)
            logger.info("RAG pipeline loaded and ready.")
        except Exception:  # noqa: BLE001 - readiness must expose any startup failure
            error_type = type(sys.exception()).__name__
            app.state.startup_error = error_type
            metrics.set_ready(False)
            logger.error(
                "RAG pipeline failed to initialize.",
                extra={"error_type": error_type},
            )
        yield
        metrics.set_ready(False)

    app = FastAPI(
        title="BuildYourOwnRAG API",
        version="1.0.0",
        description="Measured hybrid retrieval and generation service.",
        lifespan=lifespan,
    )
    app.state.metrics = metrics
    app.state.admission = admission
    app.state.authenticator = authenticator
    app.state.rate_limiter = rate_limiter

    @app.middleware("http")
    async def correlate_request(request: Request, call_next):
        request_id = resolve_request_id(request.headers.get(REQUEST_ID_HEADER))
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request_id
        return response

    @app.get("/")
    async def root():
        return {
            "service": "BuildYourOwnRAG",
            "docs": "/docs",
            "health": "/health",
            "ready": "/ready",
            "metrics": "/metrics",
        }

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        if app.state.pipeline is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "reason": app.state.startup_error or "pipeline_not_loaded",
                },
            )
        return {"status": "ready"}

    @app.post("/answer", response_model=AnswerResponse)
    async def answer(payload: AnswerRequest, request: Request):
        request_id = request.state.request_id
        log_context = {"request_id": request_id}
        if not authenticator.is_authorized(request.headers.get("Authorization")):
            metrics.observe_auth_rejection()
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        pipeline = app.state.pipeline
        if pipeline is None:
            raise HTTPException(status_code=503, detail="RAG pipeline is not ready")
        client_key = request.client.host if request.client is not None else "unknown"
        rate_limit = rate_limiter.check(client_key)
        if not rate_limit.allowed:
            metrics.observe_rate_limit_rejection()
            logger.warning(
                "RAG answer request rejected by per-client rate limit.",
                extra=log_context,
            )
            raise HTTPException(
                status_code=429,
                detail="RAG request rate limit exceeded",
                headers={
                    "Retry-After": str(
                        max(1, math.ceil(rate_limit.retry_after_seconds))
                    ),
                },
            )

        started = time.perf_counter()
        decision = await run_in_threadpool(admission.acquire)
        metrics.observe_admission(decision.wait_seconds, decision.admitted)
        if not decision.admitted:
            logger.warning(
                "RAG answer request rejected at capacity.",
                extra=log_context,
            )
            raise HTTPException(
                status_code=503,
                detail="RAG service is at capacity",
                headers={
                    "Retry-After": str(max(1, math.ceil(queue_timeout_seconds))),
                },
            )

        try:
            result = await run_in_threadpool(
                pipeline.answer,
                payload.question,
                payload.top_k,
                payload.use_cache,
            )
        except ProviderGenerationError:
            metrics.observe_failure(
                time.perf_counter() - started,
                category="provider",
            )
            logger.error(
                "LLM provider failed during RAG inference.",
                extra={
                    **log_context,
                    "error_type": type(sys.exception()).__name__,
                },
            )
            raise HTTPException(status_code=502, detail="LLM provider failed") from None
        except Exception:  # noqa: BLE001 - API boundary converts unknown failures
            metrics.observe_failure(
                time.perf_counter() - started,
                category="internal",
            )
            logger.error(
                "RAG answer request failed.",
                extra={
                    **log_context,
                    "error_type": type(sys.exception()).__name__,
                },
            )
            raise HTTPException(
                status_code=500, detail="RAG inference failed"
            ) from None
        finally:
            admission.release()
            metrics.observe_request_finished()

        metrics.observe_success(
            result.timings_seconds,
            result.fallback,
            time.perf_counter() - started,
            cache_result=result.cache_status,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
            safety_filtered_chunks=len(result.safety_filtered_chunk_ids),
            context_budget_dropped_chunks=len(result.context_budget_dropped_chunk_ids),
        )
        logger.info(
            "RAG answer request completed.",
            extra={
                **log_context,
                "cache_status": result.cache_status,
                "provider_called": result.provider_called,
                "retrieved_chunks": len(result.retrieved_chunk_ids),
                "elapsed_ms": round((time.perf_counter() - started) * 1_000, 3),
            },
        )
        return AnswerResponse(
            request_id=request_id,
            answer=result.answer,
            retrieved_chunk_ids=result.retrieved_chunk_ids,
            fallback=result.fallback,
            timings_ms={
                stage: round(seconds * 1_000, 3)
                for stage, seconds in result.timings_seconds.items()
            },
            cache_hit=result.cache_hit,
            cache_status=result.cache_status,
            provider_called=result.provider_called,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
            safety_filtered_chunk_ids=result.safety_filtered_chunk_ids,
            context_budget_dropped_chunk_ids=result.context_budget_dropped_chunk_ids,
            ttft_ms=(
                round(result.ttft_seconds * 1_000, 3)
                if result.ttft_seconds is not None
                else None
            ),
        )

    @app.get("/metrics")
    async def prometheus_metrics():
        payload, content_type = metrics.render()
        return Response(payload, headers={"Content-Type": content_type})

    return app


app = create_app()
