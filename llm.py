import json
import logging
import math
import os
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ALLOWED_MODELS = [
    "meta-llama/llama-3.1-8b-instruct",
    "meta-llama/llama-3-8b-instruct",
    "qwen/qwen3-8b",
    "qwen/qwen-2.5-7b-instruct",
    "allenai/olmo-3-7b-instruct",
    "mistralai/mistral-7b-instruct",
]
DEFAULT_MODEL = ALLOWED_MODELS[0]
TRANSIENT_PROVIDER_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
PROVIDER_MAX_ATTEMPTS = 3
PROVIDER_RETRY_BACKOFF_SECONDS = 0.25
PROVIDER_MAX_RETRY_DELAY_SECONDS = 5.0

logger = logging.getLogger(__name__)


def _retry_delay_seconds(response: requests.Response, retry_number: int) -> float:
    """Return a bounded provider-directed or exponential retry delay."""
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            delay = float(retry_after)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                delay = (
                    retry_at.timestamp() - time.time()
                    if retry_at.tzinfo is not None
                    else math.nan
                )
            except (OverflowError, TypeError, ValueError):
                delay = math.nan
        if math.isfinite(delay) and delay >= 0:
            return min(delay, PROVIDER_MAX_RETRY_DELAY_SECONDS)
    return min(
        PROVIDER_RETRY_BACKOFF_SECONDS * (2 ** (retry_number - 1)),
        PROVIDER_MAX_RETRY_DELAY_SECONDS,
    )


def _provider_deadline(timeout: float) -> float:
    """Return one monotonic deadline shared by every provider attempt."""
    if isinstance(timeout, bool) or not isinstance(timeout, int | float):
        raise TypeError("timeout must be a finite positive number")
    timeout = float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    return time.monotonic() + timeout


def _remaining_seconds(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise requests.Timeout("OpenRouter request deadline exceeded")
    return remaining


def _post_with_transient_retries(*, deadline: float, **kwargs) -> requests.Response:
    """Retry explicit transient HTTP failures before response consumption.

    Network exceptions are not retried because a completion may already have
    been accepted and billed. Streaming read failures are also surfaced after
    the successful response is returned, so partial generations are never
    replayed.
    """
    for attempt in range(1, PROVIDER_MAX_ATTEMPTS + 1):
        response = requests.post(
            OPENROUTER_URL,
            timeout=_remaining_seconds(deadline),
            **kwargs,
        )
        if time.monotonic() >= deadline:
            response.close()
            raise requests.Timeout("OpenRouter request deadline exceeded")
        if (
            response.status_code not in TRANSIENT_PROVIDER_STATUS_CODES
            or attempt == PROVIDER_MAX_ATTEMPTS
        ):
            return response

        delay = _retry_delay_seconds(response, attempt)
        remaining = deadline - time.monotonic()
        if delay >= remaining:
            response.close()
            raise requests.Timeout("OpenRouter retry budget exhausted")
        logger.warning(
            "Retrying transient OpenRouter response.",
            extra={
                "provider_status_code": response.status_code,
                "provider_attempt": attempt,
                "retry_delay_seconds": delay,
            },
        )
        response.close()
        time.sleep(delay)

    raise AssertionError("provider retry loop must return a response")


@dataclass(frozen=True)
class LLMResponse:
    """Text plus provider telemetry from one streamed completion."""

    content: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cost_usd: float | None
    ttft_seconds: float | None


def _optional_usage_integer(usage: dict[str, object], field: str) -> int | None:
    value = usage.get(field)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise RuntimeError(
            f"OpenRouter usage field {field} must be a non-negative integer"
        )
    return value


def _validated_provider_usage(
    usage: dict[str, object],
) -> tuple[int | None, int | None, int | None, float | None]:
    """Validate provider-reported usage before it reaches metrics and benchmarks."""
    prompt_tokens = _optional_usage_integer(usage, "prompt_tokens")
    completion_tokens = _optional_usage_integer(usage, "completion_tokens")
    total_tokens = _optional_usage_integer(usage, "total_tokens")
    if (
        prompt_tokens is not None
        and completion_tokens is not None
        and total_tokens is not None
        and prompt_tokens + completion_tokens != total_tokens
    ):
        raise RuntimeError("OpenRouter usage token totals are inconsistent")

    raw_cost = usage.get("cost")
    if raw_cost is None:
        cost = None
    elif (
        isinstance(raw_cost, bool)
        or not isinstance(raw_cost, int | float)
        or not math.isfinite(float(raw_cost))
        or raw_cost < 0
    ):
        raise RuntimeError(
            "OpenRouter usage field cost must be a finite non-negative number"
        )
    else:
        cost = float(raw_cost)
    return prompt_tokens, completion_tokens, total_tokens, cost


def call_llm(
    query: str,
    system_prompt: str = "",
    model: str = DEFAULT_MODEL,
    max_tokens: int = 64,
    temperature: float = 0.0,
    timeout: int = 30,
) -> str:
    """
    Call OpenRouter chat completions and return the assistant text.

    Constraints:
    - Uses OPENROUTER_API_KEY from environment.
    - Allows only models in ALLOWED_MODELS.
    """
    assert model in ALLOWED_MODELS, (
        f"Model '{model}' is not allowed. Allowed models: {ALLOWED_MODELS}"
    )

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is required")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": query})

    deadline = _provider_deadline(timeout)
    response = None
    try:
        response = _post_with_transient_retries(
            deadline=deadline,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        response.raise_for_status()
        data = response.json()
        _remaining_seconds(deadline)
    except requests.Timeout:
        raise RuntimeError("OpenRouter request timed out") from None
    except requests.ConnectionError as e:
        raise RuntimeError(f"OpenRouter connection failed: {e}") from None
    except requests.HTTPError as e:
        raise RuntimeError(f"OpenRouter HTTP error: {e}") from None
    except ValueError as e:
        raise RuntimeError(f"OpenRouter invalid JSON: {e}") from None
    finally:
        if response is not None:
            response.close()

    if data.get("choices"):
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"OpenRouter response missing expected content: {data}")

    raise RuntimeError(f"OpenRouter response missing choices: {data}")


def call_llm_with_metrics(
    query: str,
    system_prompt: str = "",
    model: str = DEFAULT_MODEL,
    max_tokens: int = 64,
    temperature: float = 0.0,
    timeout: int = 30,
) -> LLMResponse:
    """Stream a completion and return TTFT, token usage, and provider cost."""
    if model not in ALLOWED_MODELS:
        raise ValueError(
            f"Model '{model}' is not allowed. Allowed models: {ALLOWED_MODELS}"
        )

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is required")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": query})

    started = time.perf_counter()
    deadline = _provider_deadline(timeout)
    response = None
    try:
        response = _post_with_transient_retries(
            deadline=deadline,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            stream=True,
        )
        response.raise_for_status()

        content_parts = []
        usage: dict[str, object] = {}
        ttft_seconds = None
        for raw_line in response.iter_lines(decode_unicode=True):
            _remaining_seconds(deadline)
            if not raw_line or raw_line.startswith(":"):
                continue
            line = raw_line[5:].strip() if raw_line.startswith("data:") else raw_line
            if line == "[DONE]":
                break
            payload = json.loads(line)
            if "usage" in payload and payload["usage"] is not None:
                if not isinstance(payload["usage"], dict):
                    raise RuntimeError("OpenRouter usage payload must be an object")
                _validated_provider_usage(payload["usage"])
                usage = payload["usage"]
            choices = payload.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            token = delta.get("content")
            if token:
                if ttft_seconds is None:
                    ttft_seconds = time.perf_counter() - started
                content_parts.append(token)
    except requests.Timeout:
        raise RuntimeError("OpenRouter request timed out") from None
    except requests.ConnectionError as exc:
        raise RuntimeError(f"OpenRouter connection failed: {exc}") from None
    except requests.HTTPError as exc:
        raise RuntimeError(f"OpenRouter HTTP error: {exc}") from None
    except (json.JSONDecodeError, TypeError) as exc:
        raise RuntimeError(f"OpenRouter invalid streaming response: {exc}") from None
    finally:
        if response is not None:
            response.close()

    content = "".join(content_parts).strip()
    if not content:
        raise RuntimeError("OpenRouter streaming response contained no text")
    prompt_tokens, completion_tokens, total_tokens, cost = _validated_provider_usage(
        usage
    )
    return LLMResponse(
        content=content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost,
        ttft_seconds=ttft_seconds,
    )
