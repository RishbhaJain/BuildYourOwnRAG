import pytest

from service.rate_limit import TokenBucketRateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def test_token_bucket_isolated_per_client_and_refills_deterministically():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(2.0, burst=2, max_clients=10, clock=clock)

    assert limiter.check("client-a").allowed is True
    assert limiter.check("client-a").allowed is True
    rejected = limiter.check("client-a")
    assert rejected.allowed is False
    assert rejected.retry_after_seconds == pytest.approx(0.5)
    assert limiter.check("client-b").allowed is True

    clock.advance(0.5)
    assert limiter.check("client-a").allowed is True


def test_token_bucket_bounds_client_tracking_with_lru_eviction():
    limiter = TokenBucketRateLimiter(1.0, burst=1, max_clients=2)

    assert limiter.check("client-a").allowed is True
    assert limiter.check("client-b").allowed is True
    assert limiter.check("client-c").allowed is True
    assert limiter.tracked_clients == 2
    assert limiter.check("client-a").allowed is True


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"requests_per_second": 0, "burst": 1, "max_clients": 1}, "must be positive"),
        (
            {"requests_per_second": float("nan"), "burst": 1, "max_clients": 1},
            "positive and finite",
        ),
        ({"requests_per_second": 1, "burst": 0, "max_clients": 1}, "positive integer"),
        ({"requests_per_second": 1, "burst": 1, "max_clients": 0}, "positive integer"),
    ],
)
def test_token_bucket_rejects_invalid_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TokenBucketRateLimiter(**kwargs)


def test_token_bucket_rejects_empty_client_key():
    limiter = TokenBucketRateLimiter(1.0, burst=1, max_clients=1)

    with pytest.raises(ValueError, match="client_key"):
        limiter.check("")
