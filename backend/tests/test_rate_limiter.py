import threading
import time

import httpx
import pytest

from app.services.rate_limiter import (
    RollingTokenRateLimiter,
    build_token_bounded_batches,
    compute_429_retry_delay,
    estimate_tokens,
)


def test_estimate_tokens_is_conservative_for_code() -> None:
    sample = "def verify(token: str) -> bool:\n    return len(token) > 10\n"
    est = estimate_tokens(sample)
    assert est >= len(sample) // 3
    assert estimate_tokens("") == 1


def test_build_token_bounded_batches_splits_by_count_and_token_budget() -> None:
    items = ["a" * 300 for _ in range(10)]
    # Each item is ~108 estimated tokens -> max_tokens_per_batch=250 fits at most 2 items
    batches = build_token_bounded_batches(
        items, lambda s: s, max_batch_size=8, max_tokens_per_batch=250
    )
    assert [len(b) for b in batches] == [2, 2, 2, 2, 2]

    # When token budget is roomy, max_batch_size=4 bounds batch length
    batches_by_count = build_token_bounded_batches(
        items, lambda s: s, max_batch_size=4, max_tokens_per_batch=20_000
    )
    assert [len(b) for b in batches_by_count] == [4, 4, 2]


def test_rolling_token_rate_limiter_enforces_60s_window() -> None:
    now = 100.0
    sleeps: list[float] = []
    waits: list[tuple[float, int]] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = RollingTokenRateLimiter(
        max_tokens_per_minute=20_000,
        max_concurrency=1,
        window_seconds=60.0,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
    )

    limiter.acquire_budget(12_000)
    assert limiter.current_window_tokens() == 12_000

    # At t=110s, 12k is still in window; requesting 9k exceeds 20k and must sleep ~50s
    now = 110.0
    limiter.acquire_budget(9_000, on_wait=lambda w, u: waits.append((w, u)))

    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(50.05, abs=0.01)
    assert waits == [(pytest.approx(50.05, abs=0.01), 12_000)]
    assert limiter.current_window_tokens() == 9_000


def test_rolling_rate_limiter_enforces_rpm_items_and_dual_windows() -> None:
    now = 200.0
    sleeps: list[float] = []
    waits: list[tuple[float, int, int]] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = RollingTokenRateLimiter(
        max_tokens_per_minute=20_000,
        max_items_per_minute=10,
        max_concurrency=1,
        window_seconds=60.0,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
    )

    # A batch of 8 consumes 8 RPM units even when tokens are tiny
    limiter.acquire_budget(100, items=8)
    assert limiter.current_window_items() == 8
    assert limiter.current_window_tokens() == 100

    # At t=215s, TPM is nearly unused (100/20,000), but adding 4 items (8+4=12 > 10 RPM) must wait ~45s
    now = 215.0
    limiter.acquire_budget(100, items=4, on_wait=lambda w, ut, ui: waits.append((w, ut, ui)))

    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(45.05, abs=0.01)
    assert waits == [(pytest.approx(45.05, abs=0.01), 100, 8)]
    assert limiter.current_window_items() == 4
    assert limiter.current_window_tokens() == 100


def test_rolling_token_rate_limiter_enforces_concurrency_one() -> None:
    limiter = RollingTokenRateLimiter(max_tokens_per_minute=100_000, max_concurrency=1)
    active = 0
    max_active = 0
    lock = threading.Lock()

    def work() -> None:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with lock:
            active -= 1

    threads = [
        threading.Thread(target=lambda: limiter.run_with_budget(100, work))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_active == 1


def test_compute_429_retry_delay_respects_headers_and_google_retry_info() -> None:
    resp_header = httpx.Response(429, headers={"Retry-After": "12"})
    delay, is_daily, reason = compute_429_retry_delay(
        resp_header, 0, jitter_fn=lambda a, b: 0.5
    )
    assert not is_daily
    assert delay == pytest.approx(12.5)
    assert "Retry-After" in reason

    resp_google = httpx.Response(
        429,
        json={
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "16.5s",
                    }
                ],
            }
        },
    )
    delay_g, is_daily_g, reason_g = compute_429_retry_delay(
        resp_google, 1, jitter_fn=lambda a, b: 0.25
    )
    assert not is_daily_g
    assert delay_g == pytest.approx(16.75)
    assert "RetryInfo" in reason_g

    resp_plain = httpx.Response(429, json={"error": {"code": 429}})
    delay_b, is_daily_b, reason_b = compute_429_retry_delay(
        resp_plain, 2, base_delay=2.0, jitter_fn=lambda a, b: 0.5
    )
    assert not is_daily_b
    assert delay_b == pytest.approx(8.5)
    assert "exponential backoff" in reason_b


def test_compute_429_retry_delay_flags_daily_quota_as_non_retryable() -> None:
    resp_daily = httpx.Response(
        429,
        json={
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "EmbedContentRequestsPerDayPerProjectPerModel-FreeTier"}
                        ],
                    }
                ],
            }
        },
    )
    _, is_daily, _ = compute_429_retry_delay(resp_daily, 0)
    assert is_daily is True
