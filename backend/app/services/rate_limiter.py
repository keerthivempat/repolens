import inspect
import math
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx

T = TypeVar("T")

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s)\s*$", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Conservatively estimate token count for source code or queries.

    Uses ~3 characters per token plus small framing overhead so code punctuation
    and short identifiers do not underestimate Gemini Embedding 2 TPM usage.
    """
    if not text:
        return 1
    return max(1, math.ceil(len(text) / 3) + 8)


def build_token_bounded_batches(
    items: Sequence[T],
    text_fn: Callable[[T], str],
    *,
    max_batch_size: int,
    max_tokens_per_batch: int,
) -> list[list[T]]:
    """Group items into small batches bounded by both item count and estimated tokens."""
    max_batch_size = max(1, max_batch_size)
    max_tokens_per_batch = max(1, max_tokens_per_batch)

    batches: list[list[T]] = []
    current_batch: list[T] = []
    current_tokens = 0

    for item in items:
        item_tokens = estimate_tokens(text_fn(item))
        if current_batch and (
            len(current_batch) >= max_batch_size
            or (current_tokens + item_tokens) > max_tokens_per_batch
        ):
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0

        current_batch.append(item)
        current_tokens += item_tokens

    if current_batch:
        batches.append(current_batch)

    return batches


class RollingTokenRateLimiter:
    """Thread-safe rolling-minute dual TPM + RPM (item count) budget and concurrency gate."""

    def __init__(
        self,
        *,
        max_tokens_per_minute: int = 20_000,
        max_items_per_minute: int = 60,
        max_concurrency: int = 1,
        window_seconds: float = 60.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_tokens_per_minute = max(1, max_tokens_per_minute)
        self.max_items_per_minute = max(1, max_items_per_minute)
        self.max_concurrency = max(1, max_concurrency)
        self.window_seconds = window_seconds
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._semaphore = threading.Semaphore(self.max_concurrency)
        self._lock = threading.Lock()
        # Each entry stores (timestamp, estimated_tokens, item_count)
        self._events: deque[tuple[float, int, int]] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] <= cutoff:
            self._events.popleft()

    def current_window_tokens(self) -> int:
        with self._lock:
            self._prune(self._clock())
            return sum(tokens for _, tokens, _ in self._events)

    def current_window_items(self) -> int:
        with self._lock:
            self._prune(self._clock())
            return sum(items for _, _, items in self._events)

    def acquire_budget(
        self,
        tokens: int,
        items: int = 1,
        *,
        on_wait: Callable[..., None] | None = None,
    ) -> None:
        """Wait until both TPM and RPM rolling windows have capacity, then reserve them."""
        tokens = max(1, tokens)
        items = max(1, items)
        while True:
            wait_seconds = 0.0
            used_tokens = 0
            used_items = 0
            with self._lock:
                now = self._clock()
                self._prune(now)
                used_tokens = sum(t for _, t, _ in self._events)
                used_items = sum(n for _, _, n in self._events)

                fits_tpm = (used_tokens + tokens) <= self.max_tokens_per_minute
                fits_rpm = (used_items + items) <= self.max_items_per_minute

                if not self._events or (fits_tpm and fits_rpm):
                    self._events.append((now, tokens, items))
                    return

                # Compute exact time until enough old entries expire for BOTH TPM and RPM
                proj_tokens = used_tokens
                proj_items = used_items
                target_expire_ts = now
                for ts, old_tokens, old_items in self._events:
                    proj_tokens -= old_tokens
                    proj_items -= old_items
                    target_expire_ts = ts + self.window_seconds
                    if (proj_tokens + tokens) <= self.max_tokens_per_minute and (
                        proj_items + items
                    ) <= self.max_items_per_minute:
                        break
                wait_seconds = max(0.05, (target_expire_ts - now) + 0.05)

            if on_wait is not None:
                _invoke_wait_callback(on_wait, wait_seconds, used_tokens, used_items)
            self._sleep(wait_seconds)

    def run_with_budget(
        self,
        tokens: int,
        fn: Callable[[], T],
        *,
        items: int = 1,
        on_wait: Callable[..., None] | None = None,
    ) -> T:
        """Acquire concurrency slot plus rolling TPM & RPM budgets, then execute `fn`."""
        with self._semaphore:
            self.acquire_budget(tokens, items=items, on_wait=on_wait)
            return fn()


def _invoke_wait_callback(
    on_wait: Callable[..., None],
    wait_seconds: float,
    used_tokens: int,
    used_items: int,
) -> None:
    try:
        param_count = len(inspect.signature(on_wait).parameters)
    except (TypeError, ValueError):
        param_count = 2
    if param_count >= 3:
        on_wait(wait_seconds, used_tokens, used_items)
    else:
        on_wait(wait_seconds, used_tokens)


_SHARED_LIMITERS_LOCK = threading.Lock()
_SHARED_LIMITERS: dict[tuple[str, int, int, int], RollingTokenRateLimiter] = {}


def get_shared_rate_limiter(
    key: str,
    *,
    max_tokens_per_minute: int,
    max_items_per_minute: int = 60,
    max_concurrency: int = 1,
) -> RollingTokenRateLimiter:
    cache_key = (
        key,
        max(1, max_tokens_per_minute),
        max(1, max_items_per_minute),
        max(1, max_concurrency),
    )
    with _SHARED_LIMITERS_LOCK:
        limiter = _SHARED_LIMITERS.get(cache_key)
        if limiter is None:
            limiter = RollingTokenRateLimiter(
                max_tokens_per_minute=cache_key[1],
                max_items_per_minute=cache_key[2],
                max_concurrency=cache_key[3],
            )
            _SHARED_LIMITERS[cache_key] = limiter
        return limiter


def parse_retry_after_header(
    headers: httpx.Headers | dict[str, str],
    *,
    now_dt: datetime | None = None,
) -> float | None:
    raw = None
    for k, v in headers.items():
        if k.lower() == "retry-after":
            raw = v
            break
    if not raw:
        return None
    raw = raw.strip()
    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(raw)
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        now = now_dt or datetime.now(timezone.utc)
        return max(0.0, (target - now).total_seconds())
    except (TypeError, ValueError):
        return None


def parse_google_retry_info(payload: dict) -> tuple[float | None, bool]:
    """Extract google.rpc.RetryInfo delay (seconds) and daily-quota exhaustion flag."""
    error_obj = payload.get("error")
    if not isinstance(error_obj, dict):
        return None, False

    retry_delay: float | None = None
    is_daily_exhausted = False

    for detail in error_obj.get("details") or []:
        if not isinstance(detail, dict):
            continue
        type_name = str(detail.get("@type", ""))
        if type_name.endswith("google.rpc.RetryInfo"):
            raw_delay = str(detail.get("retryDelay", ""))
            match = _DURATION_RE.match(raw_delay)
            if match:
                val = float(match.group(1))
                unit = match.group(2).lower()
                retry_delay = val / 1000.0 if unit == "ms" else val
        elif type_name.endswith("google.rpc.QuotaFailure"):
            for violation in detail.get("violations") or []:
                if not isinstance(violation, dict):
                    continue
                quota_id = str(violation.get("quotaId", "")).lower()
                quota_metric = str(violation.get("quotaMetric", "")).lower()
                if "perday" in quota_id or "rpd" in quota_id or "daily" in quota_metric:
                    is_daily_exhausted = True

    return retry_delay, is_daily_exhausted


def compute_429_retry_delay(
    response: httpx.Response,
    attempt: int,
    *,
    base_delay: float = 2.0,
    max_delay: float = 65.0,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> tuple[float, bool, str]:
    """Determine retry delay and whether the 429 is a non-retryable daily quota error."""
    header_delay = parse_retry_after_header(response.headers)

    google_delay: float | None = None
    is_daily = False
    try:
        payload = response.json()
        if isinstance(payload, dict):
            google_delay, is_daily = parse_google_retry_info(payload)
    except ValueError:
        payload = None

    if is_daily:
        return 0.0, True, "Daily Gemini quota (RPD) exhausted"

    if header_delay is not None and header_delay > 0:
        jitter = jitter_fn(0.25, 1.0)
        return min(max_delay, header_delay + jitter), False, f"Retry-After ({header_delay:.1f}s)"

    if google_delay is not None and google_delay > 0:
        jitter = jitter_fn(0.25, 1.0)
        return min(max_delay, google_delay + jitter), False, f"Google RetryInfo ({google_delay:.1f}s)"

    exp = min(max_delay, base_delay * (2**attempt))
    jitter = jitter_fn(0.2, max(0.5, exp * 0.25))
    return min(max_delay, exp + jitter), False, f"exponential backoff ({exp:.1f}s)"
