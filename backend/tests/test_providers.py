import json
import logging
import math

import httpx
import pytest

from app.config import Settings
from app.services.providers import (
    GeminiEmbeddingProvider,
    GeminiLLMProvider,
    MockEmbeddingProvider,
    MockLLMProvider,
    ProviderError,
    format_chunk_for_embedding,
    format_query_for_embedding,
    get_embedding_provider,
    get_llm_provider,
)
from app.services.rate_limiter import RollingTokenRateLimiter


_ORIG_HTTPX_CLIENT = httpx.Client


def _patch_httpx_transport(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    transport = httpx.MockTransport(handler)

    def _mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return _ORIG_HTTPX_CLIENT(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _mock_client)


def test_mock_embedding_provider_produces_normalized_vectors_and_ranks_similar_code() -> None:
    embedder = MockEmbeddingProvider(dimension=128)
    vectors = embedder.embed_texts(
        [
            "def verify_jwt_token(token: str): return decode_jwt(token)",
            "SELECT * FROM invoices WHERE customer_id = 42",
            "How does JWT token verification work?",
        ]
    )

    assert len(vectors) == 3
    for vec in vectors:
        assert len(vec) == 128
        norm = math.sqrt(sum(v * v for v in vec))
        assert norm == pytest.approx(1.0, abs=1e-5)

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    sim_jwt = cosine(vectors[0], vectors[2])
    sim_sql = cosine(vectors[1], vectors[2])
    assert sim_jwt > sim_sql


def test_mock_llm_provider_cites_retrieved_sources() -> None:
    llm = MockLLMProvider()
    user_prompt = (
        "Retrieved Code Context:\n\n"
        "[Source 1] app/auth.py:L10-L20 (similarity=0.850)\n"
        "```python\ndef verify_token(tok: str) -> bool:\n    return tok.startswith('ok_')\n```\n\n"
        "Question: How are tokens verified?"
    )
    answer = llm.complete("You are RepoLens.", user_prompt)
    assert "app/auth.py:L10-L20" in answer
    assert "verify_token" in answer


def test_provider_factories_require_api_keys_when_configured() -> None:
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        get_embedding_provider(Settings(embedding_provider="openai", openai_api_key=""))

    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        get_llm_provider(Settings(llm_provider="gemini", gemini_api_key=""))


def test_independent_embedding_and_llm_provider_selection() -> None:
    cfg = Settings(
        embedding_provider="gemini",
        llm_provider="mock",
        gemini_api_key="dummy-key",
        gemini_embedding_model="gemini-embedding-2",
        embedding_dimension=768,
    )
    emb = get_embedding_provider(cfg)
    llm = get_llm_provider(cfg)
    assert isinstance(emb, GeminiEmbeddingProvider)
    assert emb.model_name == "gemini-embedding-2"
    assert emb.dimension == 768
    assert isinstance(llm, MockLLMProvider)


def test_chunk_and_query_formatting_helpers() -> None:
    assert (
        format_chunk_for_embedding("src/auth.py", "def login(): pass")
        == "title: src/auth.py | text: def login(): pass"
    )
    assert (
        format_query_for_embedding("How does login work?")
        == "task: code retrieval | query: How does login work?"
    )


def test_gemini_embedding_provider_uses_header_auth_and_768_dim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    {"values": [0.01] * 768},
                    {"values": [0.02] * 768},
                ]
            },
        )

    _patch_httpx_transport(monkeypatch, handler)

    provider = GeminiEmbeddingProvider(
        api_key="test-gemini-secret",
        model="gemini-embedding-2",
        dimension=768,
    )
    vectors = provider.embed_texts(
        [
            "title: app.py | text: print('hi')",
            "task: code retrieval | query: what prints hi?",
        ]
    )

    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:batchEmbedContents"
    )
    assert "key=" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "test-gemini-secret"
    assert len(captured["body"]["requests"]) == 2
    assert captured["body"]["requests"][0]["model"] == "models/gemini-embedding-2"
    assert captured["body"]["requests"][0]["outputDimensionality"] == 768
    assert len(vectors) == 2
    assert len(vectors[0]) == 768
    assert len(vectors[1]) == 768


def test_gemini_embedding_provider_rejects_dimension_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [{"values": [0.1] * 512}]})

    _patch_httpx_transport(monkeypatch, handler)
    provider = GeminiEmbeddingProvider(
        api_key="test-gemini-secret",
        model="gemini-embedding-2",
        dimension=768,
    )
    with pytest.raises(ProviderError, match="expected 768, got 512"):
        provider.embed_texts(["title: a.py | text: x = 1"])


def test_gemini_llm_provider_uses_interactions_api_and_header_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "inter_123",
                "status": "completed",
                "model": "gemini-3.8-flash",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": "Authentication is handled in `src/auth.py:L1-L4`.",
                            }
                        ],
                    }
                ],
            },
        )

    _patch_httpx_transport(monkeypatch, handler)

    llm = GeminiLLMProvider(api_key="test-gemini-secret", model="gemini-3.8-flash")
    reply = llm.complete("System instructions", "User prompt with code")

    assert captured["url"] == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert "key=" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "test-gemini-secret"
    assert captured["body"]["model"] == "gemini-3.8-flash"
    assert captured["body"]["system_instruction"] == "System instructions"
    assert captured["body"]["input"] == "User prompt with code"
    assert captured["body"]["store"] is False
    assert reply == "Authentication is handled in `src/auth.py:L1-L4`."


def test_gemini_llm_provider_handles_http_errors_and_empty_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def error_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "API key invalid"}})

    _patch_httpx_transport(monkeypatch, error_handler)
    llm = GeminiLLMProvider(api_key="bad-key", model="gemini-3.8-flash")
    with pytest.raises(ProviderError, match="401"):
        llm.complete("sys", "usr")

    def empty_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "inter_empty", "status": "completed", "steps": []})

    _patch_httpx_transport(monkeypatch, empty_handler)
    with pytest.raises(ProviderError, match="no text output"):
        llm.complete("sys", "usr")


def test_gemini_embedding_provider_retries_429_and_reports_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []
    retries: list[tuple[int, int, float, str]] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                "retryDelay": "11s",
                            }
                        ],
                    }
                },
            )
        return httpx.Response(200, json={"embeddings": [{"values": [0.05] * 768}]})

    _patch_httpx_transport(monkeypatch, handler)
    limiter = RollingTokenRateLimiter(max_tokens_per_minute=20_000, max_concurrency=1)
    provider = GeminiEmbeddingProvider(
        api_key="test-gemini-secret",
        model="gemini-embedding-2",
        dimension=768,
        batch_size=8,
        max_retries=3,
        rate_limiter=limiter,
        sleep_fn=sleeps.append,
    )

    vectors = provider.embed_texts(
        ["title: app.py | text: x = 1"],
        on_retry=lambda a, m, d, r: retries.append((a, m, d, r)),
    )

    assert attempts == 2
    assert len(vectors) == 1
    assert len(vectors[0]) == 768
    assert len(sleeps) == 1
    assert 11.0 <= sleeps[0] <= 12.5
    assert len(retries) == 1
    assert retries[0][0] == 1 and retries[0][1] == 3


def test_gemini_embedding_provider_stops_at_max_retries_on_persistent_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "1"})

    _patch_httpx_transport(monkeypatch, handler)
    limiter = RollingTokenRateLimiter(max_tokens_per_minute=20_000, max_concurrency=1)
    provider = GeminiEmbeddingProvider(
        api_key="test-gemini-secret",
        model="gemini-embedding-2",
        dimension=768,
        max_retries=2,
        rate_limiter=limiter,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(ProviderError, match="after 2 retries"):
        provider.embed_texts(["title: a.py | text: pass"])

    assert calls == 3  # initial attempt + 2 retries
    assert len(sleeps) == 2


def test_gemini_embedding_provider_fails_fast_on_daily_quota_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [{"quotaId": "RequestsPerDay-FreeTier"}],
                        }
                    ],
                }
            },
        )

    _patch_httpx_transport(monkeypatch, handler)
    limiter = RollingTokenRateLimiter(max_tokens_per_minute=20_000, max_concurrency=1)
    provider = GeminiEmbeddingProvider(
        api_key="test-gemini-secret",
        model="gemini-embedding-2",
        dimension=768,
        max_retries=5,
        rate_limiter=limiter,
        sleep_fn=lambda _: None,
    )

    with pytest.raises(ProviderError, match="daily quota"):
        provider.embed_texts(["title: a.py | text: pass"])

    assert calls == 1


def test_gemini_embedding_provider_splits_into_small_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        n = len(body["requests"])
        batch_sizes.append(n)
        return httpx.Response(200, json={"embeddings": [{"values": [0.01] * 768} for _ in range(n)]})

    _patch_httpx_transport(monkeypatch, handler)
    limiter = RollingTokenRateLimiter(max_tokens_per_minute=20_000, max_concurrency=1)
    provider = GeminiEmbeddingProvider(
        api_key="test-gemini-secret",
        model="gemini-embedding-2",
        dimension=768,
        batch_size=8,
        rate_limiter=limiter,
    )

    vectors = provider.embed_texts([f"title: f{i}.py | text: x = {i}" for i in range(18)])
    assert batch_sizes == [8, 8, 2]
    assert len(vectors) == 18


def test_gemini_batch_of_eight_consumes_eight_rpm_units_and_enforces_rpm_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 500.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        n = len(body["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [0.02] * 768} for _ in range(n)]})

    _patch_httpx_transport(monkeypatch, handler)

    limiter = RollingTokenRateLimiter(
        max_tokens_per_minute=20_000,
        max_items_per_minute=12,
        max_concurrency=1,
        window_seconds=60.0,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
    )
    provider = GeminiEmbeddingProvider(
        api_key="test-gemini-secret",
        model="gemini-embedding-2",
        dimension=768,
        batch_size=8,
        max_tokens_per_minute=20_000,
        max_items_per_minute=12,
        rate_limiter=limiter,
    )

    # First batch of 8 consumes 8 RPM units
    batch_one = provider.embed_texts([f"title: a{i}.py | text: x = {i}" for i in range(8)])
    assert len(batch_one) == 8
    assert limiter.current_window_items() == 8

    # Second batch of 8 exceeds 12 RPM and must wait for the rolling 60s window
    now = 510.0
    batch_two = provider.embed_texts([f"title: b{i}.py | text: y = {i}" for i in range(8)])
    assert len(batch_two) == 8
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(50.05, abs=0.01)
    assert limiter.current_window_items() == 8


def test_gemini_llm_retries_read_and_connect_timeout_then_succeeds_with_safe_logging(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    attempts = 0
    sleeps: list[float] = []
    now = 1000.0

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts, now
        attempts += 1
        now += 1.5
        if attempts == 1:
            raise httpx.ReadTimeout("The read operation timed out", request=request)
        if attempts == 2:
            raise httpx.ConnectTimeout("The connect operation timed out", request=request)
        return httpx.Response(
            200,
            json={
                "id": "inter_ok",
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "Confirmed in `src/app.py:L1-L5`."}],
                    }
                ],
            },
        )

    _patch_httpx_transport(monkeypatch, handler)
    caplog.set_level(logging.INFO, logger="app.services.providers")

    secret_key = "super-secret-gemini-key-do-not-log"
    secret_prompt = "SECRET_SOURCE_CODE_SNIPPET_XYZ"
    llm = GeminiLLMProvider(
        api_key=secret_key,
        model="gemini-3.8-flash",
        request_timeout_seconds=30.0,
        total_timeout_seconds=120.0,
        max_retries=2,
        retry_base_delay_seconds=2.0,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
        jitter_fn=lambda a, b: 0.2,
    )

    reply = llm.complete("System instructions", secret_prompt)
    assert reply == "Confirmed in `src/app.py:L1-L5`."
    assert attempts == 3
    assert sleeps == [pytest.approx(2.2), pytest.approx(4.2)]

    # Safe structured logs must include metadata and NEVER include keys, headers, or prompts
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_key not in log_text
    assert secret_prompt not in log_text
    assert "x-goog-api-key" not in log_text
    assert '"exception_type": "ReadTimeout"' in log_text
    assert '"exception_type": "ConnectTimeout"' in log_text
    assert '"retry_attempt": 0' in log_text
    assert '"retry_attempt": 1' in log_text
    assert '"retry_attempt": 2' in log_text
    assert '"upstream_status": 200' in log_text
    assert '"elapsed_ms":' in log_text


def test_gemini_llm_exhausts_repeated_timeouts_and_returns_friendly_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []
    now = 2000.0

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts, now
        attempts += 1
        now += 10.0
        raise httpx.ReadTimeout("The read operation timed out", request=request)

    _patch_httpx_transport(monkeypatch, handler)

    llm = GeminiLLMProvider(
        api_key="test-key",
        model="gemini-3.8-flash",
        request_timeout_seconds=20.0,
        total_timeout_seconds=90.0,
        max_retries=2,
        retry_base_delay_seconds=1.5,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
        jitter_fn=lambda a, b: 0.1,
    )

    with pytest.raises(ProviderError, match="timed out.*ReadTimeout.*3 attempts"):
        llm.complete("sys", "usr")

    assert attempts == 3
    assert len(sleeps) == 2


def test_gemini_llm_retries_503_with_retry_after_and_502_504_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                503,
                headers={"Retry-After": "4"},
                json={"error": {"message": "Service temporarily unavailable"}},
            )
        if attempts == 2:
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(
            200,
            json={
                "id": "inter_recovered",
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "Recovered cleanly."}],
                    }
                ],
            },
        )

    _patch_httpx_transport(monkeypatch, handler)

    llm = GeminiLLMProvider(
        api_key="test-key",
        model="gemini-3.8-flash",
        max_retries=2,
        retry_base_delay_seconds=1.0,
        sleep_fn=sleeps.append,
        jitter_fn=lambda a, b: 0.25,
    )

    reply = llm.complete("sys", "usr")
    assert reply == "Recovered cleanly."
    assert attempts == 3
    assert sleeps[0] == pytest.approx(4.25)
    assert sleeps[1] == pytest.approx(2.25)


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_gemini_llm_does_not_retry_non_retryable_errors(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, json={"error": {"message": "Client error"}})

    _patch_httpx_transport(monkeypatch, handler)

    llm = GeminiLLMProvider(
        api_key="test-key",
        model="gemini-3.8-flash",
        max_retries=3,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(ProviderError, match=f"HTTP {status_code}"):
        llm.complete("sys", "usr")

    assert attempts == 1
    assert sleeps == []
