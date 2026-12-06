import hashlib
import json
import logging
import math
import random
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

import httpx

from app.config import Settings, get_settings
from app.services.rate_limiter import (
    RollingTokenRateLimiter,
    build_token_bounded_batches,
    compute_429_retry_delay,
    estimate_tokens,
    get_shared_rate_limiter,
    parse_google_retry_info,
    parse_retry_after_header,
)

logger = logging.getLogger(__name__)
_RETRYABLE_LLM_STATUS_CODES: frozenset[int] = frozenset({502, 503, 504})

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}|[0-9]+")


class ProviderError(RuntimeError):
    """Raised when an embedding or LLM provider fails or is misconfigured."""


def format_chunk_for_embedding(file_path: str, content: str) -> str:
    """Format a code chunk consistently for code retrieval embeddings."""
    return f"title: {file_path} | text: {content}"


def format_query_for_embedding(question: str) -> str:
    """Format a natural-language question consistently for code retrieval."""
    return f"task: code retrieval | query: {question}"


class EmbeddingProvider(ABC):
    provider_name: str
    model_name: str
    dimension: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate one embedding vector per input string."""


class LLMProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a grounded completion for the given prompts."""


class MockEmbeddingProvider(EmbeddingProvider):
    """Deterministic unit-normalized token-projection embedder for offline testing.

    Projects word tokens and character trigrams into a fixed-dimension vector via
    signed feature hashing so lexically related code chunks and queries rank higher
    under cosine similarity without external API keys.
    """

    provider_name = "mock"
    model_name = "deterministic-token-hash-v1"

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for tok in tokens:
            self._add_feature(vec, f"w:{tok}", 2.0)
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    self._add_feature(vec, f"c:{tok[i:i+3]}", 0.5)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % self.dimension
        sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * weight


class MockLLMProvider(LLMProvider):
    """Deterministic extractive responder for offline testing and smoke verification."""

    provider_name = "mock"
    model_name = "mock-grounded-extractive-v1"

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        # Extract the question, optional coverage summary, and source blocks deterministically
        question_match = re.search(r"Question:\s*(.+)", user_prompt)
        question = question_match.group(1).strip() if question_match else "your question"

        assessment_match = re.search(r"Coverage assessment:\s*(\S+)", user_prompt)
        assessment = assessment_match.group(1).strip() if assessment_match else None
        files_match = re.search(r"Indexed files:\s*(\d+\s*/\s*\d+)", user_prompt)
        chunks_match = re.search(r"Indexed chunks:\s*(\d+\s*/\s*\d+)", user_prompt)
        terms_match = re.search(r"Search terms checked:\s*(.+)", user_prompt)

        source_blocks = re.findall(
            r"\[Source\s+\d+\]\s+([^\n]+)\n```[^\n]*\n(.*?)```",
            user_prompt,
            flags=re.DOTALL,
        )

        if assessment == "no_evidence_in_inspected_files":
            files_info = files_match.group(1) if files_match else "all indexed"
            chunks_info = chunks_match.group(1) if chunks_match else "all indexed"
            terms_info = terms_match.group(1).strip() if terms_match else "(none)"
            lines = [
                f"**Verdict: No evidence found in the inspected files** for \"{question}\".",
                "",
                f"- Repository-wide keyword/symbol search scanned `{files_info}` files (`{chunks_info}` chunks) for `{terms_info}` and found 0 matching occurrences.",
                "- Note: Only indexed text files were inspected; excluded binaries, build artifacts, or non-indexed files were not scanned.",
            ]
            if source_blocks:
                lines.append("- Closest semantic context reviewed (no implementation confirmed):")
                for header, _ in source_blocks[:2]:
                    lines.append(f"  - `{header}`")
            return "\n".join(lines)

        if assessment == "insufficient_coverage":
            files_info = files_match.group(1) if files_match else "unknown"
            chunks_info = chunks_match.group(1) if chunks_match else "unknown"
            lines = [
                f"**Verdict: Insufficient repository coverage** to confirm or rule out \"{question}\".",
                "",
                f"- Inspected `{files_info}` files (`{chunks_info}` chunks); repository-wide coverage or search terms are insufficient to prove absence.",
            ]
            if source_blocks:
                lines.append("- Retrieved snippets inspected (do not prove absence across the full repository):")
                for header, code in source_blocks[:3]:
                    preview_lines = [ln.strip() for ln in code.strip().splitlines() if ln.strip()][:2]
                    preview = " | ".join(preview_lines)
                    lines.append(f"  - `{header}`: `{preview}`")
            return "\n".join(lines)

        if not source_blocks:
            return (
                "Insufficient repository coverage: no relevant code chunks were retrieved "
                f"to answer \"{question}\"."
            )

        header_line = (
            f"**Verdict: Confirmed implementation** — based on the indexed repository sources (mock LLM mode), here are the most relevant findings for \"{question}\":"
            if assessment == "confirmed_evidence_candidates"
            else f"Based on the indexed repository sources (mock LLM mode), here are the most relevant findings for \"{question}\":"
        )
        lines = [header_line, ""]
        for header, code in source_blocks[:3]:
            preview_lines = [ln.strip() for ln in code.strip().splitlines() if ln.strip()][:3]
            preview = " | ".join(preview_lines)
            if len(preview) > 180:
                preview = preview[:177] + "..."
            lines.append(f"- `{header}`: `{preview}`")

        lines.append("")
        lines.append(
            "Configure `LLM_PROVIDER=openai`, `gemini`, or `ollama` in `.env` for full natural-language synthesis."
        )
        return "\n".join(lines)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    provider_name = "openai"

    def __init__(self, api_key: str, model: str, base_url: str, dimension: int) -> None:
        if not api_key:
            raise ProviderError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        self.api_key = api_key
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model_name, "input": texts}
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenAI embeddings request failed: {exc}") from exc

        items = sorted(data.get("data", []), key=lambda item: item["index"])
        vectors = [item["embedding"] for item in items]
        _validate_vector_dimensions(vectors, self.dimension, "OpenAI")
        return vectors


class OpenAILLMProvider(LLMProvider):
    provider_name = "openai"

    def __init__(self, api_key: str, model: str, base_url: str) -> None:
        if not api_key:
            raise ProviderError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        self.api_key = api_key
        self.model_name = model
        self.base_url = base_url.rstrip("/")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions", headers=headers, json=payload
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenAI chat completion failed: {exc}") from exc

        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Unexpected OpenAI response format: {data}") from exc


class GeminiEmbeddingProvider(EmbeddingProvider):
    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        dimension: int,
        *,
        batch_size: int = 8,
        max_tokens_per_minute: int = 20_000,
        max_items_per_minute: int = 60,
        max_concurrency: int = 1,
        max_retries: int = 5,
        rate_limiter: RollingTokenRateLimiter | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ProviderError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
        self.api_key = api_key
        self.model_name = model.removeprefix("models/")
        self.dimension = dimension
        self.batch_size = max(1, batch_size)
        self.max_tokens_per_minute = max(1, max_tokens_per_minute)
        self.max_items_per_minute = max(1, max_items_per_minute)
        self.max_concurrency = max(1, max_concurrency)
        self.max_retries = max(0, max_retries)
        self._sleep = sleep_fn
        self._rate_limiter = rate_limiter or get_shared_rate_limiter(
            "gemini",
            max_tokens_per_minute=self.max_tokens_per_minute,
            max_items_per_minute=self.max_items_per_minute,
            max_concurrency=self.max_concurrency,
        )

    def embed_texts(
        self,
        texts: list[str],
        *,
        on_wait: Callable[..., None] | None = None,
        on_retry: Callable[[int, int, float, str], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []

        batches = build_token_bounded_batches(
            texts,
            lambda t: t,
            max_batch_size=min(self.batch_size, self.max_items_per_minute),
            max_tokens_per_batch=self.max_tokens_per_minute,
        )
        all_vectors: list[list[float]] = []
        for batch in batches:
            all_vectors.extend(
                self._embed_single_batch(batch, on_wait=on_wait, on_retry=on_retry)
            )
        return all_vectors

    def _embed_single_batch(
        self,
        batch: list[str],
        *,
        on_wait: Callable[..., None] | None = None,
        on_retry: Callable[[int, int, float, str], None] | None = None,
    ) -> list[list[float]]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:batchEmbedContents"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        requests_body = [
            {
                "model": f"models/{self.model_name}",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": self.dimension,
            }
            for t in batch
        ]
        estimated_tokens = sum(estimate_tokens(t) for t in batch)
        item_count = len(batch)

        for attempt in range(self.max_retries + 1):
            try:
                resp = self._rate_limiter.run_with_budget(
                    estimated_tokens,
                    lambda: self._post_embed_batch(url, headers, requests_body),
                    items=item_count,
                    on_wait=on_wait,
                )
            except httpx.HTTPError as exc:
                raise ProviderError(f"Gemini embeddings request failed: {exc}") from exc

            if resp.status_code == 429:
                delay, is_daily, reason = compute_429_retry_delay(resp, attempt)
                if is_daily:
                    raise ProviderError(
                        f"Gemini embeddings daily quota exceeded (429): {resp.text[:300]}"
                    )
                if attempt >= self.max_retries:
                    raise ProviderError(
                        f"Gemini embeddings rate-limited (429) after {self.max_retries} retries "
                        f"({reason}): {resp.text[:300]}"
                    )
                if on_retry is not None:
                    on_retry(attempt + 1, self.max_retries, delay, reason)
                self._sleep(delay)
                continue

            if resp.status_code >= 400:
                raise ProviderError(
                    f"Gemini embeddings request failed ({resp.status_code}): {resp.text[:300]}"
                )

            data = resp.json()
            vectors = [item["values"] for item in data.get("embeddings", [])]
            _validate_vector_dimensions(
                vectors, self.dimension, "Gemini", expected_count=len(batch)
            )
            return vectors

        raise ProviderError("Gemini embeddings failed after exhausting retries.")

    @staticmethod
    def _post_embed_batch(
        url: str, headers: dict[str, str], requests_body: list[dict]
    ) -> httpx.Response:
        with httpx.Client(timeout=60.0) as client:
            return client.post(url, headers=headers, json={"requests": requests_body})


class GeminiLLMProvider(LLMProvider):
    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        request_timeout_seconds: float = 90.0,
        total_timeout_seconds: float = 210.0,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 2.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if not api_key:
            raise ProviderError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        self.api_key = api_key
        self.model_name = model.removeprefix("models/")
        self.request_timeout_seconds = max(1.0, request_timeout_seconds)
        self.total_timeout_seconds = max(self.request_timeout_seconds, total_timeout_seconds)
        self.max_retries = max(0, max_retries)
        self.retry_base_delay_seconds = max(0.1, retry_base_delay_seconds)
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._jitter = jitter_fn

    def _compute_transient_delay(
        self,
        attempt: int,
        response: httpx.Response | None = None,
    ) -> float:
        max_delay = 30.0
        if response is not None:
            header_delay = parse_retry_after_header(response.headers)
            if header_delay is not None and header_delay > 0:
                return min(max_delay, header_delay + self._jitter(0.1, 0.5))
            try:
                body = response.json()
                if isinstance(body, dict):
                    google_delay, _ = parse_google_retry_info(body)
                    if google_delay is not None and google_delay > 0:
                        return min(max_delay, google_delay + self._jitter(0.1, 0.5))
            except ValueError:
                pass

        exp = min(max_delay, self.retry_base_delay_seconds * (2**attempt))
        jitter = self._jitter(0.1, max(0.3, exp * 0.25))
        return min(max_delay, exp + jitter)

    @staticmethod
    def _log_attempt(
        level: int,
        event: str,
        *,
        model: str,
        retry_attempt: int,
        upstream_status: int | None,
        elapsed_ms: int,
        exception_type: str | None,
        retry_delay_s: float | None = None,
    ) -> None:
        record = {
            "event": event,
            "provider": "gemini",
            "model": model,
            "retry_attempt": retry_attempt,
            "upstream_status": upstream_status,
            "elapsed_ms": elapsed_ms,
            "exception_type": exception_type,
        }
        if retry_delay_s is not None:
            record["retry_delay_s"] = round(retry_delay_s, 2)
        logger.log(level, json.dumps(record))

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        url = "https://generativelanguage.googleapis.com/v1beta/interactions"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "system_instruction": system_prompt,
            "input": user_prompt,
            "store": False,
            "generation_config": {"temperature": 0.1},
        }

        overall_start = self._clock()
        deadline = overall_start + self.total_timeout_seconds
        last_exc_type: str | None = None
        last_status: int | None = None

        for attempt in range(self.max_retries + 1):
            remaining = deadline - self._clock()
            if remaining <= 0:
                break

            per_attempt_timeout = min(self.request_timeout_seconds, remaining)
            client_timeout = httpx.Timeout(
                per_attempt_timeout,
                connect=min(10.0, per_attempt_timeout),
            )
            attempt_start = self._clock()

            try:
                with httpx.Client(timeout=client_timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
            except (httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
                elapsed_ms = int((self._clock() - attempt_start) * 1000)
                last_exc_type = type(exc).__name__
                last_status = None
                delay = self._compute_transient_delay(attempt)
                remaining_after = deadline - self._clock()

                if attempt >= self.max_retries or remaining_after <= delay:
                    self._log_attempt(
                        logging.ERROR,
                        "llm_request_timeout_exhausted",
                        model=self.model_name,
                        retry_attempt=attempt,
                        upstream_status=None,
                        elapsed_ms=elapsed_ms,
                        exception_type=last_exc_type,
                    )
                    break

                self._log_attempt(
                    logging.WARNING,
                    "llm_request_timeout_retrying",
                    model=self.model_name,
                    retry_attempt=attempt,
                    upstream_status=None,
                    elapsed_ms=elapsed_ms,
                    exception_type=last_exc_type,
                    retry_delay_s=delay,
                )
                self._sleep(delay)
                continue
            except httpx.HTTPError as exc:
                elapsed_ms = int((self._clock() - attempt_start) * 1000)
                exc_name = type(exc).__name__
                self._log_attempt(
                    logging.ERROR,
                    "llm_request_transport_error",
                    model=self.model_name,
                    retry_attempt=attempt,
                    upstream_status=None,
                    elapsed_ms=elapsed_ms,
                    exception_type=exc_name,
                )
                raise ProviderError(
                    f"Unable to reach Gemini Interactions API ({exc_name}). Please try again."
                ) from exc

            elapsed_ms = int((self._clock() - attempt_start) * 1000)

            if resp.status_code in _RETRYABLE_LLM_STATUS_CODES:
                last_exc_type = "HTTPStatusError"
                last_status = resp.status_code
                delay = self._compute_transient_delay(attempt, response=resp)
                remaining_after = deadline - self._clock()

                if attempt >= self.max_retries or remaining_after <= delay:
                    self._log_attempt(
                        logging.ERROR,
                        "llm_request_upstream_exhausted",
                        model=self.model_name,
                        retry_attempt=attempt,
                        upstream_status=resp.status_code,
                        elapsed_ms=elapsed_ms,
                        exception_type=last_exc_type,
                    )
                    break

                self._log_attempt(
                    logging.WARNING,
                    "llm_request_upstream_retrying",
                    model=self.model_name,
                    retry_attempt=attempt,
                    upstream_status=resp.status_code,
                    elapsed_ms=elapsed_ms,
                    exception_type=last_exc_type,
                    retry_delay_s=delay,
                )
                self._sleep(delay)
                continue

            if resp.status_code >= 400:
                self._log_attempt(
                    logging.ERROR,
                    "llm_request_non_retryable_error",
                    model=self.model_name,
                    retry_attempt=attempt,
                    upstream_status=resp.status_code,
                    elapsed_ms=elapsed_ms,
                    exception_type="HTTPStatusError",
                )
                if resp.status_code in {401, 403}:
                    raise ProviderError(
                        f"Gemini API authentication failed (HTTP {resp.status_code}). "
                        "Verify GEMINI_API_KEY configuration."
                    )
                if resp.status_code == 429:
                    raise ProviderError(
                        "Gemini API rate limit exceeded (HTTP 429). Please wait briefly and retry."
                    )
                raise ProviderError(
                    f"Gemini Interactions API rejected the request (HTTP {resp.status_code})."
                )

            data = resp.json()
            text = _extract_interaction_text(data)
            self._log_attempt(
                logging.INFO,
                "llm_request_succeeded",
                model=self.model_name,
                retry_attempt=attempt,
                upstream_status=resp.status_code,
                elapsed_ms=elapsed_ms,
                exception_type=None,
            )
            return text

        total_elapsed_s = self._clock() - overall_start
        attempts_made = min(self.max_retries + 1, attempt + 1 if "attempt" in locals() else 1)
        if last_status is not None:
            raise ProviderError(
                f"Gemini model '{self.model_name}' is temporarily unavailable "
                f"(HTTP {last_status} after {attempts_made} attempts in {total_elapsed_s:.1f}s). "
                "Your repository context is intact; please retry your question shortly."
            )
        raise ProviderError(
            f"Gemini model '{self.model_name}' timed out ({last_exc_type or 'Timeout'}) "
            f"after {attempts_made} attempts in {total_elapsed_s:.1f}s. "
            "Please retry your question in a moment."
        )


def _extract_interaction_text(data: dict) -> str:
    """Extract assistant text from a Gemini Interactions API response."""
    text_parts: list[str] = []

    for step in data.get("steps") or []:
        if step.get("type") == "model_output":
            for block in step.get("content") or []:
                if block.get("type") == "text" and block.get("text"):
                    text_parts.append(str(block["text"]))

    if not text_parts:
        for block in data.get("outputs") or []:
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                text_parts.append(str(block["text"]))

    if not text_parts and isinstance(data.get("output_text"), str) and data["output_text"].strip():
        text_parts.append(data["output_text"])

    combined = "\n".join(part.strip() for part in text_parts if part.strip()).strip()
    if not combined:
        status = data.get("status", "unknown")
        raise ProviderError(
            f"Gemini Interactions API returned no text output (status={status})."
        )
    return combined


class OllamaEmbeddingProvider(EmbeddingProvider):
    provider_name = "ollama"

    def __init__(self, base_url: str, model: str, dimension: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model_name, "input": texts},
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama embed request failed: {exc}") from exc

        vectors = data.get("embeddings", [])
        _validate_vector_dimensions(vectors, self.dimension, "Ollama")
        return vectors


class OllamaLLMProvider(LLMProvider):
    provider_name = "ollama"

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama chat request failed: {exc}") from exc

        try:
            return data["message"]["content"].strip()
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"Unexpected Ollama response format: {data}") from exc


def _validate_vector_dimensions(
    vectors: list[list[float]],
    expected_dim: int,
    provider_label: str,
    expected_count: int | None = None,
) -> None:
    if not vectors:
        raise ProviderError(f"{provider_label} returned no embeddings.")
    if expected_count is not None and len(vectors) != expected_count:
        raise ProviderError(
            f"{provider_label} embedding count mismatch: expected {expected_count}, got {len(vectors)}."
        )
    for idx, vec in enumerate(vectors):
        actual_dim = len(vec)
        if actual_dim != expected_dim:
            raise ProviderError(
                f"{provider_label} embedding dimension mismatch at index {idx}: "
                f"expected {expected_dim}, got {actual_dim}. "
                "Update EMBEDDING_DIMENSION in .env to match your model and recreate the database schema."
            )


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    cfg = settings or get_settings()
    if cfg.embedding_provider == "mock":
        return MockEmbeddingProvider(dimension=cfg.embedding_dimension)
    if cfg.embedding_provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=cfg.openai_api_key,
            model=cfg.openai_embedding_model,
            base_url=cfg.openai_base_url,
            dimension=cfg.embedding_dimension,
        )
    if cfg.embedding_provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=cfg.gemini_api_key,
            model=cfg.gemini_embedding_model,
            dimension=cfg.embedding_dimension,
            batch_size=cfg.embedding_batch_size,
            max_tokens_per_minute=cfg.embedding_max_tokens_per_minute,
            max_items_per_minute=cfg.embedding_max_items_per_minute,
            max_concurrency=cfg.embedding_max_concurrency,
            max_retries=cfg.embedding_max_retries,
        )
    if cfg.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_embedding_model,
            dimension=cfg.embedding_dimension,
        )
    raise ProviderError(f"Unsupported embedding provider: {cfg.embedding_provider}")


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    cfg = settings or get_settings()
    if cfg.llm_provider == "mock":
        return MockLLMProvider()
    if cfg.llm_provider == "openai":
        return OpenAILLMProvider(
            api_key=cfg.openai_api_key,
            model=cfg.openai_chat_model,
            base_url=cfg.openai_base_url,
        )
    if cfg.llm_provider == "gemini":
        return GeminiLLMProvider(
            api_key=cfg.gemini_api_key,
            model=cfg.gemini_chat_model,
            request_timeout_seconds=cfg.llm_request_timeout_seconds,
            total_timeout_seconds=cfg.llm_total_timeout_seconds,
            max_retries=cfg.llm_max_retries,
            retry_base_delay_seconds=cfg.llm_retry_base_delay_seconds,
        )
    if cfg.llm_provider == "ollama":
        return OllamaLLMProvider(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_chat_model,
        )
    raise ProviderError(f"Unsupported LLM provider: {cfg.llm_provider}")
