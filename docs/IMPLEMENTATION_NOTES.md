# RepoLens Implementation Notes (Interview & Deep-Dive Guide)

This document captures key engineering decisions, invariants, and trade-offs made in RepoLens.

## 1. Security & Safe Repository Inspection
- **Threat**: Accepting arbitrary URLs and running `git clone` or reading files can expose SSRF, local file read (`file://`), git hook execution, symlink escapes, zip/repo bombs, and accidental ingestion of secrets.
- **Mitigations implemented**:
  1. **Strict URL Parsing**: Only `https` scheme with exact host `github.com`, no credentials/userinfo, no query string/fragment, and strict `[A-Za-z0-9._-]+` path segments.
  2. **Git Argument & Hook Hardening**: `git clone` is invoked via `subprocess.run` with `shell=False`, `--` separator before positional arguments, `-c core.hooksPath=/dev/null`, `-c submodule.recurse=false`, `-c protocol.file.allow=never`, and a hard timeout.
  3. **No Code Execution**: Files are read strictly as UTF-8 text; no AST evaluation, `import`, or build scripts run.
  4. **Symlink & Traversal Defense**: Directory walking explicitly checks `not os.path.islink(path)` and resolves real paths inside the temp root.
  5. **Resource Budgets**: Bounded depth (`--depth 1`), per-file byte cap, max file count, and max total repo bytes.
  6. **Secret & Binary Filtering**: Denylist for `.env*` (keeping `.env.example`), private key/certificate extensions, cloud credential files, plus NUL-byte binary detection.

## 2. Line-Accurate Code Chunking
- **Goal**: Every retrieved chunk must map back to exact 1-indexed `(start_line, end_line)` in `file_path` so the LLM and UI cite verifiable locations.
- **Algorithm**:
  - Split file into lines keeping 1-indexed line offsets.
  - Advance a window up to `CHUNK_MAX_LINES` and `CHUNK_MAX_CHARS`.
  - When approaching the limit (past 60% of window), scan backward for a natural boundary (blank line or top-level function/class declaration) to avoid slicing mid-function where possible.
  - Overlap the next chunk by `CHUNK_OVERLAP_LINES` (clamped so progress is always monotonic) to preserve context across boundaries.

## 3. Vector Retrieval & Grounded Prompting
- **Metric**: Cosine distance (`embedding <=> query_vector`) via `pgvector`, converted to similarity `1 - distance`.
- **Dimension Consistency**: `EMBEDDING_DIMENSION` must match the active `EMBEDDING_PROVIDER` model (e.g., `1536` for OpenAI `text-embedding-3-small`, `768` for Gemini `gemini-embedding-2` via `outputDimensionality` and Ollama `nomic-embed-text`). If you change `EMBEDDING_DIMENSION`, recreate the `code_chunks` table or database volume. Switching `EMBEDDING_PROVIDER` also requires re-indexing existing repositories because different embedding models produce incompatible vector spaces.
- **Task & Title Formatting**: Repository code chunks are formatted as `title: <file_path> | text: <chunk_content>` during indexing, and retrieval questions are formatted as `task: code retrieval | query: <question>` during querying.
- **Prompt Grounding**: Retrieved chunks are formatted with explicit `[Source N] file_path:Lstart-Lend` headers alongside a `[Retrieval Coverage Summary]` block. The system prompt requires the LLM to distinguish between (1) confirmed implementation with source evidence, (2) no evidence found in the inspected files (only when repository-wide keyword/symbol search scanned the full index), and (3) insufficient repository coverage — never claiming absence from top-K semantic retrieval alone.

## 6. Hybrid Semantic + Repository-Wide Keyword Search (`search.py`, `rag.py`)
- **Problem**: Top-K vector search cannot prove a feature or symbol is absent from a codebase.
- **Solution**: `search.py` detects existence/negative-existence questions, extracts symbol/path/keyword terms, runs a SQL `ILIKE` scan over **all** indexed `code_chunks.file_path` and `code_chunks.content` rows for the repository, merges keyword hits with semantic top-K results (deduplicating as `hybrid`), and computes `RetrievalCoverage` so answers remain grounded and honest without re-indexing or altering `EMBEDDING_DIMENSION`.

## 4. Provider Abstraction (`mock` vs Cloud/Local)
- Using `httpx` directly for OpenAI, Gemini, and Ollama keeps dependencies minimal and behavior transparent.
- Gemini requests pass `GEMINI_API_KEY` exclusively via the `x-goog-api-key` HTTP header (never in URL query parameters) and use the Gemini Interactions API (`POST /v1beta/interactions`) with `store: false` for stateless grounded Q&A.
- The `mock` embedding provider computes normalized character/token n-gram projections so tests and local smoke runs verify genuine semantic/lexical vector ordering in PostgreSQL without external API keys or fabricated test assertions.

## 5. Free-Tier Rate Limiting & Safe Resumable Indexing (`rate_limiter.py`, `indexer.py`)
- **Dual Rolling TPM + RPM Budget**: `RollingTokenRateLimiter` enforces both `EMBEDDING_MAX_TOKENS_PER_MINUTE=20000` and `EMBEDDING_MAX_ITEMS_PER_MINUTE=60` (counting every text item inside `batchEmbedContents`, matching AI Studio Free Tier metering) over a 60-second sliding window with `EMBEDDING_MAX_CONCURRENCY=1` across all embedding requests, using a conservative code token estimator (`ceil(len(text)/3) + 8`).
- **Small Token-Bounded Batches**: Chunks are grouped into batches of up to `EMBEDDING_BATCH_SIZE=8` (and dynamically split earlier if a batch would exceed the token ceiling).
- **429 Retry Handling**: Parses `Retry-After` headers and `google.rpc.RetryInfo.retryDelay`, fails fast on daily quota (`QuotaFailure` `PerDay`/`RPD`), and otherwise applies bounded exponential backoff with jitter up to `EMBEDDING_MAX_RETRIES=5`.
- **Safe Atomic Re-Indexing & Resumption**: Each batch checkpoints into `staged_chunks` keyed by `(repository_id, run_id, chunk_index)` and a SHA-256 `staging_manifest` (commit SHA + embedding provider/model/dimension + chunk ranges). Interrupted runs resume from the remaining un-staged chunks, and existing `code_chunks` are swapped atomically only after 100% of replacement chunks are validated.
