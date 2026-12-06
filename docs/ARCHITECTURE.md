# RepoLens Architecture

## System Overview

RepoLens is a modular Retrieval-Augmented Generation (RAG) platform for codebase intelligence. It ingests public GitHub repositories safely without executing repository code, splits source files into line-numbered chunks, indexes vector embeddings in PostgreSQL via `pgvector`, and answers natural-language engineering questions with grounded file paths and line citations.

```
┌─────────────────────────┐       HTTP/JSON        ┌──────────────────────────────┐
│   Next.js + TypeScript  │ ─────────────────────▶ │      FastAPI Backend         │
│   Developer Dashboard   │ ◀───────────────────── │  (REST API + BackgroundTasks)│
└─────────────────────────┘                        └──────────────┬───────────────┘
                                                                  │
                    ┌─────────────────────────────────────────────┼──────────────────────────────┐
                    ▼                                             ▼                              ▼
        ┌───────────────────────┐                     ┌───────────────────────┐      ┌───────────────────────┐
        │   Safe Git Cloner &   │                     │   Configurable AI     │      │ PostgreSQL + pgvector │
        │  Line-Aware Chunker   │                     │  Providers (Embed/LLM)│      │  repositories +       │
        │ (TempDir, No Execute) │                     │ OpenAI|Gemini|Ollama| │      │  code_chunks (HNSW)   │
        └───────────────────────┘                     │         Mock          │      └───────────────────────┘
                                                      └───────────────────────┘
```

## Core Components

### 1. Frontend (`frontend/`)
- **Framework**: Next.js (App Router) + TypeScript + Tailwind CSS.
- **Responsibilities**:
  - Repository URL submission with client-side + server-side validation feedback.
  - Repository sidebar with live status polling (`pending`, `cloning`, `indexing`, `ready`, `failed`) and deletion/re-indexing actions.
  - Natural-language Q&A chat panel scoped to a selected `ready` repository.
  - Interactive Source Reference inspector showing `file_path`, `L{start}-L{end}`, cosine similarity score, language badge, and line-numbered source snippet.

### 2. Backend API (`backend/app/`)
- **Framework**: FastAPI + Pydantic v2 + SQLAlchemy 2.0.
- **Endpoints**:
  - `GET /health` — database connectivity, pgvector extension check, and active provider config.
  - `POST /api/repositories` — validates GitHub HTTPS URL, creates or resets a repository record, and dispatches background indexing via FastAPI `BackgroundTasks`.
  - `GET /api/repositories` — lists indexed/indexing repositories ordered by update time.
  - `GET /api/repositories/{id}` — returns status, commit SHA, file/chunk counts, and error details if failed.
  - `DELETE /api/repositories/{id}` — deletes repository metadata and cascades chunk deletion.
  - `POST /api/repositories/{id}/query` — embeds user query, combines pgvector cosine search with repository-wide keyword/symbol search (`search.py`) for existence/symbol queries, builds a coverage-aware grounded prompt, calls the LLM, and returns the verdict-classified answer, coverage metadata, and verified source references.

### 3. Safe Ingestion & Chunking Pipeline (`backend/app/services/`)
- **URL Validation (`url_validator.py`)**:
  - Enforces `https://` scheme, exact `github.com` host, no userinfo/query/fragments, and strict `owner`/`repo` character allowlists (`[A-Za-z0-9._-]`).
  - Canonicalizes URLs (e.g., stripping trailing `.git` or `/`) to prevent duplicate entries.
- **Sandboxed Git Clone (`ingester.py`)**:
  - Clones into `tempfile.TemporaryDirectory()` that is always deleted in `finally`.
  - Executes `git clone --depth 1 --single-branch` with `-c core.hooksPath=/dev/null`, `-c submodule.recurse=false`, `-c protocol.file.allow=never`, explicit `--` argument delimiter, and hard subprocess timeout.
  - Never executes any repository file, package manager, or build tool.
- **File Filtering & Secret Exclusion (`ingester.py`)**:
  - Skips symlinks (`os.path.islink`, `followlinks=False`) to prevent path traversal outside the temp directory.
  - Excludes `.git`, `node_modules`, `dist`, `build`, `.next`, `out`, `target`, `__pycache__`, `.venv`, `venv`, `vendor`, `coverage`, and lockfiles.
  - Excludes secret files (`.env`, `.env.*` except `.env.example`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa`, `id_ed25519`, `credentials.json`, `.npmrc`, `.pypirc`).
  - Enforces per-file size limits (`MAX_FILE_SIZE_BYTES`), total file count (`MAX_REPO_FILES`), total byte budget (`MAX_TOTAL_BYTES`), and NUL-byte / UTF-8 binary detection.
- **Line-Preserving Code Chunker (`chunker.py`)**:
  - Splits files into overlapping windows (`CHUNK_MAX_LINES`, `CHUNK_OVERLAP_LINES`, `CHUNK_MAX_CHARS`).
  - Prefers boundary splits at blank lines or structural declarations (`def `, `async def `, `class `, `function `, `export `, `func `, `struct `, `impl `) near the target window end.
  - Records exact 1-indexed `start_line` and `end_line` for every chunk.

### 4. Configurable AI Providers (`backend/app/services/providers.py`)
- Abstract `EmbeddingProvider` and `LLMProvider` interfaces selected via `EMBEDDING_PROVIDER` and `LLM_PROVIDER`:
  - `openai` — OpenAI Embeddings + Chat Completions API via `httpx`.
  - `gemini` — Google Gemini `gemini-embedding-2` (`v1beta/models/...:batchEmbedContents` with `outputDimensionality`) + Gemini Interactions API (`v1beta/interactions` with `gemini-3.8-flash`) authenticated via `x-goog-api-key` headers.
  - `ollama` — Local Ollama `/api/embed` and `/api/chat` endpoints.
  - `mock` — Deterministic local token-projection embedder + extractive grounded responder for zero-cost testing and CI without external API keys.

### 5. Database Layer (`backend/app/models.py`, `backend/app/db.py`)
- **PostgreSQL 16 + pgvector**:
  - `repositories` table: UUID primary key, normalized URL, owner, name, default branch, commit SHA, status, error message, file/chunk counts, progress/retry counters (`total_chunks`, `embedded_chunks`, `retry_count`, `progress_message`), staging fingerprint (`staging_run_id`, `staging_manifest`), timestamps.
  - `code_chunks` table: UUID primary key, foreign key to `repositories` (`ON DELETE CASCADE`), `file_path`, `language`, `start_line`, `end_line`, `content`, `char_count`, `embedding` (`VECTOR(EMBEDDING_DIMENSION)`).
  - `staged_chunks` table: staging buffer for resumable, rate-limited indexing; existing `code_chunks` are never deleted until 100% of replacement embeddings are generated, dimension-validated, and swapped atomically in one transaction.
  - HNSW cosine index (`vector_cosine_ops`) on `code_chunks.embedding` for fast approximate nearest-neighbor retrieval.

## Why This Architecture (MVP Trade-offs)
- **FastAPI `BackgroundTasks` instead of Celery + Redis**: Keeps deployment to 3 containers (DB, API, UI) with zero broker overhead while still returning HTTP `202` immediately on repository submission. Easily replaceable with a worker queue if multi-worker concurrency or durable retries are needed later.
- **PostgreSQL + pgvector instead of a separate vector DB**: Stores relational repository metadata and vector embeddings in one ACID database, eliminating cross-store sync bugs and simplifying cascade deletes.
- **Line-range heuristic chunker instead of full Tree-sitter AST per language**: Works uniformly across Python, TypeScript, Go, Rust, Java, SQL, Markdown, and config files with zero native parser build dependencies, while preserving exact line numbers.
