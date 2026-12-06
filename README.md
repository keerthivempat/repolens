# RepoLens

AI-powered codebase intelligence platform built with **Next.js + TypeScript**, **FastAPI**, **PostgreSQL + pgvector**, and configurable **Embedding / LLM providers** (`openai`, `gemini`, `ollama`, or deterministic `mock` for zero-cost local testing).

## Features

- **Safe GitHub Ingestion**: Strictly validates public `https://github.com/<owner>/<repo>` URLs, shallow-clones into temporary directories with git hooks/submodules disabled, never executes repository code, enforces file/repo size limits, and skips symlinks, binaries, `node_modules`, `.git`, build folders, and secrets (`.env*`, `.pem`, `.key`, credentials).
- **Line-Accurate Code Chunking**: Splits source files into overlapping line-numbered chunks preserving exact `file_path`, `start_line`, and `end_line`.
- **PostgreSQL + pgvector Search**: Persists repository metadata and chunk embeddings with an HNSW cosine similarity index (`vector_cosine_ops`).
- **Grounded Q&A with Citations**: Retrieves top-k relevant chunks via cosine distance, sends grounded context to the configured LLM provider, and returns answers with exact file paths and line references.
- **Developer Dashboard**: Next.js + TypeScript 3-column workspace featuring repository connection, live indexing status polling, Q&A chat, and an interactive line-numbered source snippet inspector.

## Project Structure

```text
repolens/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI app, lifespan DB init, REST endpoints
│   │   ├── config.py              # Environment-based Pydantic Settings
│   │   ├── db.py                  # SQLAlchemy engine, SessionLocal, pgvector init
│   │   ├── models.py              # Repository & CodeChunk ORM models
│   │   ├── schemas.py             # Request/response Pydantic schemas
│   │   └── services/
│   │       ├── url_validator.py   # Strict GitHub HTTPS URL validator
│   │       ├── ingester.py        # Safe shallow clone & file/secret filtering
│   │       ├── chunker.py         # Line-preserving code chunker
│   │       ├── providers.py       # OpenAI, Gemini, Ollama & Mock providers
│   │       ├── indexer.py         # Background indexing pipeline
│   │       └── rag.py             # Vector search & grounded Q&A prompt builder
│   ├── tests/                     # Pytest unit & PostgreSQL integration tests
│   ├── Dockerfile
│   ├── pytest.ini
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/                   # Next.js App Router layout & dashboard page
│   │   ├── components/            # ConnectRepoForm, RepoSidebar, ChatPanel, SourceViewer
│   │   └── lib/                   # Typed API client & interfaces
│   ├── Dockerfile
│   └── package.json
├── docs/
│   ├── ARCHITECTURE.md
│   └── IMPLEMENTATION_NOTES.md
├── docker-compose.yml
└── .env.example
```

## Quick Start

### 1. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` to pick your providers (`mock` works out of the box with zero API keys; or choose `openai`, `gemini`, or `ollama` and set the corresponding key and `EMBEDDING_DIMENSION`).

> **Note**: `EMBEDDING_DIMENSION` must match your embedding model (e.g., `1536` for `text-embedding-3-small`, `768` for Gemini `gemini-embedding-2` with `outputDimensionality=768` or Ollama `nomic-embed-text`). Changing `EMBEDDING_PROVIDER` requires re-indexing existing repositories.

### 2. Run Everything with Docker Compose

```bash
docker compose up --build
```

- **Frontend Dashboard**: http://localhost:3000
- **Backend API & Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

### 3. Local Development (Database in Docker, Backend & Frontend Locally)

Start PostgreSQL + `pgvector`:

```bash
docker compose up -d db
```

Run the FastAPI backend:

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Run the Next.js frontend:

```bash
cd frontend
npm install
npm run dev
```

## Running Tests

With PostgreSQL (`db`) running (`docker compose up -d db`):

```bash
cd backend
.venv/bin/pytest -v
```

Frontend typecheck and production build verification:

```bash
cd frontend
npm run typecheck
npm run build
```

## API Reference

- `GET /health` — database, `pgvector` extension, and provider status
- `POST /api/repositories` — validate GitHub HTTPS URL and start background indexing (`202 Accepted`)
- `GET /api/repositories` — list connected repositories and indexing status
- `GET /api/repositories/{id}` — inspect a single repository status and counts
- `DELETE /api/repositories/{id}` — delete repository and cascade-remove all code chunks
- `POST /api/repositories/{id}/query` — embed question, run pgvector similarity search, and return grounded answer + `sources`

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Implementation & Interview Notes](docs/IMPLEMENTATION_NOTES.md)
