import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db, init_db
from app.models import Repository
from app.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RepositoryCreateRequest,
    RepositoryResponse,
)
from app.services.indexer import index_repository
from app.services.providers import ProviderError
from app.services.rag import RepositoryNotReadyError, answer_repository_question
from app.services.url_validator import InvalidGitHubURLError, validate_github_url


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


settings = get_settings()

app = FastAPI(
    title="RepoLens API",
    version="0.1.0",
    description="AI-powered codebase intelligence platform using FastAPI + pgvector",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    db_status = "ok"
    has_pgvector = False
    try:
        db.execute(text("SELECT 1"))
        ext = db.execute(
            text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
        has_pgvector = ext is not None
    except Exception:
        db_status = "error"

    cfg = get_settings()
    return HealthResponse(
        status="ok" if db_status == "ok" and has_pgvector else "degraded",
        database=db_status,
        pgvector=has_pgvector,
        embedding_provider=cfg.embedding_provider,
        llm_provider=cfg.llm_provider,
        embedding_dimension=cfg.embedding_dimension,
    )


@app.post(
    "/api/repositories",
    response_model=RepositoryResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["repositories"],
)
def connect_repository(
    payload: RepositoryCreateRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> Repository:
    try:
        parsed = validate_github_url(payload.url)
    except InvalidGitHubURLError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    existing = db.execute(
        select(Repository).where(Repository.url == parsed.canonical_url)
    ).scalar_one_or_none()

    if existing is not None:
        if existing.status in {"pending", "cloning", "indexing"}:
            return existing
        existing.status = "pending"
        existing.error_message = None
        existing.progress_message = "Queued for indexing"
        db.commit()
        db.refresh(existing)
        repo = existing
    else:
        repo = Repository(
            url=parsed.canonical_url,
            owner=parsed.owner,
            name=parsed.name,
            status="pending",
            progress_message="Queued for indexing",
        )
        db.add(repo)
        db.commit()
        db.refresh(repo)

    background_tasks.add_task(index_repository, repo.id)
    return repo


@app.get("/api/repositories", response_model=list[RepositoryResponse], tags=["repositories"])
def list_repositories(db: Session = Depends(get_db)) -> list[Repository]:
    stmt = select(Repository).order_by(Repository.updated_at.desc())
    return list(db.execute(stmt).scalars().all())


@app.get("/api/repositories/{repo_id}", response_model=RepositoryResponse, tags=["repositories"])
def get_repository(repo_id: uuid.UUID, db: Session = Depends(get_db)) -> Repository:
    repo = db.get(Repository, repo_id)
    if repo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")
    return repo


@app.delete(
    "/api/repositories/{repo_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["repositories"],
)
def delete_repository(repo_id: uuid.UUID, db: Session = Depends(get_db)) -> Response:
    repo = db.get(Repository, repo_id)
    if repo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")
    db.delete(repo)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post(
    "/api/repositories/{repo_id}/query",
    response_model=QueryResponse,
    tags=["query"],
)
def query_repository(
    repo_id: uuid.UUID,
    payload: QueryRequest,
    db: Session = Depends(get_db),
) -> QueryResponse:
    repo = db.get(Repository, repo_id)
    if repo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")

    query_start = time.monotonic()
    try:
        return answer_repository_question(
            db,
            repository=repo,
            question=payload.question.strip(),
            top_k=payload.top_k,
        )
    except RepositoryNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ProviderError as exc:
        elapsed_ms = int((time.monotonic() - query_start) * 1000)
        logger.error(
            json.dumps(
                {
                    "event": "query_failed_upstream",
                    "repository_id": str(repo_id),
                    "http_status": status.HTTP_502_BAD_GATEWAY,
                    "exception_type": type(exc).__name__,
                    "elapsed_ms": elapsed_ms,
                }
            )
        )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
