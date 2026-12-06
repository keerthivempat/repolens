import hashlib
import inspect
import logging
import uuid
from collections.abc import Callable

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import SessionLocal
from app.models import CodeChunk, Repository, StagedChunk
from app.services.chunker import CodeChunkData, chunk_repository_files
from app.services.ingester import CloneResult, clone_and_extract_repo
from app.services.providers import (
    EmbeddingProvider,
    ProviderError,
    format_chunk_for_embedding,
    get_embedding_provider,
)
from app.services.rate_limiter import build_token_bounded_batches

logger = logging.getLogger(__name__)


def compute_staging_manifest(
    *,
    commit_sha: str | None,
    provider: EmbeddingProvider,
    chunks: list[CodeChunkData],
) -> str:
    """Compute a deterministic fingerprint for the repo commit, embedding model, and chunk layout."""
    hasher = hashlib.sha256()
    hasher.update(f"{commit_sha or ''}|{provider.provider_name}|{provider.model_name}|{provider.dimension}\n".encode("utf-8"))
    for idx, chunk in enumerate(chunks):
        hasher.update(
            f"{idx}:{chunk.file_path}:{chunk.start_line}:{chunk.end_line}:{chunk.char_count}\n".encode("utf-8")
        )
    return hasher.hexdigest()


def _supports_rate_limit_hooks(provider: EmbeddingProvider) -> bool:
    sig = inspect.signature(provider.embed_texts)
    return "on_wait" in sig.parameters and "on_retry" in sig.parameters


def _record_progress(
    session_factory: Callable[[], Session],
    repo_id: uuid.UUID,
    *,
    progress_message: str,
    increment_retry: bool = False,
) -> None:
    """Persist lightweight progress/retry updates in an isolated short-lived transaction."""
    progress_db = session_factory()
    try:
        repo = progress_db.get(Repository, repo_id)
        if repo is None:
            return
        repo.progress_message = progress_message[:500]
        if increment_retry:
            repo.retry_count = (repo.retry_count or 0) + 1
        progress_db.commit()
    except Exception:
        progress_db.rollback()
    finally:
        progress_db.close()


def _validate_staged_chunks(
    staged_rows: list[StagedChunk],
    *,
    expected_count: int,
    expected_dimension: int,
) -> None:
    if len(staged_rows) != expected_count:
        raise ProviderError(
            f"Staged chunk count mismatch before index swap: expected {expected_count}, got {len(staged_rows)}."
        )
    for expected_idx, row in enumerate(staged_rows):
        if row.chunk_index != expected_idx:
            raise ProviderError(
                f"Staged chunk index gap/duplicate detected: expected {expected_idx}, got {row.chunk_index}."
            )
        if row.embedding is None or len(row.embedding) != expected_dimension:
            actual = 0 if row.embedding is None else len(row.embedding)
            raise ProviderError(
                f"Staged chunk {expected_idx} has invalid embedding dimension {actual} (expected {expected_dimension})."
            )


def index_repository(
    repo_id: uuid.UUID,
    *,
    session_factory: Callable[[], Session] = SessionLocal,
    settings: Settings | None = None,
    clone_fn: Callable[[str, Settings | None], CloneResult] = clone_and_extract_repo,
    embedder: EmbeddingProvider | None = None,
) -> None:
    """Clone, chunk, embed in rate-limited staged batches, validate, and atomically swap index."""
    cfg = settings or get_settings()
    db = session_factory()
    try:
        provider = embedder or get_embedding_provider(cfg)

        repo = db.get(Repository, repo_id)
        if repo is None:
            logger.warning("Repository %s not found for indexing.", repo_id)
            return

        repo.status = "cloning"
        repo.error_message = None
        repo.progress_message = "Cloning repository safely..."
        db.commit()

        clone_url = f"{repo.url}.git"
        clone_result = clone_fn(clone_url, cfg)

        chunks = chunk_repository_files(clone_result.files, settings=cfg)
        manifest = compute_staging_manifest(
            commit_sha=clone_result.commit_sha,
            provider=provider,
            chunks=chunks,
        )

        # Resume existing staging run if commit, model, and chunk layout match; otherwise reset staging only.
        resuming = repo.staging_run_id is not None and repo.staging_manifest == manifest
        if not resuming:
            db.execute(delete(StagedChunk).where(StagedChunk.repository_id == repo_id))
            run_id = uuid.uuid4()
            repo.staging_run_id = run_id
            repo.staging_manifest = manifest
            repo.retry_count = 0
        else:
            run_id = repo.staging_run_id  # type: ignore[assignment]

        already_staged = set(
            db.execute(
                select(StagedChunk.chunk_index).where(
                    StagedChunk.repository_id == repo_id,
                    StagedChunk.run_id == run_id,
                )
            )
            .scalars()
            .all()
        )

        total_chunks = len(chunks)
        repo.status = "indexing"
        repo.total_chunks = total_chunks
        repo.embedded_chunks = len(already_staged)
        repo.progress_message = (
            f"Resuming embedding from {len(already_staged)}/{total_chunks} chunks..."
            if resuming and already_staged
            else f"Starting embedding for {total_chunks} chunks..."
        )
        db.commit()

        remaining_items = [
            (idx, chunk) for idx, chunk in enumerate(chunks) if idx not in already_staged
        ]

        if remaining_items:
            batches = build_token_bounded_batches(
                remaining_items,
                lambda pair: format_chunk_for_embedding(pair[1].file_path, pair[1].content),
                max_batch_size=min(cfg.embedding_batch_size, cfg.embedding_max_items_per_minute),
                max_tokens_per_batch=cfg.embedding_max_tokens_per_minute,
            )
            use_hooks = _supports_rate_limit_hooks(provider)
            total_batches = len(batches)
            embedded_so_far = len(already_staged)

            for batch_num, batch in enumerate(batches, start=1):
                texts = [format_chunk_for_embedding(c.file_path, c.content) for _, c in batch]

                def _on_wait(
                    wait_secs: float,
                    used_tokens: int,
                    used_items: int = 0,
                    *,
                    _b: int = batch_num,
                ) -> None:
                    _record_progress(
                        session_factory,
                        repo_id,
                        progress_message=(
                            f"Batch {_b}/{total_batches}: waiting {wait_secs:.1f}s "
                            f"for {cfg.embedding_max_tokens_per_minute:,} TPM / "
                            f"{cfg.embedding_max_items_per_minute} RPM budget "
                            f"({used_tokens:,} tokens, {used_items} items in window)"
                        ),
                    )

                def _on_retry(
                    attempt: int,
                    max_retries: int,
                    delay_secs: float,
                    reason: str,
                    *,
                    _b: int = batch_num,
                ) -> None:
                    _record_progress(
                        session_factory,
                        repo_id,
                        progress_message=(
                            f"Batch {_b}/{total_batches}: rate limited (429), "
                            f"retry {attempt}/{max_retries} in {delay_secs:.1f}s ({reason})"
                        ),
                        increment_retry=True,
                    )

                _record_progress(
                    session_factory,
                    repo_id,
                    progress_message=(
                        f"Embedding batch {batch_num}/{total_batches} "
                        f"({embedded_so_far}/{total_chunks} chunks staged)"
                    ),
                )

                if use_hooks:
                    vectors = provider.embed_texts(  # type: ignore[call-arg]
                        texts,
                        on_wait=_on_wait,
                        on_retry=_on_retry,
                    )
                else:
                    vectors = provider.embed_texts(texts)

                if len(vectors) != len(batch):
                    raise ProviderError(
                        f"Embedding batch count mismatch: expected {len(batch)}, got {len(vectors)}."
                    )

                db.add_all(
                    [
                        StagedChunk(
                            repository_id=repo_id,
                            run_id=run_id,
                            chunk_index=idx,
                            file_path=chunk.file_path,
                            language=chunk.language,
                            start_line=chunk.start_line,
                            end_line=chunk.end_line,
                            content=chunk.content,
                            char_count=chunk.char_count,
                            embedding=vec,
                        )
                        for (idx, chunk), vec in zip(batch, vectors, strict=True)
                    ]
                )
                embedded_so_far += len(batch)
                db.refresh(repo)
                repo.embedded_chunks = embedded_so_far
                repo.progress_message = (
                    f"Staged {embedded_so_far}/{total_chunks} chunks "
                    f"(batch {batch_num}/{total_batches})"
                )
                db.commit()

        # Validate 100% of staged chunks BEFORE deleting old code_chunks
        staged_rows = list(
            db.execute(
                select(StagedChunk)
                .where(StagedChunk.repository_id == repo_id, StagedChunk.run_id == run_id)
                .order_by(StagedChunk.chunk_index.asc())
            )
            .scalars()
            .all()
        )
        _validate_staged_chunks(
            staged_rows,
            expected_count=total_chunks,
            expected_dimension=provider.dimension,
        )

        # Atomic swap inside one transaction: old active index is only replaced now
        db.execute(delete(CodeChunk).where(CodeChunk.repository_id == repo_id))
        db.add_all(
            [
                CodeChunk(
                    repository_id=repo_id,
                    file_path=row.file_path,
                    language=row.language,
                    start_line=row.start_line,
                    end_line=row.end_line,
                    content=row.content,
                    char_count=row.char_count,
                    embedding=row.embedding,
                )
                for row in staged_rows
            ]
        )
        db.execute(delete(StagedChunk).where(StagedChunk.repository_id == repo_id))

        repo.commit_sha = clone_result.commit_sha
        repo.default_branch = clone_result.default_branch
        repo.file_count = len(clone_result.files)
        repo.chunk_count = total_chunks
        repo.total_chunks = total_chunks
        repo.embedded_chunks = total_chunks
        repo.staging_run_id = None
        repo.staging_manifest = None
        repo.status = "ready"
        repo.progress_message = "Indexed successfully"
        repo.error_message = None
        db.commit()
    except Exception as exc:
        logger.exception("Indexing failed for repository %s", repo_id)
        db.rollback()
        repo = db.get(Repository, repo_id)
        if repo is not None:
            repo.status = "failed"
            repo.error_message = str(exc)[:1000]
            if repo.total_chunks and repo.embedded_chunks:
                repo.progress_message = (
                    f"Paused/failed at {repo.embedded_chunks}/{repo.total_chunks} staged chunks (resumable)"
                )
            else:
                repo.progress_message = "Failed"
            db.commit()
    finally:
        db.close()
