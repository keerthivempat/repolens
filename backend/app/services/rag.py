import json
import logging
import time
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

from app.config import Settings, get_settings
from app.models import CodeChunk, Repository
from app.schemas import QueryResponse, RetrievalCoverage, SourceReference
from app.services.providers import (
    EmbeddingProvider,
    LLMProvider,
    format_query_for_embedding,
    get_embedding_provider,
    get_llm_provider,
)
from app.services.search import (
    KeywordSearchResult,
    evaluate_retrieval_coverage,
    extract_search_terms,
    is_existence_question,
    keyword_search_repository,
    merge_semantic_and_keyword_sources,
)

SYSTEM_PROMPT = """You are RepoLens, a precise senior software engineer assistant.
Answer the user's question about the codebase using ONLY the provided retrieval coverage summary and code context.

Mandatory Rules:
1. Cite exact file paths and line ranges (for example `app/main.py:L12-L45`) for every code claim.
2. Never invent files, symbols, or behavior not visible in the retrieved snippets.
3. Never claim a feature, symbol, or behavior does NOT exist merely because it was absent from the top-K semantic vector chunks.
4. Distinguish explicitly between these three outcomes whenever existence, support, or implementation is asked:
   - **Confirmed implementation**: Supported by concrete source evidence in the retrieved snippets (cite exact `file_path:Lstart-Lend`).
   - **No evidence found in the inspected files**: Repository-wide keyword/symbol search scanned all indexed files and chunks with zero matching evidence, and semantic retrieval showed no implementation (state the exact inspected file/chunk counts and note excluded or non-indexed files were not scanned).
   - **Insufficient repository coverage**: Repository-wide coverage is incomplete (e.g., partial index, no concrete keywords/symbols extracted for full-index search, or matched chunks exceeded the inspection budget), so absence cannot be proven.
5. Keep explanations concise, technical, and structured."""


class RepositoryNotReadyError(RuntimeError):
    """Raised when querying a repository whose status is not 'ready'."""


def retrieve_similar_chunks(
    db: Session,
    *,
    repository_id: uuid.UUID,
    query_embedding: list[float],
    top_k: int,
) -> list[SourceReference]:
    distance_expr = CodeChunk.embedding.cosine_distance(query_embedding).label("distance")
    stmt = (
        select(CodeChunk, distance_expr)
        .where(CodeChunk.repository_id == repository_id)
        .order_by(distance_expr.asc())
        .limit(top_k)
    )
    rows = db.execute(stmt).all()

    sources: list[SourceReference] = []
    for chunk, distance in rows:
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        sources.append(
            SourceReference(
                chunk_id=chunk.id,
                file_path=chunk.file_path,
                language=chunk.language,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                similarity=round(similarity, 4),
                content=chunk.content,
                match_type="semantic",
            )
        )
    return sources


def build_rag_user_prompt(
    question: str,
    sources: list[SourceReference],
    coverage: RetrievalCoverage | None = None,
) -> str:
    parts: list[str] = []

    if coverage is not None:
        inspected_kw = sum(1 for s in sources if s.match_type in {"keyword", "hybrid"})
        truncated_note = ""
        if coverage.keyword_matched_chunks > inspected_kw:
            truncated_note = (
                f" ({inspected_kw} of {coverage.keyword_matched_chunks} matched chunks shown below; "
                "additional matches exist)"
            )
        terms_str = ", ".join(coverage.search_terms) if coverage.search_terms else "(none extracted)"
        matched_files_str = (
            ", ".join(coverage.keyword_matched_files)
            if coverage.keyword_matched_files
            else "(none)"
        )
        parts.append(
            "Retrieval Coverage Summary:\n"
            f"- Indexed files: {coverage.indexed_files} / {coverage.repository_files}\n"
            f"- Indexed chunks: {coverage.indexed_chunks} / {coverage.repository_chunks}\n"
            f"- Semantic top-K chunks inspected: {coverage.semantic_chunks_inspected}\n"
            f"- Repository-wide keyword/symbol search executed: "
            f"{'yes' if coverage.keyword_search_executed else 'no'}\n"
            f"- Search terms checked: {terms_str}\n"
            f"- Repository-wide keyword matches: {coverage.keyword_matched_chunks} chunks "
            f"across {len(coverage.keyword_matched_files)} files{truncated_note}\n"
            f"- Matching file paths: {matched_files_str}\n"
            f"- Coverage assessment: {coverage.assessment}"
        )

    sections: list[str] = []
    for idx, src in enumerate(sources, start=1):
        match_info = f"match={src.match_type}, similarity={src.similarity:.3f}"
        if src.matched_terms:
            match_info += f", terms={','.join(src.matched_terms)}"
        sections.append(
            f"[Source {idx}] {src.file_path}:L{src.start_line}-L{src.end_line} ({match_info})\n"
            f"```{src.language}\n{src.content}\n```"
        )

    context = "\n\n".join(sections) if sections else "(no code snippets retrieved)"
    parts.append(f"Retrieved Code Context:\n\n{context}")
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


def answer_repository_question(
    db: Session,
    *,
    repository: Repository,
    question: str,
    top_k: int | None = None,
    settings: Settings | None = None,
    embedder: EmbeddingProvider | None = None,
    llm: LLMProvider | None = None,
) -> QueryResponse:
    if repository.status != "ready":
        raise RepositoryNotReadyError(
            f"Repository '{repository.owner}/{repository.name}' is currently '{repository.status}' and cannot be queried yet."
        )

    cfg = settings or get_settings()
    k = top_k or cfg.top_k_default
    emb_provider = embedder or get_embedding_provider(cfg)
    llm_provider = llm or get_llm_provider(cfg)

    retrieval_start = time.monotonic()
    query_text = format_query_for_embedding(question)
    query_vector = emb_provider.embed_texts([query_text])[0]
    semantic_sources = retrieve_similar_chunks(
        db,
        repository_id=repository.id,
        query_embedding=query_vector,
        top_k=k,
    )

    existence_query = is_existence_question(question)
    repo_identity_terms = {
        repository.owner.lower(),
        repository.name.lower(),
        f"{repository.owner}/{repository.name}".lower(),
    }
    search_terms = extract_search_terms(question, exclude_terms=repo_identity_terms)
    run_keyword_search = existence_query or len(search_terms) > 0

    if run_keyword_search:
        keyword_result = keyword_search_repository(
            db,
            repository_id=repository.id,
            search_terms=search_terms,
            limit=max(k, 8),
        )
    else:
        keyword_result = keyword_search_repository(
            db,
            repository_id=repository.id,
            search_terms=[],
            limit=0,
        )

    sources = merge_semantic_and_keyword_sources(
        semantic_sources,
        keyword_result.sources if run_keyword_search else [],
        max_total=max(k, 8),
    )

    coverage = evaluate_retrieval_coverage(
        repository=repository,
        semantic_sources=semantic_sources,
        keyword_result=keyword_result,
        existence_query=existence_query,
        keyword_search_executed=run_keyword_search,
    )

    # Check if matched keyword chunks were truncated beyond what we pass to the LLM
    inspected_kw = sum(1 for s in sources if s.match_type in {"keyword", "hybrid"})
    if (
        coverage.assessment == "confirmed_evidence_candidates"
        and keyword_result.total_matched_chunks > inspected_kw
        and existence_query
    ):
        # Keep coverage honest: additional uninspected matches exist in the repo
        coverage = coverage.model_copy(update={"is_complete_coverage": False})

    if not sources and coverage.indexed_chunks == 0:
        return QueryResponse(
            repository_id=repository.id,
            question=question,
            answer=(
                "Insufficient repository coverage: 0 source code chunks are currently "
                "indexed for this repository, so no implementation or absence can be verified."
            ),
            sources=[],
            coverage=coverage,
            embedding_provider=emb_provider.provider_name,
            llm_provider=llm_provider.provider_name,
            model=llm_provider.model_name,
        )

    retrieval_elapsed_ms = int((time.monotonic() - retrieval_start) * 1000)
    logger.info(
        json.dumps(
            {
                "event": "rag_context_retrieved",
                "repository_id": str(repository.id),
                "semantic_sources": len(semantic_sources),
                "keyword_matched_chunks": coverage.keyword_matched_chunks,
                "merged_sources": len(sources),
                "assessment": coverage.assessment,
                "elapsed_ms": retrieval_elapsed_ms,
            }
        )
    )

    user_prompt = build_rag_user_prompt(question, sources, coverage=coverage)
    answer = llm_provider.complete(SYSTEM_PROMPT, user_prompt)

    return QueryResponse(
        repository_id=repository.id,
        question=question,
        answer=answer,
        sources=sources,
        coverage=coverage,
        embedding_provider=emb_provider.provider_name,
        llm_provider=llm_provider.provider_name,
        model=llm_provider.model_name,
    )
