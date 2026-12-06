import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RepositoryCreateRequest(BaseModel):
    url: str = Field(..., min_length=19, max_length=512, description="Public GitHub HTTPS URL")


class RepositoryResponse(BaseModel):
    id: uuid.UUID
    url: str
    owner: str
    name: str
    default_branch: str | None = None
    commit_sha: str | None = None
    status: Literal["pending", "cloning", "indexing", "ready", "failed"] | str
    error_message: str | None = None
    file_count: int
    chunk_count: int
    total_chunks: int = 0
    embedded_chunks: int = 0
    retry_count: int = 0
    progress_message: str | None = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceReference(BaseModel):
    chunk_id: uuid.UUID
    file_path: str
    language: str
    start_line: int
    end_line: int
    similarity: float
    content: str
    match_type: Literal["semantic", "keyword", "hybrid"] = "semantic"
    matched_terms: list[str] = Field(default_factory=list)


class RetrievalCoverage(BaseModel):
    indexed_files: int
    repository_files: int
    indexed_chunks: int
    repository_chunks: int
    semantic_chunks_inspected: int
    keyword_search_executed: bool
    search_terms: list[str] = Field(default_factory=list)
    keyword_matched_chunks: int = 0
    keyword_matched_files: list[str] = Field(default_factory=list)
    is_complete_coverage: bool
    assessment: Literal[
        "confirmed_evidence_candidates",
        "no_evidence_in_inspected_files",
        "insufficient_coverage",
    ]


class QueryResponse(BaseModel):
    repository_id: uuid.UUID
    question: str
    answer: str
    sources: list[SourceReference]
    coverage: RetrievalCoverage | None = None
    embedding_provider: str
    llm_provider: str
    model: str


class HealthResponse(BaseModel):
    status: str
    database: str
    pgvector: bool
    embedding_provider: str
    llm_provider: str
    embedding_dimension: int
