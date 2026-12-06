import re
import uuid
from dataclasses import dataclass

from sqlalchemy import distinct, func, or_, select
from sqlalchemy.orm import Session

from app.models import CodeChunk, Repository
from app.schemas import RetrievalCoverage, SourceReference

_EXISTENCE_PATTERNS = (
    re.compile(r"\bdoes\s+(?:this|the|it|click|repo|repository|codebase)?\b.*\b(?:have|support|implement|include|contain|use|provide|offer|handle)\b", re.IGNORECASE),
    re.compile(r"\b(?:is|are)\s+there\s+(?:a|an|any)\b", re.IGNORECASE),
    re.compile(r"\b(?:exist|exists|existed|present|missing|absent|without|lacks?|unsupported|supported)\b", re.IGNORECASE),
    re.compile(r"\b(?:doesn['’]t|does\s+not|do\s+not|don['’]t)\b", re.IGNORECASE),
    re.compile(r"\b(?:whether|check\s+if|verify\s+if|find\s+any)\b", re.IGNORECASE),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "check",
        "code",
        "codebase",
        "contain",
        "contains",
        "define",
        "defined",
        "do",
        "does",
        "doesn",
        "don",
        "exist",
        "exists",
        "feature",
        "features",
        "file",
        "files",
        "find",
        "for",
        "from",
        "function",
        "functions",
        "handle",
        "handled",
        "handles",
        "has",
        "have",
        "how",
        "if",
        "implement",
        "implementation",
        "implemented",
        "implements",
        "in",
        "include",
        "includes",
        "is",
        "it",
        "its",
        "line",
        "lines",
        "method",
        "methods",
        "missing",
        "not",
        "of",
        "on",
        "or",
        "present",
        "project",
        "provide",
        "provides",
        "repo",
        "repository",
        "should",
        "support",
        "supported",
        "supports",
        "that",
        "the",
        "there",
        "this",
        "to",
        "use",
        "used",
        "uses",
        "using",
        "verify",
        "was",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "with",
        "without",
        "work",
        "works",
    }
)

_BACKTICK_OR_QUOTE_RE = re.compile(r"`([^`]+)`|\"([^\"]+)\"|'([^']+)'")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]{2,}")


@dataclass(frozen=True)
class KeywordSearchResult:
    sources: list[SourceReference]
    total_matched_chunks: int
    matched_files: list[str]
    search_terms: list[str]
    indexed_files: int
    indexed_chunks: int


def is_existence_question(question: str) -> bool:
    """Return True when a question asks whether a feature, symbol, or behavior exists."""
    q = question.strip()
    if not q:
        return False
    return any(pattern.search(q) for pattern in _EXISTENCE_PATTERNS)


def extract_search_terms(
    question: str,
    *,
    max_terms: int = 8,
    exclude_terms: set[str] | None = None,
) -> list[str]:
    """Extract high-signal symbols, file paths, and keywords from a user question."""
    terms: list[str] = []
    seen: set[str] = set()
    excluded = {t.lower() for t in (exclude_terms or set())}

    def _add(term: str) -> None:
        cleaned = term.strip(".,?!:;()[]{} \t\r\n")
        if len(cleaned) < 2:
            return
        lower = cleaned.lower()
        if lower in _STOPWORDS or lower in excluded or lower in seen:
            return
        seen.add(lower)
        terms.append(cleaned)

    # 1. Prioritize explicitly quoted or backticked identifiers/paths
    for match in _BACKTICK_OR_QUOTE_RE.finditer(question):
        raw = next((g for g in match.groups() if g), "")
        for part in raw.split():
            _add(part)

    # 2. Extract remaining identifier-like and keyword tokens
    for tok in _TOKEN_RE.findall(question):
        _add(tok)
        # Also split snake_case / camelCase / path segments if compound
        if "_" in tok or "-" in tok or "/" in tok or "." in tok:
            for sub in re.split(r"[_/.\-:]+", tok):
                if len(sub) >= 3:
                    _add(sub)
        camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)", tok)
        if len(camel_parts) > 1:
            for part in camel_parts:
                if len(part) >= 3:
                    _add(part)

    return terms[:max_terms]


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _score_keyword_match(
    chunk: CodeChunk, terms: list[str]
) -> tuple[float, list[str]]:
    path_lower = chunk.file_path.lower()
    content_lower = chunk.content.lower()
    matched: list[str] = []
    score = 0.0

    for term in terms:
        t_lower = term.lower()
        in_path = t_lower in path_lower
        in_content_raw = t_lower in content_lower
        boundary_hit = bool(
            in_content_raw
            and re.search(rf"(?<![A-Za-z0-9_]){re.escape(t_lower)}(?![A-Za-z0-9_])", content_lower)
        )
        # For short acronyms/tokens (<= 4 chars like SSO, JWT, ORM), require identifier boundary
        # in content or path segment match to avoid false positives like 'SSO' inside 'processor'.
        if len(t_lower) <= 4:
            path_hit = bool(
                in_path
                and re.search(rf"(?<![A-Za-z0-9]){re.escape(t_lower)}(?![A-Za-z0-9])", path_lower)
            )
            in_content = boundary_hit
            in_path = path_hit
        else:
            in_content = in_content_raw

        if not in_path and not in_content:
            continue
        matched.append(term)
        if in_path:
            score += 3.0
        if in_content:
            if boundary_hit:
                score += 2.5
            else:
                score += 1.0
            occurrences = min(5, content_lower.count(t_lower))
            score += 0.2 * occurrences

    return score, matched


def keyword_search_repository(
    db: Session,
    *,
    repository_id: uuid.UUID,
    search_terms: list[str],
    limit: int = 8,
) -> KeywordSearchResult:
    """Search across ALL indexed file paths and chunk contents for a repository."""
    indexed_chunks = (
        db.execute(
            select(func.count(CodeChunk.id)).where(CodeChunk.repository_id == repository_id)
        ).scalar_one()
        or 0
    )
    indexed_files = (
        db.execute(
            select(func.count(distinct(CodeChunk.file_path))).where(
                CodeChunk.repository_id == repository_id
            )
        ).scalar_one()
        or 0
    )

    if not search_terms or indexed_chunks == 0:
        return KeywordSearchResult(
            sources=[],
            total_matched_chunks=0,
            matched_files=[],
            search_terms=search_terms,
            indexed_files=indexed_files,
            indexed_chunks=indexed_chunks,
        )

    predicates = []
    for term in search_terms:
        pattern = f"%{_escape_like(term)}%"
        predicates.append(CodeChunk.file_path.ilike(pattern, escape="\\"))
        predicates.append(CodeChunk.content.ilike(pattern, escape="\\"))

    stmt = (
        select(CodeChunk)
        .where(CodeChunk.repository_id == repository_id, or_(*predicates))
        .order_by(CodeChunk.file_path.asc(), CodeChunk.start_line.asc())
    )
    matched_rows = list(db.execute(stmt).scalars().all())

    if not matched_rows:
        return KeywordSearchResult(
            sources=[],
            total_matched_chunks=0,
            matched_files=[],
            search_terms=search_terms,
            indexed_files=indexed_files,
            indexed_chunks=indexed_chunks,
        )

    scored: list[tuple[float, CodeChunk, list[str]]] = []
    matched_files_set: set[str] = set()
    for row in matched_rows:
        raw_score, matched_terms = _score_keyword_match(row, search_terms)
        if matched_terms:
            matched_files_set.add(row.file_path)
            scored.append((raw_score, row, matched_terms))

    scored.sort(
        key=lambda item: (-item[0], item[1].file_path, item[1].start_line)
    )

    max_possible = max(1.0, len(search_terms) * 5.5)
    top_sources: list[SourceReference] = []
    for raw_score, row, matched_terms in scored[:limit]:
        normalized = min(0.99, round(raw_score / max_possible, 4))
        top_sources.append(
            SourceReference(
                chunk_id=row.id,
                file_path=row.file_path,
                language=row.language,
                start_line=row.start_line,
                end_line=row.end_line,
                similarity=normalized,
                content=row.content,
                match_type="keyword",
                matched_terms=matched_terms,
            )
        )

    return KeywordSearchResult(
        sources=top_sources,
        total_matched_chunks=len(scored),
        matched_files=sorted(matched_files_set),
        search_terms=search_terms,
        indexed_files=indexed_files,
        indexed_chunks=indexed_chunks,
    )


def merge_semantic_and_keyword_sources(
    semantic_sources: list[SourceReference],
    keyword_sources: list[SourceReference],
    *,
    max_total: int,
) -> list[SourceReference]:
    """Combine semantic top-K chunks with repository-wide keyword/symbol hits without duplicates."""
    merged_by_id: dict[uuid.UUID, SourceReference] = {}
    ordered_ids: list[uuid.UUID] = []

    for src in semantic_sources:
        merged_by_id[src.chunk_id] = src.model_copy(update={"match_type": "semantic"})
        ordered_ids.append(src.chunk_id)

    for kw in keyword_sources:
        if kw.chunk_id in merged_by_id:
            existing = merged_by_id[kw.chunk_id]
            merged_by_id[kw.chunk_id] = existing.model_copy(
                update={
                    "match_type": "hybrid",
                    "matched_terms": kw.matched_terms,
                    "similarity": max(existing.similarity, kw.similarity),
                }
            )
        elif len(ordered_ids) < max_total:
            merged_by_id[kw.chunk_id] = kw
            ordered_ids.append(kw.chunk_id)

    # If existence/keyword hits found exact symbols not in semantic top-K, ensure at least
    # high-scoring keyword hits appear even if semantic_sources already filled max_total.
    if len(semantic_sources) >= max_total and keyword_sources:
        extra_budget = min(4, len(keyword_sources))
        added = 0
        for kw in keyword_sources:
            if kw.chunk_id not in merged_by_id:
                merged_by_id[kw.chunk_id] = kw
                ordered_ids.append(kw.chunk_id)
                added += 1
                if added >= extra_budget:
                    break

    return [merged_by_id[cid] for cid in ordered_ids]


def evaluate_retrieval_coverage(
    *,
    repository: Repository,
    semantic_sources: list[SourceReference],
    keyword_result: KeywordSearchResult,
    existence_query: bool,
    keyword_search_executed: bool,
) -> RetrievalCoverage:
    """Assess whether repository coverage supports confirmation, absence, or is insufficient."""
    repo_files = repository.file_count or 0
    repo_chunks = repository.chunk_count or 0
    indexed_files = keyword_result.indexed_files
    indexed_chunks = keyword_result.indexed_chunks

    index_is_complete = (
        indexed_chunks > 0
        and indexed_files > 0
        and (repo_files == 0 or indexed_files >= repo_files)
        and (repo_chunks == 0 or indexed_chunks >= repo_chunks)
    )

    can_verify_repo_wide = (
        index_is_complete
        and keyword_search_executed
        and len(keyword_result.search_terms) > 0
    )

    if not index_is_complete:
        assessment = "insufficient_coverage"
    elif keyword_result.total_matched_chunks > 0:
        assessment = "confirmed_evidence_candidates"
    elif can_verify_repo_wide:
        assessment = "no_evidence_in_inspected_files"
    elif existence_query:
        assessment = "insufficient_coverage"
    elif semantic_sources:
        assessment = "confirmed_evidence_candidates"
    else:
        assessment = "insufficient_coverage"

    return RetrievalCoverage(
        indexed_files=indexed_files,
        repository_files=repo_files,
        indexed_chunks=indexed_chunks,
        repository_chunks=repo_chunks,
        semantic_chunks_inspected=len(semantic_sources),
        keyword_search_executed=keyword_search_executed,
        search_terms=keyword_result.search_terms,
        keyword_matched_chunks=keyword_result.total_matched_chunks,
        keyword_matched_files=keyword_result.matched_files[:25],
        is_complete_coverage=can_verify_repo_wide if existence_query else index_is_complete,
        assessment=assessment,
    )
