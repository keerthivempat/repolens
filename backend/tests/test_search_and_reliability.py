import json
import uuid

import httpx
import pytest
from sqlalchemy import delete, text

from app.config import Settings
from app.db import SessionLocal, engine, init_db
from app.models import CodeChunk, Repository
from app.services.providers import GeminiLLMProvider, MockEmbeddingProvider, MockLLMProvider
from app.services.rag import SYSTEM_PROMPT, answer_repository_question, build_rag_user_prompt
from app.services.search import extract_search_terms, is_existence_question


def test_is_existence_question_and_term_extraction() -> None:
    assert is_existence_question("Does this repo support GraphQL subscriptions?") is True
    assert is_existence_question("Is there any SAML authentication middleware?") is True
    assert is_existence_question("Check if `verify_hmac_signature` is implemented") is True
    assert is_existence_question("How does click parse CLI arguments?") is False

    terms = extract_search_terms("Does this repo implement `verify_hmac_signature` or OAuth2?")
    assert "verify_hmac_signature" in terms
    assert "OAuth2" in terms
    assert "does" not in [t.lower() for t in terms]
    assert "implement" not in [t.lower() for t in terms]

    filtered = extract_search_terms(
        "Does pallets/click support SAML SSO?",
        exclude_terms={"pallets", "click", "pallets/click"},
    )
    assert filtered == ["SAML", "SSO"]


def test_system_prompt_enforces_three_way_evidence_distinction() -> None:
    lower = SYSTEM_PROMPT.lower()
    assert "confirmed implementation" in lower
    assert "no evidence found in the inspected files" in lower
    assert "insufficient repository coverage" in lower
    assert "top-k" in lower


def _postgres_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _postgres_available(),
    reason="PostgreSQL + pgvector is not running; start with `docker compose up -d db`",
)
def test_hybrid_positive_negative_incomplete_and_insufficient_evidence() -> None:
    init_db()

    repo_id = uuid.uuid4()
    unique_url = f"https://github.com/repolens-test/reliability-{repo_id.hex[:8]}"
    embedder = MockEmbeddingProvider(dimension=768)
    llm = MockLLMProvider()
    cfg = Settings(embedding_provider="mock", llm_provider="mock", embedding_dimension=768)

    files = [
        ("README.md", "markdown", "# Sample Service\nGeneral overview and setup guide.\n"),
        (
            "src/app.py",
            "python",
            "def create_app():\n    return {'status': 'ok'}\n",
        ),
        (
            "src/webhooks.py",
            "python",
            "def verify_hmac_signature(payload: bytes, sig: str) -> bool:\n"
            "    # Validate webhook HMAC digest\n"
            "    return bool(payload and sig)\n",
        ),
        (
            "src/health.py",
            "python",
            "def check_health(processor):\n    return bool(processor)\n",
        ),
    ]

    with SessionLocal() as db:
        repo = Repository(
            id=repo_id,
            url=unique_url,
            owner="repolens-test",
            name=f"reliability-{repo_id.hex[:8]}",
            default_branch="main",
            commit_sha="deadbeef",
            status="ready",
            file_count=len(files),
            chunk_count=len(files),
            total_chunks=len(files),
            embedded_chunks=len(files),
        )
        db.add(repo)
        db.flush()

        for path, lang, content in files:
            vec = embedder.embed_texts([f"title: {path} | text: {content}"])[0]
            db.add(
                CodeChunk(
                    repository_id=repo_id,
                    file_path=path,
                    language=lang,
                    start_line=1,
                    end_line=len(content.splitlines()),
                    content=content.rstrip("\n"),
                    char_count=len(content),
                    embedding=vec,
                )
            )
        db.commit()

    # Fixed-vector embedder that intentionally makes README.md rank #1 on semantic top_k=1
    # so we prove repository-wide keyword/symbol search rescues positive findings outside top-K.
    class ReadmeBiasedEmbedder(MockEmbeddingProvider):
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return super().embed_texts(["README Sample Service overview" for _ in texts])

    biased_embedder = ReadmeBiasedEmbedder(dimension=768)

    try:
        with SessionLocal() as db:
            repo = db.get(Repository, repo_id)
            assert repo is not None

            # 1. POSITIVE FINDING (outside semantic top_k=1, rescued by repo-wide keyword search)
            pos = answer_repository_question(
                db,
                repository=repo,
                question="Does this repository implement `verify_hmac_signature`?",
                top_k=1,
                settings=cfg,
                embedder=biased_embedder,
                llm=llm,
            )
            assert pos.coverage is not None
            assert pos.coverage.assessment == "confirmed_evidence_candidates"
            assert pos.coverage.keyword_search_executed is True
            assert pos.coverage.keyword_matched_chunks == 1
            assert pos.coverage.keyword_matched_files == ["src/webhooks.py"]
            assert any(
                s.file_path == "src/webhooks.py" and s.match_type == "keyword"
                for s in pos.sources
            )
            assert "Confirmed implementation" in pos.answer
            assert "src/webhooks.py:L1-L3" in pos.answer

            # 2. NEGATIVE FINDING (full 4/4 file index scanned, 0 keyword hits -> no evidence in inspected files)
            neg = answer_repository_question(
                db,
                repository=repo,
                question="Does this repository support SAML SSO authentication?",
                top_k=1,
                settings=cfg,
                embedder=embedder,
                llm=llm,
            )
            assert neg.coverage is not None
            assert neg.coverage.is_complete_coverage is True
            assert neg.coverage.keyword_matched_chunks == 0
            assert neg.coverage.assessment == "no_evidence_in_inspected_files"
            assert "No evidence found in the inspected files" in neg.answer
            assert "4 / 4" in neg.answer

            # 3. INSUFFICIENT EVIDENCE (no concrete keywords/symbols extracted for repo-wide sweep)
            vague = answer_repository_question(
                db,
                repository=repo,
                question="Does this feature exist?",
                top_k=1,
                settings=cfg,
                embedder=embedder,
                llm=llm,
            )
            assert vague.coverage is not None
            assert vague.coverage.search_terms == []
            assert vague.coverage.assessment == "insufficient_coverage"
            assert "Insufficient repository coverage" in vague.answer

            # 4. INCOMPLETE RETRIEVAL / COVERAGE (repository reports 10 files, only 4 indexed)
            repo.file_count = 10
            repo.chunk_count = 10
            db.commit()

            incomplete = answer_repository_question(
                db,
                repository=repo,
                question="Does this repository support SAML SSO authentication?",
                top_k=1,
                settings=cfg,
                embedder=embedder,
                llm=llm,
            )
            assert incomplete.coverage is not None
            assert incomplete.coverage.is_complete_coverage is False
            assert incomplete.coverage.indexed_files == 4
            assert incomplete.coverage.repository_files == 10
            assert incomplete.coverage.assessment == "insufficient_coverage"
            assert "Insufficient repository coverage" in incomplete.answer

            # Verify prompt summary includes explicit coverage numbers and citations
            prompt = build_rag_user_prompt("Does SAML exist?", incomplete.sources, coverage=incomplete.coverage)
            assert "Indexed files: 4 / 10" in prompt
            assert "Coverage assessment: insufficient_coverage" in prompt

            # 5. REUSE ALREADY RETRIEVED CONTEXT ON LLM RETRY (embed_texts called only once!)
            repo.file_count = len(files)
            repo.chunk_count = len(files)
            db.commit()

            embed_calls = 0

            class CountingEmbedder(MockEmbeddingProvider):
                def embed_texts(self, texts: list[str]) -> list[list[float]]:
                    nonlocal embed_calls
                    embed_calls += 1
                    return super().embed_texts(texts)

            llm_attempts = 0
            orig_client = httpx.Client

            def llm_retry_handler(request: httpx.Request) -> httpx.Response:
                nonlocal llm_attempts
                llm_attempts += 1
                if llm_attempts == 1:
                    raise httpx.ReadTimeout("The read operation timed out", request=request)
                if llm_attempts == 2:
                    return httpx.Response(503, text="Service Unavailable")
                return httpx.Response(
                    200,
                    json={
                        "id": "inter_reuse",
                        "status": "completed",
                        "steps": [
                            {
                                "type": "model_output",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "Confirmed implementation in `src/webhooks.py:L1-L3`.",
                                    }
                                ],
                            }
                        ],
                    },
                )

            transport = httpx.MockTransport(llm_retry_handler)

            class _MockClient:
                def __init__(self, *args, **kwargs):
                    kwargs["transport"] = transport
                    self._inner = orig_client(*args, **kwargs)

                def __enter__(self):
                    return self._inner.__enter__()

                def __exit__(self, *args):
                    return self._inner.__exit__(*args)

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(httpx, "Client", _MockClient)
                retrying_llm = GeminiLLMProvider(
                    api_key="test-key",
                    model="gemini-3.8-flash",
                    max_retries=2,
                    retry_base_delay_seconds=0.1,
                    sleep_fn=lambda _: None,
                )
                reused_resp = answer_repository_question(
                    db,
                    repository=repo,
                    question="Does this repository implement `verify_hmac_signature`?",
                    top_k=2,
                    settings=cfg,
                    embedder=CountingEmbedder(dimension=768),
                    llm=retrying_llm,
                )

            assert embed_calls == 1
            assert llm_attempts == 3
            assert "src/webhooks.py:L1-L3" in reused_resp.answer
            assert reused_resp.coverage is not None
            assert reused_resp.coverage.assessment == "confirmed_evidence_candidates"
            assert any(s.file_path == "src/webhooks.py" for s in reused_resp.sources)
    finally:
        with SessionLocal() as db:
            db.execute(delete(Repository).where(Repository.id == repo_id))
            db.commit()
