import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text

from app.config import Settings, get_settings
from app.db import SessionLocal, engine, init_db
from app.main import app
from app.models import CodeChunk, Repository, StagedChunk
from app.services.indexer import index_repository
from app.services.ingester import CloneResult, ExtractedFile
from app.services.providers import MockEmbeddingProvider, MockLLMProvider, ProviderError


def _postgres_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _postgres_available(),
    reason="PostgreSQL + pgvector is not running; start with `docker compose up -d db`",
)


@pytest.fixture
def isolated_mock_settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "768")
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


def test_end_to_end_repository_index_query_and_delete(
    monkeypatch: pytest.MonkeyPatch, isolated_mock_settings: Settings
) -> None:
    init_db()

    unique_suffix = uuid.uuid4().hex[:8]
    repo_url = f"https://github.com/repolens-test/sample-{unique_suffix}"

    fake_files = [
        ExtractedFile(
            path="src/auth.py",
            language="python",
            size_bytes=160,
            content=(
                "def authenticate_request(header_value: str) -> str:\n"
                "    if not header_value.startswith('Bearer '):\n"
                "        raise PermissionError('Missing bearer token')\n"
                "    return header_value.removeprefix('Bearer ').strip()\n"
            ),
        ),
        ExtractedFile(
            path="src/billing.py",
            language="python",
            size_bytes=120,
            content=(
                "def calculate_invoice_total(subtotal_cents: int, tax_bps: int) -> int:\n"
                "    return subtotal_cents + (subtotal_cents * tax_bps) // 10_000\n"
            ),
        ),
    ]

    def fake_clone(clone_url: str, settings: Settings | None = None) -> CloneResult:
        assert clone_url == f"{repo_url}.git"
        return CloneResult(
            commit_sha="abc123def456",
            default_branch="main",
            files=fake_files,
            skipped_count=0,
        )

    monkeypatch.setattr(
        "app.main.index_repository",
        lambda repo_id: index_repository(
            repo_id, settings=isolated_mock_settings, clone_fn=fake_clone
        ),
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["pgvector"] is True

        bad = client.post("/api/repositories", json={"url": "http://github.com/a/b"})
        assert bad.status_code == 422

        created = client.post("/api/repositories", json={"url": repo_url})
        assert created.status_code == 202
        repo_id = created.json()["id"]

        fetched = client.get(f"/api/repositories/{repo_id}")
        assert fetched.status_code == 200
        detail = fetched.json()
        assert detail["status"] == "ready"
        assert detail["commit_sha"] == "abc123def456"
        assert detail["file_count"] == 2
        assert detail["chunk_count"] == 2

        query_resp = client.post(
            f"/api/repositories/{repo_id}/query",
            json={"question": "How does authenticate_request check bearer tokens?", "top_k": 2},
        )
        assert query_resp.status_code == 200
        qjson = query_resp.json()
        assert qjson["sources"][0]["file_path"] == "src/auth.py"
        assert qjson["sources"][0]["start_line"] == 1
        assert qjson["sources"][0]["end_line"] == 4
        assert "src/auth.py:L1-L4" in qjson["answer"]

        deleted = client.delete(f"/api/repositories/{repo_id}")
        assert deleted.status_code == 204

        missing = client.get(f"/api/repositories/{repo_id}")
        assert missing.status_code == 404

    with SessionLocal() as db:
        remaining = db.execute(
            select(CodeChunk).where(CodeChunk.repository_id == uuid.UUID(repo_id))
        ).scalars().all()
        assert remaining == []
        db.execute(delete(Repository).where(Repository.url == repo_url))
        db.commit()


def test_reindexing_replaces_old_chunks_without_duplicates_and_formats_inputs(
    monkeypatch: pytest.MonkeyPatch, isolated_mock_settings: Settings
) -> None:
    init_db()

    unique_suffix = uuid.uuid4().hex[:8]
    repo_url = f"https://github.com/repolens-test/reindex-{unique_suffix}"
    recorded_embed_inputs: list[str] = []

    class RecordingEmbedder(MockEmbeddingProvider):
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            recorded_embed_inputs.extend(texts)
            return super().embed_texts(texts)

    recording_embedder = RecordingEmbedder(dimension=768)

    current_files = [
        ExtractedFile(
            path="src/old.py",
            language="python",
            size_bytes=40,
            content="def old_func():\n    return 'v1'\n",
        )
    ]

    def fake_clone(clone_url: str, settings: Settings | None = None) -> CloneResult:
        return CloneResult(
            commit_sha="sha_v1",
            default_branch="main",
            files=current_files,
            skipped_count=0,
        )

    monkeypatch.setattr(
        "app.main.index_repository",
        lambda repo_id: index_repository(
            repo_id,
            settings=isolated_mock_settings,
            clone_fn=fake_clone,
            embedder=recording_embedder,
        ),
    )
    monkeypatch.setattr(
        "app.services.rag.get_embedding_provider",
        lambda cfg=None: recording_embedder,
    )
    monkeypatch.setattr(
        "app.services.rag.get_llm_provider",
        lambda cfg=None: MockLLMProvider(),
    )

    with TestClient(app) as client:
        first = client.post("/api/repositories", json={"url": repo_url})
        assert first.status_code == 202
        repo_id = first.json()["id"]

        with SessionLocal() as db:
            first_chunks = db.execute(
                select(CodeChunk).where(CodeChunk.repository_id == uuid.UUID(repo_id))
            ).scalars().all()
            assert len(first_chunks) == 1
            first_chunk_id = first_chunks[0].id

        assert recorded_embed_inputs[0] == "title: src/old.py | text: def old_func():\n    return 'v1'"

        # Update files and trigger re-index on the same URL
        current_files[:] = [
            ExtractedFile(
                path="src/new.py",
                language="python",
                size_bytes=50,
                content="def new_handler():\n    return 'v2'\n",
            )
        ]

        reindexed = client.post("/api/repositories", json={"url": repo_url})
        assert reindexed.status_code == 202
        assert reindexed.json()["id"] == repo_id

        with SessionLocal() as db:
            second_chunks = db.execute(
                select(CodeChunk).where(CodeChunk.repository_id == uuid.UUID(repo_id))
            ).scalars().all()
            assert len(second_chunks) == 1
            assert second_chunks[0].id != first_chunk_id
            assert second_chunks[0].file_path == "src/new.py"
            assert len(second_chunks[0].embedding) == 768

        recorded_embed_inputs.clear()
        q_resp = client.post(
            f"/api/repositories/{repo_id}/query",
            json={"question": "What does new_handler return?", "top_k": 1},
        )
        assert q_resp.status_code == 200
        assert recorded_embed_inputs == ["task: code retrieval | query: What does new_handler return?"]
        assert q_resp.json()["sources"][0]["file_path"] == "src/new.py"

        client.delete(f"/api/repositories/{repo_id}")


def test_failed_reindex_preserves_existing_index_and_resumes_from_staging(
    monkeypatch: pytest.MonkeyPatch, isolated_mock_settings: Settings
) -> None:
    init_db()

    unique_suffix = uuid.uuid4().hex[:8]
    repo_url = f"https://github.com/repolens-test/resume-{unique_suffix}"
    batch_settings = Settings(
        embedding_provider="mock",
        llm_provider="mock",
        embedding_dimension=768,
        embedding_batch_size=2,
        embedding_max_tokens_per_minute=20_000,
        embedding_max_concurrency=1,
    )

    initial_files = [
        ExtractedFile(
            path=f"src/init_{i}.py",
            language="python",
            size_bytes=30,
            content=f"def init_{i}():\n    return {i}\n",
        )
        for i in range(4)
    ]

    replacement_files = [
        ExtractedFile(
            path=f"src/next_{i}.py",
            language="python",
            size_bytes=30,
            content=f"def next_{i}():\n    return {i}\n",
        )
        for i in range(6)
    ]

    current_files = initial_files
    current_sha = "sha_initial"
    should_fail_on_third_batch = False
    call_inputs: list[list[str]] = []

    class FlakyMockEmbedder(MockEmbeddingProvider):
        def __init__(self) -> None:
            super().__init__(dimension=768)
            self.calls = 0

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            call_inputs.append(list(texts))
            if should_fail_on_third_batch and self.calls == 3:
                raise ProviderError("Simulated 429 rate-limit failure on batch 3")
            return super().embed_texts(texts)

    embedder = FlakyMockEmbedder()

    def fake_clone(clone_url: str, settings: Settings | None = None) -> CloneResult:
        return CloneResult(
            commit_sha=current_sha,
            default_branch="main",
            files=current_files,
            skipped_count=0,
        )

    monkeypatch.setattr(
        "app.main.index_repository",
        lambda repo_id: index_repository(
            repo_id,
            settings=batch_settings,
            clone_fn=fake_clone,
            embedder=embedder,
        ),
    )

    with TestClient(app) as client:
        # 1. Initial successful index with 4 chunks
        res1 = client.post("/api/repositories", json={"url": repo_url})
        assert res1.status_code == 202
        repo_id = res1.json()["id"]

        with SessionLocal() as db:
            initial_chunks = (
                db.execute(
                    select(CodeChunk).where(CodeChunk.repository_id == uuid.UUID(repo_id))
                )
                .scalars()
                .all()
            )
            assert len(initial_chunks) == 4
            initial_paths = {c.file_path for c in initial_chunks}

        # 2. Trigger re-index with 6 new files, failing on batch 3 (after staging 4/6 chunks)
        current_files = replacement_files
        current_sha = "sha_replacement"
        should_fail_on_third_batch = True
        embedder.calls = 0
        call_inputs.clear()

        res2 = client.post("/api/repositories", json={"url": repo_url})
        assert res2.status_code == 202

        detail2 = client.get(f"/api/repositories/{repo_id}").json()
        assert detail2["status"] == "failed"
        assert detail2["total_chunks"] == 6
        assert detail2["embedded_chunks"] == 4
        assert "resumable" in (detail2["progress_message"] or "")

        # CRITICAL SAFETY CHECK: old 4 active code_chunks remain completely intact
        with SessionLocal() as db:
            active_after_fail = (
                db.execute(
                    select(CodeChunk).where(CodeChunk.repository_id == uuid.UUID(repo_id))
                )
                .scalars()
                .all()
            )
            staged_after_fail = (
                db.execute(
                    select(StagedChunk).where(StagedChunk.repository_id == uuid.UUID(repo_id))
                )
                .scalars()
                .all()
            )
            assert {c.file_path for c in active_after_fail} == initial_paths
            assert len(staged_after_fail) == 4

        # 3. Resume re-index: only remaining 2 chunks (src/next_4.py, src/next_5.py) should be embedded
        should_fail_on_third_batch = False
        embedder.calls = 0
        call_inputs.clear()

        res3 = client.post("/api/repositories", json={"url": repo_url})
        assert res3.status_code == 202

        assert len(call_inputs) == 1
        assert len(call_inputs[0]) == 2
        assert "src/next_4.py" in call_inputs[0][0]
        assert "src/next_5.py" in call_inputs[0][1]

        detail3 = client.get(f"/api/repositories/{repo_id}").json()
        assert detail3["status"] == "ready"
        assert detail3["commit_sha"] == "sha_replacement"
        assert detail3["chunk_count"] == 6
        assert detail3["embedded_chunks"] == 6
        assert detail3["total_chunks"] == 6

        with SessionLocal() as db:
            final_chunks = (
                db.execute(
                    select(CodeChunk).where(CodeChunk.repository_id == uuid.UUID(repo_id))
                )
                .scalars()
                .all()
            )
            remaining_staged = (
                db.execute(
                    select(StagedChunk).where(StagedChunk.repository_id == uuid.UUID(repo_id))
                )
                .scalars()
                .all()
            )
            assert len(final_chunks) == 6
            assert {c.file_path for c in final_chunks} == {f"src/next_{i}.py" for i in range(6)}
            assert remaining_staged == []

        client.delete(f"/api/repositories/{repo_id}")
