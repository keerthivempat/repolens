from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.models import Base

_settings = get_settings()

engine = create_engine(
    _settings.database_url,
    pool_pre_ping=True,
    future=True,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    """Ensure pgvector extension, relational tables, new columns, and HNSW vector index exist."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        # Idempotent schema upgrades for existing volumes
        conn.execute(
            text(
                "ALTER TABLE repositories "
                "ADD COLUMN IF NOT EXISTS total_chunks INTEGER NOT NULL DEFAULT 0"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE repositories "
                "ADD COLUMN IF NOT EXISTS embedded_chunks INTEGER NOT NULL DEFAULT 0"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE repositories "
                "ADD COLUMN IF NOT EXISTS retry_count INTEGER NOT NULL DEFAULT 0"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE repositories "
                "ADD COLUMN IF NOT EXISTS progress_message TEXT"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE repositories "
                "ADD COLUMN IF NOT EXISTS staging_run_id UUID"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE repositories "
                "ADD COLUMN IF NOT EXISTS staging_manifest VARCHAR(128)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_code_chunks_embedding_hnsw "
                "ON code_chunks USING hnsw (embedding vector_cosine_ops)"
            )
        )


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
