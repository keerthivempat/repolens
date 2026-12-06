import os
from pathlib import Path

from app.config import Settings
from app.services.chunker import chunk_source_file
from app.services.ingester import ExtractedFile, extract_source_files


def test_extract_source_files_excludes_secrets_binaries_and_build_dirs(tmp_path: Path) -> None:
    # Allowed source files
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("API_KEY=\n", encoding="utf-8")

    # Secrets to exclude
    (tmp_path / ".env").write_text("API_KEY=supersecret\n", encoding="utf-8")
    (tmp_path / ".env.production").write_text("DB_PASS=secret\n", encoding="utf-8")
    (tmp_path / "private.pem").write_text("-----BEGIN PRIVATE KEY-----", encoding="utf-8")
    (tmp_path / "credentials.json").write_text('{"token": "abc"}', encoding="utf-8")

    # Excluded directories
    for dirname in (".git", "node_modules", "dist", "build", "__pycache__"):
        d = tmp_path / dirname
        d.mkdir()
        (d / "ignored.js").write_text("console.log('ignore me');", encoding="utf-8")

    # Binary file (NUL byte) & excluded binary extension
    (tmp_path / "binary.dat").write_bytes(b"hello\x00world")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    # Oversized file
    (tmp_path / "huge.py").write_text("x = 1\n" * 5000, encoding="utf-8")

    # Symlink to outside or inside
    secret_outside = tmp_path.parent / "outside_secret.txt"
    secret_outside.write_text("outside", encoding="utf-8")
    os.symlink(secret_outside, tmp_path / "link.txt")

    settings = Settings(max_file_size_bytes=500, max_repo_files=100, max_total_bytes=100_000)
    files, skipped = extract_source_files(tmp_path, settings=settings)

    paths = {f.path for f in files}
    assert paths == {"src/main.py", ".env.example"}
    assert skipped >= 10


def test_chunk_source_file_preserves_accurate_line_numbers() -> None:
    lines = [f"line_{i} = {i}" for i in range(1, 51)]
    extracted = ExtractedFile(
        path="app/demo.py",
        content="\n".join(lines),
        language="python",
        size_bytes=len("\n".join(lines)),
    )

    chunks = chunk_source_file(extracted, max_lines=20, overlap_lines=5, max_chars=2000)
    assert len(chunks) >= 3
    assert chunks[0].start_line == 1
    assert chunks[0].file_path == "app/demo.py"
    assert chunks[0].language == "python"
    assert chunks[-1].end_line == 50

    for chunk in chunks:
        chunk_lines = chunk.content.splitlines()
        assert len(chunk_lines) == (chunk.end_line - chunk.start_line + 1)
        assert chunk_lines[0] == f"line_{chunk.start_line} = {chunk.start_line}"
        assert chunk_lines[-1] == f"line_{chunk.end_line} = {chunk.end_line}"
