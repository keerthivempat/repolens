import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings, get_settings

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "out",
        "target",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "env",
        "vendor",
        ".cache",
        "coverage",
        ".turbo",
        ".parcel-cache",
        ".gradle",
        ".idea",
        ".vscode",
    }
)

EXCLUDED_EXACT_FILES: frozenset[str] = frozenset(
    {
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".htpasswd",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "cargo.lock",
        "composer.lock",
        "pipfile.lock",
    }
)

ALLOWED_ENV_FILENAMES: frozenset[str] = frozenset(
    {".env.example", ".env.sample", ".env.template"}
)

EXCLUDED_EXTENSIONS: frozenset[str] = frozenset(
    {
        # Secrets & keys
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".tfstate",
        ".backup",
        # Binaries, archives, media, compiled artifacts
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".tiff",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".a",
        ".o",
        ".obj",
        ".pyc",
        ".pyo",
        ".class",
        ".jar",
        ".war",
        ".wasm",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
        ".mov",
        ".avi",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".bin",
        ".dat",
        ".min.js",
        ".min.css",
    }
)

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".md": "markdown",
    ".mdx": "markdown",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
    ".dockerfile": "dockerfile",
    ".tf": "terraform",
}


class IngestionError(RuntimeError):
    """Raised when safe cloning or repository inspection fails."""


@dataclass(frozen=True)
class ExtractedFile:
    path: str
    content: str
    language: str
    size_bytes: int


@dataclass(frozen=True)
class CloneResult:
    commit_sha: str | None
    default_branch: str | None
    files: list[ExtractedFile]
    skipped_count: int


def detect_language(rel_path: str) -> str:
    filename = os.path.basename(rel_path).lower()
    if filename == "dockerfile" or filename.startswith("dockerfile."):
        return "dockerfile"
    if filename == "makefile":
        return "makefile"
    _, ext = os.path.splitext(filename)
    return LANGUAGE_BY_EXTENSION.get(ext, "text")


def is_secret_or_excluded_filename(filename: str) -> bool:
    lower = filename.lower()
    if lower in ALLOWED_ENV_FILENAMES:
        return False
    if lower == ".env" or lower.startswith(".env."):
        return True
    if lower in EXCLUDED_EXACT_FILES:
        return True
    if lower.startswith("service-account") and lower.endswith(".json"):
        return True
    if lower.endswith(".min.js") or lower.endswith(".min.css"):
        return True
    _, ext = os.path.splitext(lower)
    return ext in EXCLUDED_EXTENSIONS


def is_probably_binary(raw: bytes) -> bool:
    if b"\x00" in raw[:8192]:
        return True
    return False


def extract_source_files(root_dir: str | Path, settings: Settings | None = None) -> tuple[list[ExtractedFile], int]:
    """Safely walk a cloned repository directory and read allowed UTF-8 source files."""
    cfg = settings or get_settings()
    root_path = Path(root_dir).resolve()
    extracted: list[ExtractedFile] = []
    skipped = 0
    total_bytes = 0

    for current_root, dirs, files in os.walk(root_path, topdown=True, followlinks=False):
        # Prune excluded directories and symlinked directories before descending
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            full_dir = os.path.join(current_root, d)
            if d.lower() in EXCLUDED_DIRS or os.path.islink(full_dir):
                skipped += 1
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(files):
            full_path = os.path.join(current_root, fname)

            if os.path.islink(full_path):
                skipped += 1
                continue

            # Ensure resolved path remains inside root_path
            try:
                resolved = Path(full_path).resolve()
                resolved.relative_to(root_path)
            except (OSError, ValueError):
                skipped += 1
                continue

            if is_secret_or_excluded_filename(fname):
                skipped += 1
                continue

            try:
                size_bytes = os.path.getsize(resolved)
            except OSError:
                skipped += 1
                continue

            if size_bytes == 0 or size_bytes > cfg.max_file_size_bytes:
                skipped += 1
                continue

            if len(extracted) >= cfg.max_repo_files or (total_bytes + size_bytes) > cfg.max_total_bytes:
                skipped += 1
                continue

            try:
                with open(resolved, "rb") as fh:
                    raw = fh.read(cfg.max_file_size_bytes + 1)
            except OSError:
                skipped += 1
                continue

            if len(raw) > cfg.max_file_size_bytes or is_probably_binary(raw):
                skipped += 1
                continue

            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                skipped += 1
                continue

            if not text.strip():
                skipped += 1
                continue

            rel_path = resolved.relative_to(root_path).as_posix()
            extracted.append(
                ExtractedFile(
                    path=rel_path,
                    content=text,
                    language=detect_language(rel_path),
                    size_bytes=size_bytes,
                )
            )
            total_bytes += size_bytes

    return extracted, skipped


def clone_and_extract_repo(clone_url: str, settings: Settings | None = None) -> CloneResult:
    """Shallow-clone a public GitHub repository into a temporary directory without executing code."""
    cfg = settings or get_settings()
    git_env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "echo",
    }

    with tempfile.TemporaryDirectory(prefix="repolens_clone_") as tmp_dir:
        repo_dir = os.path.join(tmp_dir, "repo")
        clone_cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "submodule.recurse=false",
            "-c",
            "protocol.file.allow=never",
            "--",
            clone_url,
            repo_dir,
        ]
        try:
            proc = subprocess.run(
                clone_cmd,
                env=git_env,
                capture_output=True,
                text=True,
                timeout=cfg.git_clone_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise IngestionError(
                f"Git clone timed out after {cfg.git_clone_timeout_seconds}s."
            ) from exc
        except OSError as exc:
            raise IngestionError(f"Failed to invoke git: {exc}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "Unknown git clone error").strip()
            raise IngestionError(f"Git clone failed: {err[:400]}")

        commit_sha = _run_git_metadata(repo_dir, ["rev-parse", "HEAD"], git_env)
        default_branch = _run_git_metadata(repo_dir, ["rev-parse", "--abbrev-ref", "HEAD"], git_env)

        files, skipped = extract_source_files(repo_dir, settings=cfg)
        return CloneResult(
            commit_sha=commit_sha,
            default_branch=default_branch,
            files=files,
            skipped_count=skipped,
        )


def _run_git_metadata(repo_dir: str, args: list[str], env: dict[str, str]) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", repo_dir, *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            val = res.stdout.strip()
            return val or None
    except (subprocess.SubprocessError, OSError):
        return None
    return None
