import re
from dataclasses import dataclass
from urllib.parse import urlparse

_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


class InvalidGitHubURLError(ValueError):
    """Raised when a submitted repository URL fails GitHub HTTPS validation."""


@dataclass(frozen=True)
class ParsedGitHubRepo:
    owner: str
    name: str
    canonical_url: str
    clone_url: str


def validate_github_url(raw_url: str) -> ParsedGitHubRepo:
    """Validate and canonicalize a public GitHub HTTPS repository URL.

    Rejects non-HTTPS schemes, non-github.com hosts, credentials, query strings,
    fragments, path traversal segments, and unexpected path depths.
    """
    if not raw_url or not isinstance(raw_url, str):
        raise InvalidGitHubURLError("Repository URL must be a non-empty string.")

    cleaned = raw_url.strip()
    if any(ch.isspace() for ch in cleaned):
        raise InvalidGitHubURLError("Repository URL must not contain whitespace.")

    parsed = urlparse(cleaned)

    if parsed.scheme != "https":
        raise InvalidGitHubURLError("Only https:// GitHub URLs are supported.")

    if parsed.username or parsed.password:
        raise InvalidGitHubURLError("Repository URL must not contain embedded credentials.")

    if parsed.hostname is None or parsed.hostname.lower() != "github.com":
        raise InvalidGitHubURLError("Only github.com repository URLs are allowed.")

    if parsed.port is not None:
        raise InvalidGitHubURLError("Custom ports are not allowed in GitHub URLs.")

    if parsed.query or parsed.fragment:
        raise InvalidGitHubURLError("Query parameters and fragments are not allowed.")

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) != 2:
        raise InvalidGitHubURLError(
            "URL must point to a repository root: https://github.com/<owner>/<repo>"
        )

    owner, repo = segments
    if repo.endswith(".git"):
        repo = repo[:-4]

    for label, part in (("owner", owner), ("repository", repo)):
        if not part or part in {".", ".."} or not _SEGMENT_PATTERN.match(part):
            raise InvalidGitHubURLError(f"Invalid GitHub {label} name: '{part}'.")

    canonical_url = f"https://github.com/{owner}/{repo}"
    clone_url = f"{canonical_url}.git"
    return ParsedGitHubRepo(
        owner=owner,
        name=repo,
        canonical_url=canonical_url,
        clone_url=clone_url,
    )
