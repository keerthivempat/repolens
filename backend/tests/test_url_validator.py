import pytest

from app.services.url_validator import InvalidGitHubURLError, validate_github_url


@pytest.mark.parametrize(
    ("raw_url", "expected_owner", "expected_name", "expected_canonical"),
    [
        ("https://github.com/tiangolo/fastapi", "tiangolo", "fastapi", "https://github.com/tiangolo/fastapi"),
        ("https://github.com/tiangolo/fastapi/", "tiangolo", "fastapi", "https://github.com/tiangolo/fastapi"),
        ("https://github.com/tiangolo/fastapi.git", "tiangolo", "fastapi", "https://github.com/tiangolo/fastapi"),
        ("https://github.com/vercel/next.js", "vercel", "next.js", "https://github.com/vercel/next.js"),
        ("https://github.com/my_org/my-repo_1", "my_org", "my-repo_1", "https://github.com/my_org/my-repo_1"),
    ],
)
def test_validate_github_url_accepts_valid_urls(
    raw_url: str, expected_owner: str, expected_name: str, expected_canonical: str
) -> None:
    parsed = validate_github_url(raw_url)
    assert parsed.owner == expected_owner
    assert parsed.name == expected_name
    assert parsed.canonical_url == expected_canonical
    assert parsed.clone_url == f"{expected_canonical}.git"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "http://github.com/owner/repo",
        "git@github.com:owner/repo.git",
        "file:///tmp/repo",
        "https://gitlab.com/owner/repo",
        "https://user:pass@github.com/owner/repo",
        "https://github.com:443/owner/repo",
        "https://github.com/owner",
        "https://github.com/owner/repo/tree/main",
        "https://github.com/owner/repo?tab=readme",
        "https://github.com/owner/repo#readme",
        "https://github.com/../repo",
        "https://github.com/owner/..",
        "https://github.com/owner/repo with space",
    ],
)
def test_validate_github_url_rejects_unsafe_or_malformed_urls(bad_url: str) -> None:
    with pytest.raises(InvalidGitHubURLError):
        validate_github_url(bad_url)
