import io
import stat
import zipfile

import httpx
import pytest

from webagent_shield.repos import source
from webagent_shield.repos.inventory import classify, context_of, inventory, is_agent_file
from webagent_shield.repos.source import (GitHubRef, RepoError, download_github, parse_github_url, read_folder,
                                          read_zip)


def make_zip(entries: dict[str, bytes], top: str | None = "owner-repo-abc123", links=()) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(f"{top}/{name}" if top else name, data)
        for name in links:
            info = zipfile.ZipInfo(f"{top}/{name}" if top else name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, "/etc/passwd")
    return buffer.getvalue()


# ---------------------------------------------------------------- URLs

@pytest.mark.parametrize("url, expected", [
    ("https://github.com/psf/requests", GitHubRef("psf", "requests")),
    ("https://github.com/psf/requests.git", GitHubRef("psf", "requests")),
    ("https://github.com/psf/requests/", GitHubRef("psf", "requests")),
    ("https://github.com/a-b/c.d_e/tree/feature/x-1", GitHubRef("a-b", "c.d_e", "feature/x-1")),
])
def test_github_urls_are_parsed(url, expected):
    assert parse_github_url(url) == expected


@pytest.mark.parametrize("url", [
    "http://github.com/psf/requests", "https://gitlab.com/psf/requests", "https://github.com.evil.io/a/b",
    "https://user:pw@github.com/a/b", "https://github.com:8443/a/b", "https://github.com/psf",
    "https://github.com/psf/requests/blob/main/x.py", "https://github.com/../etc", "file:///etc/passwd",
    "https://github.com/a/b/tree/../../x", "",
])
def test_bad_urls_are_rejected(url):
    with pytest.raises(RepoError):
        parse_github_url(url)


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_download_follows_github_redirect_and_sends_token_only_to_api():
    seen = []

    def handler(request):
        seen.append((request.url.host, request.headers.get("authorization")))
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"location": "https://codeload.github.com/o/r/legacy.zip/main"})
        return httpx.Response(200, content=b"ZIPDATA")

    assert download_github(GitHubRef("o", "r"), token="secret-token", client=_client(handler)) == b"ZIPDATA"
    assert seen == [("api.github.com", "Bearer secret-token"), ("codeload.github.com", None)]


def test_download_refuses_redirect_outside_github():
    def handler(request):
        return httpx.Response(302, headers={"location": "https://evil.example.com/x.zip"})

    with pytest.raises(RepoError, match="unexpected address"):
        download_github(GitHubRef("o", "r"), client=_client(handler))


@pytest.mark.parametrize("status, message", [(404, "not found"), (403, "refused"), (500, "status 500")])
def test_download_errors_are_explained_without_secrets(status, message):
    with pytest.raises(RepoError, match=message) as error:
        download_github(GitHubRef("o", "r"), token="secret-token",
                        client=_client(lambda request: httpx.Response(status)))
    assert "secret-token" not in str(error.value)


def test_download_size_cap(monkeypatch):
    monkeypatch.setattr(source, "MAX_DOWNLOAD_BYTES", 10)
    with pytest.raises(RepoError, match="larger than"):
        download_github(GitHubRef("o", "r"), client=_client(lambda r: httpx.Response(200, content=b"x" * 50)))


# ---------------------------------------------------------------- archives

def test_zip_top_folder_is_removed_and_files_listed():
    repo = read_zip(make_zip({"README.md": b"hello", "src/app.py": b"# hi\n"}))
    assert repo.files == {"README.md": 5, "src/app.py": 5}
    assert repo.read("src/app.py") == b"# hi\n"


def test_zip_without_top_folder():
    repo = read_zip(make_zip({"README.md": b"hello", "a/b.py": b"x"}, top=None))
    assert set(repo.files) == {"README.md", "a/b.py"}


def test_unsafe_entries_are_skipped_and_recorded():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("top/ok.md", "fine")
        archive.writestr("top/../../evil.sh", "bad")
        archive.writestr("/abs/path.txt", "bad")
        archive.writestr("C:/windows/x.txt", "bad")
    repo = read_zip(buffer.getvalue())
    assert set(repo.files) == {"top/ok.md"}
    assert {reason for _, reason in repo.skipped} == {"unsafe path"}


def test_symlinks_are_skipped():
    repo = read_zip(make_zip({"README.md": b"x"}, links=["link.txt"]))
    assert ("link.txt", "symbolic link") in repo.skipped and "link.txt" not in repo.files


def test_archive_limits(monkeypatch):
    monkeypatch.setattr(source, "MAX_ENTRIES", 2)
    with pytest.raises(RepoError, match="entries"):
        read_zip(make_zip({"a": b"1", "b": b"2", "c": b"3"}))
    monkeypatch.setattr(source, "MAX_ENTRIES", 100)
    monkeypatch.setattr(source, "MAX_TOTAL_BYTES", 10)
    with pytest.raises(RepoError, match="expands"):
        read_zip(make_zip({"a": b"x" * 20}))


def test_large_file_is_skipped_not_read(monkeypatch):
    monkeypatch.setattr(source, "MAX_FILE_BYTES", 5)
    repo = read_zip(make_zip({"big.py": b"x" * 10, "small.py": b"ok"}))
    assert ("big.py", "file too large") in repo.skipped and set(repo.files) == {"small.py"}


def test_git_folder_is_ignored_and_bad_zip_rejected():
    repo = read_zip(make_zip({".git/config": b"x", "a.py": b"y"}))
    assert set(repo.files) == {"a.py"}
    with pytest.raises(RepoError, match="not a valid zip"):
        read_zip(b"not a zip")


def test_local_folder(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("# hello")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref")
    repo = read_folder(tmp_path)
    assert repo.files == {"src/a.py": 7}
    assert repo.read("src/a.py") == b"# hello"
    with pytest.raises(RepoError):
        repo.read("../outside.txt")


# ---------------------------------------------------------------- inventory

@pytest.mark.parametrize("path", [
    "AGENTS.md", "pkg/sub/AGENTS.md", "CLAUDE.md", ".cursorrules", ".cursor/rules/team/style.mdc",
    ".github/copilot-instructions.md", ".github/instructions/py.instructions.md", ".mcp.json",
    ".vscode/mcp.json", ".clinerules", ".windsurfrules", "GEMINI.md", ".claude/commands/deploy.md",
])
def test_agent_instruction_files(path):
    assert is_agent_file(path)
    assert classify(path, 10).category == "agent_instructions"


@pytest.mark.parametrize("path, category, language", [
    ("README.md", "docs", "doc"), ("docs/guide.rst", "docs", "doc"), ("LICENSE", "docs", "doc"),
    ("src/app.py", "code", "python"), ("web/index.ts", "code", "c"), ("cmd/main.go", "code", "c"),
    ("scripts/run.sh", "code", "hash"), ("Dockerfile", "config", "hash"), ("Dockerfile.dev", "code", "hash"),
    ("package.json", "config", "json"), (".github/workflows/ci.yml", "config", "hash"),
    ("pyproject.toml", "config", "hash"), ("db/schema.sql", "code", "dash"), ("site/page.html", "code", "markup"),
    ("paper.pdf", "document", "document"), (".github/ISSUE_TEMPLATE/bug.yml", "docs", "hash"),
])
def test_categories(path, category, language):
    info = classify(path, 10)
    assert (info.category, info.language) == (category, language)


@pytest.mark.parametrize("path, reason", [
    ("node_modules/x/index.js", "vendored or generated folder"), ("dist/app.js", "vendored or generated folder"),
    ("a/pkg.egg-info/PKG-INFO", "vendored or generated folder"), ("package-lock.json", "lock file"),
    ("logo.png", "binary file"), ("model.onnx", "binary file"), ("app.min.js", "minified or generated file"),
    ("data.weird", "unsupported file type"), ("empty.py", "empty file"),
])
def test_skipped_files(path, reason):
    assert classify(path, 0 if path == "empty.py" else 10) == reason


def test_context_and_priority_order():
    assert context_of("tests/test_x.py") == "test" and context_of("src/x_test.go") == "test"
    assert context_of("examples/demo.md") == "test" and context_of("src/contest.py") == "normal"
    selected, skipped = inventory({"src/a.py": 5, "README.md": 50, "AGENTS.md": 10, "tests/README.md": 1,
                                   "logo.png": 3})
    assert [f.path for f in selected] == ["AGENTS.md", "README.md", "tests/README.md", "src/a.py"]
    assert skipped == [("logo.png", "binary file")]
