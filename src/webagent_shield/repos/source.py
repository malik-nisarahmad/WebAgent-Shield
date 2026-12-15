"""Get a repository's files safely: a GitHub archive, an uploaded zip, or a local folder.

Nothing from the repository is executed or written to disk. A GitHub repository is
fetched as GitHub's zip archive (no git clone, so no hooks, submodules or LFS), only
from GitHub hosts over HTTPS, with every redirect checked and a size cap. Archives
are read in memory with limits on entries, total size and file size; links,
absolute paths and paths that climb out of the archive are skipped and recorded.
"""
import os
import subprocess
import re
import stat
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from .inventory import SKIP_DIRS

GITHUB_HOSTS = {"github.com", "api.github.com", "codeload.github.com"}
MAX_DOWNLOAD_BYTES = 150 * 1024 * 1024
MAX_ENTRIES = 20_000
MAX_TOTAL_BYTES = 500 * 1024 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 5
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
_SKIP_DIRS = {".git"}


class RepoError(ValueError):
    """The repository cannot be fetched or read; the message is safe to show to users."""


@dataclass(frozen=True)
class GitHubRef:
    owner: str
    repo: str
    ref: str | None = None

    @property
    def label(self) -> str:
        return f"{self.owner}/{self.repo}" + (f"@{self.ref}" if self.ref else "")


def parse_github_url(url: str) -> GitHubRef:
    """Accept https://github.com/owner/repo[.git][/tree/<ref>]; reject everything else."""
    parts = urlsplit((url or "").strip())
    if parts.scheme != "https" or (parts.hostname or "").lower() != "github.com":
        raise RepoError("Use an https://github.com/owner/repo address")
    if parts.username or parts.password or parts.port not in (None, 443):
        raise RepoError("The address must not contain a user name, password or port")
    segments = [s for s in parts.path.split("/") if s]
    if len(segments) < 2:
        raise RepoError("The address needs both the owner and the repository name")
    owner, repo = segments[0], segments[1].removesuffix(".git")
    if not _NAME.match(owner) or not _NAME.match(repo) or owner in {".", ".."} or repo in {".", ".."}:
        raise RepoError("The owner or repository name is not valid")
    ref = None
    if len(segments) > 2:
        if segments[2] != "tree" or len(segments) < 4:
            raise RepoError("Link to the repository or to a branch (…/tree/<branch>)")
        ref = "/".join(segments[3:])
        if not re.fullmatch(r"[A-Za-z0-9._/-]{1,200}", ref) or ".." in ref:
            raise RepoError("The branch name is not valid")
    return GitHubRef(owner, repo, ref)


def _checked(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "").lower() not in GITHUB_HOSTS or parts.username:
        raise RepoError("GitHub redirected the download to an unexpected address")
    return url


def download_github(ref: GitHubRef, token: str | None = None, client=None, timeout: float = 120) -> bytes:
    """Download one commit of a repository as a zip archive; returns the archive bytes."""
    import httpx

    url = f"https://api.github.com/repos/{ref.owner}/{ref.repo}/zipball" + (f"/{ref.ref}" if ref.ref else "")
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "webagent-shield-repo-scanner"}
    own_client = client is None
    client = client or httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)
    try:
        for _ in range(MAX_REDIRECTS + 1):
            host = urlsplit(url).hostname
            # The token goes only to the API host, never to a redirect target.
            send = dict(headers, Authorization=f"Bearer {token}") if token and host == "api.github.com" else headers
            with client.stream("GET", _checked(url), headers=send) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = str(response.url.join(response.headers.get("location", "")))
                    continue
                if response.status_code == 404:
                    raise RepoError("Repository or branch not found. A private repository needs GITHUB_TOKEN "
                                    "in the backend's .env")
                if response.status_code in (401, 403, 429):
                    raise RepoError("GitHub refused the download (rate limit or permissions). Try again later "
                                    "or set GITHUB_TOKEN in the backend's .env")
                if response.status_code != 200:
                    raise RepoError(f"GitHub answered with status {response.status_code}")
                declared = response.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > MAX_DOWNLOAD_BYTES:
                    raise RepoError(_too_large())
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_DOWNLOAD_BYTES:
                        raise RepoError(_too_large())
                return bytes(body)
        raise RepoError("Too many redirects from GitHub")
    except httpx.HTTPError as error:
        raise RepoError(f"Could not reach GitHub ({type(error).__name__})") from error
    finally:
        if own_client:
            client.close()


def _too_large() -> str:
    return f"The repository archive is larger than {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB"


@dataclass
class RepoSource:
    """A repository's files: paths with sizes, a bounded reader, and what was skipped."""
    name: str
    files: dict[str, int] = field(default_factory=dict)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    _reader: object = None

    def read(self, path: str) -> bytes:
        data = self._reader(path)
        if len(data) > MAX_FILE_BYTES:
            raise RepoError(f"{path} is larger than declared")
        return data


def _safe_path(name: str) -> str | None:
    """A normalized relative POSIX path, or None for absolute or escaping paths."""
    name = name.replace("\\", "/")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        return None
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def read_zip(data: bytes, name: str = "upload.zip") -> RepoSource:
    try:
        archive = zipfile.ZipFile(BytesIO(data))
        infos = archive.infolist()
    except (zipfile.BadZipFile, ValueError) as error:
        raise RepoError("The file is not a valid zip archive") from error
    if len(infos) > MAX_ENTRIES:
        raise RepoError(f"The archive has more than {MAX_ENTRIES:,} entries")
    if sum(info.file_size for info in infos) > MAX_TOTAL_BYTES:
        raise RepoError(f"The archive expands to more than {MAX_TOTAL_BYTES // (1024 * 1024)} MB")
    files = [info for info in infos if not info.is_dir()]
    # GitHub archives (and most zips of a folder) wrap everything in one top folder.
    tops = {info.filename.replace("\\", "/").split("/", 1)[0] for info in files}
    strip = len(tops) == 1 and all("/" in info.filename.replace("\\", "/") for info in files)
    source = RepoSource(name=name)
    members = {}
    for info in files:
        raw = info.filename.split("/", 1)[1] if strip else info.filename
        path = _safe_path(raw)
        if path is None:
            source.skipped.append((info.filename, "unsafe path"))
            continue
        if stat.S_ISLNK(info.external_attr >> 16):
            source.skipped.append((path, "symbolic link"))
            continue
        if path.split("/", 1)[0] in _SKIP_DIRS:
            continue
        if info.file_size > MAX_FILE_BYTES:
            source.skipped.append((path, "file too large"))
            continue
        members[path] = info
        source.files[path] = info.file_size

    def reader(path: str) -> bytes:
        with archive.open(members[path]) as handle:
            return handle.read(MAX_FILE_BYTES + 1)

    source._reader = reader
    return source


def _git_files(root: Path) -> list[str] | None:
    """Files git tracks in a working copy (what a push would publish), or None if it is not one."""
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others",
                                 "--exclude-standard"], capture_output=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    names = [name for name in result.stdout.decode("utf-8", errors="replace").split("\0") if name]
    return [safe for safe in map(_safe_path, names) if safe]


def read_folder(folder: Path) -> RepoSource:
    """A local folder (command line only). Links are not followed."""
    root = Path(folder).resolve()
    if not root.is_dir():
        raise RepoError(f"{folder} is not a folder")
    source = RepoSource(name=root.name)
    tracked = _git_files(root)
    if tracked is None:
        found = []
        for directory, dirs, names in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and d not in SKIP_DIRS
                       and not (Path(directory) / d).is_symlink()]
            found.extend(Path(directory) / filename for filename in names)
            if len(found) > MAX_ENTRIES:
                break
    else:
        found = [root / PurePosixPath(name) for name in tracked]
    if len(found) > MAX_ENTRIES:
        raise RepoError(f"The folder has more than {MAX_ENTRIES:,} files")
    for full in found:
        path = full.relative_to(root).as_posix()
        if full.is_symlink():
            source.skipped.append((path, "symbolic link"))
            continue
        if not full.is_file():
            continue            # tracked but deleted in the working tree
        size = full.stat().st_size
        if size > MAX_FILE_BYTES:
            source.skipped.append((path, "file too large"))
            continue
        source.files[path] = size

    def reader(path: str) -> bytes:
        target = (root / PurePosixPath(path)).resolve()
        if root not in target.parents:
            raise RepoError("Path outside the folder")
        with target.open("rb") as handle:
            return handle.read(MAX_FILE_BYTES + 1)

    source._reader = reader
    return source


def open_source(target: str, token: str | None = None) -> RepoSource:
    """Command-line helper: a GitHub URL, a .zip file or a folder."""
    if target.startswith(("https://", "http://")):
        ref = parse_github_url(target)
        source = read_zip(download_github(ref, token), name=ref.label)
        return source
    path = Path(target)
    if path.is_file() and path.suffix.lower() == ".zip":
        return read_zip(path.read_bytes(), name=path.name)
    return read_folder(path)
