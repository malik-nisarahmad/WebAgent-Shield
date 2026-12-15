"""Decide, for every file of a repository, whether and how to read it.

Each file gets a category (what kind of text it holds), a priority (what to score
first when the time budget is short), a language (how to find its comments) and a
context ("test" for tests, fixtures and examples, where security projects keep
sample attacks on purpose). Files that are not read get a recorded reason.
"""
import re
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import PurePosixPath

# Files coding agents load as instructions or tool configuration. Patterns match
# the whole path (lower case); "**/" also matches files at the top level.
AGENT_PATTERNS = (
    "**/agents.md", "**/agent.md", "**/claude.md", "**/claude.local.md", "**/gemini.md",
    "**/.cursorrules", "**/.windsurfrules", "**/.clinerules", "**/.clinerules/*", "conventions.md",
    ".github/copilot-instructions.md", ".github/instructions/*", ".github/prompts/*", ".github/chatmodes/*",
    ".cursor/rules/*", ".cursor/mcp.json", ".windsurf/rules/*", ".continue/*", ".roo/*", ".kiro/steering/*",
    ".junie/*", ".claude/*", ".mcp.json", ".vscode/mcp.json", ".aider.conf.yml", ".aiderrules",
)

LANGUAGES = {
    "python": {".py", ".pyi", ".pyw"},
    "c": {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts", ".java", ".c", ".h", ".cc", ".cpp",
          ".cxx", ".hpp", ".hh", ".cs", ".go", ".rs", ".kt", ".kts", ".swift", ".php", ".scala", ".dart",
          ".groovy", ".gradle", ".m", ".mm", ".sol", ".proto", ".zig", ".v", ".jsonc"},
    "hash": {".sh", ".bash", ".zsh", ".fish", ".rb", ".pl", ".pm", ".r", ".ps1", ".psm1", ".yml", ".yaml",
             ".toml", ".cfg", ".conf", ".ini", ".tf", ".hcl", ".ex", ".exs", ".jl", ".nix", ".cmake", ".mk",
             ".properties", ".env.example", ".gitignore", ".dockerignore", ".editorconfig"},
    "dash": {".sql", ".lua", ".hs"},
    "markup": {".html", ".htm", ".xml", ".svg", ".vue", ".svelte", ".xhtml"},
    "doc": {".md", ".markdown", ".mdx", ".rst", ".txt", ".adoc", ".textile"},
    "json": {".json", ".ipynb", ".webmanifest"},
    "document": {".pdf", ".docx", ".pptx"},
}
_BY_SUFFIX = {suffix: language for language, suffixes in LANGUAGES.items() for suffix in suffixes}
_BY_NAME = {"dockerfile": "hash", "makefile": "hash", "gemfile": "hash", "rakefile": "hash", "procfile": "hash",
            "vagrantfile": "hash", "justfile": "hash", "cmakelists.txt": "hash", "jenkinsfile": "c",
            "license": "doc", "licence": "doc", "notice": "doc", "authors": "doc", "contributors": "doc",
            "codeowners": "hash", "changelog": "doc", "readme": "doc", "copying": "doc"}

SKIP_DIRS = {"node_modules", "vendor", "dist", "build", "__pycache__", ".venv", "venv", ".tox", ".nox",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", "site-packages", "bower_components", ".next",
             ".nuxt", ".svelte-kit", "target", "coverage", ".gradle", ".idea", "third_party", "third-party",
             ".terraform", "pods", ".yarn", ".pnpm-store", ".cache", "htmlcov", "egg-info"}
LOCK_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock", "gemfile.lock",
              "composer.lock", "go.sum", "uv.lock", "pipfile.lock", "bun.lockb", "packages.lock.json",
              "npm-shrinkwrap.json", "pdm.lock", "flake.lock"}
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tif", ".tiff", ".psd", ".avif", ".heic",
    ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".mp4", ".mov",
    ".avi", ".mkv", ".webm", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar", ".jar", ".war",
    ".whl", ".egg", ".exe", ".dll", ".so", ".dylib", ".a", ".o", ".obj", ".lib", ".bin", ".class", ".pyc",
    ".pyo", ".pyd", ".wasm", ".onnx", ".pt", ".pth", ".safetensors", ".ckpt", ".h5", ".pkl", ".joblib",
    ".npy", ".npz", ".parquet", ".arrow", ".feather", ".db", ".sqlite", ".sqlite3", ".xlsx", ".xls",
    ".doc", ".ppt", ".odt", ".key", ".pages", ".numbers", ".dmg", ".iso", ".apk", ".ipa", ".deb", ".rpm",
    ".msi", ".pdb", ".snap", ".lockb", ".icns", ".blend", ".fbx", ".glb", ".stl"}
TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "fixtures", "fixture", "examples", "example",
             "samples", "sample", "testdata", "test_data", "demo", "demos", "e2e", "benchmarks", "mocks"}
_TEST_FILE = re.compile(r"(^test_|_test\.|\.test\.|\.spec\.|_spec\.)")

PRIORITY = {"agent_instructions": 1, "docs": 2, "config": 3, "code": 4, "document": 5}


@dataclass(frozen=True)
class FileInfo:
    path: str
    size: int
    category: str      # agent_instructions, docs, config, code, document
    language: str      # python, c, hash, dash, markup, doc, json, document
    context: str       # normal or test

    @property
    def priority(self) -> int:
        return PRIORITY[self.category]


def is_agent_file(path: str) -> bool:
    lower = path.lower()
    for pattern in AGENT_PATTERNS:
        if fnmatch(lower, pattern) or (pattern.startswith("**/") and fnmatch(lower, pattern[3:])):
            return True
        # "dir/*" patterns also cover deeper files, e.g. .cursor/rules/team/style.mdc
        if pattern.endswith("/*") and lower.startswith(pattern[:-1]):
            return True
    return False


def context_of(path: str) -> str:
    parts = path.lower().split("/")
    if any(part in TEST_DIRS for part in parts[:-1]) or _TEST_FILE.search(parts[-1]):
        return "test"
    return "normal"


def language_of(path: str) -> str | None:
    name = PurePosixPath(path).name.lower()
    if name.endswith(".env.example"):
        return "hash"
    if name in _BY_NAME:
        return _BY_NAME[name]
    suffix = PurePosixPath(name).suffix
    if suffix in _BY_SUFFIX:
        return _BY_SUFFIX[suffix]
    stem = name.split(".")[0]
    return _BY_NAME.get(stem)  # Dockerfile.dev, Makefile.win, LICENSE-MIT ...


def classify(path: str, size: int) -> FileInfo | str:
    """A FileInfo for files to read, or the reason the file is skipped."""
    lower = path.lower()
    parts = lower.split("/")
    name = parts[-1]
    if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in parts[:-1]):
        return "vendored or generated folder"
    if name in LOCK_FILES:
        return "lock file"
    suffix = PurePosixPath(name).suffix
    if suffix in BINARY_SUFFIXES:
        return "binary file"
    if re.search(r"\.min\.(js|css|mjs)$", name) or name.endswith((".map", ".bundle.js")):
        return "minified or generated file"
    if size == 0:
        return "empty file"
    context = context_of(path)
    if is_agent_file(path):
        return FileInfo(path, size, "agent_instructions", language_of(path) or "doc", context)
    language = language_of(path)
    if language is None:
        return "unsupported file type"
    if language == "document":
        category = "document"
    elif language == "doc":
        category = "docs"
    elif language in {"json"} or (language == "hash" and suffix in {".yml", ".yaml", ".toml", ".cfg", ".ini",
                                                                       ".conf", ".properties"}) \
            or name in {"dockerfile", "makefile", "package.json", "pyproject.toml", "setup.cfg"} \
            or lower.startswith(".github/workflows/"):
        category = "config"
    else:
        category = "code"
    if lower.startswith(".github/issue_template") or lower.startswith(".github/pull_request_template"):
        category = "docs"
    return FileInfo(path, size, category, language, context)


def inventory(files: dict[str, int]) -> tuple[list[FileInfo], list[tuple[str, str]]]:
    """Split a repository's files into those to read (highest priority first) and skipped ones."""
    selected, skipped = [], []
    for path, size in files.items():
        result = classify(path, size)
        if isinstance(result, FileInfo):
            selected.append(result)
        else:
            skipped.append((path, result))
    selected.sort(key=lambda info: (info.priority, info.context == "test", info.size, info.path))
    return selected, skipped
