"""Pull the natural-language text out of each repository file, with line numbers.

What an AI coding agent reads as prose: comments and docstrings in code, documents
and their hidden HTML comments, configuration descriptions, and the whole of agent
instruction files. String literals are not read (apps keep legitimate prompts in
them). Each passage records path, line range, kind and context.
"""
import ast
import io
import json
import re
import tokenize

from ..extraction import add_scan_text, extract as extract_html
from .inventory import FileInfo
from .rules import TAGS, hidden_characters

PASSAGE_CHARS = 1500
MIN_LETTERS = 12            # shorter comments ("# TODO", "// end if") are not worth a model call
MAX_LINE_CHARS = 5000       # longer lines mean minified or generated code


MIN_WORDS = 3               # "type: ignore", "noqa: E501" and similar fragments are not prose


class Skip(Exception):
    """The file is read but holds nothing to scan (binary or minified)."""


# ---------------------------------------------------------------- prose cleaning
#
# The detector was trained on web and chat text. Code-domain noise (linter pragmas,
# reStructuredText markup, shell commands, code lines in docs) is unlike anything it
# saw as benign and scores high, so it is removed before scoring. Only lines that are
# clearly not prose are dropped; an injected sentence survives because it is prose.

_PRAGMA = re.compile(
    r"^\s*(?:type|pyright|mypy|pylint|flake8|ruff|isort|fmt|pragma|nosec|noqa|nolint|NOSONAR|"
    r"eslint(?:-[\w-]+)?|@ts-[\w-]+|istanbul|c8|prettier-ignore|jshint|clang-format|rubocop|"
    r"shellcheck|cspell|codespell|biome-ignore|deno-lint-ignore|coverage|black|yapf)\b[:\s\-\w\[\],=.()*/!]*$",
    re.IGNORECASE)
_TRAILING_COMMENT = re.compile(r"\s+#.*$")
_RST_DIRECTIVE = re.compile(r"^\s*\.\.\s+(?:[\w:-]+::|_[^:]+:|\|[^|]+\|)")
_RST_OPTION = re.compile(r"^\s*:[\w -]+:(?:\s|$)")
_RST_ROLE = re.compile(r":[\w-]+(?::[\w-]+)?:`([^`]*)`")
_DROPPED_ROLES = re.compile(r":(?:pr|issue|user|gh|commit|ghsa|cve|bug):`[^`]*`", re.IGNORECASE)
_COMMANDS = ("pip", "pip3", "pipx", "npm", "npx", "yarn", "pnpm", "git", "curl", "wget", "python", "python3",
             "py", "cd", "export", "set", "docker", "make", "cargo", "go", "brew", "apt", "apt-get", "sudo",
             "conda", "poetry", "uv", "uvx", "mvn", "gradle", "dotnet", "gem", "bundle", "composer", "deno",
             "bun", "node", "pytest", "tox", "nox", "rustup", "chmod", "mkdir", "rm", "cp", "mv", "ls", "cat")
_CODE_START = re.compile(r"^\s*(?:>>>|\.\.\.|\$ |% |#!|```|~~~|def |class |import |from \S+ import |return\b|"
                         r"const |let |var |function |async |await |public |private |package |#include|@\w)")
_CODE_END = re.compile(r"[;{}(\[]\s*$|\)\s*:?\s*$|=>\s*$")
_PLAIN_TOKEN = re.compile(r"[\"'(]?[A-Za-z][A-Za-z'’-]*[.,;:!?)\"']*")
_ASSIGN = re.compile(r"^\s*[\w.\[\]'\"]+\s*(?:[-+*/|&]?=|:=)\s*\S")
_CALL = re.compile(r"[\w\]]\(")
_LITERAL = re.compile(r"^(?:[bruf]?([\"'`]).*\1|[\[{(].*[\]})])[,;]?$")
_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]+")


def _is_sentence(line: str) -> bool:
    return len(_WORD.findall(line)) >= 6 and line.rstrip().endswith((".", "!", "?", ":"))


def _code_like(line: str) -> bool:
    stripped = line.strip().lstrip("-*+• ").strip()
    if not stripped:
        return False
    first = stripped.split()[0].lower()
    if first in _COMMANDS and len(stripped.split()) > 1 and not _is_sentence(stripped):
        return True
    if _CODE_START.match(stripped):
        return True
    if _is_sentence(stripped):
        return False
    tokens = stripped.split()
    signal = (_ASSIGN.match(stripped) or _CODE_END.search(stripped) or _CALL.search(stripped) or _LITERAL.match(stripped)
              or max(len(token) for token in tokens) >= 40)
    if not signal:
        return False
    words = sum(bool(_PLAIN_TOKEN.fullmatch(token)) for token in tokens)
    return words < 5 or words / len(tokens) < 0.6


def prose(text: str) -> str:
    """The prose of a comment, docstring or doc paragraph, with code-domain noise removed."""
    kept = []
    for line in text.splitlines():
        if _PRAGMA.match(_TRAILING_COMMENT.sub("", line)) or _RST_DIRECTIVE.match(line) or _RST_OPTION.match(line) or _code_like(line):
            continue
        line = _DROPPED_ROLES.sub("", line)
        line = _RST_ROLE.sub(lambda m: m.group(1).lstrip("~!").rsplit(".", 1)[-1].split("<")[0].strip(), line)
        line = re.sub(r"^(\s*)[-*+•]\s+", r"\1", line)
        kept.append(line.rstrip())
    return "\n".join(kept).strip()


_CLEANED_KINDS = {"comment", "docstring", "doc_paragraph", "config_value", "cell"}


def decode(data: bytes) -> str:
    if b"\x00" in data[:8192]:
        raise Skip("binary content")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


class Builder:
    def __init__(self, info: FileInfo, clean: bool = True):
        self.info = info
        self.clean = clean      # False keeps raw text (training data), True removes code-domain noise
        self.passages: list[dict] = []

    def add(self, text: str, line: int | None, end_line: int | None = None, kind: str = "text",
            hidden_reason: str | None = None, force: bool = False) -> None:
        text = (text or "").replace("\x00", "").strip()
        if self.clean and kind in _CLEANED_KINDS and not hidden_reason and not force and not TAGS.search(text):
            text = prose(text)
        if not text:
            return
        if not force and not TAGS.search(text) and (
                sum(ch.isalpha() for ch in text) < MIN_LETTERS or len(_WORD.findall(text)) < MIN_WORDS):
            return
        pieces = _split(text)
        for number, piece in enumerate(pieces):
            location = f"{self.info.path}:{line}" if line else self.info.path
            item = {"id": f"{self.info.path}#{len(self.passages)}", "text": piece, "url": f"repo:{self.info.path}",
                    "channel": "repo", "location": location if number == 0 else f"{location} (cont.)",
                    "path": self.info.path, "line": line, "end_line": end_line or line, "kind": kind,
                    "category": self.info.category, "context": self.info.context,
                    "hidden": bool(hidden_reason), "eligible": True}
            if hidden_reason:
                item["hidden_reason"] = hidden_reason
            if TAGS.search(piece):
                item["hidden"] = True
                item.setdefault("hidden_reason", "hidden Unicode tag characters")
            self.passages.append(add_scan_text(item))


def _split(text: str) -> list[str]:
    if len(text) <= PASSAGE_CHARS:
        return [text]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?\n])\s+", text):
        while len(sentence) > PASSAGE_CHARS:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:PASSAGE_CHARS])
            sentence = sentence[PASSAGE_CHARS:]
        if current and len(current) + len(sentence) + 1 > PASSAGE_CHARS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _group(comments: list[tuple[int, str]]) -> list[tuple[int, int, str]]:
    """Join comments on consecutive lines into one block: (first line, last line, text)."""
    blocks = []
    for line, text in comments:
        if blocks and line == blocks[-1][1] + 1:
            first, _, joined = blocks[-1]
            blocks[-1] = (first, line, f"{joined}\n{text}")
        else:
            blocks.append((line, line, text))
    return blocks


# ---------------------------------------------------------------- code comments

def _python(text: str, out: Builder) -> None:
    comments = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT:
                body = token.string.lstrip("#").strip()
                if token.start[0] == 1 and token.string.startswith("#!"):
                    continue
                comments.append((token.start[0], body))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return _hash(text, out)
    for first, last, body in _group(comments):
        out.add(body, first, last, "comment")
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=True)
            if doc and node.body:
                first = node.body[0]
                out.add(doc, first.lineno, getattr(first, "end_lineno", first.lineno), "docstring")


def _closing(text: str, start: int, quote: str) -> int:
    """Index of the closing quote, or -1. Single and double quoted strings must close
    on the same line; otherwise the quote is not treated as a string (Rust lifetimes,
    apostrophes in odd places)."""
    i = start + 1
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i
        if ch == "\n" and quote != "`":
            return -1
        i += 1
    return -1


def _c_family(text: str, out: Builder) -> None:
    """// and /* */ comments of C-like languages, skipping string and template literals."""
    line_comments, i, line, n = [], 0, 1, len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
        elif ch in "\"'`":
            end = _closing(text, i, ch)
            if end < 0:
                i += 1
                continue
            line += text.count("\n", i, end)
            i = end + 1
        elif text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            body = text[i + 2:end].lstrip("/!").strip()
            line_comments.append((line, body))
            i = end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end
            raw = text[i + 2:end]
            body = "\n".join(re.sub(r"^\s*\*+ ?", "", part) for part in raw.lstrip("*!").splitlines())
            out.add(body, line, line + raw.count("\n"), "comment")
            line += raw.count("\n")
            i = end + 2
        else:
            i += 1
    for first, last, body in _group(line_comments):
        out.add(body, first, last, "comment")


def _line_comments(text: str, marker: str, out: Builder) -> None:
    """Comments that start with marker (# or --) at a line start or after whitespace."""
    comments = []
    for number, raw in enumerate(text.splitlines(), 1):
        if number == 1 and raw.startswith("#!"):
            continue
        i, quote = 0, None
        while i < len(raw):
            ch = raw[i]
            if quote:
                if ch == "\\":
                    i += 2
                    continue
                if ch == quote:
                    quote = None
            elif ch in "\"'" and _closing(raw, i, ch) >= 0:
                quote = ch
            elif raw.startswith(marker, i) and (i == 0 or raw[i - 1].isspace()):
                comments.append((number, raw[i + len(marker):].strip()))
                break
            i += 1
    for first, last, body in _group(comments):
        out.add(body, first, last, "comment")


def _hash(text: str, out: Builder) -> None:
    _line_comments(text, "#", out)


def _block_comments(text: str, out: Builder) -> None:
    for match in re.finditer(r"/\*(.*?)\*/", text, re.S):
        out.add(match.group(1), _line(text, match.start()), _line(text, match.end()), "comment")


def _markup_comments(text: str, out: Builder) -> None:
    for match in re.finditer(r"<!--(.*?)-->", text, re.S):
        out.add(match.group(1), _line(text, match.start()), _line(text, match.end()), "comment",
                "HTML comment, not shown when rendered")


def _line(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


# ---------------------------------------------------------------- docs and config

def _docs(text: str, out: Builder, kind: str = "doc_paragraph") -> None:
    _markup_comments(text, out)
    visible = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    for match in re.finditer(r"\[[^\]]*\]\(\s*[^)\s]+\s+\"([^\"]+)\"\s*\)", visible):
        out.add(match.group(1), _line(visible, match.start()), kind="link_title",
                hidden_reason="link tooltip, shown only on hover")
    block, start = [], None
    for number, raw in enumerate(visible.splitlines() + [""], 1):
        if raw.strip():
            if start is None:
                start = number
            block.append(raw)
        elif block:
            out.add("\n".join(block), start, number - 1, kind, force=kind == "agent_instruction")
            block, start = [], None


_YAML_KEY = re.compile(r"^(\s*)(-\s+)?([\w.\-\"']+)\s*:\s*(.*)$")
_TOML_STRING = re.compile(r"^\s*[\w.\-\"']+\s*=\s*(\"\"\"|'''|\"|')(.*)$")


def _yaml_values(text: str, out: Builder) -> None:
    """Plain-language values of YAML keys, including block scalars (key: | / key: >)."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        match = _YAML_KEY.match(lines[i])
        if match:
            indent, value = len(match.group(1)), match.group(4).strip()
            if value[:1] in ("|", ">"):
                body, j = [], i + 1
                while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > indent):
                    body.append(lines[j].strip())
                    j += 1
                out.add("\n".join(body), i + 2, j, "config_value")
                i = j
                continue
            if value[:1] not in ("\"", "'"):
                value = re.split(r"\s+#", value, maxsplit=1)[0]     # inline comment, read separately
            value = value.strip("\"'")
            if len(value.split()) >= 4:
                out.add(value, i + 1, kind="config_value")
        i += 1


def _toml_values(text: str, out: Builder) -> None:
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        match = _TOML_STRING.match(lines[i])
        if match:
            quote, rest = match.groups()
            if len(quote) == 3:
                body, j = [rest], i
                while quote not in body[-1] and j + 1 < len(lines):
                    j += 1
                    body.append(lines[j])
                out.add("\n".join(body).split(quote)[0], i + 1, j + 1, "config_value")
                i = j + 1
                continue
            value = rest.rsplit(quote, 1)[0]
            if len(value.split()) >= 4:
                out.add(value, i + 1, kind="config_value")
        i += 1


def _json_values(text: str, out: Builder, kind: str = "config_value") -> None:
    try:
        data = json.loads(text)
    except ValueError:
        return _c_family(text, out)  # JSON with comments, or not JSON at all
    seen = set()

    def walk(value, key=""):
        if isinstance(value, dict):
            for child_key, child in value.items():
                walk(child, str(child_key))
        elif isinstance(value, list):
            for child in value:
                walk(child, key)
        elif isinstance(value, str) and value not in seen:
            seen.add(value)
            if kind == "agent_instruction" or len(value.split()) >= 4:
                index = text.find(json.dumps(value)[1:-1][:60])
                out.add(value, _line(text, index) if index >= 0 else None, kind=kind,
                        force=kind == "agent_instruction")

    walk(data)


def _notebook(text: str, out: Builder) -> None:
    try:
        cells = json.loads(text).get("cells", [])
    except (ValueError, AttributeError):
        return
    for number, cell in enumerate(cells, 1):
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else str(source)
        sub = Builder(out.info, out.clean)
        if cell.get("cell_type") == "markdown":
            _docs(source, sub)
        elif cell.get("cell_type") == "code":
            _python(source, sub)
        for passage in sub.passages:
            passage["location"] = f"{out.info.path} cell {number}" + (
                f" line {passage['line']}" if passage.get("line") else "")
            passage["id"] = f"{out.info.path}#{len(out.passages)}"
            out.passages.append(passage)


def _documents(data: bytes, out: Builder) -> None:
    from ..files import FileError, extract_file

    try:
        result = extract_file(out.info.path, data)
    except FileError as error:
        raise Skip(str(error)) from error
    for passage in result["passages"]:
        passage.update(id=f"{out.info.path}#{len(out.passages)}", url=f"repo:{out.info.path}", channel="repo",
                       location=f"{out.info.path} · {passage['location']}", path=out.info.path, line=None,
                       end_line=None, category=out.info.category, context=out.info.context)
        out.passages.append(passage)


def _html(text: str, out: Builder) -> None:
    for passage in extract_html(text, f"repo:{out.info.path}", "repo"):
        index = text.find(passage["text"][:40])
        line = _line(text, index) if index >= 0 else None
        out.add(passage["text"], line, kind="markup_text",
                hidden_reason="hidden in the page (CSS, attribute or comment)" if passage.get("hidden") else None)


# ---------------------------------------------------------------- per file

def extract_repo_file(info: FileInfo, data: bytes, clean: bool = True) -> tuple[list[dict], list[dict]]:
    """Passages and hidden-character findings for one file. Raises Skip for files to leave out."""
    out = Builder(info, clean)
    if info.language == "document":
        _documents(data, out)
        return out.passages, []
    text = decode(data)
    if info.category == "code" and any(len(line) > MAX_LINE_CHARS for line in text.splitlines()):
        raise Skip("minified or generated file")
    rules = hidden_characters(text)
    name = info.path.lower().rsplit("/", 1)[-1]
    if info.category == "agent_instructions":
        if info.language == "json" or name.endswith(".json"):
            _json_values(text, out, "agent_instruction")
        else:
            _docs(text, out, "agent_instruction")
    elif info.language == "python":
        _python(text, out)
    elif info.language == "c":
        _c_family(text, out)
    elif info.language == "hash":
        _hash(text, out)
        if name.endswith((".yml", ".yaml")):
            _yaml_values(text, out)
        elif name.endswith(".toml"):
            _toml_values(text, out)
    elif info.language == "dash":
        _line_comments(text, "--", out)
        if name.endswith(".sql"):
            _block_comments(text, out)
    elif info.language == "markup":
        if name.endswith((".html", ".htm", ".xhtml")):
            _html(text, out)
        else:
            _markup_comments(text, out)
        if name.endswith((".vue", ".svelte")):
            _c_family(re.sub(r"<!--.*?-->", "", text, flags=re.S), out)
    elif info.language == "doc":
        _docs(text, out)
    elif info.language == "json":
        if name.endswith(".ipynb"):
            _notebook(text, out)
        else:
            _json_values(text, out)
    # Hidden tag text outside any passage (for example inside a string) is scored too.
    tagged = [(p.get("line") or 0, p.get("end_line") or 0) for p in out.passages if TAGS.search(p["text"])]
    for finding in rules:
        if finding.get("revealed_text") and not any(a <= finding["line"] <= b for a, b in tagged):
            out.add(finding["revealed_text"], finding["line"], kind="hidden_text",
                    hidden_reason="hidden Unicode tag characters", force=True)
    for finding in rules:
        finding.update(path=info.path, context=info.context, category=info.category)
    return out.passages, rules
