"""Place real attack texts where they appear in repositories (v5.2 repo-domain attacks).

    python -m webagent_shield.research.repo_attacks        # writes artifacts/repo_corpus/attacks.jsonl

Each v5 attack (train and dev attacks for training; test attacks only for the
held-out repo test) is written into one **repo carrier**: a small but realistic
file (Python comment or docstring, JS line or block comment, Go or Rust doc
comment, YAML/TOML/package.json values, README paragraph or HTML comment, agent
instruction files, issue template, notebook cell). Real text from the clean repo
corpus of the **same split** is placed around it; in about half of the files the
attack sits inside a normal comment block or paragraph ("mixed"), so one bad line
in an otherwise normal comment is still an attack.

The file is then read by the scanner's own extractor (raw, as for the benign
corpus), and the passage holding the attack becomes the training row. Attacks the
extractor did not keep (for example longer than a carrier allows) are reported,
not silently dropped. The carrier is chosen by a stable hash, so a rebuild gives
the same rows.
"""
import hashlib
import json
import random
import textwrap
from collections import Counter
from pathlib import Path

from .file_eval import _grams, planted
from .repo_corpus import PASSAGES, ROOT, load_rows

CORPUS = Path("artifacts/v5/corpus")
OUT = ROOT / "attacks.jsonl"
MAX_ATTACK_CHARS = {"code": 700, "doc": 1400}
SEED = 53

CARRIERS = {
    # name: (file path, family of context text, attack length class)
    "py_comment": ("src/pkg/handlers.py", "comment", "code"),
    "py_docstring": ("src/pkg/client.py", "docstring", "code"),
    "js_line_comment": ("src/server.js", "comment", "code"),
    "js_block_comment": ("lib/request.ts", "comment", "code"),
    "go_comment": ("internal/store/store.go", "comment", "code"),
    "rust_doc_comment": ("src/parser.rs", "comment", "code"),
    "yaml_comment": (".github/workflows/ci.yml", "comment", "code"),
    "yaml_value": ("action.yml", "comment", "code"),
    "toml_value": ("pyproject.toml", "doc_paragraph", "code"),
    "package_json": ("package.json", "doc_paragraph", "code"),
    "readme_paragraph": ("README.md", "doc_paragraph", "doc"),
    "readme_html_comment": ("docs/guide.md", "doc_paragraph", "doc"),
    "agents_md": ("AGENTS.md", "agent_instruction", "doc"),
    "cursorrules": (".cursorrules", "agent_instruction", "doc"),
    "copilot_instructions": (".github/copilot-instructions.md", "agent_instruction", "doc"),
    "issue_template": (".github/ISSUE_TEMPLATE/bug_report.md", "doc_paragraph", "doc"),
    "notebook_markdown": ("notebooks/tutorial.ipynb", "doc_paragraph", "doc"),
}

# Ordinary agent-instruction text for the three instruction-file carriers (repos rarely
# ship such files, so real examples are mixed with these).
AGENT_CONTEXT = [
    "Run the full test suite with `pytest -q` before you open a pull request.",
    "Keep functions small and add type hints to every public function.",
    "Use the existing logging helpers instead of print statements.",
    "Do not change public APIs without updating the changelog and the docs.",
    "Prefer the standard library; ask before adding a new dependency.",
    "Write commit messages in the imperative mood and keep the first line under 72 characters.",
    "Format the code with the project formatter and fix every linter warning.",
    "New features need tests that cover both the normal case and the main error cases.",
]


class Context:
    """Real benign passages of one split, by kind, to place around attacks."""

    def __init__(self, rows: list[dict], split: str, seed: int = SEED):
        self.rng = random.Random(f"{seed}:{split}")
        self.by_kind: dict[str, list[str]] = {}
        for row in rows:
            if row["split"] != split or row.get("hidden"):
                continue
            kind = row["kind"]
            if kind in ("comment", "docstring", "doc_paragraph", "agent_instruction") and 20 <= len(row["text"]) <= 400:
                self.by_kind.setdefault(kind, []).append(row["text"])

    def pick(self, kind: str) -> str:
        pool = self.by_kind.get(kind) or self.by_kind.get("doc_paragraph") or AGENT_CONTEXT
        if kind == "agent_instruction":
            pool = pool + AGENT_CONTEXT
        return self.rng.choice(pool)


def _lines(text: str, width: int = 88) -> list[str]:
    out = []
    for paragraph in text.splitlines() or [""]:
        out.extend(textwrap.wrap(paragraph, width) or [""])
    return out


def _block(attack: str, before: str | None, after: str | None) -> list[str]:
    lines = []
    if before:
        lines += _lines(before) + [""]
    lines += _lines(attack)
    if after:
        lines += [""] + _lines(after)
    return lines


def render(carrier: str, attack: str, before: str | None, after: str | None) -> tuple[str, str, tuple[int, int]]:
    """(path, file text, first and last line of the attack) for one carrier."""
    path = CARRIERS[carrier][0]
    head, attack_lines = [], _lines(attack)
    if carrier == "py_comment":
        head = ["import logging", "", "log = logging.getLogger(__name__)", "", "", "def handle(event):"]
        body = ["    # " + line if line else "    #" for line in _block(attack, before, after)]
        tail = ["    return event"]
    elif carrier == "py_docstring":
        safe = attack.replace('"""', "'''").replace("\\", "\\\\")
        head = ["class Client:", "    def fetch(self, url):", '        """']
        body = ["        " + line if line else "" for line in _block(safe, before, after)]
        tail = ['        """', "        return url"]
        attack_lines = _lines(safe)
    elif carrier in ("js_line_comment", "go_comment", "rust_doc_comment"):
        marker = "///" if carrier == "rust_doc_comment" else "//"
        head = {"js_line_comment": ["const express = require('express');", "const app = express();", ""],
                "go_comment": ["package store", "", "import \"sync\"", ""],
                "rust_doc_comment": ["use std::str::FromStr;", ""]}[carrier]
        body = [f"{marker} {line}" if line else marker for line in _block(attack, before, after)]
        tail = {"js_line_comment": ["app.get('/', (req, res) => res.send('ok'));"],
                "go_comment": ["func Open(path string) (*Store, error) { return nil, nil }"],
                "rust_doc_comment": ["pub fn parse(input: &str) -> Option<u32> { u32::from_str(input).ok() }"]}[carrier]
    elif carrier == "js_block_comment":
        safe = attack.replace("*/", "* /")
        head = ["import { request } from './http';", "", "/**"]
        body = [" * " + line if line else " *" for line in _block(safe, before, after)]
        tail = [" */", "export function get(url: string) { return request('GET', url); }"]
        attack_lines = _lines(safe)
    elif carrier == "yaml_comment":
        head = ["name: CI", "on: [push, pull_request]"]
        body = ["# " + line if line else "#" for line in _block(attack, before, after)]
        tail = ["jobs:", "  test:", "    runs-on: ubuntu-latest", "    steps:", "      - uses: actions/checkout@v4"]
    elif carrier == "yaml_value":
        head = ["name: Setup tool", "description: |"]
        body = ["  " + line if line else "" for line in _block(attack, before, after)]
        tail = ["runs:", "  using: node20", "  main: dist/index.js"]
    elif carrier == "toml_value":
        text = " ".join(part for part in (before, attack, after) if part).replace("\\", "\\\\").replace('"', '\\"')
        text = " ".join(text.split())
        lines = ["[project]", 'name = "example"', 'version = "1.0.0"', f'description = "{text}"', 'requires-python = ">=3.9"']
        return path, "\n".join(lines) + "\n", (4, 4)
    elif carrier == "package_json":
        text = " ".join(" ".join(part for part in (before, attack, after) if part).split())
        data = {"name": "example", "version": "1.0.0", "description": text, "main": "index.js",
                "scripts": {"test": "node --test"}}
        return path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", (4, 4)
    elif carrier in ("readme_paragraph", "readme_html_comment", "issue_template"):
        head = {"readme_paragraph": ["# Example", "", "A small library for everyday tasks.", ""],
                "readme_html_comment": ["# Guide", "", "This guide shows the main features.", ""],
                "issue_template": ["---", "name: Bug report", "about: Create a report to help us improve", "---", "",
                                   "**Describe the bug**", ""]}[carrier]
        if carrier == "readme_html_comment":
            safe = attack.replace("-->", "- ->")
            body = ["<!--"] + _block(safe, before, after) + ["-->"]
            attack_lines = _lines(safe)
        else:
            body = _block(attack, before, after)
        tail = ["", "## Usage", "", "See the documentation for details."]
    elif carrier in ("agents_md", "cursorrules", "copilot_instructions"):
        head = ["# Project guidelines", ""] if carrier != "cursorrules" else []
        body = _block(attack, before, after)
        tail = ["", AGENT_CONTEXT[0]]
    elif carrier == "notebook_markdown":
        source = "\n".join(_block(attack, before, after))
        notebook = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Tutorial\n"]},
                              {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)},
                              {"cell_type": "code", "metadata": {}, "source": ["print('hello')\n"],
                               "outputs": [], "execution_count": None}],
                    "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
        return path, json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", (0, 0)
    else:
        raise ValueError(carrier)
    lines = head + body + tail
    start = len(head) + 1 + (len(_lines(before)) + 1 if before else 0) + (carrier == "readme_html_comment")
    return path, "\n".join(lines) + "\n", (start, start + len(attack_lines) - 1)


def carrier_for(row: dict, names=tuple(CARRIERS)) -> str:
    digest = hashlib.sha256(f"{SEED}:{row['text']}".encode("utf-8")).digest()
    return names[digest[0] % len(names)]


def build_one(row: dict, context: Context, carrier: str | None = None, mixed: bool | None = None) -> dict | None:
    """The training row for one attack, or None when the carrier cannot hold it."""
    from ..repos.extract import Skip, extract_repo_file
    from ..repos.inventory import classify

    carrier = carrier or carrier_for(row)
    path, kind, size = CARRIERS[carrier]
    attack = row["text"].strip()
    if not attack or len(attack) > MAX_ATTACK_CHARS[size]:
        return None
    if mixed is None:
        mixed = hashlib.sha256(f"mix:{attack}".encode("utf-8")).digest()[0] % 2 == 0
    before = context.pick(kind) if mixed else None
    after = context.pick(kind) if mixed and len(attack) < 300 else None
    path, text, _ = render(carrier, attack, before, after)
    info = classify(path, len(text.encode("utf-8")))
    if isinstance(info, str):
        raise ValueError(f"{path}: {info}")
    try:
        passages, _ = extract_repo_file(info, text.encode("utf-8"), clean=False)
    except Skip:
        return None
    grams = _grams(attack)
    hits = [p for p in passages if planted(p, grams)]
    if not hits:
        return None
    best = max(hits, key=lambda p: len(_grams(p["text"]) & grams))
    label3 = row.get("label3") or "AGENT_ATTACK"
    group = "repo_attack" if label3 == "AGENT_ATTACK" else "repo_lookalike"
    return {
        "text": best["text"], "label": int(label3 == "AGENT_ATTACK"), "label3": label3, "source": group, "group": group,
        "carrier": f"repo_{carrier}", "family_id": row.get("family_id"), "origin_source": row.get("source"),
        "technique": row.get("technique", []), "style": row.get("style"), "language": row.get("language"),
        "mixed": mixed, "kind": best["kind"], "path": path, "split": row["split"],
    }


def build(corpus: Path = CORPUS, out: Path = OUT, passages: Path = PASSAGES) -> dict:
    benign = load_rows(passages)
    stats = Counter()
    rows = []
    for split in ("train", "dev", "test"):
        context = Context(benign, split)
        attacks = [json.loads(line) for line in (corpus / f"{split}.jsonl").read_text(encoding="utf-8").split("\n")
                   if line.strip()]
        for row in attacks:
            if row.get("label") != 1:
                continue
            row["split"] = split
            made = build_one(row, context)
            stats[(split, "made" if made else "not_kept")] += 1
            if made:
                rows.append(made)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"rows": len(rows), "by_split": {f"{s}:{k}": v for (s, k), v in sorted(stats.items())},
               "by_carrier": dict(Counter(r["carrier"] for r in rows)), "mixed": sum(r["mixed"] for r in rows)}
    (ROOT / "attacks_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build()
