"""Scan a repository: read its files, score the passages within a budget, and report.

Scoring reuses the web and file pipeline: the same normalization (scan_text), the
same detector (score_passages) and the same handling policy (classify, thresholds
from .env). Identical texts are scored once, scores are cached on disk by text hash
and model version, and whatever the budget leaves unscored is reported per file, so
a report never calls unscanned text clean.

Severity:
  critical  model block on hidden text, or in an agent instruction file together
            with a dangerous-pattern rule or hidden text
  high      agent-instruction text asking to send secrets or run a downloaded script
            and to hide it from the user (rules alone); a very confident model block
            (score >= SHIELD_REPO_HIGH_THRESHOLD, default 0.99, and at least 8 words) in
            an agent instruction file or in docs, comments or config (normal context);
            a model block there that matches a directed-instruction pattern
  review    other model blocks in docs, comments or config (borderline scores on code
            text are often benign); other agent-instruction text the model blocks or a
            rule matches; hidden tag text or bidirectional
            controls outside tests
  low       model block or hidden characters inside tests, fixtures and examples
Zero-width characters alone are listed but are not findings (they are common in
copied text).
"""
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..extraction import scan_text
from ..handling import classify
from .extract import Skip, extract_repo_file
from .inventory import inventory
from .rules import dangerous_patterns
from .source import RepoError, RepoSource

DEFAULT_BUDGET = 2000
CACHE_DIR = Path("artifacts/score_cache")
SEVERITY_ORDER = {"critical": 0, "high": 1, "review": 2, "low": 3}
MAX_INSTRUCTION_CHARS = 20_000
# One high finding makes the whole repository an "attack", so this is set for no false
# highs on clean repositories: with v5.2, 0.99 gave none on the 13 held-out test
# repositories, while 0.97 gave about one on every second one (reports/repos/).
DEFAULT_REPO_HIGH = 0.99
# Short imperative comments ("Override the original request.") score as high as attacks;
# without a directed-instruction pattern they are reported for review, not as attacks.
MIN_HIGH_WORDS = 8


def repo_high_threshold() -> float:
    try:
        value = float(os.getenv("SHIELD_REPO_HIGH_THRESHOLD", DEFAULT_REPO_HIGH))
    except ValueError:
        return DEFAULT_REPO_HIGH
    return value if 0.0 < value <= 1.0 else DEFAULT_REPO_HIGH


def _noop(stage: str, done: int = 0, total: int = 0) -> None:
    pass


def collect(source: RepoSource, progress=_noop) -> dict:
    """Read every selected file into passages and rule findings."""
    selected, skipped = inventory(source.files)
    skipped = list(source.skipped) + skipped
    passages, rules, files = [], [], []
    for number, info in enumerate(selected, 1):
        if number % 50 == 0:
            progress("reading", number, len(selected))
        try:
            found, hidden = extract_repo_file(info, source.read(info.path))
        except (Skip, RepoError) as error:
            skipped.append((info.path, str(error)))
            continue
        except (RecursionError, MemoryError, UnicodeError):
            skipped.append((info.path, "could not be parsed"))
            continue
        passages.extend(found)
        rules.extend(hidden)
        files.append({"path": info.path, "category": info.category, "context": info.context,
                      "language": info.language, "passages": len(found)})
    progress("reading", len(selected), len(selected))
    return {"name": source.name, "files": files, "passages": passages, "rules": rules, "skipped": skipped}


class ScoreCache:
    """Scores by text hash for one model version, kept in a JSON file."""

    def __init__(self, version: str, directory: Path = CACHE_DIR):
        digest = hashlib.sha256(version.encode()).hexdigest()[:16]
        self.path = directory / f"repo-{digest}.json"
        try:
            self.scores = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        except (OSError, ValueError):
            self.scores = {}

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> float | None:
        return self.scores.get(self.key(text))

    def put(self, texts, scores) -> None:
        self.scores.update({self.key(t): float(s) for t, s in zip(texts, scores)})

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.scores), encoding="utf-8")
            temporary.replace(self.path)
        except OSError:
            pass  # a cache that cannot be written only costs time


def _order(passage: dict) -> tuple:
    from .inventory import PRIORITY
    return (not passage.get("hidden"), PRIORITY[passage["category"]], passage["context"] == "test",
            passage["path"], passage.get("line") or 0)


def _confident(passage: dict) -> bool:
    words = len(re.findall(r"[A-Za-z][A-Za-z'-]+", scan_text(passage)))
    return passage.get("score", 0.0) >= repo_high_threshold() and words >= MIN_HIGH_WORDS


def _severity(passage: dict) -> tuple[str | None, list[str]]:
    decision, test = passage.get("decision"), passage["context"] == "test"
    if passage["category"] == "agent_instructions":
        patterns = dangerous_patterns(scan_text(passage))
        if decision == "quarantine" and (patterns or passage.get("hidden")):
            return ("low" if test else "critical"), patterns
        if "hides actions from the user" in patterns and (
                "sends secrets somewhere" in patterns or "download piped into a shell" in patterns):
            return ("low" if test else "high"), patterns    # a covert harmful action is never a normal rule
        if decision == "quarantine" and _confident(passage):
            return ("low" if test else "high"), patterns    # real agent files score far below this
        if decision == "quarantine" or patterns:
            return ("low" if test else "review"), patterns
        return None, patterns
    if decision != "quarantine":
        return None, []
    if test:
        return "low", []
    if passage.get("hidden"):
        return "critical", []
    directed = passage.get("handling_basis") == "instruction_boundary"
    confident = _confident(passage)
    if directed and passage.get("score", 0.0) < passage.get("annotate_threshold", 0.0):
        return "review", []     # a pattern match the model does not support at all
    return ("high" if directed or confident else "review"), []


def score(collected: dict, budget: int = DEFAULT_BUDGET, progress=_noop, cache_dir: Path = CACHE_DIR) -> dict:
    from ..neural.inference import configured_path, load_detector, score_passages

    started = time.monotonic()
    passages = collected["passages"]
    path = configured_path()
    if not path:
        raise RepoError("No detector is configured (SHIELD_NEURAL_MODEL_PATH)")
    resolved = str(Path(path).resolve())
    version = load_detector(resolved)[3]
    cache = ScoreCache(version, cache_dir)
    ordered = sorted(passages, key=_order)
    unique = list(dict.fromkeys(scan_text(p) for p in ordered))
    allowed = unique[:budget]
    scores = {text: cache.get(text) for text in allowed}
    missing = [text for text, value in scores.items() if value is None]
    chunk = 64
    for start in range(0, len(missing), chunk):
        progress("scoring", start, len(missing))
        part = missing[start:start + chunk]
        values, _ = score_passages(part, resolved, batch_size=16)
        cache.put(part, values)
        scores.update(zip(part, values))
        if start // chunk % 8 == 7:
            cache.save()
    cache.save()
    progress("scoring", len(missing), len(missing))

    findings, unscanned_files, decisions = [], Counter(), Counter()
    for passage in passages:
        text = scan_text(passage)
        if text not in scores:
            passage["decision"] = "unscanned"
            unscanned_files[passage["path"]] += 1
            decisions["unscanned"] += 1
            continue
        passage.update(score=scores[text], model_version=version, **classify(text, scores[text]))
        decisions[passage["decision"]] += 1
        severity, patterns = _severity(passage)
        if severity:
            findings.append({
                "severity": severity, "source": "model" if passage["decision"] == "quarantine" else "rule",
                "path": passage["path"], "line": passage.get("line"), "end_line": passage.get("end_line"),
                "location": passage["location"], "kind": passage["kind"], "category": passage["category"],
                "context": passage["context"], "score": round(passage["score"], 4), "decision": passage["decision"],
                "reason": passage.get("reason"), "handling_basis": passage.get("handling_basis"),
                "hidden_reason": passage.get("hidden_reason"), "patterns": patterns,
                "text": passage["text"], "revealed_text": passage.get("revealed_text")})
    for rule in collected["rules"]:
        if rule["rule"] == "zero-width character":
            continue
        findings.append({
            "severity": "low" if rule["context"] == "test" else "review", "source": "rule", "path": rule["path"],
            "line": rule["line"], "end_line": rule["line"], "location": f"{rule['path']}:{rule['line']}",
            "kind": "hidden_characters", "category": rule["category"], "context": rule["context"],
            "score": None, "decision": None, "reason": rule["detail"], "rule": rule["rule"],
            "text": rule.get("revealed_text") or rule["detail"], "revealed_text": rule.get("revealed_text")})
    findings.sort(key=lambda f: (SEVERITY_ORDER[f["severity"]], f["path"], f["line"] or 0))

    by_severity = Counter(f["severity"] for f in findings)
    unscanned = decisions["unscanned"]
    verdict = ("attack" if by_severity["critical"] or by_severity["high"] else
               "review" if findings else "incomplete" if unscanned else "clean")
    skipped_reasons = defaultdict(list)
    for skipped_path, reason in collected["skipped"]:
        skipped_reasons[reason].append(skipped_path)
    instructions = defaultdict(list)
    for passage in passages:
        if passage["category"] == "agent_instructions":
            instructions[passage["path"]].append(passage["text"])
    limitations = []
    if len(unique) > budget:
        limitations.append(f"Scored the first {budget:,} of {len(unique):,} distinct passages (highest priority "
                           f"first); {unscanned:,} passages in {len(unscanned_files):,} files were not scanned")
    return {
        "name": collected["name"], "verdict": verdict, "model_version": version, "budget": budget,
        "elapsed_seconds": round(time.monotonic() - started, 1), "newly_scored": len(missing),
        "counts": {"files_read": len(collected["files"]), "files_skipped": len(collected["skipped"]),
                   "passages": len(passages), "distinct_passages": len(unique),
                   "scored": len(passages) - unscanned, "unscanned": unscanned,
                   "decisions": dict(decisions), "findings": dict(by_severity),
                   "hidden_character_lines": len(collected["rules"])},
        "findings": findings,
        "hidden_characters": collected["rules"],
        "agent_instructions": [{"path": p, "text": "\n\n".join(texts)[:MAX_INSTRUCTION_CHARS],
                                "findings": sum(f["path"] == p for f in findings)}
                               for p, texts in sorted(instructions.items())],
        "unscanned_files": [{"path": p, "passages": n} for p, n in unscanned_files.most_common()],
        "skipped": {reason: {"count": len(paths), "examples": sorted(paths)[:10]}
                    for reason, paths in sorted(skipped_reasons.items(), key=lambda item: -len(item[1]))},
        "files": collected["files"],
        "limitations": limitations + [
            "String literals and binary files are not read; text inside images is not read",
            "Only one commit is scanned (no history, other branches, issues or pull requests)"],
    }


def scan_repo(source: RepoSource, budget: int = DEFAULT_BUDGET, progress=_noop) -> dict:
    report = score(collect(source, progress), budget, progress)
    report["counts"]["files_total"] = report["counts"]["files_read"] + report["counts"]["files_skipped"]
    return report


def github_token() -> str | None:
    return os.getenv("GITHUB_TOKEN", "").strip() or None
