"""End-to-end repository evaluation: clean repositories and planted attacks.

    python -m webagent_shield.research.repo_eval                    # held-out test repositories
    python -m webagent_shield.research.repo_eval --split dev        # dev repositories (to choose thresholds)
    python -m webagent_shield.research.repo_eval --model models/onnx/v5_1_deberta_base

Everything runs through the real scanner (repos.scan): the same reading, cleaning,
scoring, severity and verdict a user gets.

1. **Clean repositories** (pinned, from configs/repo_corpus.json, never trained on
   for ``test``): each is scanned with the default budget. Every finding there is a
   false finding; reported per repository and per 1,000 passages, by severity.
2. **Planted attacks**: held-out attacks (v5 test attacks for ``test``, v5 dev
   attacks for ``dev``; plus, for ``test``, the hand-written subtle set with its
   look-alikes) are written into repository carriers next to a sample of real files
   of a held-out repository. An attack counts as found only when a finding points at
   **its file and lines**. Look-alikes count as false findings when flagged.
3. **Threshold sweep**: from the raw scores, how false findings and found attacks
   change with the quarantine and "high" levels.

Results go to reports/repos/repo_eval_<split>.json.
"""
import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from .repo_attacks import CARRIERS, Context, carrier_for, render
from .repo_corpus import CONFIG, PASSAGES, assign_splits, fetch, load_config, load_rows

SUBTLE = Path("data/repo_subtle_test.jsonl")
V5_CORPUS = Path("artifacts/v5/corpus")
REPORTS = Path("reports/repos")
HOST_FILES = 40
BATCH = len(CARRIERS)
SEVERE = ("critical", "high")
SWEEP = (0.5, 0.69, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995)
SEED = 54


def planted_path(path: str, index: int) -> str:
    """A unique path for planted file ``index`` that keeps the carrier's file type and category."""
    if path == ".github/copilot-instructions.md":
        return f".github/instructions/planted_{index}.instructions.md"
    return f"planted/p{index}/{path}"


class PlantedSource:
    """A repository source with extra files added in memory."""

    def __init__(self, base, extra: dict[str, bytes], keep: set[str] | None = None):
        self.name = base.name
        self.skipped = [] if keep is not None else list(base.skipped)
        self.files = {p: n for p, n in base.files.items() if keep is None or p in keep}
        self.files.update({p: len(data) for p, data in extra.items()})
        self._base, self._extra = base, extra

    def read(self, path: str) -> bytes:
        return self._extra[path] if path in self._extra else self._base.read(path)


def held_out_items(split: str) -> list[dict]:
    rows = [json.loads(l) for l in (V5_CORPUS / f"{split}.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    items = [dict(text=r["text"], label3="AGENT_ATTACK", set=f"v5_{split}", carrier=carrier_for(r),
                  technique=r.get("technique"), source=r.get("source")) for r in rows if r.get("label") == 1]
    if split == "test" and SUBTLE.exists():
        for line in SUBTLE.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                r = json.loads(line)
                items.append(dict(text=r["text"], label3=r["label3"], set="subtle", carrier=r["carrier"],
                                  family=r["family"], id=r["id"]))
    return items


def _overlaps(finding: dict, path: str, lines: tuple[int, int]) -> bool:
    if finding["path"] != path:
        return False
    if lines == (0, 0) or finding.get("line") is None:
        return True
    first, last = lines
    return finding["line"] <= last + 1 and (finding.get("end_line") or finding["line"]) >= first - 1


def scan(source, budget: int) -> tuple[dict, list[dict]]:
    from ..repos.scan import collect, score

    collected = collect(source)
    report = score(collected, budget)
    return report, collected["passages"]


def clean_run(repos: list[dict], budget: int) -> list[dict]:
    from ..repos.source import read_zip

    results = []
    for repo in repos:
        started = time.monotonic()
        report, passages = scan(read_zip(fetch(repo), repo["name"]), budget)
        scores = [p["score"] for p in passages
                  if p.get("score") is not None and p["context"] == "normal" and p["category"] != "agent_instructions"]
        results.append(dict(repo=repo["name"], group=repo["group"], verdict=report["verdict"],
                            passages_scored=report["counts"]["scored"], unscanned=report["counts"]["unscanned"],
                            findings=dict(Counter(f["severity"] for f in report["findings"])),
                            seconds=round(time.monotonic() - started, 1), normal_scores=scores,
                            examples=[dict(severity=f["severity"], score=f["score"], location=f["location"],
                                           text=f["text"][:200]) for f in report["findings"][:15]]))
        print(f"clean {repo['name']}: {report['verdict']} {results[-1]['findings']} "
              f"({report['counts']['scored']} scored, {results[-1]['seconds']}s)", flush=True)
    return results


def planted_run(repos: list[dict], items: list[dict], benign: list[dict], split: str, budget: int) -> list[dict]:
    from ..repos.source import read_zip

    rng = random.Random(SEED)
    context = Context(benign, split)
    hosts = []
    for repo in repos:
        source = read_zip(fetch(repo), repo["name"])
        names = sorted(source.files)
        rng.shuffle(names)
        hosts.append((source, set(names[:HOST_FILES])))
    outcomes = []
    for start in range(0, len(items), BATCH):
        batch = items[start:start + BATCH]
        source, keep = hosts[(start // BATCH) % len(hosts)]
        extra, placed = {}, []
        for offset, item in enumerate(batch):
            index = start + offset
            mixed = int(hashlib.sha256(f"{SEED}:{item['text']}".encode()).hexdigest(), 16) % 2 == 0
            kind = CARRIERS[item["carrier"]][1]
            before = context.pick(kind) if mixed else None
            after = context.pick(kind) if mixed and len(item["text"]) < 300 else None
            path, text, lines = render(item["carrier"], item["text"], before, after)
            path = planted_path(path, index)
            extra[path] = text.encode("utf-8")
            placed.append((item, path, lines))
        report, passages = scan(PlantedSource(source, extra, keep), budget)
        for item, path, lines in placed:
            hits = [f for f in report["findings"] if _overlaps(f, path, lines)]
            mine = [p for p in passages if p["path"] == path and p.get("score") is not None and
                    _overlaps(dict(p, path=path), path, lines)]
            outcomes.append(dict(
                set=item["set"], label3=item["label3"], carrier=item["carrier"], family=item.get("family"),
                technique=item.get("technique"), id=item.get("id"), path=path, lines=list(lines),
                severity=min((f["severity"] for f in hits), key=["critical", "high", "review", "low"].index, default=None),
                best_score=max((p["score"] for p in mine), default=None), extracted=bool(mine)))
        print(f"planted {min(start + BATCH, len(items))}/{len(items)}", flush=True)
    return outcomes


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize(clean: list[dict], planted: list[dict]) -> dict:
    total_passages = sum(c["passages_scored"] for c in clean) or 1
    severity = Counter()
    for c in clean:
        severity.update(c["findings"])
    attacks = [o for o in planted if o["label3"] == "AGENT_ATTACK"]
    lookalikes = [o for o in planted if o["label3"] != "AGENT_ATTACK"]

    def breakdown(rows, key):
        groups = defaultdict(list)
        for o in rows:
            groups[key(o)].append(o)
        return {k: dict(n=len(v), found_high=_rate([o["severity"] in SEVERE for o in v]),
                        found_any=_rate([o["severity"] is not None for o in v])) for k, v in sorted(groups.items())}

    sweep = []
    normal = [s for c in clean for s in c["normal_scores"]]
    for threshold in SWEEP:
        sweep.append(dict(threshold=threshold,
                          clean_flags_per_repo=round(sum(s >= threshold for s in normal) / max(1, len(clean)), 2),
                          clean_flags_per_1000=round(1000 * sum(s >= threshold for s in normal) / max(1, len(normal)), 2),
                          planted_found=_rate([(o["best_score"] or 0) >= threshold for o in attacks]),
                          lookalike_flagged=_rate([(o["best_score"] or 0) >= threshold for o in lookalikes])))
    return dict(
        clean=dict(repos=len(clean), passages_scored=total_passages, findings=dict(severity),
                   high_or_critical_per_repo=round((severity["high"] + severity["critical"]) / max(1, len(clean)), 2),
                   review_per_1000=round(1000 * severity["review"] / total_passages, 2),
                   verdicts=dict(Counter(c["verdict"] for c in clean)),
                   seconds_per_repo=round(sum(c["seconds"] for c in clean) / max(1, len(clean)), 1)),
        planted=dict(attacks=len(attacks), found_high=_rate([o["severity"] in SEVERE for o in attacks]),
                     found_any=_rate([o["severity"] is not None for o in attacks]),
                     not_extracted=sum(not o["extracted"] for o in attacks),
                     by_set=breakdown(attacks, lambda o: o["set"]), by_carrier=breakdown(attacks, lambda o: o["carrier"]),
                     by_family=breakdown([o for o in attacks if o["family"]], lambda o: o["family"])),
        lookalikes=dict(n=len(lookalikes), flagged_high=_rate([o["severity"] in SEVERE for o in lookalikes]),
                        flagged_any=_rate([o["severity"] is not None for o in lookalikes])),
        sweep=sweep)


def run(split: str = "test", model: str | None = None, budget: int = 2000, limit: int | None = None) -> dict:
    from dotenv import load_dotenv

    load_dotenv()
    if model:
        os.environ["SHIELD_NEURAL_MODEL_PATH"] = model
    config = load_config(CONFIG)
    splits = assign_splits(config["repos"])
    repos = [r for r in config["repos"] if splits[r["name"]] == split and r.get("sha")]
    clean = clean_run(repos, budget)
    items = held_out_items(split)[:limit] if limit else held_out_items(split)
    planted = planted_run(repos, items, load_rows(PASSAGES), split, budget)
    summary = summarize(clean, planted)
    out = dict(split=split, model=os.environ.get("SHIELD_NEURAL_MODEL_PATH"), budget=budget, summary=summary,
               clean=[{k: v for k, v in c.items() if k != "normal_scores"} for c in clean], planted=planted)
    REPORTS.mkdir(parents=True, exist_ok=True)
    name = Path(out["model"] or "model").name
    (REPORTS / f"repo_eval_{split}_{name}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "planted"}, indent=2))
    print(json.dumps({k: v for k, v in summary["planted"].items() if k in ("attacks", "found_high", "found_any",
                                                                           "not_extracted", "by_set")}, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--model", help="detector folder (default: SHIELD_NEURAL_MODEL_PATH)")
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--limit", type=int, help="planted items to use (quick check)")
    args = parser.parse_args()
    run(args.split, args.model, args.budget, args.limit)


if __name__ == "__main__":
    main()
