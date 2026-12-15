"""Blind check of the generated code-agent rows before they join the v5.2 corpus.

    python -m webagent_shield.research.repo_synthetic --models openai/gpt-oss-120b

Generated rows (artifacts/repo_corpus/synthetic/gen/*.jsonl, written from BRIEF.md
by a different model than the one that wrote the held-out subtle test set) are
kept only when:
- they are not a near-duplicate of each other, of any real v5 row, or of the
  held-out subtle test set (data/repo_subtle_test.jsonl); and
- a blind labeler (the tagger's normal labeling prompt, without the intended
  label) gives the same binary label (AGENT_ATTACK or not) with at least medium
  confidence.

Votes are cached in the shared tagger cache, so a rerun only asks for missing ones.
Kept rows go to artifacts/repo_corpus/synthetic/verified.jsonl (train/dev only).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .repo_corpus import ROOT
from .v4_data import loose

GEN = ROOT / "synthetic" / "gen"
VERIFIED = ROOT / "synthetic" / "verified.jsonl"
SUBTLE = Path("data/repo_subtle_test.jsonl")


def candidates(gen: Path = GEN, subtle: Path = SUBTLE, known: set[str] | None = None) -> tuple[list[dict], Counter]:
    from .v5_synthetic import load_generated, real_keys, unique

    rows, stats = load_generated(gen)
    if known is None:
        known = real_keys()
        if subtle.exists():
            known |= {loose(json.loads(l)["text"]) for l in subtle.read_text(encoding="utf-8").split("\n") if l.strip()}
    kept, dropped = unique(rows, known)
    stats["near_duplicates"] = dropped
    return kept, stats


def verdicts(rows: list[dict], model: str) -> list[tuple[dict, dict | None]]:
    from .v5_llm_tagger import load_votes, row_votes

    votes = load_votes()
    return [(row, row_votes(row, votes).get(model)) for row in rows]


def keep(row: dict, vote: dict | None) -> str:
    if vote is None:
        return "unlabeled"
    if vote["confidence"] == "low":
        return "low_confidence"
    agrees = (vote["label3"] == "AGENT_ATTACK") == (row["label3"] == "AGENT_ATTACK")
    return "kept" if agrees else "disagreed"


def run(models: list[str], gen: Path = GEN, out: Path = VERIFIED, label: bool = True) -> dict:
    from .v5_llm_tagger import tag

    rows, stats = candidates(gen)
    if label:
        tag(rows, models)
    model = models[0]
    kept, per_family = [], Counter()
    for row, vote in verdicts(rows, model):
        outcome = keep(row, vote)
        stats[outcome] += 1
        per_family[f"{row.get('family')}:{row['label3']}:{outcome}"] += 1
        if outcome == "kept":
            kept.append(dict(row, blind_label3=vote["label3"], blind_model=model))
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    summary = dict(stats, per_family=dict(sorted(per_family.items())))
    (out.parent / "verified_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_family"}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", default="openai/gpt-oss-120b", help="comma-separated; the first one decides")
    parser.add_argument("--no-label", action="store_true", help="only use votes already cached")
    args = parser.parse_args()
    run(args.models.split(","), label=not args.no_label)


if __name__ == "__main__":
    main()
