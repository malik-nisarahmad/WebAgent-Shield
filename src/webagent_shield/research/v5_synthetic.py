"""Check generated examples for thin techniques before they join the v5 corpus.

    python -m webagent_shield.research.v5_synthetic prepare    # blind-label chunks
    # a separate labeler fills blind/chunk<N>.out.json (no access to the intended labels)
    python -m webagent_shield.research.v5_synthetic finalize   # keep rows both agree on

A generated row is kept only if
- it is not a near-duplicate of another generated row or of any real row, and
- a blind labeler, given the normal labeling rules and not the intended label,
  gives the same binary label (AGENT_ATTACK or not).

Kept rows go to ``verified.jsonl``; v5_corpus puts them in train/dev only, so
every test stays on real data.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .v4_data import loose
from .v5_llm_tagger import LABELS, load_taxonomy, parse_answer, system_prompt, user_prompt

ROOT = Path("artifacts/v5/synthetic")
GEN, BLIND, VERIFIED = ROOT / "gen", ROOT / "blind", ROOT / "verified.jsonl"
CHUNK = 200
SEED = 5


def load_generated(gen=GEN):
    rows, bad = [], Counter()
    for path in sorted(Path(gen).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                bad["unparsable"] += 1
                continue
            if not str(item.get("text", "")).strip() or item.get("label3") not in LABELS:
                bad["invalid"] += 1
                continue
            item["generator_file"] = path.stem
            rows.append(item)
    return rows, bad


def real_keys():
    """Loose keys of every real row the corpus uses, so generated copies of real data are dropped."""
    from .v5_corpus import load_v4, load_v5
    v5_rows, _ = load_v5()
    return {loose(r["text"]) for r in load_v4() + v5_rows}


def unique(rows, known=frozenset()):
    seen, kept, dropped = set(known), [], 0
    for row in rows:
        key = loose(row["text"])
        if not key or key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept, dropped


def prepare(gen=GEN, blind=BLIND, known=None):
    rows, bad = load_generated(gen)
    rows, dupes = unique(rows, real_keys() if known is None else known)
    # Generated files list attacks first; shuffled so the position never hints at the label.
    random.Random(SEED).shuffle(rows)
    blind.mkdir(parents=True, exist_ok=True)
    (blind / "rules.md").write_text(system_prompt(load_taxonomy()), encoding="utf-8")
    (blind / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                      encoding="utf-8")
    chunks = 0
    for start in range(0, len(rows), CHUNK):
        part = rows[start:start + CHUNK]
        (blind / f"chunk{chunks}.txt").write_text(user_prompt([r["text"] for r in part]), encoding="utf-8")
        chunks += 1
    return dict(rows=len(rows), duplicates_dropped=dupes, chunks=chunks, **bad)


def finalize(blind=BLIND, out=VERIFIED):
    rows = [json.loads(l) for l in (blind / "rows.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    names = set(load_taxonomy()["techniques"])
    kept, stats = [], Counter()
    per_technique = Counter()
    for c, start in enumerate(range(0, len(rows), CHUNK)):
        part = rows[start:start + CHUNK]
        path = blind / f"chunk{c}.out.json"
        answers = parse_answer(path.read_text(encoding="utf-8"), len(part), names) if path.exists() else {}
        for i, row in enumerate(part):
            if i not in (answers or {}):
                stats["unlabeled"] += 1
                continue
            intended = row["label3"] == "AGENT_ATTACK"
            if (answers[i]["label3"] == "AGENT_ATTACK") != intended:
                stats["disagreed"] += 1
                continue
            stats["kept"] += 1
            per_technique[(row["generator_file"], row["label3"])] += 1
            kept.append(dict(row, blind_label3=answers[i]["label3"]))
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    return dict(stats, per_file={f"{f}:{l}": n for (f, l), n in sorted(per_technique.items())})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "finalize"))
    args = parser.parse_args()
    print(json.dumps(prepare() if args.command == "prepare" else finalize(), indent=2))


if __name__ == "__main__":
    main()
