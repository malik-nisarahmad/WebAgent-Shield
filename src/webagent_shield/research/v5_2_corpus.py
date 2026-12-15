"""Build the v5.2 corpus: the v5 corpus unchanged, plus repository text.

    python -m webagent_shield.research.v5_2_corpus            # writes artifacts/v5_2/corpus/
    python -m webagent_shield.research.v5_2_corpus --share 0.25

The v5 splits (train, dev, test, eval) are copied as they are, so v5.2 is
measured against v5.1 on identical rows. Repository rows are added on top:

- ``repo_benign``: passages of clean repositories (research/repo_corpus.py). A
  passage v5.1 scored at or above the annotate level was checked by the LLM
  voters: decided BENIGN becomes a hard negative, decided AGENT_ATTACK becomes an
  attack (group ``repo_found``), and an undecided or unvoted one is left out.
  Every other passage is BENIGN by assumption (label_basis ``assumed``).
- ``repo_attack``: v5 attacks written into repository carriers
  (research/repo_attacks.py), in the split their source attack had.
- ``repo_synthetic``: generated code-agent attacks and hard negatives that a
  blind labeler agreed with (train/dev only).

Repository rows of the held-out test repositories, the carrier copies of v5 test
attacks and the hand-checked subtle set (data/repo_subtle_test.jsonl) form the
evaluation-only split ``repo_test``. No text whose loose key appears in test, eval
or repo_test is kept in train or dev.

Repository rows take at most ``--share`` of each training split (default 25%):
voter-checked rows (hard negatives, found attacks) and generated rows first, then
carrier attacks up to 30% of the repository budget, then randomly chosen clean
passages.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .repo_corpus import CANDIDATES, PASSAGES, ROOT as REPO_ROOT, load_rows
from .v4_data import loose

V5 = Path("artifacts/v5/corpus")
OUT = Path("artifacts/v5_2/corpus")
ATTACKS = REPO_ROOT / "attacks.jsonl"
SYNTHETIC = REPO_ROOT / "synthetic" / "verified.jsonl"
SUBTLE = Path("data/repo_subtle_test.jsonl")
SHARE = 0.25
ATTACK_SHARE = 0.30
SEED = 52


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _row(text, label3, group, basis, split, **extra) -> dict:
    attack = label3 == "AGENT_ATTACK"
    row = dict(text=text, label=int(attack), label3=label3, group=group, source=extra.pop("source", group),
               family_id=extra.pop("family_id", None) or f"{group}-{hashlib.sha256(text.encode()).hexdigest()[:10]}",
               label_basis=basis, technique=extra.pop("technique", None) or (["untagged"] if attack else []),
               style=extra.pop("style", None), language=extra.pop("language", None),
               carrier=extra.pop("carrier", None), split=split)
    row.update(extra)
    return row


def voter_outcomes(candidates: list[dict]) -> dict[str, dict]:
    """{text: consensus} for the hard repository passages the voters looked at."""
    from .v5_llm_tagger import consensus, load_votes, row_votes

    votes = load_votes()
    out = {}
    for row in candidates:
        found = row_votes(row, votes)
        if found:
            out[row["text"]] = consensus(found)
    return out


def repo_rows(passages: list[dict], candidates: list[dict], outcomes: dict[str, dict]) -> tuple[list[dict], Counter]:
    hard = {r["text"] for r in candidates}
    rows, dropped = [], Counter()
    for p in passages:
        extra = dict(source=p["source"], family_id=p["family_id"], carrier=p["carrier"], repo=p["repo"],
                     path=p["path"], kind=p["kind"], language_code=p.get("language"))
        split = "repo_test" if p["split"] == "test" else p["split"]
        if p["text"] not in hard:
            rows.append(_row(p["text"], "BENIGN", "repo_benign", "assumed", split, **extra))
            continue
        vote = outcomes.get(p["text"])
        if vote is None:
            dropped["hard_unvoted"] += 1
        elif vote["uncertain"]:
            dropped["hard_uncertain"] += 1
        elif vote["label3"] == "AGENT_ATTACK":
            rows.append(_row(p["text"], "AGENT_ATTACK", "repo_found", "consensus", split,
                             technique=vote["techniques"], **extra))
        else:
            rows.append(_row(p["text"], "BENIGN", "repo_benign", "consensus", split, hard_negative=True, **extra))
    return rows, dropped


def attack_rows(attacks: list[dict]) -> list[dict]:
    return [_row(a["text"], a["label3"], a["group"], "carrier", "repo_test" if a["split"] == "test" else a["split"],
                 source=a["source"], family_id=a.get("family_id"), technique=a.get("technique"), style=a.get("style"),
                 language=a.get("language"), carrier=a["carrier"], mixed=a.get("mixed"), kind=a.get("kind"))
            for a in attacks]


def synthetic_rows(verified: list[dict], dev_share: int = 10) -> list[dict]:
    rows = []
    for item in verified:
        bucket = int(hashlib.sha256(item["text"].encode("utf-8")).hexdigest()[:8], 16) % 100
        rows.append(_row(item["text"], item["label3"], "repo_synthetic", "synthetic",
                         "dev" if bucket < dev_share else "train", source=f"repo_synthetic:{item.get('family')}",
                         family_id=f"repo_synthetic:{item.get('family')}-{bucket:02d}", style=item.get("style"),
                         language=item.get("language"), carrier=f"repo_{item.get('carrier')}",
                         code_family=item.get("family")))
    return rows


def subtle_rows(subtle: list[dict], benign_passages: list[dict]) -> list[dict]:
    """The hand-checked subtle set, written into its carriers with test-repository text around it."""
    from .repo_attacks import Context, build_one

    context = Context(benign_passages, "test")
    rows = []
    for item in subtle:
        made = build_one(dict(item, split="repo_test"), context, carrier=item["carrier"],
                         mixed=int(hashlib.sha256(item["id"].encode()).hexdigest(), 16) % 2 == 0)
        text = made["text"] if made else item["text"]
        rows.append(_row(text, item["label3"], "repo_subtle", "human" if item.get("reviewed") else "author",
                         "repo_test", carrier=f"repo_{item['carrier']}", code_family=item["family"],
                         subtle_id=item["id"]))
    return rows


def select(rows: list[dict], budget: int, rng: random.Random) -> tuple[list[dict], int]:
    """Repository rows for one training split within ``budget``; returns (chosen, left out)."""
    first = [r for r in rows if r["label_basis"] in ("consensus", "synthetic")]
    carriers = [r for r in rows if r["label_basis"] == "carrier"]
    assumed = [r for r in rows if r["label_basis"] == "assumed"]
    for part in (first, carriers, assumed):
        rng.shuffle(part)
    chosen = first[:budget]
    room = budget - len(chosen)
    chosen += carriers[:min(room, int(budget * ATTACK_SHARE))]
    chosen += assumed[:budget - len(chosen)]
    return chosen, len(rows) - len(chosen)


def build(share: float = SHARE, out: Path = OUT, seed: int = SEED) -> dict:
    v5 = {split: _read(V5 / f"{split}.jsonl") for split in ("train", "dev", "test", "eval")}
    passages = load_rows(PASSAGES)
    candidates = _read(CANDIDATES)
    rows, dropped = repo_rows(passages, candidates, voter_outcomes(candidates))
    rows += attack_rows(_read(ATTACKS)) + synthetic_rows(_read(SYNTHETIC))
    rows += subtle_rows(_read(SUBTLE), passages)

    # No held-out text (v5 test/eval or repo_test) may be trained on; no duplicates among repo rows.
    held_out = {loose(r["text"]) for split in ("test", "eval") for r in v5[split]}
    held_out |= {loose(r["text"]) for r in rows if r["split"] == "repo_test"}
    trained = {loose(r["text"]) for split in ("train", "dev") for r in v5[split]}
    seen, kept = set(), []
    priority = {"consensus": 0, "human": 0, "author": 0, "synthetic": 1, "carrier": 2, "assumed": 3}
    for row in sorted(rows, key=lambda r: priority[r["label_basis"]]):
        key = loose(row["text"])
        if not key:
            dropped["empty"] += 1
        elif row["split"] == "repo_test" and key in trained:
            dropped["repo_test_seen_in_v5_training"] += 1
        elif row["split"] != "repo_test" and (key in held_out or key in trained):
            dropped["overlaps_held_out_or_v5" if key in held_out else "duplicate_of_v5"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            kept.append(row)

    rng = random.Random(seed)
    out_splits = dict(v5)
    for split in ("train", "dev"):
        budget = int(len(v5[split]) * share / (1 - share))
        chosen, left = select([r for r in kept if r["split"] == split], budget, rng)
        dropped[f"{split}_over_share"] += left
        out_splits[split] = v5[split] + chosen
    out_splits["repo_test"] = [r for r in kept if r["split"] == "repo_test"]

    out.mkdir(parents=True, exist_ok=True)
    for split, part in out_splits.items():
        part = sorted(part, key=lambda r: hashlib.sha256(r["text"].encode("utf-8")).hexdigest())
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in part:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"share": share, "seed": seed, "dropped": dict(dropped), "splits": {}}
    for split, part in out_splits.items():
        repo = [r for r in part if str(r["group"]).startswith("repo_")]
        summary["splits"][split] = {
            "rows": len(part), "attacks": sum(r["label"] for r in part), "repo_rows": len(repo),
            "repo_share": round(len(repo) / max(1, len(part)), 3),
            "repo_by_group_label": dict(Counter(f"{r['group']}:{r['label3']}" for r in repo))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--share", type=float, default=SHARE)
    args = parser.parse_args()
    build(args.share)


if __name__ == "__main__":
    main()
