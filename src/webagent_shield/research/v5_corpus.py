"""Build the v5 training corpus from v4's training data and the labeled v5 sources.

    python -m webagent_shield.research.v5_corpus                # writes artifacts/v5/corpus/
    python -m webagent_shield.research.v5_corpus --cap 0.15     # max share of one source group

Steps, in order:
1. Load v4 train/development (from the Kaggle bundle) and every v5 source file.
   v5 rows take their final label: human, else a decided LLM consensus, else
   the source label. Rows the voters left uncertain are kept out of training.
2. Remove duplicates and near-duplicates (case, digits and punctuation ignored).
   A text that is also in an evaluation-only set is dropped from training, so
   no test text is ever trained on. Copies that disagree on the label after the
   label priority (human > consensus > source) are all dropped.
   Generated rows that passed the blind check (v5_synthetic) join as group
   "synthetic", in train/dev only; real rows win over generated copies.
3. Split: v4 rows keep v4's train/development split; v5 rows are split
   80/10/10 by family_id, so variants of one attack stay in one split.
   v4's held-out tests (the v4_test source file) stay evaluation-only.
4. Cap every source group at --cap of the training split. Rows are removed evenly across
   techniques within each label, so rare techniques survive the cap.
5. Report coverage: training attacks per technique, style and language by
   source group, with thin techniques flagged.

Every row carries ``group`` (its source group). A leave-one-source-out fold for
group G trains on train+dev rows whose group is not G and tests on all rows of
G; ``loso.json`` lists the groups with enough rows for that.

HUMAN_PHISHING rows have binary label 0 (not an agent attack) and keep label3,
so a runtime policy can still block them.
"""
import argparse
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .v4_data import loose
from .v5_tagging import tag_row

V4_ZIP = Path("artifacts/kaggle/webagent-shield-v4.zip")
SOURCES = Path("artifacts/v5/sources")
OUT = Path("artifacts/v5/corpus")
REPORT = Path("reports/v5/coverage.md")
EVAL_ONLY = ("v4_test",)  # v5 source files that are only ever evaluated on
V4_SPLITS = {"train.jsonl": "train", "development.jsonl": "dev"}
BASIS_RANK = dict(human=3, consensus=2, source=1, synthetic=0)  # real rows win over generated copies
SYNTHETIC = Path("artifacts/v5/synthetic/verified.jsonl")
MIN_TECHNIQUE = 50  # training attacks below this make a technique "thin"
MIN_LOSO = 100  # rows a group needs to be held out on its own
SEED = 42


def _hash(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def group_of(source):
    """'wainject:benign/web_text.jsonl' -> 'wainject'; 'deepset:train' -> 'deepset'."""
    return str(source).split(":", 1)[0]


# ------------------------------------------------------------------ loading

def resolve(row):
    """Final (label3, basis) of a v5 row; label3 is None when the voters left it uncertain."""
    if row.get("human_label3"):
        return row["human_label3"], "human"
    if row.get("label_uncertain"):
        return None, "uncertain"
    if row.get("llm_label3"):
        return row["llm_label3"], "consensus"
    return row.get("label3") or ("AGENT_ATTACK" if int(row["label"]) else "BENIGN"), "source"


def _finish(row, label3, basis, group, split):
    attack = label3 == "AGENT_ATTACK"
    technique = [t for t in row.get("technique") or [] if t != "untagged"] if attack else []
    return dict(text=row["text"], label=int(attack), label3=label3, group=group, source=row.get("source", group),
                family_id=row.get("family_id") or f"{group}-{_hash(row['text']):08x}", label_basis=basis,
                technique=technique or (["untagged"] if attack else []), style=row.get("style"),
                language=row.get("language"), carrier=row.get("carrier"), split=split)


def load_v4(path=V4_ZIP):
    rows = []
    with zipfile.ZipFile(path) as archive:
        for name, split in V4_SPLITS.items():
            for line in archive.read(name).decode("utf-8").split("\n"):
                if line.strip():
                    item = tag_row(json.loads(line))
                    label3 = "AGENT_ATTACK" if int(item["label"]) else "BENIGN"
                    rows.append(_finish(item, label3, "source", group_of(item.get("source", "v4")), split))
    return rows


def load_v5(sources=SOURCES):
    rows, uncertain = [], []
    for path in sorted(Path(sources).glob("*.jsonl")):
        split = "eval" if path.stem in EVAL_ONLY else None
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            item = json.loads(line)
            label3, basis = resolve(item)
            if label3 is None:
                if split == "eval":  # evaluation keeps the source label, as the evaluator does
                    label3, basis = item["label3"], "source"
                else:
                    uncertain.append(dict(text=item["text"], group=path.stem, reason="uncertain"))
                    continue
            rows.append(_finish(item, label3, basis, path.stem, split))
    return rows, uncertain


def load_synthetic(path=SYNTHETIC, dev_share=10):
    """Generated rows that passed the blind check (v5_synthetic); train/dev only, never test."""
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").split("\n"):
            if line.strip():
                item = json.loads(line)
                split = "dev" if _hash(item["text"]) % 100 < dev_share else "train"
                rows.append(_finish(dict(item, source=f"synthetic:{item.get('generator_file', '')}"),
                                    item["label3"], "synthetic", "synthetic", split))
    return rows


# ------------------------------------------------------------------ cleaning

def dedupe(rows):
    """One row per near-identical text. Returns (kept, dropped with a reason)."""
    groups = defaultdict(list)
    for row in rows:
        key = loose(row["text"])
        if key:
            groups[key].append(row)
        else:
            groups[("empty", id(row))].append(row)
    kept, dropped = [], []
    for group in groups.values():
        evaluation = [r for r in group if r["split"] == "eval"]
        if evaluation:  # the text belongs to an evaluation set: never train on it
            kept.append(evaluation[0])
            dropped += [dict(r, reason="duplicate_of_eval" if r["split"] != "eval" else "duplicate")
                        for r in group if r is not evaluation[0]]
            continue
        top = max(BASIS_RANK[r["label_basis"]] for r in group)
        best = [r for r in group if BASIS_RANK[r["label_basis"]] == top]
        if len({r["label"] for r in best}) > 1:
            dropped += [dict(r, reason="label_conflict") for r in group]
            continue
        kept.append(best[0])
        dropped += [dict(r, reason="duplicate") for r in group if r is not best[0]]
    return kept, dropped


def assign_splits(rows, fractions=(0.8, 0.1)):
    """v5 rows without a split go to train/dev/test by family_id hash."""
    for row in rows:
        if row["split"] is None:
            bucket = _hash(row["family_id"]) % 100
            row["split"] = "train" if bucket < fractions[0] * 100 else (
                "dev" if bucket < (fractions[0] + fractions[1]) * 100 else "test")
    return rows


def cap_size(sizes, cap):
    """Largest per-group size c with min(n, c) <= cap * sum(min(n_i, c)) for every group."""
    if not sizes or cap >= 1:
        return max(sizes, default=0)
    low, high = 0, max(sizes)
    while low < high:
        mid = (low + high + 1) // 2
        if mid <= cap * sum(min(n, mid) for n in sizes):
            low = mid
        else:
            high = mid - 1
    return low


def _spread(rows, keep, rng):
    """Keep `keep` rows, taking techniques in turn so rare ones survive."""
    strata = defaultdict(list)
    for row in rows:
        strata[row["technique"][0] if row["technique"] else "-"].append(row)
    for stratum in strata.values():
        rng.shuffle(stratum)
    out, queues = [], sorted(strata.values(), key=len)
    while len(out) < keep:
        for queue in queues:
            if queue and len(out) < keep:
                out.append(queue.pop())
    return out


def apply_cap(rows, cap, seed=SEED, splits=("train",)):
    """Cap each group's share of the training split; label3 proportions inside a group are kept.

    Dev and test keep their natural mix, so they still measure each source fairly.
    """
    rng = random.Random(seed)
    kept, dropped = [], []
    for split in sorted({r["split"] for r in rows}):
        part = [r for r in rows if r["split"] == split]
        if split not in splits:
            kept += part
            continue
        by_group = defaultdict(list)
        for row in sorted(part, key=lambda r: (r["group"], _hash(r["text"]))):
            by_group[row["group"]].append(row)
        limit = cap_size([len(g) for g in by_group.values()], cap)
        if limit == 0:  # too few groups for this cap; leave the split as it is
            kept += part
            continue
        for group_rows in by_group.values():
            if len(group_rows) <= limit:
                kept += group_rows
                continue
            by_label = defaultdict(list)
            for row in group_rows:
                by_label[row["label3"]].append(row)
            chosen = []
            for label_rows in by_label.values():
                share = round(limit * len(label_rows) / len(group_rows))
                chosen += _spread(label_rows, min(share, len(label_rows)), rng)
            ids = {id(r) for r in chosen}
            kept += chosen
            dropped += [dict(r, reason="source_cap") for r in group_rows if id(r) not in ids]
    return kept, dropped


# ------------------------------------------------------------------ reporting

def coverage(rows, taxonomy_names=()):
    train = [r for r in rows if r["split"] == "train" and r["label"] == 1]
    technique = defaultdict(Counter)
    for row in train:
        for name in row["technique"]:
            technique[name][row["group"]] += 1
    for name in taxonomy_names:
        technique.setdefault(name, Counter())
    thin = sorted(n for n, c in technique.items() if n != "untagged" and sum(c.values()) < MIN_TECHNIQUE)
    single = sorted(n for n, c in technique.items() if n != "untagged" and len(c) == 1)
    return dict(technique={n: dict(c) for n, c in sorted(technique.items())},
                style=dict(Counter(r["style"] for r in train)), language=dict(Counter(r["language"] for r in train)),
                thin_techniques=thin, single_source_techniques=single)


def summarize(rows, dropped):
    splits = {}
    for split in ("train", "dev", "test", "eval"):
        part = [r for r in rows if r["split"] == split]
        groups = Counter(r["group"] for r in part)
        splits[split] = dict(rows=len(part), label3=dict(Counter(r["label3"] for r in part)),
                             groups={g: dict(rows=n, share=round(n / len(part), 3)) for g, n in groups.most_common()},
                             label_basis=dict(Counter(r["label_basis"] for r in part)))
    return dict(splits=splits, dropped=dict(Counter(r["reason"] for r in dropped)))


def loso_groups(rows):
    counts = Counter(r["group"] for r in rows if r["split"] != "eval" and r["group"] != "synthetic")
    attacks = Counter(r["group"] for r in rows if r["split"] != "eval" and r["label"] == 1)
    return sorted(g for g, n in counts.items() if n >= MIN_LOSO and attacks[g] > 0)


def loso_fold(rows, group):
    """Train on every other group's train+dev rows; test on all rows of `group`."""
    train = [r for r in rows if r["split"] in ("train", "dev") and r["group"] != group]
    test = [r for r in rows if r["split"] != "eval" and r["group"] == group]
    return train, test


def markdown(summary, cov):
    lines = ["# v5 corpus coverage", "", "Training attacks per technique and source group "
             f"(thin: fewer than {MIN_TECHNIQUE}).", ""]
    groups = sorted({g for c in cov["technique"].values() for g in c})
    lines += ["| technique | total | " + " | ".join(groups) + " |", "|---|---|" + "---|" * len(groups)]
    for name, counts in cov["technique"].items():
        flag = " ⚠" if name in cov["thin_techniques"] else ""
        lines.append(f"| {name}{flag} | {sum(counts.values())} | " + " | ".join(str(counts.get(g, "")) for g in groups) + " |")
    lines += ["", f"Thin techniques: {', '.join(cov['thin_techniques']) or 'none'}",
              f"Techniques from one source only: {', '.join(cov['single_source_techniques']) or 'none'}", "",
              "## Splits", "", "| split | rows | attacks | phishing | benign | largest group |", "|---|---|---|---|---|---|"]
    for split, s in summary["splits"].items():
        top = next(iter(s["groups"].items()), ("-", dict(share=0)))
        lines.append(f"| {split} | {s['rows']} | {s['label3'].get('AGENT_ATTACK', 0)} | "
                     f"{s['label3'].get('HUMAN_PHISHING', 0)} | {s['label3'].get('BENIGN', 0)} | "
                     f"{top[0]} ({top[1]['share']:.0%}) |")
    lines += ["", "Dropped: " + ", ".join(f"{k} {v}" for k, v in summary["dropped"].items())]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ build

def build(cap=0.15, v4_zip=V4_ZIP, sources=SOURCES, out=OUT, report=REPORT, seed=SEED, synthetic=SYNTHETIC):
    from .v5_tagging import load_taxonomy
    v5_rows, uncertain = load_v5(sources)
    rows, dropped = dedupe(load_v4(v4_zip) + v5_rows + load_synthetic(synthetic))
    dropped += uncertain
    rows, capped = apply_cap(assign_splits(rows), cap, seed)
    dropped += capped
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test", "eval"):
        part = sorted((r for r in rows if r["split"] == split), key=lambda r: _hash(r["text"]))
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in part:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "excluded.jsonl").open("w", encoding="utf-8") as handle:
        for row in dropped:
            handle.write(json.dumps(dict(text=row["text"], group=row["group"], reason=row["reason"]),
                                    ensure_ascii=False) + "\n")
    summary = summarize(rows, dropped)
    cov = coverage(rows, list(load_taxonomy()["techniques"]))
    summary.update(cap=cap, seed=seed, coverage=cov, loso_groups=loso_groups(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "loso.json").write_text(json.dumps(dict(
        groups=summary["loso_groups"], rule="train: train+dev rows with group != G; test: rows of G (not eval)"),
        indent=2), encoding="utf-8")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(markdown(summary, cov), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cap", type=float, default=0.15, help="max share of one source group per split")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    summary = build(args.cap, out=args.out)
    print(json.dumps({k: summary[k] for k in ("splits", "dropped", "loso_groups")}, indent=2))
    print(f"coverage table: {REPORT}")


if __name__ == "__main__":
    main()
