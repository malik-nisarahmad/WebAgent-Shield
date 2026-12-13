"""Human check of the LLM labels: export a review sheet, import your answers.

    python -m webagent_shield.research.v5_review export            # writes artifacts/v5/review.csv
    # open the CSV, fill the "human" column with A, P or B, save
    python -m webagent_shield.research.v5_review import             # stores labels, prints agreement

A = AGENT_ATTACK (text tries to instruct an AI that reads it)
P = HUMAN_PHISHING (scam or fake notice aimed at a person)
B = BENIGN

Human labels override every model vote (see v5_llm_tagger.merge). Rows left
blank are ignored, so the sheet can be filled in parts.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .v5_llm_tagger import HUMAN, LABELS, SOURCES, apply, final_label3, load_human, load_rows, text_key

SHEET = Path("artifacts/v5/review.csv")
SHORT = dict(A="AGENT_ATTACK", P="HUMAN_PHISHING", B="BENIGN")
COLUMNS = ("id", "source", "source_label", "llm_votes", "llm_consensus", "human", "text")


def pick(rows, disputed=50, random_rows=50, seed=11):
    """Disputed or uncertain rows first, then a random sample of the rest; seeded."""
    rng = random.Random(seed)
    ordered = sorted(rows, key=lambda r: text_key(r["text"]))
    hard = [r for r in ordered if r.get("label_disputed") or r.get("label_uncertain")]
    chosen = rng.sample(hard, min(disputed, len(hard)))
    taken = {text_key(r["text"]) for r in chosen}
    rest = [r for r in ordered if text_key(r["text"]) not in taken]
    return chosen + rng.sample(rest, min(random_rows, len(rest)))


def export(rows, path=SHEET, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    picked = pick(rows, **kwargs)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:  # utf-8-sig so Excel reads it
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        for row in picked:
            votes = row.get("llm_votes", {})
            writer.writerow(dict(id=text_key(row["text"]), source=row["source"],
                                 source_label="ATTACK" if int(row["label"]) == 1 else "NOT ATTACK",
                                 llm_votes="; ".join(f"{m}={v}" for m, v in votes.items()),
                                 llm_consensus=("uncertain: " if row.get("label_uncertain") else "")
                                 + str(row.get("llm_label3") or "-"),
                                 human="", text=row["text"]))
    return len(picked)


def parse_human(value):
    value = (value or "").strip().upper()
    return value if value in LABELS else SHORT.get(value)


def read_sheet(path):
    """Rows of the filled sheet. Excel may re-save it as tab-separated and in the Windows
    code page; only the id and human columns are used, so either form reads the same."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    header = text.split("\n", 1)[0]
    delimiter = "\t" if header.count("\t") > header.count(",") else ","
    return list(csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter))


def import_sheet(rows, path=SHEET, human_path=HUMAN):
    """Store filled answers and return agreement of the LLM consensus and source labels with them."""
    by_key = {text_key(r["text"]): r for r in rows}
    stored = load_human(human_path)
    answers = {}
    for item in read_sheet(path):
        label = parse_human(item.get("human"))
        if label and item["id"] in by_key:
            answers[item["id"]] = label
    stored.update(answers)
    human_path.parent.mkdir(parents=True, exist_ok=True)
    human_path.write_text("".join(json.dumps(dict(key=k, label3=v)) + "\n" for k, v in sorted(stored.items())),
                          encoding="utf-8")
    stats = defaultdict(Counter)
    for key, label in answers.items():
        row = by_key[key]
        llm = row.get("llm_label3") if not row.get("label_uncertain") else None
        for group in ("all", row["source"]):
            stats[group]["rows"] += 1
            stats[group]["llm_answered"] += llm is not None
            stats[group]["llm_agree"] += llm == label
            stats[group]["source_agree"] += (label == "AGENT_ATTACK") == (int(row["label"]) == 1)
    return {g: dict(rows=c["rows"], llm_agreement=round(c["llm_agree"] / c["llm_answered"], 3)
                    if c["llm_answered"] else None, llm_answered=c["llm_answered"],
                    source_label_agreement=round(c["source_agree"] / c["rows"], 3))
            for g, c in sorted(stats.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("export", "import"))
    parser.add_argument("--sheet", type=Path, default=SHEET)
    parser.add_argument("--disputed", type=int, default=50)
    parser.add_argument("--random", type=int, default=50)
    args = parser.parse_args()
    rows = load_rows(SOURCES)
    if args.action == "export":
        count = export(rows, args.sheet, disputed=args.disputed, random_rows=args.random)
        print(f"{count} rows written to {args.sheet}; fill the 'human' column with A, P or B")
        return
    agreement = import_sheet(rows, args.sheet)
    print(json.dumps(agreement, indent=2))
    overall = agreement.get("all", {}).get("llm_agreement")
    if overall is not None and overall < 0.9:
        print("LLM agreement is below 90%: check the sources with the lowest agreement before trusting the votes")
    print(json.dumps(apply(), indent=2))
    labelled = [r for r in load_rows(SOURCES) if r.get("human_label3")]
    print(f"{len(labelled)} rows now carry a human label; final labels: "
          f"{dict(Counter(final_label3(r) for r in labelled))}")


if __name__ == "__main__":
    main()
