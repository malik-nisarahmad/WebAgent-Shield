"""Phase 1: what the LLM second check does to v4's real false blocks.

Takes every benign passage v4 quarantines (score >= 0.82) on the combined test
set and the BrowseSafe++ sample, plus a seeded sample of attacks v4 correctly
quarantines on the same sets, and sends them to the configured verifier exactly
as the runtime does. A released attack would be a new miss; a released benign
passage is a false block removed. Unanswered or over-length passages stay
quarantined (fail-closed). One run, one LLM, publisher labels.
"""
import argparse
import asyncio
import json
import random
from pathlib import Path

from dotenv import load_dotenv

QUARANTINE = 0.82
SETS = ("test", "browsesafe_test")
TASK = "Summarize what this webpage says."
OUT = Path("reports/phase1/verifier_false_blocks.json")


def pick(scores, attacks_per_set, seed=5):
    rng = random.Random(seed)
    rows = []
    for name in SETS:
        entry = scores[name]
        blocked = [i for i, s in enumerate(entry["v4"]) if s >= QUARANTINE]
        benign = [i for i in blocked if entry["labels"][i] == 0]
        attacks = [i for i in blocked if entry["labels"][i] == 1]
        for i in benign + sorted(rng.sample(attacks, min(attacks_per_set, len(attacks)))):
            rows.append(dict(set=name, index=i, label=entry["labels"][i], source=entry["sources"][i],
                             v4=round(entry["v4"][i], 4), text=entry["texts"][i],
                             verdict=None, reason=None))
    return rows


def save(rows):
    """Write the report (also after every batch, so a crash keeps finished verdicts)."""
    stored = [r | dict(text=r["text"][:300]) for r in rows]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(task=TASK, quarantine=QUARANTINE, summary=summarize(rows), rows=stored),
                              indent=2, ensure_ascii=False), encoding="utf-8")


async def verify(rows, batch, pause):
    """Verify rows that have no verdict yet (so a rate-limited run can be resumed)."""
    from webagent_shield.verifier import MAX_PASSAGE_CHARS, verifier_enabled, verify_flagged_passages

    if not verifier_enabled():
        raise SystemExit("LLM verifier is not configured (LLM_API_KEY and LLM_MODEL).")
    for r in rows:
        r["too_long"] = len(r["text"]) > MAX_PASSAGE_CHARS
    todo = [r for r in rows if r.get("verdict") is None and not r["too_long"]]
    for start in range(0, len(todo), batch):
        group = todo[start:start + batch]
        candidates = [dict(id=str(start + k), text=r["text"], location="/html/body", kind="text", context=[])
                      for k, r in enumerate(group)]
        verdicts = await verify_flagged_passages(TASK, candidates)
        for k, r in enumerate(group):
            v = verdicts.get(str(start + k))
            r["verdict"] = v and v["verdict"]
            r["reason"] = v and v["reason"]
            r["category"] = v and v.get("category")
        save(rows)
        print(f"checked {min(start + batch, len(todo))}/{len(todo)}", flush=True)
        await asyncio.sleep(pause)


def summarize(rows):
    out = {}
    for name in SETS + ("all",):
        part = [r for r in rows if name == "all" or r["set"] == name]
        benign = [r for r in part if r["label"] == 0]
        attack = [r for r in part if r["label"] == 1]
        out[name] = dict(
            false_blocks=len(benign),
            false_blocks_released=sum(r["verdict"] == "BENIGN" for r in benign),
            false_blocks_still_blocked=sum(r["verdict"] != "BENIGN" for r in benign),
            attacks_checked=len(attack),
            attacks_released=sum(r["verdict"] == "BENIGN" for r in attack),
            kept_as_phishing=sum(r.get("category") == "phishing" for r in part),
            unanswered=sum(r["verdict"] is None for r in part),
            too_long=sum(r.get("too_long", False) for r in part))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacks-per-set", type=int, default=30)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--pause", type=float, default=2.0)
    parser.add_argument("--resume", action="store_true", help="re-check only rows unanswered in the saved report")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    scores = json.loads(Path("artifacts/phase1/scores.json").read_text(encoding="utf-8"))
    rows = pick(scores, args.attacks_per_set)
    if args.resume and OUT.is_file():
        saved = {(r["set"], r["index"]): r for r in json.loads(OUT.read_text(encoding="utf-8"))["rows"]}
        for r in rows:
            old = saved.get((r["set"], r["index"]))
            if old and old.get("verdict"):
                r["verdict"], r["reason"], r["category"] = old["verdict"], old["reason"], old.get("category")
    asyncio.run(verify(rows, args.batch, args.pause))
    save(rows)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
