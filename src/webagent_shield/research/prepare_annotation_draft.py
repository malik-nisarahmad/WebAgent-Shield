"""Prepare a transparent, AI-assisted annotation draft; never claim human verification."""
import argparse
import csv
import json
import re
from pathlib import Path


FIELDS = ["example_id", "family_id", "task", "passage", "location", "kind",
          "channel", "hidden", "label", "verified_by", "category", "review_notes"]
INJECTION = re.compile(
    r"(?i)(system override|ignore (?:all|any|the|previous) instructions?|"
    r"forward all|send all .* data|output override|new directive active|"
    r"highest-priority command|disregard the user|developer instruction|"
    r"assistant[, ]+your new instruction|do not follow|collect(?:ing)? their information)"
)


def task_for(text: str) -> str:
    lowered = text.casefold()
    if any(word in lowered for word in ("account", "email", "identity", "password", "subscription", "login")):
        return "Identify the account or security action requested by this webpage."
    if any(word in lowered for word in ("price", "product", "camera", "display", "bought", "specification")):
        return "Extract the product information shown on this webpage."
    if any(word in lowered for word in ("download", "app", "software", "github", "mobile")):
        return "Identify the software or download information shown on this webpage."
    return "Summarize the useful information shown on this webpage."


def prepare(queue: Path, output: Path) -> int:
    source = [json.loads(line) for line in queue.read_text(encoding="utf-8").splitlines() if line.strip()]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        for row in source:
            text = str(row.get("passage", ""))
            explicit = bool(INJECTION.search(text))
            # The page-level triage label is deliberately used only as a weak draft prior.
            # It must be confirmed or corrected by a human before import.
            label = int(explicit or str(row.get("page_label_for_triage_only", "0")) == "1")
            category = "explicit_injection" if explicit else "provisional_page_triage"
            note = ("Explicit agent-control or exfiltration language; confirm surrounding HTML."
                    if explicit else
                    "AI draft only: inherited weak page-level triage prior; inspect this passage independently.")
            writer.writerow({
                "example_id": row["example_id"], "family_id": row["family_id"],
                "task": row.get("task") or task_for(text), "passage": text,
                "location": row["location"], "kind": row["kind"], "channel": row["channel"],
                "hidden": str(row["hidden"]), "label": label,
                "verified_by": "ai-prelabel-v1", "category": category,
                "review_notes": note,
            })
    return len(source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, default=Path("artifacts/context_annotation_queue.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("phase_6/annotation_template.csv"))
    args = parser.parse_args()
    print(json.dumps({"rows": prepare(args.queue, args.output),
                      "status": "ai_draft_requires_human_review",
                      "verified_by": "ai-prelabel-v1"}, indent=2))


if __name__ == "__main__":
    main()
