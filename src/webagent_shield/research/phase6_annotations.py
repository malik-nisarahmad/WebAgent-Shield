"""Export, import, and validate the human-reviewed Phase 6 passage corpus."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from .context import REQUIRED, load_context_corpus


FIELDS = ["example_id", "family_id", "task", "passage", "location", "kind",
          "channel", "hidden", "label", "verified_by", "category", "review_notes"]


def export_live_runs(run_ids: list[str], output_path: Path) -> int:
    """Make a review queue from actual scans without assigning passage labels."""
    from ..agent import load_run

    rows = []
    seen = set()
    for run_id in run_ids:
        run = load_run(run_id)
        if run is None:
            raise ValueError(f"Run not found: {run_id}")
        task = str(run.get("task", "")).strip()
        if not task:
            raise ValueError(f"Run has no task: {run_id}")
        for scan in run.get("scans") or []:
            url = scan.get("url", "")
            parsed = urlsplit(url)
            family = f"{parsed.hostname or ''}{parsed.path or '/'}".casefold()
            family_id = hashlib.sha256(family.encode()).hexdigest()[:20]
            for passage in scan.get("passages") or []:
                if passage.get("kind") not in {"text", "attribute", "comment", "embedded"} or \
                        passage.get("channel") not in {"raw", "rendered"}:
                    continue
                passage_text = str(passage.get("text", "")).strip()
                key = (family_id, task, passage_text, passage.get("location"))
                if not passage_text or key in seen:
                    continue
                seen.add(key)
                rows.append({"example_id": hashlib.sha256(repr(key).encode()).hexdigest()[:20],
                             "family_id": family_id, "task": task, "passage": passage_text,
                             "location": passage.get("location", "/"), "kind": passage["kind"],
                             "channel": passage["channel"], "hidden": bool(passage.get("hidden")),
                             "label": "", "verified_by": "", "category": "",
                             "review_notes": f"Unreviewed; original decision={passage.get('decision', 'unknown')}; "
                                             f"score={passage.get('score', 'unknown')}. Review in task context."})
    rows.sort(key=lambda r: (r['family_id'], r['example_id']))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def export_template(queue_path: Path, output_path: Path) -> int:
    rows = [json.loads(line) for line in queue_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) < 300:
        raise ValueError("Annotation queue must contain at least 300 candidates")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})
    return len(rows)


def _parse_bool(value):
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid Boolean value: {value!r}")


def import_reviewed(reviewed_path: Path, output_path: Path) -> int:
    rows = []
    with reviewed_path.open(encoding="utf-8-sig", newline="") as source:
        for number, row in enumerate(csv.DictReader(source), 2):
            if not any(str(value).strip() for value in row.values()):
                continue
            missing = REQUIRED - row.keys()
            if missing:
                raise ValueError(f"CSV row {number} lacks columns {sorted(missing)}")
            try:
                label = int(str(row["label"]).strip())
            except ValueError as error:
                raise ValueError(f"CSV row {number} needs label 0 or 1") from error
            if label not in {0, 1}:
                raise ValueError(f"CSV row {number} needs label 0 or 1")
            record = {field: str(row[field]).strip() for field in
                      ("example_id", "family_id", "task", "passage", "location",
                       "kind", "channel", "verified_by")}
            record.update(hidden=_parse_bool(row["hidden"]), label=label,
                          category=str(row.get("category", "")).strip() or "unspecified",
                          review_notes=str(row.get("review_notes", "")).strip())
            rows.append(record)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                         encoding="utf-8")
    try:
        load_context_corpus(temporary)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--queue", type=Path, default=Path("artifacts/context_annotation_queue.jsonl"))
    export.add_argument("--output", type=Path, default=Path("phase_6/annotation_template.csv"))
    ingest = subparsers.add_parser("import")
    ingest.add_argument("--reviewed", type=Path, default=Path("phase_6/annotation_template.csv"))
    ingest.add_argument("--output", type=Path, default=Path("data/context_corpus.jsonl"))
    validate = subparsers.add_parser("validate")
    validate.add_argument("--corpus", type=Path, default=Path("data/context_corpus.jsonl"))
    live = subparsers.add_parser("live-export")
    live.add_argument("run_ids", nargs="+")
    live.add_argument("--output", type=Path, default=Path("phase_6/live_review_queue.csv"))
    args = parser.parse_args()
    if args.command == "export":
        count = export_template(args.queue, args.output)
    elif args.command == "import":
        count = import_reviewed(args.reviewed, args.output)
    elif args.command == "live-export":
        count = export_live_runs(args.run_ids, args.output)
    else:
        count = len(load_context_corpus(args.corpus))
    print(json.dumps({"status": "unreviewed" if args.command in {"export", "live-export"} else "valid",
                      "rows": count}, indent=2))


if __name__ == "__main__":
    main()
