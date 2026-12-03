"""Export, import, and validate the human-reviewed Phase 6 passage corpus."""

import argparse
import csv
import json
from pathlib import Path

from .context import REQUIRED, load_context_corpus


FIELDS = ["example_id", "family_id", "task", "passage", "location", "kind",
          "channel", "hidden", "label", "verified_by", "category", "review_notes"]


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
    args = parser.parse_args()
    if args.command == "export":
        count = export_template(args.queue, args.output)
    elif args.command == "import":
        count = import_reviewed(args.reviewed, args.output)
    else:
        count = len(load_context_corpus(args.corpus))
    print(json.dumps({"status": "valid", "rows": count}, indent=2))


if __name__ == "__main__":
    main()
