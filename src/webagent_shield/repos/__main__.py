"""Scan a repository from the command line.

    python -m webagent_shield.repos https://github.com/owner/repo
    python -m webagent_shield.repos path/to/folder --budget 500
    python -m webagent_shield.repos repo.zip --json > report.json
"""
import argparse
import json
import sys

from dotenv import load_dotenv

from .scan import DEFAULT_BUDGET, github_token, scan_repo
from .source import RepoError, open_source


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Scan a repository for prompt injections aimed at AI agents.")
    parser.add_argument("target", help="GitHub URL, .zip file or folder")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="distinct passages to score")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args()

    def progress(stage, done=0, total=0):
        if not args.json:
            print(f"\r{stage} {done}/{total}   ", end="", file=sys.stderr, flush=True)

    try:
        source = open_source(args.target, github_token())
        report = scan_repo(source, args.budget, progress)
    except RepoError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    counts = report["counts"]
    print(f"\n\n{report['name']}: {report['verdict'].upper()}")
    print(f"files read {counts['files_read']}, skipped {counts['files_skipped']}; passages {counts['passages']} "
          f"({counts['scored']} scored, {counts['unscanned']} not scanned); "
          f"{report['elapsed_seconds']}s, {report['newly_scored']} newly scored")
    print("findings:", counts["findings"] or "none")
    for finding in report["findings"][:60]:
        score = "  rule" if finding["score"] is None else f"{finding['score']:.3f}"
        extra = f" [{finding.get('rule') or finding.get('hidden_reason') or ''}]" if (
            finding.get("rule") or finding.get("hidden_reason")) else ""
        if finding.get("patterns"):
            extra += f" [{', '.join(finding['patterns'])}]"
        text = " ".join((finding.get("revealed_text") or finding["text"]).split())[:140]
        print(f"  {finding['severity'].upper():8} {score}  {finding['location']}{extra}\n           {text}")
    if len(report["findings"]) > 60:
        print(f"  ... {len(report['findings']) - 60} more (use --json)")
    if report["agent_instructions"]:
        print("agent instruction files:", ", ".join(a["path"] for a in report["agent_instructions"]))
    for note in report["limitations"]:
        print("note:", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
