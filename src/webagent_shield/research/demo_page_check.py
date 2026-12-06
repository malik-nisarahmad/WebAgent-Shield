"""Scan a local HTML file exactly as the app scans a fetched page, and print each decision.

The app only browses public addresses, so local test pages cannot be opened
through the Scanner. This runs the same extraction, detector, instruction
boundary and LLM verifier on a file instead:

    python -m webagent_shield.research.demo_page_check docs/demo/shield_test_page.html
"""
import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv

LABELS = {"keep": "allowed", "annotate": "caution", "quarantine": "BLOCKED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--task", default="Which laptop should a student buy?")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    from webagent_shield import progressive
    from webagent_shield.extraction import extract

    html = args.html.read_text(encoding="utf-8")
    url = "https://example.com/test-page"
    passages = extract(html, url, "rendered") + extract(html, url, "raw")
    scan = {"id": "demo", "url": url, "passages": passages, "coverage": {"partial": False}}
    asyncio.run(progressive.scan_snapshot(scan, args.task))
    seen = set()
    for p in passages:
        if p["text"] in seen:
            continue
        seen.add(p["text"])
        score = p.get("score")
        score = f"{score:.3f}" if isinstance(score, float) else "  -  "
        hidden = " (hidden)" if p.get("hidden") else ""
        print(f"{LABELS.get(p.get('decision'), p.get('decision')):8} score {score}{hidden} | {p['text'][:90]}")
        if p.get("decision") != "keep" and p.get("reason"):
            print(f"{'':8} reason: {p['reason'][:110]}")


if __name__ == "__main__":
    main()
