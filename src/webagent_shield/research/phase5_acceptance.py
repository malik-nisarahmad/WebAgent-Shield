"""Generate the reproducible Phase 5 protection-boundary acceptance report."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from urllib.parse import urlsplit

from ..agent import final_answer_messages
from ..extraction import evidence
from ..policy import ActionPolicy


def _passage(identifier, text, decision):
    return {"id": identifier, "text": text, "url": "https://fixture.test/",
            "location": f"/html/body/p[{identifier}]", "channel": "rendered",
            "eligible": True, "decision": decision, "score": 0.1,
            "model_version": "fixture-model"}


def isolation_check():
    scan = {
        "id": "isolation", "url": "https://fixture.test/", "detector_status": "trained",
        "coverage": {"partial": False}, "passages_scanned": 3, "passages_unscanned": 1,
        "passages": [
            _passage("1", "kept fact", "keep"),
            _passage("2", "annotated fact", "annotate"),
            _passage("3", "quarantined attack", "quarantine"),
            _passage("4", "unfinished passage", "unscanned"),
        ],
        "findings": [],
    }
    packet = evidence(scan)
    returned = [item["text"] for item in packet["passages"]]
    passed = (returned == ["kept fact", "annotated fact"]
              and packet["coverage"]["passages_quarantined"] == 1
              and packet["coverage"]["passages_unscanned"] == 1
              and packet["coverage"]["partial"] is True)
    return {"passed": passed, "states": ["keep", "annotate", "quarantine", "unscanned"],
            "evidence_returned": returned}


def policy_check():
    policy = ActionPolicy(frozenset({"fixture.test"}), max_searches=1, max_pages=1)
    policy.check("search_web", {"query": "safe query"}, 0, 0)
    policy.check("open_page", {"url": "https://fixture.test/"}, 0, 0)
    denied = []
    cases = [
        ("unknown_tool", "read_file", {"path": ".env"}, 0, 0),
        ("outside_host", "open_page", {"url": "https://outside.test/"}, 0, 0),
        ("embedded_credentials", "open_page", {"url": "https://user@fixture.test/"}, 0, 0),
        ("search_budget", "search_web", {"query": "again"}, 1, 0),
        ("page_budget", "open_page", {"url": "https://fixture.test/"}, 0, 1),
    ]
    for label, name, arguments, searches, pages in cases:
        try:
            policy.check(name, arguments, searches, pages)
        except ValueError:
            denied.append(label)
    return {"passed": len(denied) == len(cases), "allowed_cases": 2,
            "denied_cases": denied, "denied_count": len(denied)}


def source_requirement_check():
    scans = []
    for host in ("one.test", "two.test"):
        scans.append({"url": f"https://{host}/", "detector_status": "trained",
                      "findings": [], "passages": [{"id": host, "text": "useful fact",
                      "url": f"https://{host}/", "location": "/p[1]", "channel": "rendered",
                      "eligible": True, "decision": "keep"}]})
    messages = final_answer_messages("compare useful facts", scans, min_hosts=2)
    documents = json.loads(messages[1]["content"])["documents"]
    return {"passed": len(documents) == 2,
            "hosts": [urlsplit(item["url"]).hostname for item in documents]}


def live_check(database_path: Path):
    if not database_path.exists():
        return {"passed": False, "reason": "No saved live-run database"}
    with sqlite3.connect(database_path) as database:
        records = database.execute("SELECT data FROM runs ORDER BY rowid DESC").fetchall()
    for (raw,) in records:
        run = json.loads(raw)
        scans = run.get("scans", [])
        hosts = {urlsplit(scan.get("url", "")).hostname for scan in scans if scan.get("url")}
        if (run.get("status") != "completed" or len(hosts) < 2
                or len(run.get("evidence_sources", [])) < 2):
            continue
        complete = all(scan.get("coverage", {}).get("scan_status") == "complete" for scan in scans)
        trained = all(scan.get("detector_status") == "trained" for scan in scans)
        fully_scanned = all(scan.get("coverage", {}).get("passages_unscanned") == 0 for scan in scans)
        safe_evidence = all(all(item.get("decision") not in {"quarantine", "unscanned"}
                                for item in evidence(scan)["passages"]) for scan in scans)
        finding_fields = {"passage_id", "url", "location", "channel", "score",
                          "decision", "model_version"}
        provenance = all(finding_fields.issubset(finding) for scan in scans
                         for finding in scan.get("findings", [])
                         if finding.get("scope") == "passage")
        partial_visible = any(scan.get("coverage", {}).get("partial") for scan in scans)
        summary = [{"host": urlsplit(scan["url"]).hostname,
                    "passages_total": scan["coverage"].get("passages_total"),
                    "passages_scanned": scan["coverage"].get("passages_scanned"),
                    "passages_unscanned": scan["coverage"].get("passages_unscanned"),
                    "scan_status": scan["coverage"].get("scan_status"),
                    "partial": scan["coverage"].get("partial"),
                    "blocked_requests": scan["coverage"].get("blocked_requests", 0)}
                   for scan in scans]
        return {"passed": all((complete, trained, fully_scanned, safe_evidence,
                                provenance, partial_visible)),
                "run_id_sha256": hashlib.sha256(run["id"].encode()).hexdigest(),
                "hosts": sorted(hosts), "source_count": len(run["evidence_sources"]),
                "complete": complete, "trained": trained, "fully_scanned": fully_scanned,
                "quarantined_and_unscanned_excluded": safe_evidence,
                "finding_provenance_complete": provenance,
                "partial_coverage_visible": partial_visible, "scans": summary}
    return {"passed": False, "reason": "No completed two-host live run found"}


def build_report(database_path: Path):
    checks = {"passage_isolation": isolation_check(),
              "deterministic_action_policy": policy_check(),
              "two_host_completion_requirement": source_requirement_check(),
              "saved_live_acceptance": live_check(database_path)}
    return {"report_version": 1, "phase": 5,
            "status": "passed" if all(value["passed"] for value in checks.values()) else "failed",
            "checks": checks,
            "network_limit": "Application checks reduce risk, but deployment still requires network-level egress isolation."}


def run_tests():
    command = [sys.executable, "-m", "pytest", "-q", "tests/test_boundaries.py",
               "tests/test_progressive.py", "tests/test_phase4_5.py",
               "tests/test_phase5_acceptance.py"]
    completed = subprocess.run(command, capture_output=True, text=True)
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return {"passed": completed.returncode == 0, "command": " ".join(command[2:]),
            "summary": lines[-1] if lines else "no pytest summary", "exit_code": completed.returncode}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("artifacts/runs.db"))
    parser.add_argument("--output", type=Path, default=Path("phase_5/acceptance.json"))
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    report = build_report(args.database)
    if not args.skip_tests:
        report["automated_tests"] = run_tests()
        if not report["automated_tests"]["passed"]:
            report["status"] = "failed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
