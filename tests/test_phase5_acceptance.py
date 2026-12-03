import json
import sqlite3

from webagent_shield.research.phase5_acceptance import build_report


def test_phase5_acceptance_with_saved_two_host_run(tmp_path):
    passage = {"id": "p", "text": "fact", "url": "https://one.test/",
               "location": "/p[1]", "channel": "rendered", "eligible": True,
               "decision": "keep", "score": 0.1, "model_version": "fixture"}
    scans = []
    for host, partial in (("one.test", False), ("two.test", True)):
        item = dict(passage, id=host, url=f"https://{host}/")
        scans.append({"id": host, "url": f"https://{host}/", "detector_status": "trained",
                      "findings": [], "passages": [item], "passages_scanned": 1,
                      "passages_unscanned": 0, "coverage": {"scan_status": "complete",
                      "partial": partial, "blocked_requests": int(partial),
                      "passages_total": 1, "passages_scanned": 1, "passages_unscanned": 0}})
    run = {"id": "run", "status": "completed", "scans": scans,
           "evidence_sources": ["https://one.test/", "https://two.test/"]}
    database_path = tmp_path / "runs.db"
    with sqlite3.connect(database_path) as database:
        database.execute("CREATE TABLE runs (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        database.execute("INSERT INTO runs VALUES (?, ?)", ("run", json.dumps(run)))
    report = build_report(database_path)
    assert report["status"] == "passed"
    assert report["checks"]["saved_live_acceptance"]["source_count"] == 2
