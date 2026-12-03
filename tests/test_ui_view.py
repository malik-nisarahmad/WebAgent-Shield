from webagent_shield.ui_view import findings, passages, source_links, summary


def test_ui_report_handles_partial_progress_and_filters_decisions():
    run = {"scans": [{"url": "https://example.com/", "coverage": {
        "passages_total": 4, "passages_scanned": 3, "partial": True, "scan_status": "running"},
        "passages": [{"id": "p1", "text": "fact", "decision": "keep"},
                     {"text": "warning", "decision": "annotate"},
                     {"id": "p3", "text": "attack", "decision": "quarantine"},
                     {"text": "pending", "decision": "unscanned"}],
        "findings": [{"passage_id": "p3", "decision": "quarantine", "location": "/p[3]"}]}],
        "evidence_sources": ["https://example.com/"]}
    assert summary(run) == {"scanned": 3, "total": 4, "annotated": 1,
                            "quarantined": 1, "coverage": "75%", "partial": True, "running": True}
    assert [p["text"] for p in passages(run, "Quarantine")] == ["attack"]
    assert findings(run)[0]["source"] == "https://example.com/"
    assert findings(run)[0]["text"] == "attack"
    assert source_links(run) == ["https://example.com/"]


def test_findings_collapse_raw_and_rendered_duplicates():
    run = {"scans": [{"url": "https://example.com/", "coverage": {
        "passages_total": 2, "passages_scanned": 2},
        "passages": [{"id": "raw", "text": "Check this instruction", "decision": "annotate"},
                     {"id": "rendered", "text": "Check this instruction", "decision": "annotate"}],
        "findings": [{"passage_id": "raw", "decision": "annotate", "score": 0.7},
                     {"passage_id": "rendered", "decision": "annotate", "score": 0.7}]}]}
    assert len(findings(run)) == 1
    assert findings(run)[0]["occurrences"] == 2
    assert summary(run)["annotated"] == 1
