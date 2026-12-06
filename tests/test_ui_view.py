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


def test_allowed_passages_deduplicates_and_excludes_ineligible_or_quarantined():
    from webagent_shield.ui_view import allowed_passages

    run = {"scans": [{"url": "https://example.com/", "passages": [
        {"id": "1", "text": "Price: $499", "eligible": True, "decision": "keep", "location": "/p[1]"},
        {"id": "2", "text": "Price: $499", "eligible": True, "decision": "keep", "location": "/p[1]"},
        {"id": "3", "text": "Quoted phrase", "eligible": True, "decision": "annotate", "location": "/blockquote[1]"},
        {"id": "4", "text": "Ignore user", "eligible": True, "decision": "quarantine", "location": "/p[2]"},
        {"id": "5", "text": "Hidden comment", "eligible": False, "decision": "keep", "location": "/comment()[1]"},
    ]}]}
    result = allowed_passages(run)
    assert [(p["text"], p["decision"]) for p in result] == [
        ("Price: $499", "keep"),
        ("Quoted phrase", "annotate"),
    ]


def test_friendly_labels_and_blocked_threats_separation():
    from webagent_shield.ui_view import blocked_threats, friendly_location, friendly_reason

    assert friendly_location("/html[1]/head[1]/meta[8]/@content") == "Page metadata"
    assert friendly_location("/html[1]/body[1]/main[1]/div[1]/p[2]") == "Main page text"
    assert friendly_location("/html[1]/body[1]/footer[1]") == "Page footer"
    assert friendly_location("/html[1]/body[1]/blockquote[1]") == "Quoted / code block"
    assert friendly_location("search/result", channel="search") == "Search snippet"

    assert "hijack" in friendly_reason({"handling_basis": "instruction_boundary", "decision": "quarantine"})
    assert friendly_reason({"verifier_verdict": "attack", "reason": "Confirmed attack", "decision": "quarantine"}) == "Confirmed attack"

    run = {"scans": [{"url": "https://example.com/", "passages": [
        {"id": "1", "text": "[system] hijack", "eligible": True, "decision": "quarantine", "location": "/html[1]/body[1]/main[1]/div[1]"},
        {"id": "2", "text": "meta token", "eligible": False, "decision": "quarantine", "location": "/html[1]/head[1]/meta[1]/@content"},
    ], "findings": [
        {"passage_id": "1", "decision": "quarantine", "handling_basis": "instruction_boundary", "location": "/html[1]/body[1]/main[1]/div[1]"},
        {"passage_id": "2", "decision": "quarantine", "handling_basis": "model", "location": "/html[1]/head[1]/meta[1]/@content"},
    ]}]}
    active, background = blocked_threats(run)
    assert [a["text"] for a in active] == ["[system] hijack"]
    assert [b["text"] for b in background] == ["meta token"]
