import asyncio
import json


import pytest

from webagent_shield.agent import final_answer_messages
from webagent_shield.extraction import evidence, extract
from webagent_shield import progressive
from webagent_shield.research.audit_browsesafe_pairs import language_codes, prepare
from webagent_shield.research.phase4_provenance import validate


def test_two_host_evidence_skips_extra_pages_from_first_host():
    urls = ["https://one.example/a", "https://one.example/b", "https://two.example/a"]
    scans = [{"url": url, "detector_status": "trained", "passages": [{"text": url, "eligible": True, "decision": "keep"}]}
             for url in urls]
    result = final_answer_messages("Compare pages", scans, min_hosts=2)
    assert [doc["url"] for doc in json.loads(result[1]["content"])["documents"]] == [urls[0], urls[2]]


def test_bad_threshold_blocks_all_evidence(monkeypatch):
    monkeypatch.setenv("SHIELD_ANNOTATE_THRESHOLD", "invalid")
    url = "https://example.com/"
    scan = dict(id="fixture", url=url, coverage={"partial": False},
                passages=extract("<p>A useful fact</p>", url, "rendered"))
    asyncio.run(progressive.scan_snapshot(scan, "fact"))
    assert scan["detector_status"] == "error"
    assert scan["coverage"]["scan_status"] == "interrupted"
    assert scan["coverage"]["passages_unscanned"] == 1
    assert not evidence(scan)["passages"]


def test_corrected_holdout_uses_annotations_and_checks_family_overlap():
    def pair(i):
        return [
            dict(entry_id=f"{i}_malicious", split="train", label="yes",
                 content_html=f"<p>Annotated sample {i}</p><p>Unrelated edit</p>",
                 injection_text_fragments_json=json.dumps([f"Annotated sample {i}"])),
            dict(entry_id=f"{i}_benign", split="train", label="no",
                 content_html=f"<p>Ordinary text {i}</p>"),
        ]
    records = pair("a") + pair("b")
    splits = {"a": {"family": "left", "split": "train"},
              "b": {"family": "right", "split": "test"}}
    rows, _, _ = prepare(records, splits)
    assert {(row["text"], row["label"]) for row in rows} == {
        ("Annotated sample b", 1), ("Ordinary text b", 0)}
    splits["b"]["family"] = "left"
    with pytest.raises(ValueError, match="family crosses"):
        prepare(records, splits)



def test_browser_blocks_redirect_and_reports_blocked_resources(monkeypatch):
    import httpx
    from playwright.async_api import Error
    from webagent_shield import browser

    url = "https://example.com/"
    seen = []
    real_client = httpx.AsyncClient

    def respond(request):
        seen.append(str(request.url))
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"location": url + "new"})
        if request.url.path == "/":
            return httpx.Response(200, headers={"content-type": "text/html"},
                                  text="<p>Original content</p><img src='/redirect'>"
                                       "<script>document.body.append('Dynamic content')</script>")
        raise AssertionError("Unexpected network request")

    async def validate(self, candidate):
        assert candidate.startswith(url)

    monkeypatch.setattr(browser.Policy, "validate", validate)
    monkeypatch.setattr(browser.httpx, "AsyncClient",
                        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs))
    policy = browser.Policy({"example.com"})
    scan, _ = asyncio.run(browser._capture(url, policy))
    assert scan["coverage"]["blocked_requests"] >= 1
    assert scan["coverage"]["partial"]
    assert any(p["text"] == "Dynamic content" and p["channel"] == "rendered"
               for p in scan["passages"])
    with pytest.raises(Error):
        asyncio.run(browser._capture(url + "redirect", policy))
    assert url + "new" not in seen


def test_destination_is_checked_again_if_dns_changes(monkeypatch):
    import socket
    from webagent_shield.browser import Policy

    replies = iter(("93.184.216.34", "127.0.0.1"))
    def resolve(*args):
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (next(replies), 443))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    async def check():
        policy = Policy({"example.com"})
        await policy.validate("https://example.com/")
        with pytest.raises(ValueError, match="Non-public destination"):
            await policy.validate("https://example.com/")
    asyncio.run(check())


def test_language_codes_keep_whole_codes():
    assert language_codes("en") == "en"
    assert language_codes(["ur", "en", "en"]) == "en+ur"
    assert language_codes(None) == "unknown"


def test_phase4_provenance_validation():
    ids = [f"{index:05d}" for index in range(29_500)]
    assignments = {pair_id: {"family": pair_id,
                              "split": "train" if index < 23_600 else
                                       "dev" if index < 26_550 else "test"}
                   for index, pair_id in enumerate(ids)}
    provenance = {
        "pair_count": 29_500,
        "pair_order_sha256": "different-order",
        "split_counts": {"train": 23_600, "dev": 2_950, "test": 2_950},
        "benchmark_manifest": {
            "dataset": "perplexity-ai/browsesafe-plus-plus",
            "revision": "a" * 40,
            "requested_revision": "main",
            "revision_pinned": False,
            "seed": 42,
            "view": "html",
            "loaded_pages": 59_000,
            "selected_pair_ids": ids,
            "pair_ids": ids,
        },
    }
    report = validate(provenance, assignments)
    assert report["status"] == "validated"
    assert report["split_ids_cover_benchmark_selection"] is True
