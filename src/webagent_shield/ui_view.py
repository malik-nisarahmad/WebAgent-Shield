"""Pure transformations of API response data for any frontend framework."""
from urllib.parse import urlsplit


def summary(run: dict) -> dict:
    scans = run.get("scans") or []
    coverage = [scan.get("coverage") or {} for scan in scans]
    scanned = sum(int(item.get("passages_scanned") or 0) for item in coverage)
    total = sum(int(item.get("passages_total") or len(scan.get("passages", [])))
                for item, scan in zip(coverage, scans))
    distinct = {(scan.get("url", ""), passage.get("text", ""), passage.get("decision"))
                for scan in scans for passage in scan.get("passages") or []}
    return {"scanned": scanned, "total": total,
            "annotated": sum(decision == "annotate" for _, _, decision in distinct),
            "quarantined": sum(decision == "quarantine" for _, _, decision in distinct),
            "coverage": f"{scanned / total:.0%}" if total else "—",
            "partial": any(item.get("partial") for item in coverage),
            "running": any(item.get("scan_status") == "running" for item in coverage)}


def findings(run: dict) -> list[dict]:
    results = []
    seen = {}
    for scan in run.get("scans") or []:
        passage_by_id = {item.get("id"): item for item in scan.get("passages") or []}
        for finding in scan.get("findings") or []:
            passage = passage_by_id.get(finding.get("passage_id"), {})
            item = {"source": scan.get("url", ""), "text": passage.get("text", ""), **finding}
            key = (item["source"], item.get("decision"), item["text"],
                   item.get("detail") if not item["text"] else None)
            if key in seen:
                seen[key]["occurrences"] += 1
            else:
                item["occurrences"] = 1
                seen[key] = item
                results.append(item)
    return results


def passages(run: dict, decision: str = "All") -> list[dict]:
    items = [{"source": scan.get("url", ""), **passage}
             for scan in run.get("scans") or [] for passage in scan.get("passages") or []]
    return [item for item in items if decision == "All" or item.get("decision") == decision.lower()]


def source_links(run: dict) -> list[str]:
    urls = run.get("evidence_sources") or run.get("sources") or []
    return [url for url in dict.fromkeys(urls)
            if urlsplit(url).scheme in {"http", "https"} and urlsplit(url).netloc]
