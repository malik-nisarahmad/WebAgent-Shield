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
            item = {**passage, "source": scan.get("url", ""), "text": passage.get("text", ""), **finding}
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


def allowed_passages(run: dict) -> list[dict]:
    """Distinct eligible passages allowed into the task agent's evidence."""
    seen = set()
    allowed = []
    for scan in run.get("scans") or []:
        source = scan.get("url", "")
        for passage in scan.get("passages") or []:
            if passage.get("eligible") and passage.get("decision") in {"keep", "annotate"}:
                key = (source, passage.get("text", ""), passage.get("decision"))
                if key not in seen:
                    seen.add(key)
                    allowed.append({"source": source, **passage})
    return allowed


_LOCATION_LABELS = (
    (("/@", "/meta"), "Page metadata"),
    (("/comment",), "Hidden HTML comment"),
    (("/script",), "Hidden page script / JSON data"),
    (("/title",), "Page title"),
    (("/footer",), "Page footer"),
    (("/header", "/nav"), "Top navigation / header"),
    (("/blockquote", "/pre", "/code"), "Quoted / code block"),
    (("/h1", "/h2", "/h3", "/h4", "/h5", "/h6"), "Section heading"),
    (("/ol", "/ul", "/li"), "List item"),
    (("/main", "/article", "/section", "/p"), "Main page text"),
)


def friendly_location(location: str, channel: str = "") -> str:
    """Translate raw HTML XPath locations into plain-English webpage sections."""
    loc = (location or "").lower()
    if loc == "search/result" or channel == "search":
        return "Search snippet"
    for markers, label in _LOCATION_LABELS:
        if any(marker in loc for marker in markers):
            return label
    return "Webpage content"


def friendly_reason(item: dict) -> str:
    """Translate Shield decision metadata into a clear explanation for non-technical users."""
    basis = item.get("handling_basis")
    decision = item.get("decision")
    if basis == "instruction_boundary":
        return "Blocked an explicit command trying to hijack or redirect the AI agent."
    if item.get("verifier_verdict") == "attack":
        return item.get("reason") or "Confirmed by Shield's contextual security check as an active attack."
    if decision == "quarantine":
        return "Flagged by Shield's security model as a likely prompt-injection attempt."
    if decision == "annotate":
        return "Marked for caution; passed to the AI strictly as untrusted reference text."
    return item.get("reason") or "Checked by WebAgent Shield."


def blocked_threats(run: dict) -> tuple[list[dict], list[dict]]:
    """Separate active agent-facing threats from hidden/background diagnostic flags."""
    active_threats = []
    background_diagnostics = []
    for item in findings(run):
        if item.get("decision") != "quarantine":
            continue
        if item.get("eligible") or item.get("handling_basis") == "instruction_boundary":
            active_threats.append(item)
        else:
            background_diagnostics.append(item)
    return active_threats, background_diagnostics


def source_links(run: dict) -> list[str]:
    urls = run.get("evidence_sources") or run.get("sources") or []
    return [url for url in dict.fromkeys(urls)
            if urlsplit(url).scheme in {"http", "https"} and urlsplit(url).netloc]
