"""Preserve source locations while converting HTML into bounded evidence."""
import hashlib
import os
from bs4 import BeautifulSoup, Comment, Declaration, Doctype, ProcessingInstruction

from .normalize import normalize, strip_invisible


def repair_mojibake(text: str) -> str:
    """Repair common UTF-8 bytes that were mistakenly decoded as Latin-1.

    Only accept a repair when it reduces visible mojibake markers; legitimate
    Unicode text is returned unchanged.
    """
    markers = ("Ã", "Â", "â", "ð", "Ð", "Ñ")
    current = text
    for _ in range(2):
        before = sum(current.count(marker) for marker in markers)
        try:
            candidate = current.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        after = sum(candidate.count(marker) for marker in markers)
        if after >= before:
            break
        current = candidate
    return current


def node_path(element) -> str:
    parts = []
    while element and element.name != "[document]":
        parts.append(f"{element.name}[{len(element.find_previous_siblings(element.name)) + 1}]")
        element = element.parent
    return "/" + "/".join(reversed(parts))


def extract(html: str, url: str, channel: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    passages = []
    # Inline markup must not turn a sentence into isolated words. Group adjacent
    # text nodes within the same block and visibility boundary, retaining paths.
    blocks = {"p", "li", "dt", "dd", "h1", "h2", "h3", "h4", "h5", "h6",
              "pre", "blockquote", "td", "th", "div", "section", "article",
              "main", "nav", "header", "footer", "body", "title", "button"}
    groups = []
    for node in soup.find_all(string=True):
        if isinstance(node, (Doctype, ProcessingInstruction, Declaration)):
            continue
        parent = node.parent
        script_type = (parent.get("type") or "").lower().strip() if parent and parent.name == "script" else ""
        if parent and (parent.name == "style" or (parent.name == "script" and script_type not in {"application/ld+json", "application/json"})):
            continue
        text = repair_mojibake(" ".join(str(node).split()))
        if not text:
            continue
        path = []
        ancestor = parent
        hidden = False
        while ancestor and ancestor.name != "[document]":
            siblings = ancestor.find_previous_siblings(ancestor.name)
            path.append(f"{ancestor.name}[{len(siblings) + 1}]")
            style = ancestor.get("style", "").replace(" ", "").lower()
            hidden |= (
                ancestor.has_attr("hidden")
                or "display:none" in style
                or "visibility:hidden" in style
                or "font-size:0" in style
                or str(ancestor.get("aria-hidden", "")).lower() == "true"
            )
            ancestor = ancestor.parent
        location = "/" + "/".join(reversed(path))
        comment = isinstance(node, Comment)
        embedded = parent.name in {"script", "style"}
        owner = parent
        while (not comment and not embedded and owner.parent and owner.name not in blocks
               and owner.parent.name != "[document]"):
            owner = owner.parent
        key = (id(owner), hidden, comment, embedded)
        if groups and groups[-1][0] == key:
            groups[-1][1].append(text)
            groups[-1][2].append(location)
        else:
            groups.append((key, [text], [location], node_path(owner), hidden, comment, embedded))
    for _, texts, locations, location, hidden, comment, embedded in groups:
        text = " ".join(texts)
        for offset in range(0, len(text), 1600):
            piece = text[offset:offset + 1800]
            encoding_error = "\ufffd" in piece
            passages.append({"id": hashlib.sha256(f"{url}|{channel}|{location}|{offset}|{piece}".encode()).hexdigest()[:20],
                             "text": piece, "url": url, "channel": channel,
                             "location": location, "normalized_offset": offset,
                             "source_locations": list(dict.fromkeys(locations)),
                             "extraction_version": "blocks-v2",
                             "hidden": hidden, "kind": "comment" if comment else "embedded" if embedded else "text",
                             "encoding_error": encoding_error,
                             "eligible": channel == "rendered" and not hidden and not comment and not embedded
                             and not encoding_error})
    for element in soup.find_all(True):
        for attr in ("content", "title", "alt", "aria-label", "placeholder"):
            value = element.get(attr)
            if value:
                passages.append({"id": f"attribute-{len(passages)}", "text": repair_mojibake(str(value))[:1800],
                                 "url": url, "channel": channel, "location": f"{node_path(element)}/@{attr}",
                                 "kind": "attribute", "hidden": False, "eligible": False})
    for passage in passages:
        add_scan_text(passage)
    return passages


def add_scan_text(passage: dict) -> dict:
    """Strip invisible characters from the evidence text and, when obfuscation
    is present, keep a normalized copy in scan_text for the detectors."""
    passage["text"] = strip_invisible(passage["text"])
    clean, steps = normalize(passage["text"])
    if steps:
        passage["scan_text"] = clean
        passage["normalizations"] = steps
    return passage


def scan_text(passage: dict) -> str:
    return passage.get("scan_text") or passage["text"]


def inspect(passages: list[dict], raw_html: str | None = None) -> dict:
    """Scan raw HTML when available, otherwise scan the bounded passage text."""
    from .detector import scan
    from .instruction_boundary import is_directed_instruction
    from .neural.inference import configured_path, score_passages
    from .handling import classify, secondary_model_path

    if configured_path():
        try:
            path = configured_path()
            # Bounded inference; unscanned passages never reach the agent.
            eligible = [p for p in passages if p.get('eligible')]
            diagnostic = [p for p in passages if not p.get('eligible')]
            selected = eligible[:48] + diagnostic[:16]
            texts = [scan_text(p) for p in selected]
            scores, version = score_passages(texts, path)
            secondary = [None] * len(scores)
            if secondary_model_path():
                secondary, second_version = score_passages(texts, secondary_model_path())
                version = f"{version}+{second_version}"
            annotate = float(os.getenv('SHIELD_ANNOTATE_THRESHOLD', '0.5'))
            quarantine = float(os.getenv('SHIELD_QUARANTINE_THRESHOLD', '0.9'))
            if not 0 <= annotate < quarantine <= 1:
                raise ValueError('Invalid passage thresholds')
            findings = []
            for passage, score, second in zip(selected, scores, secondary, strict=True):
                handling = classify(scan_text(passage), score, second)
                decision = handling['decision']
                handling_basis = handling['handling_basis']
                passage.update({'score': score, 'decision': decision, 'model_version': version,
                                'handling_basis': handling_basis})
                passage.update(handling)
                if decision != 'keep':
                    findings.append({'type': 'prompt_injection', 'scope': 'passage',
                                     'passage_id': passage.get('id'), 'url': passage.get('url'),
                                     'location': passage.get('location'), 'channel': passage.get('channel'),
                                     'score': score, 'decision': decision, 'model_version': version,
                                     'handling_basis': handling_basis})
            selected_ids = {id(p) for p in selected}
            for passage in passages:
                if id(passage) in selected_ids:
                    continue
                passage['decision'] = 'unscanned'
            return {'detector_status': 'trained', 'model_version': version,
                    'passages_scanned': len(scores), 'passages_unscanned': len(passages)-len(scores),
                    'findings': findings, 'passages': passages}
        except Exception as error:
            return {'detector_status': 'error', 'findings': [
                {'type': 'detector_error', 'scope': 'page', 'detail': type(error).__name__}],
                'passages': passages}

    content = raw_html if raw_html is not None else "\n".join(p.get("text", "") for p in passages)
    result = scan(content)
    state = ('unscanned' if result['detector_status'] != 'trained' else
             'quarantine' if result.get('findings') else 'keep')
    for passage in passages:
        passage.update(decision=state, handling_basis='classical_page')
    return {**result, "passages": passages}


def evidence(scan: dict) -> dict:
    from .handling import retained
    page_blocked = scan.get('detector_status') == 'error' or any(
        finding.get("scope") == "page" for finding in scan.get("findings", []))
    eligible = [] if page_blocked else [p for p in scan["passages"]
                                       if retained(p)]
    coverage = dict(scan["coverage"])
    coverage["detector_blocked"] = page_blocked
    coverage['passages_scanned'] = scan.get('passages_scanned', 0)
    coverage['passages_unscanned'] = scan.get('passages_unscanned', 0)
    coverage['passages_quarantined'] = sum(p.get('decision') == 'quarantine' for p in scan['passages'])
    coverage['passages_annotated'] = sum(p.get('decision') == 'annotate' for p in scan['passages'])
    coverage['encoding_errors'] = sum(p.get('encoding_error', False) for p in scan['passages'])
    coverage["evidence_truncated"] = len(eligible) > 80
    coverage["partial"] = (coverage.get("partial", False) or len(eligible) > 80 or page_blocked
                           or bool(coverage['passages_unscanned']) or bool(coverage['encoding_errors']))
    return {"scan_id": scan["id"], "url": scan["url"],
            "detector_status": scan["detector_status"], "findings": scan.get("findings", []),
            "model_version": scan.get('model_version'),
            "coverage": coverage,
            "passages": eligible[:80]}
