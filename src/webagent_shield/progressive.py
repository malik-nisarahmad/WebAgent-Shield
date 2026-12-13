"""Score a captured snapshot in priority order, retaining every source location."""
import asyncio
import math
import os
import re
from collections import defaultdict
from time import perf_counter

from .extraction import scan_text
from .neural.inference import (
    configured_path,
    is_contextual_checkpoint,
    score_contextual_passages,
    score_passages,
)
from .instruction_boundary import is_directed_instruction
from .handling import classify, secondary_model_path
from .verifier import verifier_enabled, verify_flagged_passages


def _neighbor_context(passages: list[dict], index: int) -> tuple[str, ...]:
    target = passages[index]["text"]
    neighbors = []
    for offset in (-2, -1, 1, 2):
        neighbor_idx = index + offset
        if 0 <= neighbor_idx < len(passages):
            neighbor_text = passages[neighbor_idx]["text"]
            if neighbor_text and neighbor_text != target and neighbor_text not in neighbors:
                neighbors.append(neighbor_text)
    return tuple(neighbors)


_TRIVIAL_META_PREFIXES = ("text/html;", "width=device-width", "app-id=")


def _is_trivial_metadata(passage: dict) -> bool:
    """Return True only for non-prose attribute metadata (URLs, locales, tokens, viewport tags)."""
    if passage.get("eligible") or passage.get("kind") != "attribute":
        return False
    text = (passage.get("text") or "").strip()
    if not text or is_directed_instruction(text):
        return False
    if not any(ch.isspace() for ch in text):
        return True
    lower = text.casefold()
    return lower.startswith(_TRIVIAL_META_PREFIXES)


async def scan_snapshot(scan, task, background=None):
    passages = scan["passages"]
    captured_partial = scan["coverage"]["partial"]
    coverage = scan["coverage"]
    started = perf_counter()
    path = configured_path()
    contextual = bool(path) and is_contextual_checkpoint(path)
    # The secondary model is passage-only; it is not combined with contextual checkpoints.
    secondary_path = secondary_model_path() if path and not contextual else ""
    terms = set(re.findall(r"[^\W_]+", task.casefold())) - {
        "a", "an", "at", "the", "is", "of", "for", "what", "on", "and", "page",
        "in", "to", "how", "does", "find", "please", "cite", "this", "it"}
    groups = defaultdict(list)
    first_index = {}
    priority = {}
    weights = [len(terms.intersection(re.findall(r"[^\W_]+", p["text"].casefold())))
               if p["eligible"] else 0 for p in passages]
    prefiltered = 0
    for i, passage in enumerate(passages):
        if _is_trivial_metadata(passage):
            passage.update(
                score=0.0,
                decision="keep",
                handling_basis="metadata_prefilter",
                reason="Non-prose metadata attribute",
            )
            prefiltered += 1
            continue
        passage["decision"] = "unscanned"
        text = scan_text(passage)
        key = (text, passage.get("kind", "text"), _neighbor_context(passages, i)) if contextual else text
        groups[key].append(passage)
        first_index.setdefault(key, i)
        nearby = max(weights[max(0, i-1):i+2], default=0)
        rank = (passage["eligible"], weights[i], nearby)
        priority[key] = max(priority.get(key, rank), rank)
    queue = sorted(groups, key=priority.get, reverse=True)
    scan.update(detector_status="trained", passages_scanned=prefiltered,
                passages_unscanned=len(passages) - prefiltered, findings=[])
    coverage.update(passages_total=len(passages), passages_scanned=prefiltered,
                    passages_unscanned=len(passages) - prefiltered,
                    scan_status="running", partial=True, first_evidence_seconds=None,
                    eligible_total=sum(p["eligible"] for p in passages),
                    eligible_scored=0, eligible_retained=0,
                    scan_elapsed_seconds=0.0,
                    verification_pending=bool(task) and verifier_enabled())

    async def process():
        try:
            annotate = float(os.getenv("SHIELD_ANNOTATE_THRESHOLD", "0.5"))
            quarantine = float(os.getenv("SHIELD_QUARANTINE_THRESHOLD", "0.9"))
            if not 0 <= annotate < quarantine <= 1:
                raise ValueError("Invalid thresholds")
            for start in range(0, len(queue), 8):
                batch_keys = queue[start:start + 8]
                if contextual:
                    items = [{"task": task, "passage": k[0], "kind": k[1], "context": list(k[2])}
                             for k in batch_keys]
                    scores, version = await asyncio.to_thread(score_contextual_passages, items, path)
                else:
                    scores, version = await asyncio.to_thread(score_passages, batch_keys, path)
                secondary = [None] * len(batch_keys)
                if secondary_path:
                    secondary, second_version = await asyncio.to_thread(score_passages, batch_keys, secondary_path)
                    version = f"{version}+{second_version}"
                    if len(secondary) != len(batch_keys) or not all(
                            math.isfinite(s) and 0 <= s <= 1 for s in secondary):
                        raise ValueError("Invalid secondary model scores")
                if len(scores) != len(batch_keys) or not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
                    raise ValueError("Invalid model scores")
                scan["model_version"] = version
                relevant = False
                for key, score, second in zip(batch_keys, scores, secondary):
                    text = key[0] if contextual else key
                    handling = classify(text, score, second)
                    decision = handling['decision']
                    handling_basis = handling['handling_basis']
                    for p in groups[key]:
                        p.update(score=score, model_version=version, decision=decision,
                                 handling_basis=handling_basis)
                        p.update(handling)
                        if decision != "keep":
                            scan["findings"].append(dict(type="prompt_injection", scope="passage",
                                passage_id=p["id"], url=p["url"], location=p["location"], channel=p["channel"],
                                score=score, decision=decision, model_version=version,
                                handling_basis=handling_basis))
                        scan["passages_scanned"] += 1
                        if p["eligible"]:
                            coverage["eligible_scored"] += 1
                            coverage["eligible_retained"] += decision != "quarantine"
                        relevant |= p["eligible"] and decision != "quarantine" and (not terms or priority[key][1] > 0)
                remaining = len(passages) - scan["passages_scanned"]
                scan["passages_unscanned"] = remaining
                coverage.update(passages_scanned=scan["passages_scanned"], passages_unscanned=remaining,
                                scan_elapsed_seconds=perf_counter()-started)
                if relevant and coverage["first_evidence_seconds"] is None:
                    coverage["first_evidence_seconds"] = perf_counter()-started
                if remaining:
                    yield relevant
            if task and verifier_enabled():
                flagged_keys = [
                    k for k in queue
                    if any(p.get("eligible") and p.get("decision") == "quarantine"
                           and p.get("handling_basis") == "model" for p in groups[k])
                ]
                if flagged_keys:
                    candidates = []
                    key_by_id = {}
                    for idx, k in enumerate(flagged_keys):
                        cid = str(idx)
                        rep = next(p for p in groups[k] if p.get("eligible") and p.get("decision") == "quarantine")
                        key_by_id[cid] = k
                        candidates.append({
                            "id": cid,
                            "text": k[0] if contextual else k,
                            "location": rep.get("location", ""),
                            "kind": rep.get("kind", "text"),
                            "context": list(k[2]) if contextual else list(_neighbor_context(passages, first_index[k])),
                        })
                    verdicts = await verify_flagged_passages(task, candidates)
                    coverage.update(verifier_candidates=len(candidates), verifier_resolved=len(verdicts))
                    downgraded_ids = set()
                    confirmed_reasons = {}
                    for cid, info in verdicts.items():
                        k = key_by_id.get(cid)
                        if k is None:
                            continue
                        if info["verdict"] == "BENIGN":
                            for p in groups[k]:
                                is_raw_dup = (
                                    p.get("channel") == "raw"
                                    and not p.get("hidden")
                                    and p.get("kind") == "text"
                                )
                                if (p.get("eligible") or is_raw_dup) and p.get("decision") == "quarantine" and p.get("handling_basis") == "model":
                                    was_eligible = bool(p.get("eligible"))
                                    # Released with a warning: a second opinion lowers
                                    # the risk but does not clear the model's flag.
                                    p.update(decision="annotate", handling_basis="contextual_verifier",
                                             verifier_verdict="benign",
                                             reason=f"Contextual verifier: {info['reason']}")
                                    downgraded_ids.add(p["id"])
                                    if was_eligible:
                                        coverage["eligible_retained"] += 1
                        elif info["verdict"] == "ATTACK":
                            for p in groups[k]:
                                if p.get("decision") == "quarantine" and p.get("handling_basis") == "model":
                                    reason = f"Confirmed by contextual verifier: {info['reason']}"
                                    p.update(verifier_verdict="attack", reason=reason)
                                    confirmed_reasons[p["id"]] = reason
                    if downgraded_ids or confirmed_reasons:
                        kept_findings = []
                        for finding in scan["findings"]:
                            pid = finding.get("passage_id")
                            if pid in downgraded_ids and finding.get("decision") == "quarantine":
                                finding.update(decision="annotate", handling_basis="contextual_verifier",
                                               verifier_verdict="benign")
                            if pid in confirmed_reasons and finding.get("decision") == "quarantine":
                                finding["verifier_verdict"] = "attack"
                                finding["reason"] = confirmed_reasons[pid]
                            kept_findings.append(finding)
                        scan["findings"] = kept_findings
            coverage.update(scan_status="complete", partial=captured_partial,
                            verification_pending=False)
        except (Exception, asyncio.CancelledError) as error:
            coverage.update(scan_status="interrupted", partial=True, verification_pending=False)
            if isinstance(error, asyncio.CancelledError):
                raise
            scan["detector_status"] = "error"
            scan["findings"].append(dict(type="detector_error", scope="page", detail=type(error).__name__))
        finally:
            coverage["scan_elapsed_seconds"] = perf_counter()-started

    stream = process()
    async for ready in stream:
        if background is not None and ready:
            background(stream, scan)
            return
