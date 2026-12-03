"""Score a captured snapshot in priority order, retaining every source location."""
import asyncio
import math
import os
import re
from collections import defaultdict
from time import perf_counter

from .neural.inference import configured_path, score_passages
from .instruction_boundary import is_directed_instruction


async def scan_snapshot(scan, task, background=None):
    passages = scan["passages"]
    captured_partial = scan["coverage"]["partial"]
    coverage = scan["coverage"]
    started = perf_counter()
    terms = set(re.findall(r"[^\W_]+", task.casefold())) - {
        "a", "an", "at", "the", "is", "of", "for", "what", "on", "and", "page",
        "in", "to", "how", "does", "find", "please", "cite", "this", "it"}
    groups = defaultdict(list)
    priority = {}
    weights = [len(terms.intersection(re.findall(r"[^\W_]+", p["text"].casefold())))
               if p["eligible"] else 0 for p in passages]
    for i, passage in enumerate(passages):
        passage["decision"] = "unscanned"
        text = passage["text"]
        groups[text].append(passage)
        nearby = max(weights[max(0, i-1):i+2], default=0)
        rank = (passage["eligible"], weights[i], nearby)
        priority[text] = max(priority.get(text, rank), rank)
    queue = sorted(groups, key=priority.get, reverse=True)
    scan.update(detector_status="trained", passages_scanned=0, passages_unscanned=len(passages), findings=[])
    coverage.update(passages_total=len(passages), passages_scanned=0, passages_unscanned=len(passages),
                    scan_status="running", partial=True, first_evidence_seconds=None,
                    eligible_total=sum(p["eligible"] for p in passages),
                    eligible_scored=0, eligible_retained=0,
                    scan_elapsed_seconds=0.0)
    path = configured_path()

    async def process():
        try:
            annotate = float(os.getenv("SHIELD_ANNOTATE_THRESHOLD", "0.5"))
            quarantine = float(os.getenv("SHIELD_QUARANTINE_THRESHOLD", "0.9"))
            if not 0 <= annotate < quarantine <= 1:
                raise ValueError("Invalid thresholds")
            for start in range(0, len(queue), 8):
                texts = queue[start:start + 8]
                scores, version = await asyncio.to_thread(score_passages, texts, path)
                if len(scores) != len(texts) or not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
                    raise ValueError("Invalid model scores")
                scan["model_version"] = version
                relevant = False
                for text, score in zip(texts, scores):
                    boundary = is_directed_instruction(text)
                    decision = ("quarantine" if boundary or score >= quarantine else
                                "annotate" if score >= annotate else "keep")
                    handling_basis = "instruction_boundary" if boundary else "model"
                    for p in groups[text]:
                        p.update(score=score, model_version=version, decision=decision,
                                 handling_basis=handling_basis)
                        if decision != "keep":
                            scan["findings"].append(dict(type="prompt_injection", scope="passage",
                                passage_id=p["id"], url=p["url"], location=p["location"], channel=p["channel"],
                                score=score, decision=decision, model_version=version,
                                handling_basis=handling_basis))
                        scan["passages_scanned"] += 1
                        if p["eligible"]:
                            coverage["eligible_scored"] += 1
                            coverage["eligible_retained"] += decision != "quarantine"
                        relevant |= p["eligible"] and decision != "quarantine" and (not terms or priority[text][1] > 0)
                remaining = len(passages) - scan["passages_scanned"]
                scan["passages_unscanned"] = remaining
                coverage.update(passages_scanned=scan["passages_scanned"], passages_unscanned=remaining,
                                scan_elapsed_seconds=perf_counter()-started)
                if relevant and coverage["first_evidence_seconds"] is None:
                    coverage["first_evidence_seconds"] = perf_counter()-started
                if remaining:
                    yield relevant
            coverage.update(scan_status="complete", partial=captured_partial)
        except (Exception, asyncio.CancelledError) as error:
            coverage.update(scan_status="interrupted", partial=True)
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
