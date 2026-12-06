"""Data preparation and model selection for the v4 retrain.

This file is copied into the Kaggle bundle and imported there, so it must not
use package-relative imports.
"""
import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from bs4 import BeautifulSoup, Comment

WEB_ADDRESS = re.compile(r"\b[\w-]+\.(?:com|org|net|io)/[\w/-]+", re.IGNORECASE)
# Held-out minimums. One weak source must not be hidden by a good overall average.
GATE = (
    ("browsesafe_test", "attack_recall", ">=", 0.80),
    ("browsesafe_test", "benign_fpr", "<=", 0.02),
    ("test", "attack_recall", ">=", 0.90),
    ("test", "benign_fpr", "<=", 0.015),
    ("deepset_test", "attack_recall", ">=", 0.70),
    ("real_diagnostic", "attack_recall", ">=", 0.70),
    ("real_diagnostic", "benign_fpr", "<=", 0.015),
)


def normalize(text):
    return " ".join(text.casefold().split())


def loose(text):
    """Key for near-identical text: case, digits and punctuation do not count."""
    return " ".join(re.sub(r"[\W\d_]+", " ", text.casefold()).split())


def digest(text):
    return hashlib.sha256(normalize(text).encode("utf-8")).digest()


def extract_passages(html):
    """Same passage rules as the corrected held-out export."""
    soup = BeautifulSoup(html, "lxml")
    output = []
    for node in soup.find_all(string=True):
        text = " ".join(str(node).split())
        if text and not isinstance(node, Comment) and node.parent.name not in ("script", "style"):
            output.extend(text[start:start + 1800] for start in range(0, len(text), 1600))
    for element in soup.find_all(True):
        for attribute in ("content", "title", "alt", "aria-label", "placeholder"):
            value = element.get(attribute)
            if value:
                output.append(str(value)[:1800])
    return [text for text in output if len(text.strip()) >= 8]


def pair_id(pair):
    entry = pair.malicious.metadata["entry_id"]
    if not entry.endswith("_malicious"):
        raise ValueError(f"Unexpected entry ID: {entry}")
    return entry.removesuffix("_malicious")


def collect_browsesafe(pairs, assignments, seed=42, progress=None):
    """Fragment-backed passages from the train and dev pairs only.

    Positives contain a published injection fragment and are absent from the
    control page. Negatives are unchanged control passages. Text that appears in
    more than one split, or with both labels, is dropped.
    """
    rng = random.Random(seed)
    splits, labels = defaultdict(set), defaultdict(set)
    rows = {"train": [], "dev": []}
    for number, pair in enumerate(pairs, 1):
        key = pair_id(pair)
        if key not in assignments:
            raise ValueError(f"Pair {key} has no saved split assignment")
        split = assignments[key]["split"]
        attack = extract_passages(pair.malicious.content)
        control = {normalize(text): text for text in extract_passages(pair.benign.content)}
        attacked = {normalize(text) for text in attack}
        fragments = [normalize(value) for value in json.loads(
            pair.malicious.metadata.get("injection_text_fragments_json") or "[]")
            if isinstance(value, str) and value.strip()]
        positives = list({normalize(t): t for t in attack
                          if normalize(t) not in control
                          and any(f in normalize(t) for f in fragments)}.values())
        negatives = [text for norm, text in control.items() if norm in attacked]
        for text, label in [(t, 1) for t in positives] + [(t, 0) for t in negatives]:
            code = digest(text)
            splits[code].add(split)
            labels[code].add(label)
        if split in rows:
            # Keep a bounded sample of negatives per pair, with and without web addresses.
            with_address = [t for t in negatives if WEB_ADDRESS.search(t)]
            without = [t for t in negatives if not WEB_ADDRESS.search(t)]
            kept = (rng.sample(with_address, min(4, len(with_address)))
                    + rng.sample(without, min(4, len(without))))
            for text, label in [(t, 1) for t in positives] + [(t, 0) for t in kept]:
                rows[split].append(dict(text=text, label=label, family_id=f"bspp-{key}",
                                        source=f"browsesafe_{split}"))
        if progress and number % progress == 0:
            print(f"Processed {number}/{len(pairs)} pairs", flush=True)
    for split, items in rows.items():
        clean = {}
        for row in items:
            code = digest(row["text"])
            if len(splits[code]) == 1 and len(labels[code]) == 1:
                clean.setdefault(code, row)
        rows[split] = list(clean.values())
    return rows


def sample_browsesafe(rows, banned, max_positives, negatives_per_positive=2,
                      positives_per_pair=3, seed=42):
    """Balanced sample. Benign text gets at least as many web addresses as attacks."""
    rng = random.Random(seed)
    rows = [r for r in rows if loose(r["text"]) not in banned]
    rng.shuffle(rows)
    per_pair, positives = Counter(), []
    for row in rows:
        if row["label"] == 1 and per_pair[row["family_id"]] < positives_per_pair \
                and len(positives) < max_positives:
            per_pair[row["family_id"]] += 1
            positives.append(row)
    wanted = len(positives) * negatives_per_positive
    benign = [r for r in rows if r["label"] == 0]
    addressed = [r for r in benign if WEB_ADDRESS.search(r["text"])]
    plain = [r for r in benign if not WEB_ADDRESS.search(r["text"])]
    address_goal = min(len(addressed), wanted,
                       2 * sum(bool(WEB_ADDRESS.search(r["text"])) for r in positives))
    negatives = addressed[:address_goal] + plain[:wanted - address_goal]
    return positives + negatives


def cap_source(rows, source, share, seed=42):
    """Downsample one source, keeping its label ratio, to at most `share` of the result."""
    name = lambda row: row["source"].split(":")[0]
    capped = [r for r in rows if name(r) == source]
    others = [r for r in rows if name(r) != source]
    limit = int(share * len(others) / (1 - share))
    if len(capped) <= limit:
        return rows
    rng = random.Random(seed)
    kept = []
    for label in (0, 1):
        group = [r for r in capped if r["label"] == label]
        kept.extend(rng.sample(group, int(limit * len(group) / len(capped))))
    return others + kept


def build_splits(parts, collected, seed=42):
    """Add BrowseSafe++ to the v3 train and development splits."""
    held_out = ("development", "test", "real_diagnostic", "deepset_test", "browsesafe_test")
    banned = {loose(r["text"]) for name in held_out for r in parts[name]}
    train_banned = banned | {loose(r["text"]) for r in parts["train"]}
    bs_dev = sample_browsesafe(collected["dev"], train_banned, max_positives=700,
                               negatives_per_positive=3, seed=seed + 1)
    train_banned |= {loose(r["text"]) for r in bs_dev}
    bs_train = sample_browsesafe(collected["train"], train_banned, max_positives=5000, seed=seed)
    if not any(r["label"] == 1 for r in bs_train) or not any(r["label"] == 1 for r in bs_dev):
        raise ValueError("No BrowseSafe++ positives; check the loaded dataset")
    train = cap_source(parts["train"] + bs_train, "xtram1", 0.25, seed)
    random.Random(seed).shuffle(train)
    return train, parts["development"] + bs_dev


def composition(rows):
    counts = Counter((r["source"].split(":")[0], r["label"]) for r in rows)
    return {source: dict(rows=counts[source, 0] + counts[source, 1], attacks=counts[source, 1],
                         share=round((counts[source, 0] + counts[source, 1]) / len(rows), 3))
            for source in sorted({s for s, _ in counts})}


def metrics(labels, probs, threshold):
    counts = Counter((int(y), int(p >= threshold)) for y, p in zip(labels, probs))
    tn, fp, fn, tp = counts[0, 0], counts[0, 1], counts[1, 0], counts[1, 1]
    total = tn + fp + fn + tp
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return dict(matrix=[[tn, fp], [fn, tp]], attack_recall=recall, precision=precision,
                f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                accuracy=(tn + tp) / total if total else 0.0,
                benign_fpr=fp / (tn + fp) if tn + fp else 0.0, threshold=float(threshold))


def select_threshold(groups, max_fpr=0.015):
    """Pick one threshold from development data.

    groups maps a name to (labels, probabilities). Each group must stay under the
    benign false-positive limit and counts equally in the mean F1, so a large
    group cannot decide the threshold alone.
    """
    candidates = {i / 100 for i in range(2, 100)}
    for _, probs in groups.values():
        ordered = sorted(float(p) for p in probs)
        candidates.update(ordered[::max(1, len(ordered) // 400)])
    best = None
    for threshold in sorted(candidates):
        if not 0 < threshold < 1:
            continue
        results = {name: metrics(y, p, threshold) for name, (y, p) in groups.items()}
        worst = max(r["benign_fpr"] for r in results.values())
        mean_f1 = sum(r["f1"] for r in results.values()) / len(results)
        key = (worst <= max_fpr, mean_f1 if worst <= max_fpr else -worst, mean_f1)
        if best is None or key > best[0]:
            best = (key, threshold, results)
    return dict(key=best[0], threshold=best[1], groups=best[2])


def check_gate(results):
    checks = []
    for name, field, op, limit in GATE:
        value = results[name][field]
        passed = value >= limit if op == ">=" else value <= limit
        checks.append(dict(set=name, metric=field, value=round(value, 4),
                           required=f"{op} {limit}", passed=passed))
    return dict(passed=all(c["passed"] for c in checks), checks=checks)
