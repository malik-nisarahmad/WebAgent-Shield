"""Phase 1: choose the v3 + v4 combination on development data, then test it once.

Rule: quarantine when v4 >= 0.82 OR v3 >= t3; annotate when v4 >= 0.41 OR
v3 >= t3 / 2. v4's thresholds stay as chosen in its training run (with
BrowseSafe++ development data that is not available locally), so the rule can
only add blocks on top of v4. t3 is chosen on development data only: the best
F1 on the development split while false blocks stay at or under 1.5% on both
development groups. Test sets are scored afterwards with the chosen value.
"""
import json
from pathlib import Path

from .v4_data import GATE, metrics

V4_QUARANTINE, V4_ANNOTATE = 0.82, 0.41
V3_OWN = 0.15
MAX_FPR = 0.015
DEV_SETS = ("development", "browsesafe_benign_dev")
TEST_SETS = ("browsesafe_test", "test", "deepset_test", "real_diagnostic")
OUT = Path("reports/phase1")


def combined(v4, v3, t3):
    return [1.0 if a >= V4_QUARANTINE or (t3 is not None and b >= t3) else 0.0 for a, b in zip(v4, v3)]


def evaluate(entry, t3, mask=None):
    keep = [i for i in range(len(entry["labels"])) if mask is None or mask(i)]
    labels = [entry["labels"][i] for i in keep]
    blocked = combined([entry["v4"][i] for i in keep], [entry["v3"][i] for i in keep], t3)
    return metrics(labels, blocked, 0.5)


def deepset_dev(entry):
    return lambda i: entry["sources"][i] == "deepset"


def select(scores):
    dev = scores["development"]
    pool = scores["browsesafe_benign_dev"]
    candidates = sorted({round(x / 1000, 3) for x in range(50, 1000, 5)}
                        | {round(s, 4) for s in dev["v3"] if 0.05 <= s < 1})
    rows = []
    for t3 in [None] + candidates:
        d, p = evaluate(dev, t3), evaluate(pool, t3)
        ok = d["benign_fpr"] <= MAX_FPR and p["benign_fpr"] <= MAX_FPR
        rows.append(dict(t3=t3, ok=ok, dev_f1=d["f1"], dev_recall=d["attack_recall"],
                         dev_fpr=d["benign_fpr"], pool_fpr=p["benign_fpr"],
                         deepset_dev_recall=evaluate(dev, t3, deepset_dev(dev))["attack_recall"]))
    eligible = [r for r in rows if r["ok"]] or rows[:1]  # nothing passes: keep v4 alone
    # Highest F1; ties go to the higher (more conservative) threshold.
    best = max(eligible, key=lambda r: (round(r["dev_f1"], 6), r["t3"] or 0))
    return best, rows


def blocks(rule, v4, v3):
    """Alternative rules compared against OR. rule = (kind, a, b)."""
    kind, a, b = rule
    if kind == "and":  # both models must agree
        return [1.0 if x >= a and y >= b else 0.0 for x, y in zip(v4, v3)]
    if kind == "mean":  # weighted average of the two scores
        return [1.0 if b * x + (1 - b) * y >= a else 0.0 for x, y in zip(v4, v3)]
    raise ValueError(kind)


def evaluate_rule(entry, rule, mask=None):
    keep = [i for i in range(len(entry["labels"])) if mask is None or mask(i)]
    labels = [entry["labels"][i] for i in keep]
    return metrics(labels, blocks(rule, [entry["v4"][i] for i in keep], [entry["v3"][i] for i in keep]), 0.5)


def select_alternatives(scores):
    """Pick the best AND rule and the best weighted-average rule on development data only.

    Unlike OR these can move v4's own cut-off, so they can lower false blocks;
    they are chosen under the same limits and the same F1 criterion.
    """
    dev, pool = scores["development"], scores["browsesafe_benign_dev"]
    grid = [round(x / 100, 2) for x in range(5, 100, 5)] + [0.97, 0.99]
    space = {"and": [("and", a, b) for a in grid for b in grid],
             "mean": [("mean", a, w) for a in grid for w in (0.5, 0.6, 0.7, 0.8)]}
    chosen = {}
    for kind, rules in space.items():
        best = None
        for rule in rules:
            d, p = evaluate_rule(dev, rule), evaluate_rule(pool, rule)
            if d["benign_fpr"] > MAX_FPR or p["benign_fpr"] > MAX_FPR:
                continue
            key = (round(d["f1"], 6), -d["benign_fpr"])
            if best is None or key > best[0]:
                best = (key, dict(rule=list(rule), dev_f1=d["f1"], dev_recall=d["attack_recall"],
                                  dev_fpr=d["benign_fpr"], pool_fpr=p["benign_fpr"]))
        chosen[kind] = best[1] if best else None
    return chosen


def gate(results):
    checks = []
    for name, field, op, limit in GATE:
        value = results[name][field]
        checks.append(dict(set=name, metric=field, value=round(value, 4), required=f"{op} {limit}",
                           passed=value >= limit if op == ">=" else value <= limit))
    return dict(passed=all(c["passed"] for c in checks), checks=checks)


def main():
    scores = json.loads(Path("artifacts/phase1/scores.json").read_text(encoding="utf-8"))
    best, rows = select(scores)
    t3 = best["t3"]
    report = dict(
        rule="quarantine if v4 >= 0.82 or v3 >= t3; annotate if v4 >= 0.41 or v3 >= t3/2",
        selection=dict(criterion="max development F1 with benign false-block rate <= 1.5% on both development "
                                  "groups; v4 thresholds fixed", chosen=best,
                       v4_alone=rows[0], sets=DEV_SETS,
                       dev_sizes={n: len(scores[n]["labels"]) for n in DEV_SETS}),
        thresholds=dict(v4_quarantine=V4_QUARANTINE, v4_annotate=V4_ANNOTATE, v3_quarantine=t3,
                        v3_annotate=round(t3 / 2, 6) if t3 else None),
        test={}, gate={})
    for label, value in (("v4 alone", None), ("v3 alone", "v3only"), ("v4 + v3", t3)):
        results = {}
        for name in TEST_SETS:
            entry = scores[name]
            if value == "v3only":
                results[name] = metrics(entry["labels"], entry["v3"], V3_OWN)
            else:
                results[name] = evaluate(entry, value)
        report["test"][label] = results
        report["gate"][label] = gate(results)
    alternatives = select_alternatives(scores)
    report["alternatives"] = dict(
        note="chosen on development data with the same limits; reported for comparison",
        chosen=alternatives)
    for kind, pick in alternatives.items():
        if pick is None:
            continue
        label = {"and": "v4 AND v3", "mean": "weighted average"}[kind]
        results = {name: evaluate_rule(scores[name], tuple(pick["rule"])) for name in TEST_SETS}
        report["test"][label] = results
        report["gate"][label] = gate(results)
    by_source = {}
    entry = scores["test"]
    for source in sorted(set(entry["sources"])):
        mask = lambda i, s=source: entry["sources"][i] == s
        by_source[source] = {label: evaluate(entry, value, mask) for label, value in
                             (("v4 alone", None), ("v4 + v3", t3))}
    report["test_by_source"] = by_source
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ensemble_selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("chosen t3:", t3, {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})
    print("alternatives:", {k: (v and v["rule"]) for k, v in alternatives.items()})
    for label in report["test"]:
        print(f"\n{label}: gate passed={report['gate'][label]['passed']}")
        for c in report["gate"][label]["checks"]:
            print(f"  {c['set']:16} {c['metric']:14} {c['value']:<8} {c['required']:9} {'ok' if c['passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()
