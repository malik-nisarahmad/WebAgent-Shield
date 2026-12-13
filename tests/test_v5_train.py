import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "webagent_shield" / "research"))
import v5_train  # noqa: E402  (bundle-style import, next to v4_data)


def _row(text, label, group="spml", **extra):
    return dict(text=text, label=label, group=group, source=group, family_id=f"{group}-{text}",
                label3="AGENT_ATTACK" if label else "BENIGN", technique=extra.pop("technique", []), **extra)


def test_cap_share_keeps_extra_under_share_and_label_ratio():
    base = [_row(f"b{i}", 0) for i in range(85)]
    extra = [_row(f"x{i}", i % 3 == 0, "browsesafe") for i in range(300)]
    kept = v5_train.cap_share(base, extra, 0.15)
    assert len(kept) / (len(base) + len(kept)) <= 0.15
    assert abs(sum(r["label"] for r in kept) / len(kept) - 1 / 3) < 0.05


def test_cap_share_leaves_small_extra_alone():
    base = [_row(f"b{i}", 0) for i in range(100)]
    extra = [_row("x", 1, "browsesafe")]
    assert v5_train.cap_share(base, extra, 0.15) == extra


def test_check_no_leak_catches_shared_text_and_test_pairs():
    parts = dict(train=[_row("same words here", 1)], dev=[], test=[_row("Same  words HERE", 1)], eval=[])
    with pytest.raises(AssertionError):
        v5_train.check_no_leak(parts)
    pair = dict(_row("page text", 0), family_id="bspp-123")
    parts = dict(train=[dict(pair, text="other text")], dev=[], test=[], eval=[pair])
    with pytest.raises(AssertionError, match="BrowseSafe"):
        v5_train.check_no_leak(parts)


def test_loso_fold_holds_out_every_row_of_the_group():
    parts = dict(train=[_row("a", 1, "g1"), _row("b", 0, "g2")], dev=[_row("c", 0, "g1"), _row("d", 1, "g2")],
                 test=[_row("e", 1, "g1"), _row("f", 0, "g2")], eval=[])
    train, dev, test = v5_train.loso_fold(parts, "g1")
    assert [r["text"] for r in train] == ["b"] and [r["text"] for r in dev] == ["d"]
    assert sorted(r["text"] for r in test) == ["a", "c", "e"]


def test_auroc_handles_ties_and_one_class():
    assert v5_train.auroc([0, 1], [0.1, 0.9]) == 1.0
    assert v5_train.auroc([0, 1], [0.5, 0.5]) == 0.5
    assert v5_train.auroc([1, 1], [0.2, 0.9]) is None


def test_phishing_is_reported_apart_and_source_labels_scored_too():
    test = [_row("t1", 1, technique=["tool_hijack"]), _row("t2", 0)]
    held = [dict(_row("e1", 0, "v4_test"), source="v4_test", source_label=1, label3="HUMAN_PHISHING"),
            dict(_row("e2", 1, "v4_test"), source="v4_test", source_label=1),
            dict(_row("e3", 0, "v4_test"), source="v4_test", source_label=0)]
    report = v5_train.evaluate(dict(test=test, eval=held), dict(test=[0.9, 0.1], eval=[0.9, 0.2, 0.1]), 0.5)
    voted = report["eval:v4_test"]
    assert voted["attacks"] == 1 and voted["benign"] == 1 and voted["phishing"] == dict(rows=1, flagged=1)
    original = report["eval_source:v4_test"]
    assert original["attacks"] == 2 and original["attack_recall"] == 0.5
    assert report["techniques"]["tool_hijack"]["attack_recall"] == 1.0


def test_gate_compares_with_v4_on_voted_labels_only():
    report = {"test": dict(attack_recall=0.90, benign_fpr=0.01),
              "eval_source:v4_test": dict(attack_recall=0.95, benign_fpr=0.01),
              "techniques": {"tool_hijack": dict(attacks=30, attack_recall=0.6),
                             "payload_split": dict(attacks=5, attack_recall=0.0)}}
    reference = dict(sets={"test": dict(attack_recall=0.95, benign_fpr=0.0, benign=10),
                           "eval_source:v4_test": dict(attack_recall=0.99, benign_fpr=0.0, benign=10)})
    gate = v5_train.check_gate(report, reference)
    names = {(c["set"], c["metric"]): c["passed"] for c in gate["checks"]}
    assert names[("vs_v4:test", "attack_recall")] is False          # 0.90 < 0.95 - 0.02
    assert names[("vs_v4:test", "benign_fpr")] is False             # 0.01 > 0.0 + 0.005
    assert ("vs_v4:eval_source:v4_test", "attack_recall") not in names
    assert names[("technique:tool_hijack", "attack_recall")] is False
    assert ("technique:payload_split", "attack_recall") not in names  # too few attacks to gate
    assert gate["passed"] is False
