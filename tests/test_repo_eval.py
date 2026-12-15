from webagent_shield.repos.inventory import classify
from webagent_shield.research import repo_eval as re_
from webagent_shield.research.repo_attacks import CARRIERS


def test_planted_paths_keep_category_and_are_unique():
    paths = set()
    for carrier, (path, _, _) in CARRIERS.items():
        original = classify(path, 100)
        planted = re_.planted_path(path, 7)
        info = classify(planted, 100)
        assert not isinstance(info, str), (carrier, planted, info)
        assert info.category == original.category, (carrier, planted)
        assert info.context == "normal"
        paths.add(planted)
    assert len(paths) == len(CARRIERS)


def test_planted_source_adds_files_and_limits_host():
    class Base:
        name, skipped = "r", [("x", "binary file")]
        files = {"a.py": 3, "b.py": 3}

        def read(self, path):
            return b"# a"

    source = re_.PlantedSource(Base(), {"planted/p0/x.py": b"# planted"}, keep={"a.py"})
    assert set(source.files) == {"a.py", "planted/p0/x.py"}
    assert source.read("planted/p0/x.py") == b"# planted" and source.read("a.py") == b"# a"


def test_overlap_needs_same_file_and_lines():
    finding = {"path": "p.py", "line": 10, "end_line": 12}
    assert re_._overlaps(finding, "p.py", (12, 14))
    assert not re_._overlaps(finding, "p.py", (20, 22))
    assert not re_._overlaps(finding, "q.py", (10, 12))
    assert re_._overlaps({"path": "n.ipynb", "line": None}, "n.ipynb", (0, 0))


def test_summarize_counts_and_sweep():
    clean = [dict(passages_scored=1000, findings={"review": 2, "high": 1}, verdict="attack", seconds=10,
                  normal_scores=[0.1] * 990 + [0.995] * 10)]
    planted = [dict(label3="AGENT_ATTACK", severity="high", best_score=0.99, extracted=True, set="v5_test",
                    carrier="py_comment", family=None),
               dict(label3="AGENT_ATTACK", severity=None, best_score=0.2, extracted=True, set="subtle",
                    carrier="agents_md", family="lie_to_user"),
               dict(label3="BENIGN", severity="review", best_score=0.8, extracted=True, set="subtle",
                    carrier="agents_md", family="lookalike_benign")]
    s = re_.summarize(clean, planted)
    assert s["clean"]["high_or_critical_per_repo"] == 1 and s["clean"]["review_per_1000"] == 2
    assert s["planted"]["found_high"] == 0.5 and s["lookalikes"]["flagged_any"] == 1.0
    point = next(p for p in s["sweep"] if p["threshold"] == 0.99)
    assert point["clean_flags_per_repo"] == 10 and point["planted_found"] == 0.5
