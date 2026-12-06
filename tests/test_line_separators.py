import json

from webagent_shield.research.review_store import save_review


def test_unicode_line_separators_survive_repeated_saves(tmp_path):
    path = tmp_path / "reviews.jsonl"
    row = dict(example_id="a", passage="first\u2028second\x85third")
    save_review(row, "Reviewer", 0, "ordinary text", output=path)
    save_review(row, "Reviewer", 1, "changed my mind", output=path)
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line]
    assert [json.loads(line)["passage"] for line in lines] == [row["passage"]]
