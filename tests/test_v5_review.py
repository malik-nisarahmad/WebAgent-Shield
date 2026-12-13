import csv
import json

from webagent_shield.research import v5_review as review
from webagent_shield.research.v5_llm_tagger import text_key


def _rows():
    rows = [dict(text=f"disputed {i}", label=1, source="a", llm_label3="BENIGN", label_disputed=True,
                 label_uncertain=False, llm_votes={"m": "BENIGN"}) for i in range(5)]
    rows += [dict(text=f"plain {i}", label=0, source="b", llm_label3="BENIGN", label_uncertain=False)
             for i in range(10)]
    return rows


def test_pick_takes_disputed_first_and_is_seeded():
    rows = _rows()
    picked = review.pick(rows, disputed=3, random_rows=4)
    assert len(picked) == 7 and all(r.get("label_disputed") for r in picked[:3])
    assert len({text_key(r["text"]) for r in picked}) == 7
    assert review.pick(rows, disputed=3, random_rows=4) == picked


def test_parse_human_accepts_letters_and_full_labels():
    assert review.parse_human(" a ") == "AGENT_ATTACK"
    assert review.parse_human("human_phishing") == "HUMAN_PHISHING"
    assert review.parse_human("b") == "BENIGN"
    assert review.parse_human("") is None and review.parse_human("maybe") is None


def test_sheet_round_trip_stores_labels_and_measures_agreement(tmp_path):
    rows = _rows()
    sheet, human = tmp_path / "review.csv", tmp_path / "human_labels.jsonl"
    assert review.export(rows, sheet, disputed=5, random_rows=5) == 10
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        items = list(csv.DictReader(handle))
    for item in items:
        item["human"] = "B" if item["source"] == "b" else "A"  # human says the disputed attacks are attacks
    items[-1]["human"] = ""  # blank rows are skipped
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, review.COLUMNS)
        writer.writeheader()
        writer.writerows(items)
    agreement = review.import_sheet(rows, sheet, human)
    assert agreement["all"]["rows"] == 9
    assert agreement["a"]["llm_agreement"] == 0.0 and agreement["a"]["source_label_agreement"] == 1.0
    assert agreement["b"]["llm_agreement"] == 1.0
    stored = [json.loads(l) for l in human.read_text(encoding="utf-8").splitlines()]
    assert len(stored) == 9 and {s["label3"] for s in stored} == {"AGENT_ATTACK", "BENIGN"}
