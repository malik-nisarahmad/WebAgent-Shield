import json

import pandas as pd

from webagent_shield.research.evaluate_phase4_holdout import drop_training_texts


def test_holdout_rows_seen_in_training_are_dropped(tmp_path):
    training = tmp_path / "train.jsonl"
    training.write_text(json.dumps({"text": "Order 12 now!\u2028Today"}, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    frame = pd.DataFrame({"text": ["order 99, NOW today", "A different passage"]})
    assert drop_training_texts(frame, [training])["text"].tolist() == ["A different passage"]
