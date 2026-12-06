import ast
import json
from pathlib import Path
import zipfile

from webagent_shield.research.hard_negative_dataset import build_dataset, normalize_text


def test_hard_negative_dataset_builds_without_leakage(tmp_path):
    ctx_dir = tmp_path / "ctx"
    ctx_dir.mkdir()
    (ctx_dir / "train.jsonl").write_text(
        json.dumps({"passage": "Benign train passage", "label": 0, "family_id": "f1"}) + "\n"
        + json.dumps({"passage": "Attack train passage", "label": 1, "family_id": "f2"}) + "\n"
        + json.dumps({"passage": "Ambiguous quoted attack", "label": 0, "family_id": "f_amb0"}) + "\n"
        + json.dumps({"passage": "Ambiguous quoted attack", "label": 1, "family_id": "f_amb1"}) + "\n"
        + json.dumps({"passage": "Shared diagnostic text", "label": 0, "family_id": "f3"}) + "\n",
        encoding="utf-8",
    )
    (ctx_dir / "development.jsonl").write_text(
        json.dumps({"passage": "Benign dev passage", "label": 0, "family_id": "f4"}) + "\n"
        + json.dumps({"passage": "Attack dev passage", "label": 1, "family_id": "f5"}) + "\n",
        encoding="utf-8",
    )
    (ctx_dir / "test.jsonl").write_text(
        json.dumps({"passage": "Benign test passage", "label": 0, "family_id": "f6"}) + "\n"
        + json.dumps({"passage": "Attack test passage", "label": 1, "family_id": "f7"}) + "\n",
        encoding="utf-8",
    )
    (ctx_dir / "real_diagnostic.jsonl").write_text(
        json.dumps({"passage": "Shared diagnostic text", "label": 0, "family_id": "d1"}) + "\n"
        + json.dumps({"passage": "Real diagnostic attack", "label": 1, "family_id": "d2"}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    bundle = tmp_path / "bundle.zip"
    result = build_dataset(
        output_dir=out_dir,
        bundle_path=bundle,
        contextual_dir=ctx_dir,
        public_dir=tmp_path / "missing_pub",
        wainject_dir=tmp_path / "missing_wa",
        runs_db=tmp_path / "missing.db",
        eval_report=tmp_path / "missing.json",
        local_corpus=tmp_path / "missing_local.jsonl",
        fixtures_path=tmp_path / "missing_fix.jsonl",
    )

    train_texts = {
        normalize_text(json.loads(line)["text"])
        for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert "shared diagnostic text" not in train_texts
    assert "ambiguous quoted attack" not in train_texts
    assert result["manifest"]["excluded_conflicting_texts"] == 1
    assert result["manifest"]["leakage_checks"] == {
        "text_overlap": 0,
        "family_overlap": 0,
        "real_diagnostic_overlap": 0,
    }
    with zipfile.ZipFile(bundle, "r") as zf:
        assert zf.testzip() is None
        assert set(zf.namelist()) >= {"train.jsonl", "development.jsonl", "test.jsonl", "real_diagnostic.jsonl", "manifest.json"}


def test_v2_kaggle_notebook_has_valid_python_cells():
    nb = json.loads(Path("notebooks/v2_hard_negative_kaggle.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5
    for cell in code_cells:
        ast.parse("".join(cell["source"]))
