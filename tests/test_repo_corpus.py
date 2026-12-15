import io
import json
import zipfile

import httpx
import pytest

from webagent_shield.research import repo_corpus as rc

SHA = "a" * 40


def make_zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(f"repo-{SHA[:7]}/{name}", text)
    return buffer.getvalue()


def test_config_is_valid_and_has_no_security_repos():
    config = rc.load_config()
    names = [r["name"].lower() for r in config["repos"]]
    assert len(names) == len(set(names)) >= 60
    assert all(r.get("sha") for r in config["repos"])
    assert not any(word in n for n in names for word in ("inject", "jailbreak", "redteam", "red-team", "garak"))


def test_bad_names_and_shas_are_rejected(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"repos": [{"name": "../etc", "group": "x"}]}))
    with pytest.raises(ValueError):
        rc.load_config(path)
    path.write_text(json.dumps({"repos": [{"name": "a/b", "group": "x", "sha": "main; rm"}]}))
    with pytest.raises(ValueError):
        rc.load_config(path)


def test_splits_are_by_repo_and_cover_each_group():
    repos = [{"name": f"o/r{i}", "group": "g1"} for i in range(10)] + [{"name": f"p/q{i}", "group": "g2"} for i in range(7)]
    split = rc.assign_splits(repos)
    assert set(split) == {r["name"] for r in repos}
    for group in ("o/", "p/"):
        values = [s for n, s in split.items() if n.startswith(group)]
        assert values.count("train") >= len(values) * 0.6 and "test" in values
    assert split == rc.assign_splits(list(reversed(repos)))     # stable


def test_sample_spreads_across_files_and_dedupes():
    passages = [{"text": f"file a passage number {i}", "path": "a.py"} for i in range(50)]
    passages += [{"text": f"file b passage number {i}", "path": "b.py"} for i in range(3)]
    passages += [{"text": "File A passage number 1", "path": "c.py"}]            # duplicate, case ignored
    chosen = rc.sample(passages, cap=10)
    assert len(chosen) == 10
    assert sum(p["path"] == "b.py" for p in chosen) == 3
    assert not any(p["path"] == "c.py" for p in chosen)


def test_extract_reads_raw_text_with_kinds():
    data = make_zip({"src/a.py": "# type: ignore[arg-type] and keep this comment readable\nx = 1\n",
                     "README.md": "A library for parsing dates and times quickly.\n",
                     "node_modules/x/index.js": "// vendored code comment that is skipped\n"})
    passages, reasons = rc.extract(data, "o/r")
    texts = {p["text"] for p in passages}
    assert "type: ignore[arg-type] and keep this comment readable" in texts    # raw, not prose-filtered
    assert "A library for parsing dates and times quickly." in texts
    assert reasons["vendored or generated folder"] == 1
    assert {p["language"] for p in passages} == {"python", "doc"}


def test_to_row_format():
    repo = {"name": "o/r", "group": "python", "sha": SHA}
    passage = {"text": "Some words here", "kind": "comment", "path": "a.py", "line": 3, "category": "code",
               "context": "normal"}
    row = rc.to_row(passage, repo, "dev")
    assert row["label"] == 0 and row["label3"] == "BENIGN" and row["split"] == "dev"
    assert row["family_id"] == "repo:o/r" and row["origin"] == f"o/r@{SHA[:12]}:a.py:3"


def test_fetch_uses_codeload_and_caches(tmp_path):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, content=b"zipbytes")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    repo = {"name": "o/r", "sha": SHA}
    assert rc.fetch(repo, tmp_path, client) == b"zipbytes"
    assert rc.fetch(repo, tmp_path, client) == b"zipbytes"
    assert calls == [f"https://codeload.github.com/o/r/zip/{SHA}"]


def test_fetch_error_status(tmp_path):
    from webagent_shield.repos.source import RepoError

    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(RepoError):
        rc.fetch({"name": "o/r", "sha": SHA}, tmp_path, client)
