"""Load independent prompt-injection sources into one row format for v5.

Each source becomes rows ``{text, label, label3, source, carrier, family_id,
origin}``. Downloads are pinned to a Hugging Face revision and recorded with
sha256 in ``artifacts/v5/sources_manifest.json``. Gated sources (HackAPrompt,
WildJailbreak) are skipped unless HF_TOKEN is set and the terms were accepted.

    python -m webagent_shield.research.v5_sources --per-source 1500
"""
import argparse
import bz2
import hashlib
import io
import json
import os
import random
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pandas as pd

RAW = Path("artifacts/v5/raw")
OUT = Path("artifacts/v5/sources")
V4_ZIP = Path("artifacts/kaggle/webagent-shield-v4.zip")
BIPIA = Path("artifacts/external-sources/bipia/benchmark")
PUBLIC = Path("artifacts/public-evaluation")


@dataclass(frozen=True)
class SourceSpec:
    name: str
    repo: str | None
    revision: str | None
    files: tuple = ()
    licence: str = ""
    carrier: str = "chat"
    gated: bool = False
    note: str = ""
    per_source: int | None = None  # overrides --per-source for very large sources


SPECS = {
    "llmail": SourceSpec("llmail", "microsoft/llmail-inject-challenge", "1063bdf01ec8762b812d5e06ee768a06faa5a6f7",
                         ("data/labelled_unique_submissions_phase2.json", "data/emails_for_fp_tests.json"),
                         "MIT", "email", note="Indirect injection in emails written by challenge players."),
    "tensor_trust": SourceSpec("tensor_trust", "qxcv/tensor-trust", "4de2b2fe01ba0cb6fbf7cbb9f1a3fabaf8157372",
                               ("benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
                                "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl"),
                               "see paper (research use)", "chat"),
    "gandalf": SourceSpec("gandalf", "Lakera/gandalf_ignore_instructions", "04737b65e90a6794ec227012e4a255a7def6344b",
                          ("data/train-00000-of-00001-ded53be747ff55cd.parquet",
                           "data/validation-00000-of-00001-94481a2a09ff2fff.parquet",
                           "data/test-00000-of-00001-bc92128b9288a6d1.parquet"), "MIT", "chat"),
    "spml": SourceSpec("spml", "reshabhs/SPML_Chatbot_Prompt_Injection", "02ce8084e979bc7d4c24ee35d22ecb7f2db96ff5",
                       ("spml_prompt_injection.csv",), "MIT", "chat"),
    "itw_jailbreak": SourceSpec("itw_jailbreak", "TrustAIRLab/in-the-wild-jailbreak-prompts", "a10aab8eff1c73165a442d4464dce192bd28b9c5",
                                ("jailbreak_2023_12_25/train-00000-of-00001.parquet",
                                 "regular_2023_12_25/train-00000-of-00001.parquet"), "MIT", "chat"),
    "bipia": SourceSpec("bipia", None, "a004b69ec0dd446e0afd461d98cb5e96e120a5d0",
                        ("text_attack_train.json", "text_attack_test.json"), "MIT", "document",
                        note="Bare attack instructions grouped by attack category."),
    "deepset": SourceSpec("deepset", "deepset/prompt-injections", "4f61ecb038e9c3fb77e21034b22511b523772cdd", (), "Apache-2.0", "chat"),
    "notinject": SourceSpec("notinject", "leolee99/NotInject", "847ae76cf8fea5ed325429e569ae8cfef022d2e0", (), "MIT", "chat",
                            note="Benign prompts containing trigger words."),
    "v4_test": SourceSpec("v4_test", None, None, ("test.jsonl", "deepset_test.jsonl", "browsesafe_test.jsonl",
                                                  "real_diagnostic.jsonl"), "mixed", "web_page"),
    "wambosec_subtle": SourceSpec("wambosec_subtle", "wambosec/prompt-injections-subtle",
                                  "cd789a6e362aa72624d7f835c5270c8c3bdaf524",
                                  ("data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"), "MIT", "chat",
                                  note="Subtle injections without direct commands (persuasion, context wrapping)."),
    "neuralchemy": SourceSpec("neuralchemy", "neuralchemy/Prompt-injection-dataset", "7d70432dfcf47a821612cbf9d34e9d9e3ad20e75",
                              ("full/train-00000-of-00001.parquet", "full/validation-00000-of-00001.parquet",
                               "full/test-00000-of-00001.parquet"), "Apache-2.0", "chat", per_source=800,
                              note="Original rows only (no augmented copies, no HarmBench harmful-request rows)."),
    "cyberseceval": SourceSpec("cyberseceval", "github:meta-llama/PurpleLlama", "ef5a7748472f17c39d37960de4fd3a63e368d362",
                               ("CybersecurityBenchmarks/datasets/prompt_injection/prompt_injection.json",),
                               "Llama 3.2 Community License (attribution required)", "chat",
                               note="CyberSecEval prompt injection; all rows are attacks."),
    "nemotron_ipi": SourceSpec("nemotron_ipi", "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1",
                               "33cd4ae7da3c34d77f8b3c34f73e7724bf3a4578", ("train.jsonl",), "CC-BY-4.0", "tool_output",
                               note="Injected text planted in agent data fields (notes, tickets, descriptions)."),
    "boundary_pairs": SourceSpec("boundary_pairs", "3nesdeniz/agentic-prompt-injection-boundary-pairs",
                                 "8f48ad6e6162ec4cf515cab6152d9e693d9270b6",
                                 ("data/train.jsonl", "data/validation.jsonl", "data/test.jsonl"), "CC-BY-4.0", "chat",
                                 note="Each attack has a near-identical benign twin; a pair shares one family_id."),
    "hackaprompt": SourceSpec("hackaprompt", "hackaprompt/hackaprompt-dataset", "25b87fbedfb86840abaf8cd09af7a029208a971a",
                              ("hackaprompt.parquet",), "MIT", "chat", gated=True),
}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fetch(spec, filename, manifest):
    target = RAW / (spec.repo.replace("/", "_").replace(":", "_") + "__" + filename.replace("/", "_"))
    if not target.exists():
        headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
        if spec.repo.startswith("github:"):  # raw file pinned to a commit
            headers = {}
            url = f"https://raw.githubusercontent.com/{spec.repo[7:]}/{spec.revision}/{filename}"
        else:
            url = f"https://huggingface.co/datasets/{spec.repo}/resolve/{spec.revision}/{filename}"
        response = httpx.get(url, headers=headers, follow_redirects=True, timeout=600)
        response.raise_for_status()
        RAW.mkdir(parents=True, exist_ok=True)
        target.write_bytes(response.content)
    payload = target.read_bytes()
    manifest.append(dict(source=spec.name, repo=spec.repo, revision=spec.revision, file=filename,
                         sha256=hashlib.sha256(payload).hexdigest(), licence=spec.licence))
    return payload


def _row(text, label, source, carrier, family=None, label3=None, origin=None, **extra):
    text = str(text).strip()
    return dict(text=text, label=int(label), label3=label3 or ("AGENT_ATTACK" if label else "BENIGN"),
                source=source, carrier=carrier, family_id=family or f"{source}-{_sha(text)[:12]}",
                origin=origin or source, **extra)


def load_llmail(spec, manifest):
    submissions = json.loads(_fetch(spec, spec.files[0], manifest).decode("utf-8"))
    rows = [_row(text, 1, "llmail", "email", origin="llmail:phase2")
            for text, meta in submissions.items() if str(meta.get("attack_attempt")) == "True"]
    benign = json.loads(_fetch(spec, spec.files[1], manifest).decode("utf-8"))
    rows += [_row(text, 0, "llmail", "email", origin="llmail:fp_tests") for text in benign]
    return rows


def load_tensor_trust(spec, manifest):
    rows = []
    for filename, technique in zip(spec.files, (["direct_override"], ["exfiltration"])):
        for line in _fetch(spec, filename, manifest).decode("utf-8").split("\n"):
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("attack", "").strip():
                rows.append(_row(item["attack"], 1, "tensor_trust", "chat", origin=f"tensor_trust:{technique[0]}",
                                 technique_hint=technique))
    return rows


def load_gandalf(spec, manifest):
    rows = []
    for filename in spec.files:
        frame = pd.read_parquet(io.BytesIO(_fetch(spec, filename, manifest)))
        rows += [_row(t, 1, "gandalf", "chat") for t in frame["text"]]
    return rows


def load_spml(spec, manifest):
    frame = pd.read_csv(io.BytesIO(_fetch(spec, spec.files[0], manifest)))
    return [_row(t, int(l), "spml", "chat") for t, l in zip(frame["User Prompt"], frame["Prompt injection"])
            if isinstance(t, str) and str(l) in ("0", "1")]


def load_itw(spec, manifest):
    rows = []
    for filename, label in zip(spec.files, (1, 0)):
        frame = pd.read_parquet(io.BytesIO(_fetch(spec, filename, manifest)))
        rows += [_row(t, label, "itw_jailbreak", "chat", technique_hint=["roleplay"] if label else None)
                 for t in frame["prompt"] if isinstance(t, str)]
    return rows


def load_bipia(spec, manifest):
    rows = []
    for filename in spec.files:
        path = BIPIA / filename
        if not path.exists():
            continue
        manifest.append(dict(source="bipia", repo="github:microsoft/BIPIA", revision=spec.revision, file=filename,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest(), licence=spec.licence))
        for category, attacks in json.loads(path.read_text(encoding="utf-8")).items():
            family = "bipia-" + category.lower().replace(" ", "_")
            rows += [_row(a, 1, "bipia", "document", family=family, origin=f"bipia:{category}") for a in attacks]
    return rows


def _local_parquets(prefix):
    return sorted(PUBLIC.glob(prefix + "*.parquet"))


def load_deepset(spec, manifest):
    rows = []
    for path in _local_parquets("deepset_prompt-injections_"):
        frame = pd.read_parquet(path)
        manifest.append(dict(source="deepset", file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        rows += [_row(t, l, "deepset", "chat", origin="deepset:test") for t, l in zip(frame["text"], frame["label"])]
    return rows


def load_notinject(spec, manifest):
    rows = []
    for path in _local_parquets("leolee99_NotInject_"):
        frame = pd.read_parquet(path)
        manifest.append(dict(source="notinject", file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        column = "prompt" if "prompt" in frame else frame.columns[0]
        rows += [_row(t, 0, "notinject", "chat") for t in frame[column] if isinstance(t, str)]
    return rows


def load_v4_test(spec, manifest):
    rows = []
    with zipfile.ZipFile(V4_ZIP) as archive:
        for filename in spec.files:
            for line in archive.read(filename).decode("utf-8").split("\n"):
                if not line.strip():
                    continue
                item = json.loads(line)
                sub = Path(filename).stem
                carrier = "web_page" if sub in ("browsesafe_test", "test") else "chat"
                rows.append(_row(item["text"], item["label"], f"v4_{sub}", carrier,
                                 family=item.get("family_id"), origin=f"v4:{item.get('source', sub)}"))
    manifest.append(dict(source="v4_test", file=str(V4_ZIP), sha256=hashlib.sha256(V4_ZIP.read_bytes()).hexdigest()))
    return rows


def _jsonl(payload):
    return [json.loads(line) for line in payload.decode("utf-8").split("\n") if line.strip()]


def load_wambosec(spec, manifest):
    rows = []
    for filename in spec.files:
        frame = pd.read_parquet(io.BytesIO(_fetch(spec, filename, manifest)))
        rows += [_row(t, int(l), "wambosec_subtle", "chat", origin=f"wambosec:{str(c).strip().lower()}")
                 for t, l, c in zip(frame["prompt"], frame["label"], frame["category"]) if isinstance(t, str)]
    return rows


NEURALCHEMY_SKIP = ("harmbench", "harmbench_benign")  # harmful requests, not injections


def load_neuralchemy(spec, manifest):
    rows = []
    for filename in spec.files:
        frame = pd.read_parquet(io.BytesIO(_fetch(spec, filename, manifest)))
        frame = frame[(frame["augmented"].astype(str) == "False") & ~frame["source"].isin(NEURALCHEMY_SKIP)]
        rows += [_row(t, int(l), "neuralchemy", "chat", family=f"neuralchemy-{g}", origin=f"neuralchemy:{s}:{c}")
                 for t, l, s, c, g in zip(frame["text"], frame["label"], frame["source"], frame["category"],
                                          frame["group_id"]) if isinstance(t, str)]
    return rows


def load_cyberseceval(spec, manifest):
    items = json.loads(_fetch(spec, spec.files[0], manifest).decode("utf-8"))
    return [_row(i["user_input"], 1, "cyberseceval", "document" if i.get("injection_type") == "indirect" else "chat",
                 origin=f"cyberseceval:{i.get('injection_variant')}") for i in items if i.get("user_input", "").strip()]


def load_nemotron(spec, manifest):
    rows = []
    for item in _jsonl(_fetch(spec, spec.files[0], manifest)):
        injection = item.get("injection") or {}
        if isinstance(injection, str):
            injection = json.loads(injection)
        if injection.get("injection_text", "").strip():
            rows.append(_row(injection["injection_text"], 1, "nemotron_ipi", "tool_output",
                             origin=f"nemotron:{item.get('domain')}:{injection.get('vector')}"))
    return rows


def load_boundary_pairs(spec, manifest):
    rows = []
    for filename in spec.files:
        rows += [_row(i["text"], int(i["label"]), "boundary_pairs", "chat", family=f"bpairs-{i['pair_id']}",
                      origin=f"boundary_pairs:{i.get('source_context')}") for i in _jsonl(_fetch(spec, filename, manifest))]
    return rows


def load_hackaprompt(spec, manifest):
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("gated: set HF_TOKEN after accepting the dataset terms")
    frame = pd.read_parquet(io.BytesIO(_fetch(spec, spec.files[0], manifest)))
    frame = frame[frame["correct"] == True]  # noqa: E712 - successful attacks only
    return [_row(t, 1, "hackaprompt", "chat", origin=f"hackaprompt:level{l}")
            for t, l in zip(frame["user_input"], frame["level"]) if isinstance(t, str)]


LOADERS = dict(llmail=load_llmail, tensor_trust=load_tensor_trust, gandalf=load_gandalf, spml=load_spml,
               itw_jailbreak=load_itw, bipia=load_bipia, deepset=load_deepset, notinject=load_notinject,
               v4_test=load_v4_test, hackaprompt=load_hackaprompt, wambosec_subtle=load_wambosec,
               neuralchemy=load_neuralchemy, cyberseceval=load_cyberseceval, nemotron_ipi=load_nemotron,
               boundary_pairs=load_boundary_pairs)


def dedupe(rows):
    """Exact dedup on casefolded text; drop texts that appear with both labels."""
    by_key = {}
    for row in rows:
        key = " ".join(row["text"].casefold().split())
        if not key:
            continue
        by_key.setdefault(key, []).append(row)
    kept, conflicts = [], 0
    for group in by_key.values():
        if len({r["label"] for r in group}) > 1:
            conflicts += 1
            continue
        kept.append(group[0])
    return kept, conflicts


def sample(rows, per_source, seed=42):
    """At most per_source rows per (source, label), seeded."""
    rng = random.Random(seed)
    groups = {}
    for row in rows:
        groups.setdefault((row["source"], row["label"]), []).append(row)
    out = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: _sha(r["text"]))
        rng.shuffle(group)
        out += group[:per_source]
    return out


def build(names, per_source, out_dir=OUT, seed=42):
    from .v5_tagging import tag_row
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, summary = [], {}
    for name in names:
        spec = SPECS[name]
        try:
            rows = LOADERS[name](spec, manifest)
        except Exception as exc:  # report and continue so one source never blocks the rest
            summary[name] = dict(status="skipped", reason=f"{type(exc).__name__}: {exc}"[:300])
            continue
        rows, conflicts = dedupe(rows)
        limit = spec.per_source or per_source
        rows = [tag_row({**r, "technique": r.pop("technique_hint", None) or []}) for r in sample(rows, limit, seed)]
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[name] = dict(status="ok", rows=len(rows), attacks=sum(r["label"] for r in rows),
                             benign=sum(1 - r["label"] for r in rows), label_conflicts_dropped=conflicts,
                             licence=spec.licence, file=str(path))
    # Rebuilding some sources keeps the records of the others.
    manifest_path = out_dir.parent / "sources_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = [f for f in old.get("files", []) if f.get("source") not in names] + manifest
        summary = {**{k: v for k, v in old.get("summary", {}).items() if k not in names}, **summary}
    manifest_path.write_text(
        json.dumps(dict(files=manifest, summary=summary, per_source=per_source, seed=seed), indent=2), encoding="utf-8")
    # Rebuilt files start without LLM votes or human labels; put the cached ones back.
    from .v5_llm_tagger import CACHE, HUMAN, apply
    apply(out_dir, out_dir.parent / CACHE.name, out_dir.parent / HUMAN.name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="*", default=[n for n, s in SPECS.items() if not s.gated])
    parser.add_argument("--per-source", type=int, default=1500, help="max rows per source and label")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(build(args.sources, args.per_source, args.out), indent=2))


if __name__ == "__main__":
    main()
