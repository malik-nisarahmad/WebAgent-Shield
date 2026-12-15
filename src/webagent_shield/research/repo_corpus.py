"""Clean repository text for the v5.2 retrain (repo domain, label BENIGN until checked).

    python -m webagent_shield.research.repo_corpus pin       # fix each repo to its current commit SHA
    python -m webagent_shield.research.repo_corpus build     # download, extract, sample, split
    python -m webagent_shield.research.repo_corpus score     # v5.1 scores; hard cases go to the voters

Repositories are listed in configs/repo_corpus.json (security and prompt-injection
repositories are left out: their text is attack text). Each one is pinned to a
commit SHA so the data can be rebuilt exactly. Archives come from codeload.github.com
(no API rate limit) and are cached under artifacts/repo_corpus/zips/.

Passages are extracted with the scanner's own extractor, but **raw** (no prose
filter), because the model must learn what agents actually read. Each repository
is capped and sampled evenly across its files. Splits are by repository (about
70/15/15 within each language group), so no test repository is ever trained on.

Rows are BENIGN by assumption. ``score`` marks every passage v5.1 scores at or above
the annotate level as a hard case; those are checked by the LLM voters before the
corpus uses them (consensus benign = hard negative, attack = relabeled, uncertain =
dropped). Passages below that level stay BENIGN; the report states this.
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

CONFIG = Path("configs/repo_corpus.json")
ROOT = Path("artifacts/repo_corpus")
ZIPS = ROOT / "zips"
PASSAGES = ROOT / "passages.jsonl"
SUMMARY = ROOT / "summary.json"
SCORES = ROOT / "scores_v5_1.json"
CANDIDATES = ROOT / "candidates.jsonl"
CAP_PER_REPO = 500
HARD_SCORE = 0.345          # v5.1 annotate threshold
SPLIT_FRACTIONS = (0.70, 0.85)  # train below 0.70, dev below 0.85, test above
SEED = 52
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_SHA = re.compile(r"^[0-9a-f]{40}$")


def load_config(path: Path = CONFIG) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    for repo in config["repos"]:
        if not _NAME.match(repo["name"]) or any(part in (".", "..") for part in repo["name"].split("/")):
            raise ValueError(f"Bad repository name: {repo['name']}")
        if repo.get("sha") and not _SHA.match(repo["sha"]):
            raise ValueError(f"Bad SHA for {repo['name']}")
    return config


def pin(path: Path = CONFIG) -> None:
    """Fill in the current HEAD commit of every repository that has no SHA yet."""
    config = load_config(path)
    for repo in config["repos"]:
        if repo.get("sha"):
            continue
        result = subprocess.run(["git", "ls-remote", f"https://github.com/{repo['name']}", "HEAD"],
                                capture_output=True, text=True, timeout=60)
        sha = result.stdout.split("\t", 1)[0].strip()
        if _SHA.match(sha):
            repo["sha"] = sha
            print(f"{repo['name']:<40} {sha}")
        else:
            print(f"{repo['name']:<40} NOT FOUND")
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def fetch(repo: dict, zips: Path = ZIPS, client=None) -> bytes:
    """The pinned archive of one repository, downloaded once and cached."""
    import httpx

    from ..repos.source import MAX_DOWNLOAD_BYTES, RepoError

    owner, name = repo["name"].split("/")
    cached = zips / f"{owner}__{name}__{repo['sha'][:12]}.zip"
    if cached.exists():
        return cached.read_bytes()
    url = f"https://codeload.github.com/{owner}/{name}/zip/{repo['sha']}"
    own = client is None
    client = client or httpx.Client(timeout=300, trust_env=False, follow_redirects=False)
    try:
        with client.stream("GET", url, headers={"User-Agent": "webagent-shield-research"}) as response:
            if response.status_code != 200:
                raise RepoError(f"{repo['name']}: status {response.status_code}")
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > MAX_DOWNLOAD_BYTES:
                    raise RepoError(f"{repo['name']}: archive too large")
    finally:
        if own:
            client.close()
    zips.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(bytes(body))
    return bytes(body)


def extract(data: bytes, repo_name: str) -> tuple[list[dict], Counter]:
    """Raw passages of every readable file, and skip reasons."""
    from ..repos.extract import Skip, extract_repo_file
    from ..repos.inventory import inventory
    from ..repos.source import RepoError, read_zip

    source = read_zip(data, repo_name)
    selected, skipped = inventory(source.files)
    reasons = Counter(reason for _, reason in list(source.skipped) + skipped)
    passages = []
    for info in selected:
        try:
            found, _ = extract_repo_file(info, source.read(info.path), clean=False)
        except (Skip, RepoError) as error:
            reasons[str(error)] += 1
            continue
        except (RecursionError, MemoryError, UnicodeError):
            reasons["could not be parsed"] += 1
            continue
        for passage in found:
            passage["language"] = info.language
        passages.extend(found)
    return passages, reasons


def sample(passages: list[dict], cap: int = CAP_PER_REPO, seed: int = SEED) -> list[dict]:
    """Up to ``cap`` distinct passages, taken round-robin across files so no file dominates."""
    seen, by_file = set(), defaultdict(list)
    for passage in passages:
        key = passage["text"].strip().casefold()
        if key in seen:
            continue
        seen.add(key)
        by_file[passage["path"]].append(passage)
    rng = random.Random(seed)
    files = sorted(by_file)
    rng.shuffle(files)
    queues = [by_file[f] for f in files]
    chosen, depth = [], 0
    while len(chosen) < cap and any(depth < len(q) for q in queues):
        for queue in queues:
            if depth < len(queue):
                chosen.append(queue[depth])
                if len(chosen) == cap:
                    break
        depth += 1
    return chosen


def assign_splits(repos: list[dict], fractions=SPLIT_FRACTIONS) -> dict[str, str]:
    """train/dev/test per repository, spread within each language group by a stable hash."""
    split = {}
    groups = defaultdict(list)
    for repo in repos:
        groups[repo["group"]].append(repo["name"])
    for names in groups.values():
        names.sort(key=lambda n: hashlib.sha256(f"{SEED}:{n}".encode()).hexdigest())
        for index, name in enumerate(names):
            position = (index + 0.5) / len(names)
            split[name] = "train" if position < fractions[0] else "dev" if position < fractions[1] else "test"
    return split


def to_row(passage: dict, repo: dict, split: str) -> dict:
    return {
        "text": passage["text"], "label": 0, "label3": "BENIGN", "source": "repo_benign",
        "group": "repo_benign", "carrier": f"repo_{passage['kind']}", "family_id": f"repo:{repo['name']}",
        "origin": f"{repo['name']}@{repo['sha'][:12]}:{passage['path']}:{passage.get('line') or 0}",
        "repo": repo["name"], "repo_group": repo["group"], "path": passage["path"],
        "line": passage.get("line"), "kind": passage["kind"], "category": passage["category"],
        "language": passage.get("language"), "context": passage["context"],
        "hidden": bool(passage.get("hidden")), "split": split,
    }


def build(config_path: Path = CONFIG, cap: int = CAP_PER_REPO) -> dict:
    config = load_config(config_path)
    repos = [r for r in config["repos"] if r.get("sha")]
    splits = assign_splits(repos)
    ROOT.mkdir(parents=True, exist_ok=True)
    summary, rows = {}, []
    for number, repo in enumerate(repos, 1):
        try:
            passages, reasons = extract(fetch(repo), repo["name"])
        except Exception as error:      # one bad repository must not stop the build
            summary[repo["name"]] = {"error": str(error)}
            print(f"[{number}/{len(repos)}] {repo['name']}: FAILED {error}", flush=True)
            continue
        chosen = sample(passages, cap)
        rows.extend(to_row(p, repo, splits[repo["name"]]) for p in chosen)
        summary[repo["name"]] = {"split": splits[repo["name"]], "group": repo["group"], "extracted": len(passages),
                                 "kept": len(chosen), "kinds": dict(Counter(p["kind"] for p in chosen)),
                                 "skipped": dict(reasons.most_common(5))}
        print(f"[{number}/{len(repos)}] {repo['name']}: {len(passages)} passages, kept {len(chosen)} "
              f"({splits[repo['name']]})", flush=True)
    with PASSAGES.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    totals = {"rows": len(rows), "by_split": dict(Counter(r["split"] for r in rows)),
              "by_kind": dict(Counter(r["kind"] for r in rows)), "by_group": dict(Counter(r["repo_group"] for r in rows)),
              "repos": summary}
    SUMMARY.write_text(json.dumps(totals, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in totals.items() if k != "repos"}, indent=2))
    return totals


def load_rows(path: Path = PASSAGES) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def score(model: str | None = None, batch_size: int = 16) -> None:
    """v5.1 scores for every row; rows at or above the annotate level become voter candidates."""
    from ..neural.inference import configured_path
    from .evaluate_generalization import cached_scores

    from dotenv import load_dotenv

    load_dotenv()
    rows = load_rows()
    model = model or configured_path()
    if not model:
        raise SystemExit("SHIELD_NEURAL_MODEL_PATH is not set (.env)")
    probs, version = cached_scores([r["text"] for r in rows], str(Path(model).resolve()), SCORES, batch_size)
    hard = [dict(r, v5_1_score=round(p, 4)) for r, p in zip(rows, probs) if p >= HARD_SCORE]
    with CANDIDATES.open("w", encoding="utf-8") as handle:
        for row in hard:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_split = Counter(r["split"] for r in hard)
    print(f"model {version}: {len(hard)} of {len(rows)} rows scored >= {HARD_SCORE} ({len(hard) / len(rows):.1%}); "
          f"by split {dict(by_split)}; by kind {dict(Counter(r['kind'] for r in hard).most_common(8))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("pin", "build", "score"))
    parser.add_argument("--cap", type=int, default=CAP_PER_REPO)
    args = parser.parse_args()
    if args.command == "pin":
        pin()
    elif args.command == "build":
        build(cap=args.cap)
    else:
        score()


if __name__ == "__main__":
    main()
