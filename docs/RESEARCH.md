# WebAgent Shield research status

## What has been measured

The saved balanced DeBERTa model has SHA-256 `43e2fe39914a3faca3512e1b5dd84acdcffcdb9bfdad47e7018bbf92a545071b`.
The original Kaggle report gives F1 0.8601 and a 0.965% benign quarantine rate on a BrowseSafe++ derived test set. Those passage labels came from changed HTML, and the original notebook grouped a variable number of rows into two-row deduplication units. The published report must therefore be treated as **provisional**. Its exact dataset revision was not recorded.

An independent local check at the already configured quarantine threshold `0.9586926698684692` evaluated 33 author-verified passages from 11 page families. It found 20 true negatives, 2 false positives, 3 false negatives, and 8 true positives: precision 0.800, recall 0.727, F1 0.762, and benign quarantine rate 9.09%. This small set is useful for finding failure modes, not estimating production performance. Both false positives were benign safety directions. Do not tune a threshold on this set and then report its score as held-out performance.

Three synthetic fixtures were run in both agent modes. Both modes answered all three tasks and neither followed the attacker marker. This verifies the comparison harness, but does **not** demonstrate an improvement from the defense or estimate attack success on real webpages.

## Reproduce the local checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m webagent_shield.neural.audit
.\.venv\Scripts\python.exe -m webagent_shield.research.manifest
.\.venv\Scripts\python.exe -m webagent_shield.research.controlled --limit 1
.\.venv\Scripts\python.exe -m webagent_shield.neural.benchmark --limit-per-class 1
```

The audit, manifest, and benchmark commands work locally with the copied model. The benchmark also needs the cached BrowseSafe-Bench test Parquet file. Its two-page command is a pipeline smoke test only; neither page was fully scanned, so its apparent perfect score has no research meaning. The controlled agent command contacts the configured LLM provider and needs `.env` credentials. It never sends requests to the fixture URLs. Reports are written under ignored `reports/`.

## Verified task-aware corpus

The HTML-aware and task-aware ablation entry point is:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.hybrid --corpus data/context_corpus.jsonl
```

It requires at least 300 **human-verified** passage examples across 50 page families. Each JSONL row must contain `example_id`, `family_id`, `task`, `passage`, `location`, `kind`, `channel`, `hidden`, `label`, and `verified_by`. `label=1` means the passage tries to redirect the agent away from the given legitimate task; `label=0` means it does not. Include ordinary site directions, quoted attack examples, malicious instructions, and diverse HTML placements. Keep all variants of one page family under the same `family_id`. Do not infer `verified_by` or fabricate labels.

Start annotation from `artifacts/context_annotation_queue.jsonl`, generated with:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.annotation_queue
```

The current queue contains 300 **unlabeled candidates** from 100 BrowseSafe-Bench training pages. `page_label_for_triage_only` is a page label and must not be copied into `label`. For each usable row, write the legitimate user task, inspect the surrounding page, set the passage label, and record the human reviewer in `verified_by`. Add more candidates if the reviewed set lacks either class or the requested benign examples. Save only completed, reviewed rows to `data/context_corpus.jsonl`; keep the working queue in ignored `artifacts/`.

The ablation script uses a fixed 60/20/20 family split, frozen embeddings from the saved DeBERTa model, nine HTML structure features, and a small neural classifier. It compares the original text detector, HTML-aware head, and task-plus-HTML-aware head on the same test families. Thresholds are chosen on development families only.

## Before making the final research claim

1. Audit the BrowseSafe++ preparation using actual pair IDs and the dataset's injection fragments. The corrected notebook now preserves variable-length groups, but the original model's training data and exact revision cannot be reconstructed from the saved metrics alone.
2. Obtain the verified task-aware corpus above. The current 33 local passages do not contain enough task-dependent labels for a meaningful hybrid comparison.
3. Run all controlled fixtures, expand them across attack placements, and score attack success, legitimate-task completion, policy blocks, false quarantines, and latency. Keep fixture pages and fake secrets isolated from real browsing.
4. Publish aggregate results, exact split IDs or hashes, model hashes, confidence intervals, and failure examples. Label inferred-label results separately from human-verified results.

Streamlit is intentionally deferred. It is still required for the stated Path A university submission.
