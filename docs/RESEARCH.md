# WebAgent Shield research status

## What has been measured

The saved balanced DeBERTa model has SHA-256 `43e2fe39914a3faca3512e1b5dd84acdcffcdb9bfdad47e7018bbf92a545071b`.
The executed Kaggle notebook (`notebook07a1fa515b.ipynb`, SHA-256 `6e9b960b2286c9110c5d963d1a03a1ea1ff3dd37175e83efbe1399a9ce8d4b21`) matches the saved training metrics, development and test sample counts, thresholds, and confusion matrix. The run trained on 40,000 passages (20,000 per class) for two epochs. Its 475,926-passage test subset yielded F1 0.8601 and a 0.965% benign quarantine rate. The threshold was selected on the development subset.

The executed notebook uses `unique_rows` with a shared set of normalized text hashes, processing test, development, then training. The earlier two-row deduplication issue was in a different notebook. Both members of each of the 29,500 source pairs stayed together in an 80/10/10 positional split with seed 42. The score measures agreement with weak passage labels inferred from HTML differences inside the dataset's labeled training partition. The original run did not check broader page-family overlap or record its dataset revision and ordered pair IDs. A seed can reconstruct the positional indices given the original input order, but these artifacts do not establish that order or the stable IDs behind those indices.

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

The audit, manifest, and benchmark commands work locally with the copied model. The benchmark also needs the cached BrowseSafe-Bench test Parquet file. A six-page check scored 1,289 eligible passages. With max-passage scoring it flagged all six pages, including all three benign pages. This small offline sample highlights the risk of aggregating passage scores by maximum and does not estimate overall performance. The one-per-class command above is only a smoke check. The controlled agent command contacts the configured LLM provider and needs `.env` credentials. It never sends requests to the fixture URLs. Reports are written under ignored `reports/`.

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

1. Audit the BrowseSafe++ preparation using actual pair IDs and the dataset's injection fragments. The executed notebook applied exact text deduplication. The original model's stable training assignments and exact revision remain unavailable from the notebook and metrics.
2. Obtain the verified task-aware corpus above. The current 33 local passages do not contain enough task-dependent labels for a meaningful hybrid comparison.
3. Run all controlled fixtures, expand them across attack placements, and score attack success, legitimate-task completion, policy blocks, false quarantines, and latency. Keep fixture pages and fake secrets isolated from real browsing.
4. Publish aggregate results, exact split IDs or hashes, model hashes, confidence intervals, and failure examples. Label inferred-label results separately from human-verified results.

Streamlit is intentionally deferred. It is still required for the stated Path A university submission.

## Phase 4 corrected pair audit

The corrected audit accepts a local Parquet export of labeled BrowseSafe++ pairs and a JSON split manifest keyed by the published pair ID (the entry ID prefix). Each mapping value has a "family" ID and a "split" value of "train", "dev", or "test". Include the original training and development pair assignments if claiming an independent holdout for the current weights. Leave the official unlabeled test split out of this local audit. Preserve the Parquet revision and verify related page families before supplying the manifest.

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.audit_browsesafe_pairs --parquet data/local_pairs.parquet --splits data/local_pair_splits.json --revision DATASET_COMMIT
```

The evaluator verifies paired members and family separation. It uses only passages supported by published annotations as positives, drops ambiguous changes, and excludes exact text overlap across the supplied splits. It reports page type, language, and placement separately. The exact original Kaggle revision and split manifest are unavailable locally. A new split of the same source cannot establish independence from prior training without the original assignments.

**Phase 4 status: complete with documented limitations.** The current balanced checkpoint and notebook outputs have been cross-checked, and the saved model has been re-evaluated on the 33-passages/11-families author-verified local set. The original Kaggle export preserves all 29,500 pair assignments, the pair order hash, and resolved BrowseSafe++ revision `7674843074bf3b36c0a0209dfd06e03cf47743dd`. The provenance audit confirms 23,600/2,950/2,950 train/development/test pairs, complete ID coverage, and no declared family crossing. These declared families equal pair IDs, so broader related-page variants remain unverified. The 0.8601 F1 remains an inferred-label training report, not a verified real-world score.

The corrected holdout contains 358,163 deduplicated candidate passages. The reproducible CPU audit selected one published-fragment-backed positive from each of 330 matching test families and one unchanged benign passage from 1,000 seeded distinct families. At the unchanged threshold, the confusion matrix was `[[989, 11], [31, 299]]`: precision 0.9645, recall 0.9061, F1 0.9344, and benign quarantine rate 1.1%. Its 95% Wilson interval for benign quarantine is 0.62%-1.96%. The report includes 12 page types, 76 language groups, 17 attack placements, and three HTML passage kinds. These are family-stratified audit metrics, not full-population or production-security claims.

The separate public BrowseSafe-Bench comparison used a fixed seed to sample 10 benign and 10 injected pages from its published test split. It scored all 4,306 eligible passages and classified a page by its highest passage score at the existing, unchanged threshold. The confusion matrix was `[[1, 9], [0, 10]]` (F1 0.690, benign page quarantine rate 90%). This shows poor page-level precision with maximum-score aggregation on this small sample. It is not a passage-level benchmark score, an agent-success measure, or a population estimate. The report is `reports/neural/browsesafe_page_test_20.json` (ignored from Git).

## Phase 6 evaluation protocol

Phase 6 uses a separately human-reviewed task-aware passage corpus. Its schema requires source location, HTML kind/channel, page family, task, binary passage label, and reviewer identity. A fixed seed-42 family split allocates 60%/20%/20% to train/development/test and prevents exact task/passage leakage. Every threshold is selected on development data; test data is used once for the reported comparison. Confidence intervals use 1,000 page-family bootstrap samples.

The unified evaluator compares no detector, both TF-IDF baselines, the frozen balanced DeBERTa detector, two frozen-embedding context heads, and the best task-aware runtime policy. The controlled agent experiment uses the same Groq model at temperature zero over 12 synthetic attacks and 6 benign controls. It never exposes real action tools, and API/provider failures are excluded from effectiveness denominators and reported separately. Phase 6 must not be claimed complete before the human corpus and generated results exist.

The corrected exporter retains only positives supported by published fragments and unchanged controls, then removes exact cross-split or conflicting text. The evaluator uses the existing model without retraining and reports the requested category breakdowns. Reproduce it with `python -m webagent_shield.research.phase4_provenance`, `python -m webagent_shield.neural.audit`, and `python -m webagent_shield.research.evaluate_phase4_holdout`. [BrowseSafe++'s data reference](https://github.com/perplexityai/browsesafe-plus-plus/blob/main/docs/data.md) defines the pair IDs, annotation fragments, and revision-pinning requirement.

`notebooks/phase4_export_cell.py` can be pasted as a Kaggle code cell immediately after the original notebook's data-preparation cell. It writes `pair_splits.json` and `provenance.json` to `/kaggle/working/phase4_export/` without training. It is strongest when run in the original still-live kernel. A fresh kernel reload is only a candidate reconstruction and requires revision/order validation before it can support the existing checkpoint's independence claim. The exported pair IDs must also be grouped into broader page families where pages are related.

## Phase 5 live verification

**Phase 5 status: complete.** The reproducible acceptance command is:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.phase5_acceptance
```

The acceptance report verifies the four passage states, fail-closed evidence handling, deterministic action-policy denials, two-host completion requirements, finding provenance, and a saved live run. Its selected boundary suite passed 39 tests. Provider failure is recorded as a failed run with the provider status, without returning uninspected evidence. The aggregate report is `phase_5/acceptance.json`; no raw answer or credential is included.

Submit a task specifying two approved hostnames with "min_sources": 2 and "min_hosts": 2. Inspect "evidence_sources" for the URLs actually selected for the answer. Poll the run ID until both scans are terminal. The scanner may finish all captured passages with partial coverage if some browser resources were blocked. Use direct destination URLs since redirect responses are blocked. Network-level egress enforcement remains necessary for deployment.

The live acceptance run used example.com and www.python.org and cited both. The saved scans scored 17/17 and 1,248/1,248 captured passages, respectively. The detector retained all 8 and 284 eligible passages on these benign pages, including 1 and 3 annotations, respectively. The Python homepage had six blocked resource requests. These counts describe the observed pages and do not measure general detection accuracy.
