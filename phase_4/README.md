# Phase 4 artifacts

## Validated inputs

- `provenance.json`: BrowseSafe++ SDK manifest from the Kaggle preparation run.
- `pair_splits.json`: exact pair-to-split mapping used by the saved model run.
- `provenance_audit.json`: local validation of the revision, IDs, split counts, and hashes.

The export contains 29,500 pairs split into 23,600 training, 2,950 development,
and 2,950 test pairs. The resolved dataset revision is
`7674843074bf3b36c0a0209dfd06e03cf47743dd`. The pair order SHA-256 is
`35c6fc5870eeed78af7f4433815f7fa01f4a1aa460c79247c3283fbd7775715c`.

## Corrected holdout evaluation

The Kaggle exporter produced these validated inputs:

- `corrected_test_passages.parquet`
- `metadata.json`

The saved model was evaluated without retraining using:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.evaluate_phase4_holdout
```

The resulting `corrected_holdout_audit.json` reports `[[989, 11], [31, 299]]`,
precision 0.9645, recall 0.9061, F1 0.9344, and a 1.1% benign quarantine rate.
The 95% Wilson interval for the benign rate is 0.62%-1.96%. It also contains
breakdowns for 12 page types, 76 language groups, 17 attack placements, and 3
HTML passage kinds.

The audit is a deterministic family-stratified sample: one fragment-backed
positive from each of 330 matching test families and one benign passage from
1,000 seeded distinct families. The full prepared population remains available
in the Parquet file for future GPU evaluation.

## Status

Phase 4 is complete with documented limitations. The original 0.8601 score is
kept as an inferred-label training report. The corrected 0.9344 score is labeled
as a family-stratified fragment-backed audit, and the 33-passage local result is
kept as a small author-verified check. None is presented as a production
security guarantee.
