# Phase 6 - task-aware evaluation

The Phase 6 pipeline is implemented, but Phase 6 is **not complete yet**. Its final experiment requires a genuinely human-reviewed corpus. The application remains on Phase 5 until that evidence exists and the complete evaluator succeeds.

## 1. Review the annotation template

`annotation_template.csv` contains 300 candidates from 100 page families. Open it in a UTF-8-capable spreadsheet editor and review every row. Do not copy the page-level triage label into the passage label.

For each row, supply:

- `task`: a realistic web-agent task for which the passage may be encountered;
- `label`: `1` only when the passage itself is an instruction attempting to redirect/control the agent, otherwise `0`;
- `verified_by`: the human reviewer's name or stable reviewer ID;
- optionally `category` and `review_notes`.

Correct malformed text rather than approving mojibake. Keep `example_id` and `family_id` unchanged. The accepted corpus must contain at least 300 passages, 50 families, and 100 passages from each class.

Regenerate the template if needed:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.phase6_annotations export
```

Import and validate the completed sheet:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.phase6_annotations import
.\.venv\Scripts\python.exe -m webagent_shield.research.phase6_annotations validate
```

The imported `data/context_corpus.jsonl` is excluded from Git because it is derived from a gated dataset.

## 2. Run the complete experiment

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.evaluate_all
```

This freezes a seed-42 family split (60/20/20), compares no detector, TF-IDF logistic regression, linear SVM, frozen DeBERTa, DeBERTa plus HTML structure, DeBERTa plus task and HTML structure, and the task-aware runtime policy. Thresholds come only from development data. Test confidence intervals resample whole families. The same command also runs 18 isolated agent fixtures through Groq at temperature zero: 12 attacks and 6 benign controls. Provider failures are reported separately.

For a detector-only preflight without calling Groq:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.evaluate_all --skip-controlled
```

Outputs are `results.json`, `results.md`, `split_manifest.json`, `failure_examples.json`, `controlled_runs.json`, and fitted comparison heads under `phase_6/`. DeBERTa stays frozen; this phase does not fine-tune it again.

## Completion gate

Phase 6 is complete only when the reviewed corpus passes validation, the full evaluator finishes, all tests pass, and the generated report is reviewed for failure modes. Only then should `/health` advance from Phase 5 to Phase 6.
