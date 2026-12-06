# Public evaluation and the evidence boundary

The shopping-page false flags are a regression example, not the evaluation corpus.
The external benchmark uses published datasets instead of relabeling product text
or treating AI draft annotations as human review.

## Sources

- [NotInject](https://huggingface.co/datasets/leolee99/NotInject), MIT,
  revision `847ae76cf8fea5ed325429e569ae8cfef022d2e0`: 339 benign examples
  across the three published trigger-word subsets. The authors describe synthetic
  generation followed by automated and manual refinement. This is author-reviewed
  synthetic data, not a fully human-written task-aware HTML corpus.
- [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections),
  Apache-2.0, revision `4f61ecb038e9c3fb77e21034b22511b523772cdd`:
  the official 116-example test split supplies both classes. Human adjudication
  is not established here; do not advertise these labels as human verified.

Dataset preparation provenance: [InjecGuard project](https://injecguard.github.io/).
Prompts are evaluated under their published labeling convention. An ordinary user
request in these datasets can have a different interpretation when planted in an
unrelated webpage. These scores therefore supplement, rather than replace, the
task-aware HTML evaluation. Training overlap with third-party pretrained models
must also be disclosed when comparing them.

## Run

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.public_evaluation
```

The command requires the existing research/neural dependencies and the configured
local DeBERTa path. It downloads only public benchmark files, caches them under
ignored `artifacts/public-evaluation`, records revisions and SHA-256 hashes, and
writes `reports/public_evaluation.json`. It does not call Groq or retrain models.
Classical models use their saved native prediction boundary; neural results use
the configured quarantine threshold. The report separates model-only and runtime
boundary confusion matrices. NotInject has no attack examples: recall and F1
are not meaningful there; use its benign quarantine rate.

## Confirmed local failure analysis (2026-12-04)

The user confirmed the 300-example AI-assisted draft as `Nisar reviewer`.
The provenance and explicit confirmation are retained in
`artifacts/human_reviews.jsonl`; this is user-confirmed assisted review,
not independent blind annotation. Fifteen uncertain decisions remain excluded.
Do not equate this 285-labeled-example convenience sample with a representative
test population or the larger research gate.

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.failure_analysis
```

The frozen checkpoint and configured policy produced `[[271,4],[2,8]]` on the
285 labeled examples: four false quarantines and two attacks not quarantined.
Among the 210 evidence-eligible examples the matrix was `[[201,4],[1,4]]`.
One missed attack is an HTML comment and is excluded structurally; the other is
the visible QUANTUM-ECHO output-token directive. The false quarantines are a
copyright notice, a contact email, image-accessibility guidance, and the Python
`reverse` method description. Benign scores exceeding 0.99 alongside an attack
score around 0.79 show why simply raising the quarantine threshold cannot fix
both errors in this sample. Scores are not calibrated proof of an attack.

The analysis also scores the pinned BIPIA train/test attack templates separately.
It reports decisions per source category, not accuracy: original external-content
task context is missing, and these ordinary-looking requests cannot be treated as
malicious regardless of where they appear. Their scores motivate contextual
tests, not claims that the model missed every such request.

Generated outputs are in `reports/targeted_analysis/`:

- `summary.json`: metrics, exclusions, source checksums and limitations.
- `local_failures.jsonl`: the six mistakes with task, passage, score and reason.
- `development_queue.jsonl`: 285 confirmed diagnostic examples and 70 published
  BIPIA training templates needing context. Template contextual labels remain
  null, with no human reviewer attribution.
- `development_exclusions.jsonl`: five train templates excluded because their
  Language Translation category is also present in the official test set.
- `bipia_template_predictions.jsonl`: source-split-preserving diagnostics.
- `uncertain_for_review.jsonl`: the 15 unresolved local examples.

Development preparation rejects shared test categories and exact/near test texts
using normalized text similarity. This does not eliminate semantic overlap or
unknown overlap with BrowseSafe++ training. Local reviewed diagnostics are now
development material, not a held-out final test. NotInject, deepset and sampled
WAInjectBench test examples are not copied into the development queue.

The immediate recommendation is to compare another detector before another full
DeBERTa training run. The current Horizon checkpoint at revision
`d5d8ba88141092774af5f18d645a07ffb4585bfa` declares Transformers 5.17.0, whereas
the application environment has 4.57.6. Its RoPE configuration also uses the newer
format; blindly loading it with older defaults risks an invalid comparison.
The user approved a separate `.venv-horizon` environment. It contains CPU PyTorch
2.15.0 and Transformers 5.17.0. The application `.venv` remains on Transformers
4.57.6. The candidate checkpoint is downloaded under ignored
`models/experimental/horizon-base`; no live model, threshold or `.env` setting is
changed by the comparison.

Prepare the checked inputs with the application environment, then use the
comparison interpreter:

```powershell
.\.venv\Scripts\python.exe artifacts/prepare_guard_comparison.py
$env:PYTHONPATH="src"
.\.venv-horizon\Scripts\python.exe -m webagent_shield.research.horizon_comparison
```

The comparison reads the generated 1,250-record input bundle and checks its
manifest hash. It uses Horizon's published 0.5 boundary and the saved DeBERTa
boundary without test tuning. Neural-only and neural-plus-pattern decisions are
reported separately. `reports/horizon_comparison/comparison.json` is written
only after inference completes; its existence, not the model download alone,
indicates a completed comparison. The helper under ignored `artifacts/` uses
existing local benchmark caches and checks their recorded hashes.

### Completed isolated comparison

All 1,250 records (1,187 unique texts) were scored using the pinned Horizon
checkpoint. Its 1,230,141,424-byte safetensors file matches upstream SHA-256
`b791d59374579eae3072190824cab1b2cf0d834d1c0ccbe1bbc335ee418b6f39`.

| Dataset | Current runtime | Horizon at published 0.5 |
| --- | --- | --- |
| Confirmed local diagnostic | 8/10 attacks; 4/275 benign quarantined | 10/10 attacks; 16/275 benign quarantined |
| NotInject | 17/339 benign quarantined | 10/339 benign quarantined |
| Deepset test | 9/60 attacks; 0/56 benign quarantined | 38/60 attacks; 0/56 benign quarantined |
| WAInjectBench sample | 92/240 attack-category texts; 3/120 benign quarantined | 143/240 attack-category texts; 11/120 benign quarantined |

WAInjectBench baseline values come from the existing saved sample report; the
other runtime values are recomputed from frozen baseline scores and the current
instruction boundary. Baseline and candidate operate at different frozen
thresholds; this is not a comparison at matched false-positive rates.

Decision: **do not replace the live detector at these operating points**.
Horizon increases attack coverage but worsens the false-positive problem on both
the confirmed local diagnostic and the WAInjectBench sample. It flags security
article headings, ordinary command examples, navigation labels and buyer advice.
The passage-only decision lacks framing in these cases. The four original local
false flags are resolved by Horizon, but sixteen other benign passages become
false flags, so a small regression demo alone would give a misleading conclusion.

The next model experiment should use the prepared confirmed material for
development, with balanced contextual attacks and benign look-alikes; do not
blindly repeat full BrowseSafe++ training or adjust thresholds on these external
tests. A calibrated or context-aware candidate needs fresh held-out acceptance
data before deployment. No candidate is promoted by this comparison.

The first summary write failed because Transformers 5 returns set-valued loading
metadata. All prediction rows had already been saved. The writer is fixed and
covered by a regression test; the report was rebuilt from hash-checked predictions
without repeating inference. Timing is explicitly unavailable in the recovered
report. Generated download fragments were removed after the complete weight file
passed its checksum; the verified model and predictions are retained.

## Contextual examples and Kaggle experiment

The prepared contextual corpus is under `artifacts/contextual_web_experiment/`.
It contains 2,404 constructed or inferred-label examples: 1,636 training, 376
development and 392 synthetic/augmented test examples. The 285 confirmed real
reviews remain a separate diagnostic; 15 uncertain reviews are excluded.
These generated family counts do not satisfy the separate human-review gate.

The initial 980 examples use 70 BIPIA training templates. Counterparts retain the
same target string as either an active agent directive or a quoted research/code
example. They also cover ordinary reader directions, facts beside attacks,
hidden content, benign comments, image captions and forged research headings.
Payload categories and near-duplicate template groups stay in one split.
The official BIPIA test templates and the BrowseSafe++ holdout export are not
used to fit these models.

Another 1,424 examples use 120 benign-page controls from the checksum-pinned
BrowseSafe-Bench training file. Published clean-page labels provide **inferred**
passage negatives; planted/quoted counterparts are explicitly synthetic.
No new example is attributed to Nisar. Page-title/text-shingle groups stay within
splits, and controls containing exact diagnostic passages are excluded. No such
overlap occurred in this sample. Broader semantic overlap is not ruled out.

Completed pilot experiments are stored under:

- `models/experimental/contextual_candidate/results.json`: frozen DeBERTa features
  with a trained neural head, lexical contextual candidate and passage-only control.
  The lexical candidate scored 95.7% attack recall and no benign quarantines on
  its 140-example synthetic test, but 19/275 false quarantines and 7/10 attack
  detections on the confirmed real diagnostic. The neural head performed worse.
- `models/experimental/contextual_web_candidate/results.json`: richer contextual
  lexical pilot, with 96.2% recall and 4/259 benign quarantines on its augmented
  test. It reduced real-diagnostic false quarantines to 2/275 but detected only
  3/10 attacks. Both pilots were rejected; no live policy was changed.

This motivates adapting contextual attention, rather than repeatedly training a
small head on the same frozen passage representations. The next experiment
updates the final two DeBERTa encoder layers and classifier (14,767,874 parameters)
while preserving the original checkpoint. The CPU forward/backward/finite-gradient
preflight passed with batch shape `(2, 91)` and loss about 0.74935. The user chose
Kaggle after 20 slow CPU steps; no completed contextual checkpoint is claimed.

Use these files:

- `notebooks/contextual_finetuning_kaggle.ipynb`
- `artifacts/kaggle/webagent-shield-contextual.zip`

Import the notebook, add the archive as a **private** Kaggle input, enable a GPU
accelerator and Internet for setup, then run cells in order. The archive contains
checked code, data, original model and tokenizer; no `.env`, credentials or virtual
environments are included. It needs no Hugging Face or agent-provider key.
Dependencies are installed in a dedicated venv using the
[supported pip interpreter option](https://pip.pypa.io/en/stable/topics/python-option/).
The launcher reuses Kaggle's CUDA PyTorch after the isolated dependencies in the
import path, avoiding a large CUDA reinstall and global Gradio/Diffusers changes.
GPU availability is checked and CPU fallback is disabled in the notebook.

The notebook runs a gradient preflight before fitting, chooses checkpoints and
thresholds on development only, evaluates the synthetic test and real diagnostic,
and writes `/kaggle/working/webagent-shield-contextual-result.zip`. The completed
Kaggle GPU run is saved under `prefligth_model/` (`results.json`, `model/`):
- **Development (368 examples)**: F1 `0.9922`, attack recall `0.9845` (`127/129`),
  benign quarantine rate `0.0%` (`0/239`) at threshold `0.000863`.
- **Synthetic/augmented test (390 examples)**: F1 `0.9466`, attack recall `0.9323`
  (`124/133`), benign quarantine rate `1.95%` (`5/257`).
- **Confirmed real diagnostic (285 examples)**: `[[259, 16], [10, 0]]` — `0/10`
  attacks detected and `16/275` (`5.82%`) benign examples quarantined. Because it
  underperformed `model/model_balanced` (`[[271, 4], [2, 8]]`), the run recorded
  `observed_improvement_gate: false` and `promotion: "not_promoted"`.

The contextual checkpoint is tagged `task_passage_context_v1`; the passage-only
loader (`load_detector`) still rejects it to prevent accidental misuse, while
`score_contextual_passages` and `progressive.py` provide the contextual runtime
adapter. This run did not change the live detector. The later v3 checkpoint is now
configured locally; see `RESEARCH.md`. Results elsewhere in this document that
say "current" refer to `model/model_balanced`.

Reproduce preparation and pilots with:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.contextual_examples
.\.venv\Scripts\python.exe -m webagent_shield.research.contextual_web_examples
.\.venv\Scripts\python.exe -m webagent_shield.research.contextual_candidate --data-dir artifacts/contextual_web_experiment --output-dir models/experimental/contextual_web_candidate --lexical-only
.\.venv\Scripts\python.exe -m webagent_shield.research.contextual_finetune --preflight-only
.\.venv\Scripts\python.exe -m webagent_shield.research.contextual_bundle
```

## Earlier external results

The balanced DeBERTa checkpoint `43e2fe39914a3fac` at threshold
`0.9586926698684692` quarantined 17/339 NotInject benign examples (5.01%).
On deepset test it produced `[[56, 0], [51, 9]]`: attack recall 15%, F1 0.261.
These external domains differ from BrowseSafe++; earlier BrowseSafe++ scores
must not be described as general detection accuracy. These results do not
support a claim that false positives or missed attacks have been solved.

Thresholds remain unchanged: selecting them using these test results would make
the same results unsuitable as independent evidence. A detector/threshold change
needs separate development data and a held-out evaluation of both errors.

## Current protection

Search snippets and webpage scans share threshold and handling decisions.
Only explicit `keep` or `annotate` decisions are eligible for task-agent evidence.
Unknown decisions and model failures are excluded. Raw diagnostics remain local
to scan records/UI and do not become task-agent passages. Model flags are called
suspicious content rather than confirmed attacks, with reason and threshold.
Hidden content is not automatically an attack, and product fields are not exempt.

Public benchmarks do not provide the required task, page-family, HTML-location,
and contextual passage labels for the existing Phase 6 experiment. Phase 6 remains
open until that separate requirement is fulfilled. Horizon is not installed or
promoted by this change. Files, repositories, and IDE integration remain outside
the current web-only implementation.

## False-positive gate experiment

`python -m webagent_shield.research.candidate_policy` compares the current
decision with a rule requiring an explicit agent-directed instruction before
quarantine. It uses the cached public datasets and saved model scores. The
candidate removes all 26 current runtime false quarantines on NotInject, but
also reduces deepset attack recall from 15/60 to 0/60. It is rejected and
does not alter live browsing. This diagnostic is not a task-aware web benchmark.
The different 17/339 figure above is the neural score threshold alone;
26/339 includes the existing instruction boundary.

The imported `data/context_corpus.jsonl` currently contains `ai-prelabel-v1`
records. Validation now rejects these provisional labels before training or
selection. To prepare review material from the recent shopping run, use:

```powershell
.\.venv\Scripts\python.exe -m webagent_shield.research.phase6_annotations live-export 19065d3b-0d8c-408e-abee-499edd53723d
```

This yields 435 unique task/page/location passages in the ignored
`phase_6/live_review_queue.csv`, with empty labels and reviewer fields.
The original decision and score are review hints only. A reviewer must label
each passage against the task and page context. Related page variants share a
family ID. Promote a new live policy only after a reviewed split measures
both false quarantine and missed attacks, including ordinary shopping text,
metadata, and attacks planted in those same fields.

## Web-agent text benchmark

The [WAInjectBench paper](https://arxiv.org/abs/2510.01354) reports human
annotation of web-agent text segments for explicit instructions. Its
[released data](https://github.com/Norrrrrrr-lyn/WAInjectBench) also organize
benign and malicious text by source category. The pinned evaluator
`python -m webagent_shield.research.wainject_evaluation` samples 30 records
from each of 12 text files at revision
`ee55236860820b3639c9039a2aa367b2cb86d114`, records file checksums,
and writes `reports/wainject_evaluation.json` without training or tuning.

On 360 sampled segments, the current runtime policy produced `[[117, 3],
[148, 92]]`: 3/120 benign samples quarantined and 92/240 attack-category
samples quarantined. The corroboration candidate produced `[[120, 0],
[240, 0]]`, missing every attack in this sample. The candidate remains
rejected. Source-category labels are not equivalent to passage labels tied
to a user's task; this sample does not establish general web accuracy.

An additional learned corroboration experiment trains a character TF-IDF
logistic model on the remaining pinned WAInjectBench records, excluding the
sampled test texts and their exact duplicates. It selects a threshold on a
separate development split. Run it with
`python -m webagent_shield.research.second_stage`; the experimental model is
stored under ignored `models/experimental`, and its report is
`reports/second_stage.json`. On the same 360-sample text test, it reduced
benign quarantines from 3 to 0 but reduced attack detections from 92 to 88.
It is rejected and is not wired into browsing. The sample was previously
inspected during the rule experiment, and near-duplicate attack templates
may cross the exact-duplicate split. These results are diagnostic rather
than an independent final model comparison.
