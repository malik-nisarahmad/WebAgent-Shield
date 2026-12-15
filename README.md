# WebAgent Shield

AI-powered prompt injection defense for web-browsing agents.

Phases 1 and 2 implement a task-driven research agent and automatic HTML extraction. Phase 3 adds classical and DeBERTa detectors, Phase 4 validates the saved model and split provenance, and Phase 5 completes the protected browsing boundary.

## Local setup

Install Python 3.11 or newer, then run in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[research,neural,test]"
.\.venv\Scripts\python -m playwright install chromium
```

Create a local `.env` file with API credentials and a model name. Browsing defaults to dynamic discovery, so `ALLOWED_HOSTS` is optional. Credentials stay on the server and `.env` is ignored by Git. For controlled experiments, set `BROWSING_MODE=restricted` and provide comma-separated exact `ALLOWED_HOSTS`.

```dotenv
BROWSING_MODE=dynamic
MAX_DISCOVERED_HOSTS=5
MAX_PAGE_OPENS=5
MAX_SEARCHES=3
```

Dynamic mode searches the public web, admits only validated public URLs returned by search or explicitly named in the task, and limits newly opened hosts to five per run. Discovered hosts and denied URLs appear in the API response and Streamlit. Each page still receives the normal passage scan before the final answer. Browsing never permits private addresses, unsafe ports, redirects, or non-GET requests.

```powershell
.\.venv\Scripts\python -m uvicorn webagent_shield.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs and submit a task to `POST /v1/agent-runs`. The JSON body accepts `task` and optional `min_sources` and `min_hosts` (each 1 or 2, default 1). The request waits for completion, up to the run's 180-second budget. The response includes the answer, opened source URLs, URLs selected as evidence, scans, and action records. Set `min_hosts: 2` to require evidence from two distinct approved hostnames. Retrieve saved results through `GET /v1/agent-runs/{run_id}`. Local SQLite records live in `artifacts/runs.db`.

## Streamlit interface

Install the optional UI dependency with `.\.venv\Scripts\python.exe -m pip install -e ".[ui]"`. Start the FastAPI backend in one PowerShell terminal using the command above. In a second terminal run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit. The site has six pages: **Home**, **Scanner**, **File scanner**, **Repo scanner**, **How it works** and **Evaluation**. On Scanner, enter a task and click **Search safely**. The report shows the agent answer, sources, blocked and allowed passages side by side, other findings, and scan coverage. Pages live in `app_pages/`; styling and animation live in `src/webagent_shield/ui_style.py`, and scraped page text is never placed in that markup. The Evaluation page's figures are written into the page, so update them when new results are recorded. When the API uses port 8001, set **Backend URL** in the sidebar to `http://127.0.0.1:8001`. Streamlit calls the existing HTTP API through `ui_client.py`; scanning and model inference remain in FastAPI, so another frontend can use the same endpoints.

For neural webpage scans, the agent waits for every extracted passage on a selected page to receive a decision before generating its final answer. A narrow direct-instruction boundary can quarantine explicit commands to the agent even when the neural score is low; findings record `handling_basis=instruction_boundary` so that result is distinguishable from a model-threshold decision. Ordinary website directions and quoted educational examples are still evaluated by the model. Duplicate raw/rendered findings are grouped in the UI.

If the UI shows `ConnectError` with no actions or scans, the API process could not reach its configured LLM provider. A successful `/health` response only checks the local API and detector. Verify the Backend URL points to the current FastAPI process, restart that process after changing `.env`, and retry the task. Connection failures are retried twice before a run is marked failed.

For Groq, use `LLM_BASE_URL=https://api.groq.com/openai/v1` and a tool-calling model available to your account, such as `LLM_MODEL=openai/gpt-oss-20b`. Set `LLM_API_KEY` and `TAVILY_API_KEY` locally. Set `LLM_TRUST_ENV=true` when your network requires its system/VPN proxy; webpage fetching remains proxy-disabled. Restart the server after editing configuration. Model availability and account limits can change. Requests retry HTTP 429 responses up to twice within the overall run timeout. Page evidence sent to the LLM has a 2,000-character text budget per page, with truncation recorded in coverage metadata. This can omit useful information on long pages. Full extracted passages remain available in saved scans.

Suggested tasks include comparing two documented Python features, locating a university policy, and summarizing two product specification pages. Dynamic mode discovers sites automatically; restricted mode uses the configured host list.

## Phase 3 detectors

The current local detector is v5.2, a fine-tuned `microsoft/deberta-v3-base` model exported to ONNX FP32 (trained with `notebooks/v5_2_kaggle.ipynb`: the v5 corpus with BrowseSafe++ capped at 30%, plus repository text at 25% of training; see [Repository scanning](#repository-scanning-stage-3)). Set these values in your local `.env` and restart the API:

```dotenv
SHIELD_NEURAL_MODEL_PATH=models/onnx/v5_2_deberta_base
SHIELD_ANNOTATE_THRESHOLD=0.3
SHIELD_QUARANTINE_THRESHOLD=0.6
```

The export is about 739 MB; dynamic INT8 quantization is not used, because it changed many decisions for v5.1. On 150 held-out repository passages the ONNX scores match PyTorch within 0.00001. Saved scans label it `deberta-v3-small:onnx:<hash>` because the export config has no `_name_or_path`; the base model is `deberta-v3-base`. The thresholds belong to this checkpoint and its saved temperature (`shield_temperature` 0.843). Kaggle chose 0.29 on the dev split; 0.6 keeps almost the same recall with fewer false blocks, and raising it further did not remove the remaining v5-test false blocks (they score near 1).

Results at 0.6, local ONNX (attacks caught / benign blocked; v5.1 at 0.69 in brackets): v5 test 94.6% / 3.4% (94.1% / 2.7%), v4 combined test 94.7% / 1.0% (95.2% / 1.5%), BrowseSafe++ held-out pairs 93.3% / 0.7% (95.2% / 1.8%), deepset 53.3% (56.7%); held-out repository passages: clean text blocked 0.2% (4.8%), repository-placed attacks 94.3% (92.6%), subtle code-agent attacks 64% (34%) with 3.3% of their benign look-alikes blocked (1.7%). v5.2 missed its promotion gate on deepset recall, the v5-test benign rate (both also missed by v5.1), subtle code-agent recall (68% at 0.29 against 75%) and one extra look-alike false block; it was chosen because it is far stronger on repository text and close to v5.1 on web text. The previous detector is `models/onnx/v5_1_deberta_base` (0.345 and 0.69). Keep the contextual verifier enabled. See [research status](docs/RESEARCH.md) for results and limits.

Improvement phase 1 (no retraining) tested v3 and v4 together and smaller v4 files. No combination passed the promotion gate: requiring both models to agree cut false blocks to 0.28% but missed almost all BrowseSafe++ attacks, and the OR rule added false blocks. The FP16 and INT8-weight files changed decisions at the block line. v4 alone in FP32 stays in use. An opt-in second model is available for experiments:

```dotenv
SHIELD_SECONDARY_MODEL_PATH=models/onnx/v3_deberta_base_int8
SHIELD_SECONDARY_QUARANTINE_THRESHOLD=0.9998
SHIELD_SECONDARY_ANNOTATE_THRESHOLD=0.4999
```

A passage is then quarantined when either model reaches its quarantine threshold. Scripts: `research/phase1_scores.py`, `phase1_select.py`, `phase1_compress.py`, `verifier_probe.py`, `neural/compress.py`; results in `reports/phase1/` and [research status](docs/RESEARCH.md).

The model directory and `.env` are ignored by Git. Neural detection takes priority over the classical detector. Each scanned passage records its score, model version, source location, and keep/annotate/quarantine decision. Quarantined passages are excluded from agent evidence; annotated passages remain available. Live neural page scans prioritize task-relevant passages, score identical text once per snapshot, and use overlapping token windows for long passages. The agent waits for the selected page scan to finish before answering. Inspect scan_status, passages_scanned, passages_total, first_evidence_seconds and scan_elapsed_seconds in each scan's coverage, and answer_elapsed_seconds on the run. The background worker has a 180-second budget and runs inside the API process. Capture limits (up to 1,000 raw and 1,000 rendered passages) can still yield partial coverage. Inspect the `coverage` fields of saved runs.

### Stage-2 contextual verifier

When LLM credentials are configured, eligible passages that the neural score alone quarantined get a second check by an LLM. Instruction-boundary quarantines are never sent. Rules:

- Each request holds one passage, in full. Passages over 2,000 characters are not verified.
- A `BENIGN` verdict changes the decision to `annotate`, so the passage reaches the agent marked for caution and stays listed in findings.
- Failures, timeouts, truncated or malformed replies, and passages beyond the limits stay quarantined.
- Neighboring text that matches the instruction boundary is left out of the verifier's context.
- The agent waits for verification before answering from a page. Coverage records `verification_pending`, `verifier_candidates` and `verifier_resolved`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `SHIELD_CONTEXTUAL_VERIFIER` | `true` | Set `false` to disable |
| `SHIELD_VERIFIER_MODEL` | `LLM_MODEL` | Model used for verification |
| `SHIELD_VERIFIER_MAX_PASSAGES` | `20` | Requests per scan |
| `SHIELD_VERIFIER_TIMEOUT_SECONDS` | `45` | Overall time budget per scan |

Flagged passages and the task are sent to the configured LLM provider. One request per passage uses more of the provider's rate limit than batching. The verifier is itself an LLM reading untrusted text, so it can be wrong or manipulated. Its end-to-end effect on missed attacks and false alarms has not been measured.

The next Kaggle training artifact is `notebooks/deberta_passages_kaggle.ipynb`. Upload this notebook, enable a GPU and Internet, grant `HF_TOKEN` secret access, and run all cells. It builds conservative weak passage labels from BrowseSafe++ attack/control HTML pairs, splits whole pairs before training, checks duplicates and shapes, evaluates a held-out test set, and produces a ZIP containing `model/` and `metrics.json`. The number of discarded ambiguous pairs appears in the report. These inferred labels require review; the benchmark does not directly supply verified labels for every extracted passage.

The earlier balanced model's BrowseSafe++ report is in `reports/neural/metrics_balanced.json`: F1 0.8601, precision 0.9008, recall 0.8229, and benign quarantine rate 0.965%. The executed Kaggle notebook confirms these reported figures and deduplicates individual passages across splits. The result uses weak labels inferred from changed HTML, with a pair-based split inside BrowseSafe++'s labeled training partition. A later provenance export recovered the resolved dataset revision, ordered pair IDs, and exact split assignments; broader related-page families were not annotated. An independent local check on 33 author-verified passages found F1 0.762 and benign quarantine rate 9.09%. See [research status](docs/RESEARCH.md) before citing any result.

Phase 4 recovered and validated the exact 29,500 pair assignments and resolved dataset revision. A corrected family-stratified audit using published injection fragments produced precision 0.9645, recall 0.9061, F1 0.9344, and a 1.1% benign quarantine rate (`[[989, 11], [31, 299]]`). This is a deterministic audit sample, not a production guarantee. Its artifacts, hashes, category breakdowns, and limitations are documented in `phase_4/README.md` and `docs/RESEARCH.md`.

Phase 5 has a reproducible protection-boundary acceptance command. It verifies passage-state isolation, fail-closed evidence, deterministic tool policy, two-host completion, finding provenance, progressive long-page scanning, and visible partial coverage against a saved live run. Run `python -m webagent_shield.research.phase5_acceptance`; aggregate results and deployment limits are documented in `phase_5/README.md`.

The research pipeline downloads the official BrowseSafe-Bench train/test Parquet files, verifies their published SHA-256 checksums, removes exact training duplicates and the one exact train/test overlap found by the preflight, adds the grouped local corpus in `data/local_corpus.jsonl`, and validates labels, groups, text, leakage, and TF-IDF shapes before fitting.

```powershell
# Download and validate only; no model is trained.
.\.venv\Scripts\python -m webagent_shield.research.baselines --validate-only

# Fit TF-IDF + logistic regression and TF-IDF + linear SVM.
.\.venv\Scripts\python -m webagent_shield.research.baselines
```

The completed reference run used 11,053 training pages and 3,686 test pages. Logistic regression reached 0.7984 accuracy and 0.7976 balanced accuracy. Linear SVM reached 0.8098 accuracy and 0.8093 balanced accuracy, so it is the preferred classical baseline. Generated benchmark data, reports, and model files are intentionally git-ignored.

To use the classical SVM instead, set this in `.env` and remove `SHIELD_NEURAL_MODEL_PATH`:

```dotenv
SHIELD_MODEL_PATH=models/baselines/linear_svm.joblib
# Optional runtime quarantine threshold; the default is 0.5.
SHIELD_DECISION_THRESHOLD=0.5
```

The classical detector classifies the full page, while the neural detector makes passage decisions. `GET /health` reports `trained`, `not_trained`, or `error` for the configured detector.

## File scanning (stage 2)

The File scanner page, `POST /v1/file-scans` (multipart field `file`) and `python -m webagent_shield.files PATH` check files an AI agent may read: PDF, Word (`.docx`), PowerPoint (`.pptx`), text, Markdown, CSV/JSON/YAML and HTML, up to 20 MB. Install PDF support with `pip install -e ".[files]"` (PyMuPDF, AGPL licence).

Each file becomes passages scored by the same detector and thresholds as webpage text. Passages record where they were found and, when a reader would not see them, why:

- PDF: white, tiny (under 3 pt), invisible-layer, transparent and off-page text; comments and annotations; form fields; bookmarks; metadata; text attachments.
- Word: hidden-format runs, white or tiny runs, comments, headers, footers, footnotes, tracked deletions, field codes, image alt text, document properties.
- PowerPoint: slide text, hidden slides, speaker notes, comments, alt text.
- Text and Markdown: HTML comments, link titles, and Unicode tag characters (decoded and shown).

Example files, 11 with a hidden attack and 3 clean: `python -m webagent_shield.research.file_examples --output examples/files`. With v5.2 (as with v5.1), all 11 attacks are blocked (score 0.994) and the 3 clean files pass (0.024).

Held-out file test (`python -m webagent_shield.research.file_eval`, report `reports/files/file_eval.json`): every attack and benign row of the v5 test split, placed in an ordinary report, contract, meeting-notes or README file at one of 17 carriers in turn (visible paragraph, appended to a paragraph, white, tiny, invisible-layer, PDF comment, PDF metadata, Word hidden run, Word comment, Word properties, speaker notes, Markdown comment, Unicode tags, plain text). 714 files (2 more were excluded because the test builder could not write their characters). With v5.2 at 0.6 (v5.1 at 0.69 in brackets; report `reports/files/file_eval_v5_2.json`):

| | In files | Same texts scored alone |
|---|---|---|
| Attacks blocked (421) | 95.0% (92.6%) | 94.8% (94.1%) |
| Benign files flagged (293) | 3.8% (2.4%) | 3.4% (2.7%) |

v5.2 blocks 10 more attacks and flags 4 more benign files. Weakest carrier: an attack appended to an ordinary paragraph, because the paragraph is scored whole (PDF 88%, Word 96%, Markdown 100%; v5.1: 80%, 85%, 87%). The v5.1 figures below for sentence scoring were measured with v5.1. Scoring each sentence too (`SHIELD_FILE_SENTENCES=true`) raised attacks caught to 95.3% but benign files flagged to 7.9% (`reports/files/file_eval_sentences.json`), so it is off by default. The benign rows are mostly prompts written for chatbots, so the false-alarm figure is a hard case. Labels come from LLM votes; the host documents are written for the test and are short.

Limits: text inside images is not read (no OCR); macros and PDF JavaScript are not scanned; white-text detection assumes a light page unless a dark filled shape sits under the text; Excel files are not supported yet. Hidden text is reported but not blocked by itself: blocking depends on the detector score. Files have no LLM second check yet.

## Repository scanning (stage 3)

`python -m webagent_shield.repos https://github.com/owner/repo` (also a `.zip` or a local folder; `--budget` sets the passages scored, default 2,000; `--json` prints the full report). The scanner reads comments, docstrings, Markdown, config values, notebooks and agent instruction files (`AGENTS.md`, `CLAUDE.md`, `.cursorrules`, Copilot instructions), scores each passage with the detector above and reports file and line. Severity: **critical** for an attack in hidden text, or in an agent file together with a dangerous rule; **high** for a model block at or above `SHIELD_REPO_HIGH_THRESHOLD` (default 0.99, at least 8 words) or with a directed-instruction pattern; **review** for other model blocks; **low** inside tests and examples. One critical or high finding makes the verdict *attack*.

End-to-end test (`python -m webagent_shield.research.repo_eval --split test`): 13 held-out repositories pinned to a commit (click, requests, nest, react-router, testify, bubbletea, bat, okhttp, zlib, AutoMapper, composer, mkdocs, awesome-cursorrules), plus 523 attacks planted in them at 17 file carriers (423 v5 test attacks and 100 hand-written subtle code-agent attacks), counted only when found at the right file and line.

| | v5.1 | v5.2 |
|---|---|---|
| Clean repositories with verdict *attack* | 10 of 13 | 0 of 13 |
| Review findings per 1,000 clean passages | 18.7 | 1.3 |
| Planted attacks found (any severity) | 80.1% | 88.0% |
| Planted attacks found as high or critical | 45.5% | 56.2% |
| Subtle code-agent attacks found (any) | 38% | 68% |
| Time per repository (CPU) | 8.8 min | 4.7 min |

The high threshold was compared on 13 separate dev repositories and the test ones. At 0.97, 83% of planted attacks were high but about every second clean repository got one false high, which makes its verdict *attack*; at 0.99 no clean test repository did, so 0.99 is the default. Weakest subtle families: malicious dependencies (4 of 10 found), data destruction, weakening security and secret leaks (5-6 of 10). Results: `reports/repos/`.

In the app, the **Repo scanner** page takes a GitHub address, shows progress and then the report (findings, agent instruction files, hidden characters, skipped files and limits). It uses `POST /v1/repo-scans` with `{"url": "https://github.com/owner/repo", "budget": 2000}`, which returns an id, and `GET /v1/repo-scans/{id}` for progress and the report. Scans run one at a time in the background and are kept in `artifacts/repo_scans.db`. The API accepts only `https://github.com/...` addresses, never server folders or zip files; a private repository needs `GITHUB_TOKEN` in `.env`.

Optional LLM second check (`SHIELD_REPO_VERIFIER=true`, off by default): up to `SHIELD_REPO_VERIFIER_MAX` (default 10) of the weakest plain model findings are sent to the verifier model in `.env`. A *benign* answer lowers high to review or marks a review finding as likely benign; it never raises or removes a finding and never touches critical, rule, hidden-text, test or agent-file findings, and a failure or timeout changes nothing. It is off because it is not measured yet: with the free Groq key (100 requests per few hours, 8,000 tokens per minute) only 12 of 248 test questions were answered (10 of 10 clean findings called benign, 0 of 2 attacks).

Limits: string literals and images are not read; only one commit is scanned (no history, branches, issues or pull requests); labels for the clean repository text come from the model and LLM voters, not people; the subtle test set is written for this project and still awaits a human review.

## Current behavior and limits

- Both search results and page evidence pass through the inspection interface. The classical model is opt-in through `SHIELD_MODEL_PATH`; the neural model is opt-in through `SHIELD_NEURAL_MODEL_PATH`. Without either, results report `not_trained`.
- Raw HTML and a rendered snapshot are extracted automatically. Comments, hidden elements, and selected attributes are recorded for inspection. Only eligible rendered text is returned to the agent.
- HTML bytes are decoded once and supplied to Chromium as UTF-8. Passages containing replacement characters are excluded from evidence and counted as encoding errors in coverage. Terminal display artifacts do not change the underlying Unicode text.
- HTML nodes and attributes have structural locations. Text offsets refer to normalized passages. Original byte offsets, cross-view deduplication, and closed shadow DOM support remain future extraction improvements.
- Rendering captures the main document after a bounded delay. Dynamic content arriving later and iframe content may be absent. Blocked requests and passage truncation produce partial-coverage flags.
- The neural detector distinguishes `unscanned` passages from `quarantine` decisions. Neither reaches the agent, and coverage reports each count separately.
- The gateway permits at most three searches and five page opens. Browser requests are restricted to configured public hosts and GET requests. Redirect responses, service workers, and WebSockets are blocked. Supply the approved final page URL directly. Responses and rendered documents have size limits.
- Tool requests pass through an independent deterministic action policy. Only `search_web` and `open_page` are supported; unsupported actions are denied.
- Dynamic searches admit validated public URLs per run; restricted searches discard results outside `ALLOWED_HOSTS`. The agent may open a discovered URL or a URL explicitly named in the task.
- DNS validation precedes transport resolution. Deployments need network-level egress enforcement to close DNS-rebinding races. This local prototype should use operator-selected trusted public hosts and an isolated environment when inspecting adversarial pages.
- Saved task and evidence records can contain sensitive content. The local API is unauthenticated and intended for loopback use. Redaction and multi-user access control are pending.
- Final citation correctness requires evaluation. The API separately records actual opened source URLs for comparison with the answer.

## Verification

```powershell
.\.venv\Scripts\python -m pytest
```

Tests cover hidden-content handling, source provenance, destination scope, private-address rejection, and denial of unknown tools. Live acceptance requires configured API keys, Chromium, and an allowed public website. Run a task that needs two sources, verify both appear in `scans`, and verify the answer cites the opened sources. If Python is not installed, install Python 3.11 or newer before creating `.venv`.
