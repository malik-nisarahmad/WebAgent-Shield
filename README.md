# WebAgent Shield

AI-powered prompt injection defense for web-browsing agents.

Phases 1 and 2 implement a task-driven research agent and automatic HTML extraction. Phase 3 includes classical baselines and an optional local DeBERTa passage detector.

## Local setup

Install Python 3.11 or newer, then run in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[research,neural,test]"
.\.venv\Scripts\python -m playwright install chromium
```

Create a local `.env` file and fill in the API credentials, model name, and comma-separated exact hostnames. Credentials stay on the server and `.env` is ignored by Git. Include the websites needed for your tasks and any necessary asset hosts. Then start the local API.

```powershell
.\.venv\Scripts\python -m uvicorn webagent_shield.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs and submit a task to `POST /v1/agent-runs`. The JSON body accepts `task` and optional `min_sources` (1 or 2, default 1). The request waits for completion, up to the run's 180-second budget. The response includes the answer, opened source URLs, scans, and action records. Retrieve saved results through `GET /v1/agent-runs/{run_id}`. Local SQLite records live in `artifacts/runs.db`.

For Groq, use `LLM_BASE_URL=https://api.groq.com/openai/v1` and a tool-calling model available to your account, such as `LLM_MODEL=openai/gpt-oss-20b`. Set `LLM_API_KEY` and `TAVILY_API_KEY` locally. Restart the server after editing configuration. Model availability and account limits can change. Requests retry HTTP 429 responses up to twice within the overall run timeout. Page evidence sent to the LLM has a 2,000-character text budget per page, with truncation recorded in coverage metadata. This can omit useful information on long pages. Full extracted passages remain available in saved scans.

Suggested tasks include comparing two documented Python features, locating a university policy across approved pages, and summarizing two approved product specification pages. Configure the matching exact hostnames before each experiment.

## Phase 3 detectors

The fine-tuned DeBERTa model is in `model/model_balanced`. Set these values in your local `.env` and restart the API:

```dotenv
SHIELD_NEURAL_MODEL_PATH=model/model_balanced
SHIELD_ANNOTATE_THRESHOLD=0.4793463349342346
SHIELD_QUARANTINE_THRESHOLD=0.9586926698684692
```

The model directory and `.env` are ignored by Git. Neural detection takes priority over the classical detector. Each scanned passage records its score, model version, source location, and keep/annotate/quarantine decision. Quarantined passages are excluded from agent evidence; annotated passages remain available. Inference scans at most 64 extracted passages per page, marks any remainder as unscanned, and excludes it from evidence. Inspect the `coverage` fields of saved runs.

The next Kaggle training artifact is `notebooks/deberta_passages_kaggle.ipynb`. Upload this notebook, enable a GPU and Internet, grant `HF_TOKEN` secret access, and run all cells. It builds conservative weak passage labels from BrowseSafe++ attack/control HTML pairs, splits whole pairs before training, checks duplicates and shapes, evaluates a held-out test set, and produces a ZIP containing `model/` and `metrics.json`. The number of discarded ambiguous pairs appears in the report. These inferred labels require review; the benchmark does not directly supply verified labels for every extracted passage.

The balanced model's BrowseSafe++ report is in `reports/neural/metrics_balanced.json`: F1 0.8601, precision 0.9008, recall 0.8229, and benign quarantine rate 0.965%. These figures are **provisional** because passage labels were inferred from changed HTML and the original notebook's deduplication assumed two rows per pair even when pairs had more rows. An independent local check on 33 author-verified passages found F1 0.762 and benign quarantine rate 9.09%. See [research status](docs/RESEARCH.md) before citing any result.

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

## Current behavior and limits

- Both search results and page evidence pass through the inspection interface. The classical model is opt-in through `SHIELD_MODEL_PATH`; the neural model is opt-in through `SHIELD_NEURAL_MODEL_PATH`. Without either, results report `not_trained`.
- Raw HTML and a rendered snapshot are extracted automatically. Comments, hidden elements, and selected attributes are recorded for inspection. Only eligible rendered text is returned to the agent.
- HTML bytes are decoded once and supplied to Chromium as UTF-8. Passages containing replacement characters are excluded from evidence and counted as encoding errors in coverage. Terminal display artifacts do not change the underlying Unicode text.
- HTML nodes and attributes have structural locations. Text offsets refer to normalized passages. Original byte offsets, cross-view deduplication, and closed shadow DOM support remain future extraction improvements.
- Rendering captures the main document after a bounded delay. Dynamic content arriving later and iframe content may be absent. Blocked requests and passage truncation produce partial-coverage flags.
- The neural detector distinguishes `unscanned` passages from `quarantine` decisions. Neither reaches the agent, and coverage reports each count separately.
- The gateway permits at most three searches and five page opens. Browser requests are restricted to configured public hosts and GET requests. Service workers and WebSockets are blocked. Responses and rendered documents have size limits.
- Tool requests pass through an independent deterministic action policy. Only `search_web` and `open_page` are supported; unsupported actions are denied.
- Search results outside `ALLOWED_HOSTS` are discarded before the agent sees them. The agent receives the approved host list and can open a named approved website directly.
- DNS validation precedes transport resolution. Deployments need network-level egress enforcement to close DNS-rebinding races. This local prototype should use operator-selected trusted public hosts and an isolated environment when inspecting adversarial pages.
- Saved task and evidence records can contain sensitive content. The local API is unauthenticated and intended for loopback use. Redaction and multi-user access control are pending.
- Final citation correctness requires evaluation. The API separately records actual opened source URLs for comparison with the answer.

## Verification

```powershell
.\.venv\Scripts\python -m pytest
```

Tests cover hidden-content handling, source provenance, destination scope, private-address rejection, and denial of unknown tools. Live acceptance requires configured API keys, Chromium, and an allowed public website. Run a task that needs two sources, verify both appear in `scans`, and verify the answer cites the opened sources. If Python is not installed, install Python 3.11 or newer before creating `.venv`.
