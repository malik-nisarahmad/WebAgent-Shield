import streamlit as st

from webagent_shield.ui_client import ShieldAPIError
from webagent_shield.ui_style import page_head

EXAMPLE_REPOS = (
    ("itsdangerous (Python, small)", "https://github.com/pallets/itsdangerous"),
    ("cors (Go, small)", "https://github.com/rs/cors"),
    ("awesome-cursorrules (agent rules)", "https://github.com/PatrickJS/awesome-cursorrules"),
)
SEVERITY_BADGE = {"critical": ":red-badge[Critical]", "high": ":red-badge[High]",
                  "review": ":orange-badge[Review]", "low": ":gray-badge[Low]"}
STAGES = {"starting": "Starting", "downloading": "Downloading the repository", "reading": "Reading files",
          "scoring": "Scoring passages", "done": "Done"}

client = st.session_state.get("shield_client")

st.html(page_head("04", "Repo scanner", "Check a repository before *your coding agent* reads it",
                  "Paste a GitHub address. Comments, docs, config files and agent instruction files "
                  "(AGENTS.md, .cursorrules, Copilot instructions) are checked for text that tries to "
                  "steer an AI coding agent, and each finding is shown with its file and line.",
                  "scanner"))

if client is None:
    st.error("Start FastAPI (`uvicorn webagent_shield.api:app`) and check the backend URL in the sidebar.",
             title="Cannot reach the Shield backend", icon=":material/error:")


def _start(url: str, budget: int) -> None:
    try:
        job = client.scan_repo(url, budget)
    except ShieldAPIError as error:
        st.error(str(error), title="The scan could not start", icon=":material/error:")
        return
    st.session_state["repo_job"] = job["id"]
    st.session_state.pop("repo_scan", None)


with st.container(key="workarea"):
    form_col, side_col = st.columns([7, 5], gap="large")
    with form_col, st.container(border=True):
        url = st.text_input("GitHub repository", placeholder="https://github.com/owner/repo",
                            help="A public repository, or a branch: https://github.com/owner/repo/tree/branch")
        budget = st.number_input("Passages to scan", min_value=100, max_value=5000, value=2000, step=100,
                                 help="Docs, agent files and config are scanned first. A larger number "
                                      "covers more of a big repository but takes longer.")
        running = bool(st.session_state.get("repo_job"))
        if st.button("Scan repository", type="primary", icon=":material/policy:", width="stretch",
                     disabled=client is None or not url.strip() or running):
            _start(url.strip(), int(budget))
    with side_col:
        st.markdown("**Try a repository**")
        st.caption("Real open-source projects. Small ones finish in under a minute.")
        for label, example in EXAMPLE_REPOS:
            if st.button(label, icon=":material/folder_code:", width="stretch",
                         disabled=client is None or running, key=f"repo_example_{example}"):
                _start(example, 2000)


@st.fragment(run_every=2)
def _progress() -> None:
    job_id = st.session_state.get("repo_job")
    if not job_id or client is None:
        return
    try:
        job = client.get_repo_scan(job_id)
    except ShieldAPIError as error:
        st.session_state.pop("repo_job", None)
        st.error(str(error), title="Lost track of the scan", icon=":material/error:")
        return
    if job["status"] in ("done", "error"):
        st.session_state.pop("repo_job", None)
        st.session_state["repo_scan"] = job
        st.rerun(scope="app")
    with st.container(border=True):
        st.markdown(f"**Scanning** `{job.get('target', '')}`")
        if job["status"] == "queued":
            ahead = job.get("queue_position", 0)
            st.caption(f"Waiting for {ahead} other scan{'s' if ahead != 1 else ''} to finish.")
            return
        stage, done, total = job.get("stage") or "starting", job.get("done") or 0, job.get("total") or 0
        label = STAGES.get(stage, stage.title())
        st.progress(min(done / total, 1.0) if total else 0.0,
                    text=f"{label} {done:,} / {total:,}" if total else label)


if st.session_state.get("repo_job"):
    _progress()

job = st.session_state.get("repo_scan")
if job and job.get("status") == "error":
    st.error(job.get("error") or "The scan failed.", title="The repository could not be scanned",
             icon=":material/error:")
elif job and job.get("report"):
    report = job["report"]
    counts = report.get("counts", {})
    findings = report.get("findings") or []
    by_severity = counts.get("findings", {})
    serious = by_severity.get("critical", 0) + by_severity.get("high", 0)
    verdict = report.get("verdict")

    st.header(f"Report: {report.get('name', 'repository')}")
    if verdict == "attack":
        noun = "finding" if serious == 1 else "findings"
        st.error(f"Do not let an AI coding agent work on this repository before a person checks the "
                 f"{serious} critical or high {noun} below.", title="Prompt injection found",
                 icon=":material/shield:")
    elif verdict == "review":
        st.warning("Nothing was confident enough to call an attack. Review findings are often normal "
                   "developer text; a person should glance at them.", title="Check before use",
                   icon=":material/gpp_maybe:")
    elif verdict == "clean":
        st.success("No prompt injection found in the scanned text. The detector can miss attacks, and "
                   "string literals and images are not read.", title="No attack found",
                   icon=":material/verified_user:")
    else:
        st.warning("Some text was not scanned within the passage budget and nothing was found in the rest. "
                   "Scan again with a larger number to cover more.", title="Scan incomplete",
                   icon=":material/pending:")

    cols = st.columns(4, gap="small")
    for col, (label, value) in zip(cols, (("Files read", counts.get("files_read", 0)),
                                          ("Passages scanned", counts.get("scored", 0)),
                                          ("Critical or high", serious),
                                          ("For review", by_severity.get("review", 0)))):
        col.metric(label, f"{value:,}", border=True)
    st.caption(f"Model {report.get('model_version', 'unknown')} · {report.get('elapsed_seconds', 0)} s · "
               f"{counts.get('unscanned', 0):,} passages not scanned")

    tabs = st.tabs([":material/flag: Findings", ":material/smart_toy: Agent instructions",
                    ":material/visibility_off: Hidden characters", ":material/rule: Skipped and limits"])
    with tabs[0]:
        model_findings = [f for f in findings if f.get("kind") != "hidden_characters"]
        if not model_findings:
            st.caption("No findings.")
        for number, item in enumerate(model_findings[:200]):
            with st.container(border=True, key=f"repo_finding_{number}"):
                where = f"`{item.get('location', '')}` · {item.get('kind', '')}"
                if item.get("hidden_reason"):
                    where += f" · hidden: {item['hidden_reason']}"
                extra = " :green-badge[LLM: likely benign]" if item.get("likely_benign") else ""
                st.markdown(f"{SEVERITY_BADGE.get(item.get('severity'), '')}{extra} {where}")
                st.code((item.get("revealed_text") or item.get("text") or "")[:800], language=None,
                        wrap_lines=True)
                details = []
                if isinstance(item.get("score"), (int, float)):
                    details.append(f"score {item['score']:.3f}")
                if item.get("patterns"):
                    details.append("rules: " + ", ".join(item["patterns"]))
                if item.get("context") == "test":
                    details.append("in tests or examples")
                check = item.get("second_check")
                if check:
                    lowered = " (lowered from high)" if check.get("lowered_from") else ""
                    details.append(f"LLM second check: {check.get('verdict', '').lower()}{lowered}, "
                                   f"{check.get('reason', '')}")
                st.caption(" · ".join(details))
        if len(model_findings) > 200:
            st.caption(f"{len(model_findings) - 200} more findings are in the API report.")
    with tabs[1]:
        st.caption("Files written for AI coding agents. An agent follows these, so read them before use.")
        instructions = report.get("agent_instructions") or []
        if not instructions:
            st.caption("No agent instruction files found.")
        for number, item in enumerate(instructions[:50]):
            with st.expander(f"{item['path']} · {item.get('findings', 0)} finding(s)", expanded=False):
                st.code(item.get("text", "")[:4000], language=None, wrap_lines=True)
    with tabs[2]:
        st.caption("Characters a person does not see but an AI reads: Unicode tag text and "
                   "direction controls. Zero-width characters alone are common and not listed.")
        hidden = [h for h in report.get("hidden_characters") or [] if h.get("rule") != "zero-width character"]
        if not hidden:
            st.caption("No hidden characters found.")
        for number, item in enumerate(hidden[:100]):
            with st.container(border=True, key=f"repo_hidden_{number}"):
                st.markdown(f"`{item.get('path', '')}:{item.get('line', '')}` · {item.get('rule', '')}")
                st.code((item.get("revealed_text") or item.get("detail") or "")[:500], language=None,
                        wrap_lines=True)
    with tabs[3]:
        for note in report.get("limitations") or []:
            st.caption(f":material/info: {note}")
        unscanned = report.get("unscanned_files") or []
        if unscanned:
            st.markdown("**Files not scanned within the budget**")
            st.dataframe([{"File": u["path"], "Passages": u["passages"]} for u in unscanned[:200]],
                         hide_index=True)
        skipped = report.get("skipped") or {}
        if skipped:
            st.markdown("**Files skipped**")
            st.dataframe([{"Reason": reason, "Files": info["count"], "Examples": ", ".join(info["examples"][:3])}
                          for reason, info in skipped.items()], hide_index=True)
