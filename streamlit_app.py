"""WebAgent Shield presentation; all scanning and policy live behind FastAPI."""
import os

import streamlit as st

from webagent_shield.ui_client import ShieldAPIError, ShieldClient
from webagent_shield.ui_view import findings, passages, source_links, summary


st.set_page_config(page_title="WebAgent Shield", page_icon="W", layout="wide",
                   initial_sidebar_state="collapsed")

# Design pass follows Unslop by Damir Sokolovsky (CC BY 4.0):
# https://github.com/heydamir/unslop
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root{color-scheme:dark}
html,body,[data-testid="stApp"]{background:#141415;color:#ededed;font-family:'IBM Plex Sans',sans-serif}
.block-container{max-width:1440px;padding:32px 32px 64px}
h1,h2,h3{font-family:'IBM Plex Sans',sans-serif;font-weight:500;letter-spacing:0;color:#ededed}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#0f0f10;border-right:1px solid #ffffff14}
.hero{display:flex;align-items:center;justify-content:space-between;gap:32px;padding:24px 0 32px;border-bottom:1px solid #ffffff14;margin-bottom:32px}
.hero-copy{max-width:620px}
.hero h1{font-size:36px;line-height:1.15;margin:8px 0 12px}
.hero p{color:#a1a1a6;font-size:16px;line-height:24px;margin:0}
.eyebrow{color:#a1a1a6;font-size:13px;font-weight:400;margin:0}
.trace{display:flex;align-items:center;gap:12px;min-width:252px;padding:16px 20px;background:#19191b;border:1px solid #ffffff14;border-radius:12px;font:12px/20px 'IBM Plex Mono',monospace;color:#a1a1a6}
.trace-lines{display:grid;gap:4px;flex:1}
.trace-line{height:4px;background:#3b3b3e;border-radius:2px}
.trace-line:nth-child(2){width:72%;background:#dca957}
.trace-line:nth-child(3){width:88%}
.trace-label{color:#ededed;white-space:nowrap}
.section-label{color:#ededed;font-size:20px;font-weight:500;margin:32px 0 16px}
div[data-testid="stMetric"]{background:#19191b;border:1px solid #ffffff14;border-radius:12px;padding:20px 24px;min-height:108px}
div[data-testid="stMetricLabel"]{color:#a1a1a6;font-size:13px}
div[data-testid="stMetricValue"]{color:#ededed;font-family:'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums;font-weight:500}
div[data-testid="stButton"] button[kind="primary"]{background:#ededed;color:#141415;border:1px solid #ededed;border-radius:8px;font-weight:500;min-height:44px}
div[data-testid="stButton"] button[kind="primary"]:hover{background:#d5d5d7;color:#141415;border-color:#d5d5d7}
div[data-testid="stButton"] button:focus-visible,textarea:focus-visible{outline:2px solid #dca957;outline-offset:2px}
div[data-testid="stTextArea"] textarea{background:#232325;color:#ededed;border:1px solid #ffffff1a;border-radius:8px}
.stAlert{border-radius:8px}a{color:#e5b96e}
@media(max-width:760px){.block-container{padding:24px 16px 48px}.hero{align-items:flex-start;flex-direction:column;gap:20px}.hero h1{font-size:30px}.trace{width:100%}}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="hero-copy"><div class="eyebrow">WebAgent Shield / Browse inspection</div><h1>Inspect what the agent reads</h1><p>Scan webpage passages for instructions aimed at the agent, then review what was kept, annotated, or quarantined.</p></div><div class="trace" aria-label="Passage inspection illustration"><span class="trace-label">Page</span><span class="trace-lines"><span class="trace-line"></span><span class="trace-line"></span><span class="trace-line"></span></span><span class="trace-label">Scan</span></div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Connection")
    api_url = st.text_input("Backend URL", value=os.getenv("SHIELD_API_URL", "http://127.0.0.1:8000"))
    st.caption("Your API keys stay in the backend .env file.")
    st.divider()
    st.caption("WebAgent Shield · Local research prototype")

try:
    client = ShieldClient(api_url)
    health = client.health()
    if health.get("detector_status") == "trained":
        st.success("Detector online · ML model ready")
    else:
        st.warning(f"Detector: {health.get('detector_status', 'unknown')}. Check backend configuration.")
except (ShieldAPIError, ValueError):
    client = None
    st.error("Cannot reach the Shield backend. Start FastAPI and check the Backend URL in the sidebar.")

with st.form("task_form"):
    task = st.text_area("What should the agent find?", height=92,
                        placeholder="Explain what example.com is used for and cite the page.")
    with st.expander("Source options"):
        min_sources = st.selectbox("Minimum pages", [1, 2])
        min_hosts = st.selectbox("Minimum different hosts", [1, 2])
    submitted = st.form_submit_button("Run protected task", type="primary", disabled=client is None,
                                       use_container_width=True)

if submitted:
    if not task.strip():
        st.warning("Enter a task first.")
    elif client:
        with st.spinner("The agent is browsing and Shield is scanning the evidence…"):
            try:
                st.session_state["shield_run"] = client.run(task.strip(), min_sources, min_hosts)
            except ShieldAPIError:
                st.error("The run could not reach the backend. Check the API terminal and try again.")

run = st.session_state.get("shield_run")
if run:
    st.markdown('<div class="section-label">Latest run</div>', unsafe_allow_html=True)
    run_id = run.get("id")
    if run_id and st.button("Refresh scan coverage") and client:
        try:
            run = client.get_run(run_id)
            st.session_state["shield_run"] = run
        except ShieldAPIError:
            st.warning("Could not refresh this run.")
    status = run.get("status", "unknown")
    if status == "failed":
        if run.get("error_service") == "llm_provider" or (
                run.get("error") in {"ConnectError", "ConnectTimeout"} and not run.get("actions")):
            st.error("Could not connect to the configured LLM provider. Check the backend network and LLM_BASE_URL, then restart FastAPI.")
        else:
            st.error(f"Run failed: {run.get('error', 'unknown error')}. Check the backend terminal.")
    elif status == "insufficient_evidence":
        st.warning("The agent did not find enough inspected evidence to answer.")
    elif status == "completed":
        st.success("Task completed")
    else:
        st.info(f"Run status: {status}")

    stats = summary(run)
    st.caption(f"Browsing mode: {run.get('browsing_mode', health.get('browsing_mode', 'restricted') if client else 'unknown')}")
    discovered = run.get("discovered_hosts") or []
    if discovered:
        st.caption("Discovered hosts: " + ", ".join(discovered))
    blocked_urls = run.get("blocked_urls") or []
    if blocked_urls:
        with st.expander(f"Blocked destinations ({len(blocked_urls)})"):
            for item in blocked_urls:
                st.write(f"{item.get('url', '')} — {item.get('reason', 'denied')}")
    cols = st.columns(4)
    for column, label, value in zip(cols, ("Scanned", "Annotated", "Quarantined", "Coverage"),
                                    (stats["scanned"], stats["annotated"], stats["quarantined"], stats["coverage"])):
        column.metric(label, value)
    if stats["partial"]:
        st.warning("Coverage is partial. Some page content was unavailable or has not been scanned.")

    if run.get("answer"):
        st.subheader("Agent answer")
        st.write(run["answer"])
        for url in source_links(run):
            st.link_button(url, url)

    st.subheader("Findings")
    flagged = findings(run)
    if not flagged:
        st.caption("No suspicious passages were reported in the scanned content.")
    else:
        for item in flagged:
            label = f"{item.get('decision', 'alert').title()} · {item.get('location', 'source location unknown')}"
            with st.expander(label):
                if item.get("text"):
                    st.write(item["text"])
                if item.get("occurrences", 1) > 1:
                    st.caption(f"Seen in {item['occurrences']} extracted passages")
                st.write("Score:", f"{item['score']:.3f}" if isinstance(item.get("score"), (int, float)) else "—")
                if item.get("handling_basis") == "instruction_boundary":
                    st.caption("Quarantined by the direct-instruction boundary; the score is the ML model's score.")
                st.write("Source:", item.get("source", "—"))
                st.write("Model:", item.get("model_version", "—"))

    with st.expander("Explore passages and coverage"):
        decision = st.selectbox("Decision", ["All", "Keep", "Annotate", "Quarantine", "Unscanned"])
        for item in passages(run, decision):
            st.markdown(f"**{item.get('decision', 'unknown').title()}** · {item.get('location', '—')}")
            st.caption(item.get("text", ""))
            if item.get("score") is not None:
                st.caption(f"Score {item['score']:.3f} · {item.get('source', '—')}")
        for scan in run.get("scans") or []:
            st.caption(f"{scan.get('url', 'Page')} · {scan.get('coverage', {}).get('scan_status', 'unknown')} · model {scan.get('model_version', 'unknown')}")

with st.expander("About the model and evaluation"):
    st.write("The live detector classifies webpage passages. Scores guide keep, annotate, and quarantine decisions.")
    st.caption("The saved BrowseSafe++ held-out report has F1 0.8601 with inferred passage labels. This is a research result, not a live accuracy claim. See docs/RESEARCH.md for limitations.")
