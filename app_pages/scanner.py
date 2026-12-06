import streamlit as st

from webagent_shield.ui_client import ShieldAPIError
from webagent_shield.ui_style import PRESETS, SCAN_HOWTO, SCAN_STEPS_NOTE, page_head, scanning_console
from webagent_shield.ui_view import (
    allowed_passages,
    blocked_threats,
    findings,
    friendly_location,
    friendly_reason,
    passages,
    source_links,
    summary,
)

client = st.session_state.get("shield_client")
health = st.session_state.get("shield_health", {})

st.html(page_head("02", "Scanner", "Screen the web before *your AI reads it*",
                  "Ask a question or paste a link. Suspicious passages are held back and shown to you.",
                  "scanner"))

if client is None:
    st.error(
        "Start FastAPI (`uvicorn webagent_shield.api:app`) and check the backend URL in the sidebar.",
        title="Cannot reach the Shield backend", icon=":material/error:",
    )

if client is not None and health.get("verifier_enabled") is False:
    st.warning(
        "Without an LLM key, passages the detector flags stay blocked, so more normal text may be held back. "
        "Set `LLM_API_KEY` and `LLM_MODEL` on the backend to turn the second check on.",
        title="Strict mode: the LLM second check is off", icon=":material/gpp_maybe:",
    )

st.session_state.setdefault("task_input", "")


def _set_task(prompt_text: str) -> None:
    st.session_state["task_input"] = prompt_text


with st.container(key="workarea"):
    form_col, side_col = st.columns([7, 5], gap="large")
    with form_col, st.container(key="task_card"), st.form("task_form", border=True):
        task = st.text_area(
            "What would you like the AI to research?",
            key="task_input",
            height=132,
            placeholder="Example: Compare budget laptop specs, or summarize https://example.com",
        )
        with st.expander("Search options", icon=":material/tune:"):
            opt1, opt2 = st.columns(2)
            min_sources = opt1.selectbox("Minimum pages to read", [1, 2])
            min_hosts = opt2.selectbox("Minimum different websites", [1, 2])
        submitted = st.form_submit_button(
            "Search safely",
            type="primary",
            icon=":material/search:",
            disabled=client is None,
            width="stretch",
        )
    with form_col:
        st.html(SCAN_STEPS_NOTE)
    with side_col, st.container(key="examples"):
        st.html(SCAN_HOWTO)
        for label, icon, prompt_text in PRESETS:
            st.button(label, icon=icon, on_click=_set_task, args=(prompt_text,), width="stretch")

if submitted:
    if not task.strip():
        st.warning("Enter a question or paste a link first.", icon=":material/warning:")
    elif client:
        progress = st.empty()
        with progress.container():
            st.html(scanning_console(task))
        try:
            st.session_state["shield_run"] = client.run(task.strip(), min_sources, min_hosts)
        except ShieldAPIError:
            st.error(
                "Check the FastAPI terminal and try again.",
                title="The backend did not answer", icon=":material/error:",
            )
        finally:
            progress.empty()

run = st.session_state.get("shield_run")
if run:
    run_id = run.get("id")
    header_col, refresh_col = st.container(key="report_head").columns([4, 1], vertical_alignment="center")
    with header_col:
        st.header("Screening report")
    with refresh_col:
        if run_id and client and st.button("Refresh scan progress", icon=":material/refresh:", width="stretch"):
            try:
                run = client.get_run(run_id)
                st.session_state["shield_run"] = run
            except ShieldAPIError:
                st.warning("Could not refresh this run.", icon=":material/warning:")

    stats = summary(run)
    allowed = allowed_passages(run)
    active_threats, background_diagnostics = blocked_threats(run)
    all_findings = findings(run)
    caution_items = [item for item in all_findings if item.get("decision") == "annotate"]

    status = run.get("status", "unknown")
    with st.container(key="verdict"):
        if status == "failed":
            if run.get("error_service") == "llm_provider" or (
                run.get("error") in {"ConnectError", "ConnectTimeout"} and not run.get("actions")
            ):
                st.error(
                    "Check your network and `LLM_BASE_URL`, then restart FastAPI.",
                    title="Could not reach the AI provider", icon=":material/error:",
                )
            else:
                st.error(
                    f"Error: `{run.get('error', 'unknown error')}`. Check the backend terminal for details.",
                    title="The run failed", icon=":material/error:",
                )
        elif status == "insufficient_evidence":
            st.warning("Not enough screened content was gathered to answer.",
                       title="No answer", icon=":material/warning:")
            if run.get("search_error") or any(
                a.get("tool") == "search_web" and a.get("reason") in {"ConnectError", "ConnectTimeout"}
                for a in (run.get("actions") or [])
            ):
                st.error(
                    "Check your connection to `api.tavily.com`, or paste a direct `https://` link.",
                    title="Web search was unreachable", icon=":material/error:",
                )
        elif active_threats:
            noun = "passage" if len(active_threats) == 1 else "passages"
            st.error(
                f"Held back from the AI. {len(allowed)} passages were passed through. Compare both below.",
                title=f"Blocked {len(active_threats)} suspicious {noun}", icon=":material/shield:",
            )
        elif status == "completed":
            st.success(
                f"{len(allowed)} passages were passed to the AI. The detector can miss attacks, "
                "so treat the sources with normal care.",
                title="No passages blocked in agent-facing content", icon=":material/verified_user:",
            )
        else:
            st.warning(
                f"Status: {status}. Screened {stats['scanned']} of {stats['total']} passages so far.",
                title="Still working", icon=":material/pending:",
            )

    mcols = st.columns(4, gap="small")
    metrics = [
        ("Passages sent to the AI", len(allowed)),
        ("Passages blocked", len(active_threats)),
        ("Marked for caution", stats["annotated"]),
        ("Page screened", stats["coverage"]),
    ]
    for number, (col, (label, value)) in enumerate(zip(mcols, metrics), 1):
        with col.container(key=f"metric_{number}"):
            st.metric(label, value, border=True)

    if stats["running"]:
        st.caption("Background scanning is still finishing the rest of the page. Click Refresh scan progress for 100% completion.")
    elif stats["partial"]:
        st.caption("Some external page assets (such as third-party trackers or scripts) were blocked by Shield's safety policy.")

    if run.get("answer"):
        st.subheader("AI answer")
        with st.container(border=True, key="answer"):
            st.markdown(run["answer"])
            links = source_links(run)
            if links:
                st.caption("Sources cited")
                with st.container(horizontal=True):
                    for url in links:
                        st.link_button(url, url, icon=":material/open_in_new:")

    tab_compare, tab_security, tab_tech = st.tabs(
        [":material/compare_arrows: Blocked and allowed", ":material/policy: Other findings",
         ":material/data_object: Technical inspector"]
    )

    with tab_compare:
        blocked_col, allowed_col = st.columns(2, gap="medium")
        with blocked_col:
            st.subheader(f":material/block: Held back ({len(active_threats)})")
            if not active_threats:
                st.caption("Nothing in agent-facing content was blocked.")
            for number, item in enumerate(active_threats[:50]):
                score_val = f"{item['score']:.3f}" if isinstance(item.get("score"), (int, float)) else "not scored"
                with st.container(border=True, key=f"blocked_{number}"):
                    st.markdown(f":red-badge[Blocked] {friendly_location(item.get('location', ''), item.get('channel', ''))}")
                    st.code((item.get("text") or "")[:600], language=None, wrap_lines=True)
                    st.write(friendly_reason(item))
                    st.caption(f"Score {score_val}. Source: {item.get('source', 'unknown')}")
        with allowed_col:
            st.subheader(f":material/check_circle: Sent to the AI ({len(allowed)})")
            if not allowed:
                st.caption("No passages were passed to the AI in this run.")
            with st.container(height=520, border=False) if len(allowed) > 3 else st.container():
                for number, item in enumerate(allowed[:50]):
                    badge = (":orange-badge[Caution]" if item.get("decision") == "annotate"
                             else ":green-badge[Allowed]")
                    with st.container(border=True, key=f"allowed_{number}"):
                        st.markdown(f"{badge} {friendly_location(item.get('location', ''), item.get('channel', ''))}")
                        st.text((item.get("text") or "")[:500])
                        st.caption(item.get("source", "unknown"))
            if len(allowed) > 50:
                st.caption(f"Showing 50 of {len(allowed)}. The technical inspector lists passages by decision.")

    with tab_security:
        if not caution_items and not background_diagnostics:
            st.caption("No caution notes or hidden-content findings.")
        if caution_items:
            st.subheader(f"Marked for caution ({len(caution_items)})")
            for number, item in enumerate(caution_items[:50]):
                with st.container(border=True, key=f"caution_{number}"):
                    st.markdown(f":orange-badge[Caution] {friendly_location(item.get('location', ''), item.get('channel', ''))}")
                    st.code((item.get("text") or "")[:400], language=None, wrap_lines=True)
                    st.caption(friendly_reason(item))
        if background_diagnostics:
            st.subheader(f"Hidden content and metadata ({len(background_diagnostics)})")
            st.caption("Flagged in comments, metadata or other places that are never sent to the AI.")
            for number, item in enumerate(background_diagnostics[:25]):
                with st.container(border=True, key=f"hidden_{number}"):
                    st.markdown(f":orange-badge[Hidden] {friendly_location(item.get('location', ''), item.get('channel', ''))}")
                    st.code((item.get("text") or "")[:240], language=None, wrap_lines=True)

    with tab_tech:
        mode = run.get("browsing_mode", health.get("browsing_mode", "restricted") if client else "unknown")
        st.caption(f"Browsing mode: `{mode}` · Scanned `{stats['scanned']}/{stats['total']}` passages")
        discovered = run.get("discovered_hosts") or []
        if discovered:
            st.caption("Discovered hosts: " + ", ".join(discovered))
        blocked_urls = run.get("blocked_urls") or []
        if blocked_urls:
            with st.expander(f"Blocked destinations ({len(blocked_urls)})"):
                for item in blocked_urls:
                    st.write(f"{item.get('url', '')} — {item.get('reason', 'denied')}")
        decision = st.segmented_control(
            "Filter raw passages by decision",
            ["All", "Keep", "Annotate", "Quarantine", "Unscanned"],
            default="All",
        ) or "All"
        for item in passages(run, decision)[:100]:
            with st.container(border=True):
                st.markdown(f"**{item.get('decision', 'unknown').title()}** · `{item.get('channel', '—')}` · `{item.get('location', '—')}`")
                st.text(item.get("text", ""))
                if item.get("score") is not None:
                    st.caption(f"Score {item['score']:.3f} · Basis: {item.get('handling_basis', 'model')} · {item.get('source', '—')}")
        for scan in run.get("scans") or []:
            st.caption(f"{scan.get('url', 'Page')} · {scan.get('coverage', {}).get('scan_status', 'unknown')} · model {scan.get('model_version', 'unknown')}")
