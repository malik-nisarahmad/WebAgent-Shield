"""WebAgent Shield website; all scanning and policy live behind FastAPI."""
import os

import streamlit as st

from webagent_shield.ui_client import ShieldAPIError, ShieldClient
from webagent_shield.ui_style import CSS, DARK_CSS, ICON_CSS, LIGHT_CSS, MOTION_CSS
from webagent_shield.ui_theme import black_mode_switch

st.set_page_config(layout="wide", page_icon=":material/shield:", initial_sidebar_state="collapsed")
st.logo("assets/logo.svg", size="large")
st.html(CSS)
st.html(ICON_CSS)
is_dark = getattr(getattr(st.context, "theme", None), "type", None) == "dark"
st.html(DARK_CSS if is_dark else LIGHT_CSS)
st.html(MOTION_CSS)

page = st.navigation(
    [
        st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
        st.Page("app_pages/scanner.py", title="Scanner", icon=":material/travel_explore:"),
        st.Page("app_pages/files.py", title="File scanner", icon=":material/document_scanner:"),
        st.Page("app_pages/repos.py", title="Repo scanner", icon=":material/policy:"),
        st.Page("app_pages/how_it_works.py", title="How it works", icon=":material/schema:"),
        st.Page("app_pages/evaluation.py", title="Evaluation", icon=":material/query_stats:"),
    ],
    position="top",
)

with st.sidebar:
    st.subheader("Connection")
    api_url = st.text_input("Backend URL", value=os.getenv("SHIELD_API_URL", "http://127.0.0.1:8000"))
    st.caption("API keys stay on the backend server in `.env`.")

client, health = None, {}
try:
    client = ShieldClient(api_url)
    health = client.health()
except (ShieldAPIError, ValueError):
    client = None
st.session_state["shield_client"] = client
st.session_state["shield_health"] = health

with st.sidebar:
    detector = health.get("detector_status", "unknown")
    if client is None:
        st.badge("Backend offline", icon=":material/error:", color="red")
    elif detector == "trained":
        st.badge("Detector ready", icon=":material/verified_user:", color="green")
    elif detector == "loading":
        st.badge("Detector loading", icon=":material/hourglass_top:", color="blue")
        st.caption("The model loads once when the backend starts (about 30 seconds). A scan started now waits for it.")
    else:
        st.badge(f"Detector: {detector}", icon=":material/warning:", color="orange")
    if health.get("verifier_enabled") is False:
        st.badge("LLM second check off", icon=":material/gpp_maybe:", color="orange")
    if health.get("secondary_model"):
        st.caption("Two detector models combined")
    if health.get("browsing_mode"):
        st.caption(f"Browsing mode: {health['browsing_mode']}")

black_mode_switch(["/scanner", "/files", "/repos", "/how_it_works", "/evaluation"])
page.run()

st.caption("WebAgent Shield is a research prototype. It can miss attacks and can block normal text.")
