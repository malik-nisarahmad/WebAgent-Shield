import streamlit as st

from webagent_shield.ui_style import COVERAGE, HERO, PAUSE_CSS, PRESETS, STEPS, section

st.html(HERO)

with st.container(horizontal=True, key="cta", vertical_alignment="center"):
    if st.button("Open the scanner", type="primary", icon=":material/travel_explore:"):
        st.switch_page("app_pages/scanner.py")
    if st.button("See how it works", icon=":material/schema:"):
        st.switch_page("app_pages/how_it_works.py")
    st.space("stretch")
    paused = st.toggle("Pause motion", key="pause_motion")
if paused:
    st.html(PAUSE_CSS)

st.html(section("01", "The flow", "Ask. Screen. Review."))
st.html(STEPS)

st.html(section("02", "Examples", "Try it on a real page"))
with st.container(horizontal=True, key="presets"):
    for label, icon, prompt in PRESETS:
        if st.button(label, icon=icon):
            st.session_state["task_input"] = prompt
            st.switch_page("app_pages/scanner.py")
st.caption("Fills in the scanner. Nothing runs until you press Search safely.")

st.html(section("03", "Scope", "What it covers today"))
st.html(COVERAGE)
