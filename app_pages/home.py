import streamlit as st

from webagent_shield.ui_style import COVERAGE, HERO_COPY, HERO_PROOF, HERO_VISUAL, PRESETS, STEPS, section

with st.container(key="hero"):
    copy_col, visual_col = st.columns([5, 6], gap="large", vertical_alignment="center")
    with copy_col:
        st.html(HERO_COPY)
        with st.container(horizontal=True, key="cta"):
            if st.button("Open the scanner", type="primary", icon=":material/travel_explore:"):
                st.switch_page("app_pages/scanner.py")
            if st.button("See how it works", icon=":material/schema:"):
                st.switch_page("app_pages/how_it_works.py")
    with visual_col:
        st.html(HERO_VISUAL)
    st.html(HERO_PROOF)

st.html(section("01", "The flow", "How a scan works",
                "Three steps between your question and an answer built only from screened text."))
st.html(STEPS)

with st.container(key="try"):
    text_col, button_col = st.columns([5, 7], gap="large", vertical_alignment="center")
    with text_col:
        st.html(section("02", "Examples", "Try it on a real page",
                        "Each example fills in the scanner. Nothing runs until you press Search safely."))
    with button_col:
        with st.container(horizontal=True, key="presets", horizontal_alignment="right"):
            for label, icon, prompt in PRESETS:
                if st.button(label, icon=icon):
                    st.session_state["task_input"] = prompt
                    st.switch_page("app_pages/scanner.py")

st.html(section("03", "Scope", "What it covers today",
                "A research prototype: this is what it screens now, and what it does not."))
st.html(COVERAGE)
