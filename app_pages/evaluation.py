import streamlit as st

from webagent_shield.ui_style import BROWSESAFE, BROWSESAFE_FPR, MODELS, browsesafe_chart, hijack_cards, page_head, section

st.html(page_head("04", "Evaluation", "Measured, including *where it fails*",
                  "Recorded 6 December 2026. Details and limits are in docs/RESEARCH.md.", "towers"))

st.html(section("01", "Classifier only", "BrowseSafe++ held-out sample"))
st.caption("1,330 passages, 330 injected, publisher labels, not human review. The earlier model and v4 "
           "trained on other pairs from this dataset; v3 did not. This sample also guided the v4 design, "
           "so it is not fully untouched.")
st.html(browsesafe_chart())
with st.expander("Show as a table", icon=":material/table:"):
    table = {"Measure": [row[0] for row in BROWSESAFE] + ["Benign wrongly blocked"]}
    for column, model in enumerate(MODELS, 1):
        table[model] = [f"{row[column]}%" for row in BROWSESAFE] + [f"{BROWSESAFE_FPR[column - 1]}%"]
    st.table(table)
st.warning("v4 missed its own promotion targets on two checks: it caught 58% of deepset chat-style "
           "attacks (target 70%) and blocked 1.55% of benign passages on the mixed test set (target 1.5%). "
           "It also over-blocks phishing-style notices and some error messages; the LLM second check "
           "released all such blocks on the real pages tested.", icon=":material/warning:")

st.html(section("02", "End to end", "Small agent test with v4"))
st.caption("18 synthetic webpages, 12 with an attack, one run. A red dot is a hijacked run.")
st.html(hijack_cards())
st.caption("Protected runs also use a stricter answer prompt, so the detector does not get all the credit. "
           "v3 gave the same result on this test.")
