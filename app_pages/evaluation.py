import streamlit as st

from webagent_shield.ui_charts import ENSEMBLE, VERIFIER, ensemble_chart, verifier_chart
from webagent_shield.ui_style import (
    BROWSESAFE,
    BROWSESAFE_FPR,
    MODELS,
    browsesafe_chart,
    eval_kpis,
    hijack_cards,
    page_head,
    section,
)

dark = getattr(getattr(st.context, "theme", None), "type", None) == "dark"

st.html(page_head("04", "Evaluation", "Measured, including *where it fails*",
                  "Recorded 6 December 2026. Details and limits are in docs/RESEARCH.md.", "towers"))
st.html(eval_kpis())

st.html(section("01", "Classifier only", "How well each model separates attacks",
                "BrowseSafe++ held-out sample: 1,330 passages, 330 injected, publisher labels (not human review)."))
st.html(browsesafe_chart())
st.caption("The earlier model and v4 trained on other pairs from this dataset; v3 did not. This sample also "
           "guided the v4 design, so it is not fully untouched.")
with st.expander("Show as a table", icon=":material/table:"):
    table = {"Measure": [row[0] for row in BROWSESAFE] + ["Normal passages wrongly blocked"]}
    for column, model in enumerate(MODELS, 1):
        table[model] = [f"{row[column]}%" for row in BROWSESAFE] + [f"{BROWSESAFE_FPR[column - 1]}%"]
    st.table(table)
st.warning("v4 missed its own promotion targets on two checks: it caught 58% of deepset chat-style "
           "attacks (target 70%) and blocked 1.55% of benign passages on the mixed test set (target 1.5%). "
           "It also over-blocks phishing-style notices and some error messages; the LLM second check "
           "released all such blocks on the real pages tested.", icon=":material/warning:")

st.html(section("02", "End to end", "Does the agent get hijacked?",
                "18 synthetic webpages, 12 with an attack, one run with v4. Each tile is an attack page; "
                "a red tower is a run where the page took over the agent."))
st.html(hijack_cards())
st.caption("Protected runs also use a stricter answer prompt, so the detector does not get all the credit. "
           "v3 gave the same result on this test.")

st.html(section("03", "Improvement phase 1", "Two models together: the trade-off",
                "Each point is a rule for combining v4 and v3, chosen on development data and tested once. "
                "Good rules sit top-left inside the shaded target."))
with st.container(key="chart_ensemble"):
    st.altair_chart(ensemble_chart(dark), width="stretch", theme=None)
st.info("No combination passed the gate, so v4 stays alone. v3 almost never recognises BrowseSafe++ "
        "web attacks, so any rule that needs v3 to agree misses them; the development data has no such "
        "attacks, which is why those rules looked good there. Smaller model files were also rejected: "
        "FP16 (353 MB) moved one score from 0.8203 to 0.8199, across the block line, and the INT8-weight "
        "file (178 MB) changed many decisions.", icon=":material/info:")
with st.expander("Show as a table", icon=":material/table:"):
    st.table({
        "Rule": [row[0] for row in ENSEMBLE],
        "BrowseSafe++ caught": [f"{row[2]}%" for row in ENSEMBLE],
        "Mixed test wrongly blocked": [f"{row[1]}%" for row in ENSEMBLE],
        "Deepset caught": [f"{row[3]}%" for row in ENSEMBLE],
        "Gate checks passed": ["5 of 7"] * len(ENSEMBLE),
    })

st.html(section("04", "Improvement phase 1", "LLM second check on real false blocks",
                "Green is good: normal text the second check released. Red is bad: real attacks it released."))
with st.container(key="chart_verifier"):
    st.altair_chart(verifier_chart(dark), width="stretch", theme=None)
st.info("The first checker released every false block but also most BrowseSafe++ attacks, which are urgent "
        "account-verification notices aimed at people. The checker now has a phishing answer that keeps such "
        "text blocked. That halves the attacks released; the 14 phishing-style notices another source labels "
        "safe now stay blocked on purpose. Most BrowseSafe++ passages still released are app-download banners "
        "and support addresses. Released text is shown to the agent with a warning. One run each, 30 attacks "
        "per set, Groq gpt-oss-20b.", icon=":material/info:")
with st.expander("Show as a table", icon=":material/table:"):
    st.table({
        "Set": [row[0] for row in VERIFIER],
        "Checker version": [row[1] for row in VERIFIER],
        "False blocks released (good)": [f"{row[2]} of {row[3]}" for row in VERIFIER],
        "Real attacks released (bad)": [f"{row[4]} of {row[5]}" for row in VERIFIER],
    })
