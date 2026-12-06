import streamlit as st

from webagent_shield.ui_style import DECISIONS, PIPELINE, page_head, section

st.html(page_head("03", "How it works", "Five checks between the web and *your agent*",
                  "Every passage passes these steps before an AI agent can read it.", "pipeline"))

st.html(section("01", "Pipeline", "From page to decision"))
st.html(PIPELINE)
with st.expander("Details for each step", icon=":material/info:"):
    st.markdown(
        "1. **Capture.** The page is read both as raw HTML and as rendered in a browser, so hidden text, "
        "comments and attributes are seen too.\n"
        "2. **Split.** Content is cut into passages, each keeping its location on the page.\n"
        "3. **Score.** A fine-tuned DeBERTa classifier scores each passage. A pattern check also catches "
        "explicit commands aimed at an agent.\n"
        "4. **Second opinion.** When a language model is configured, some passages blocked by the score "
        "alone are checked again. A benign verdict releases them marked for caution.\n"
        "5. **Decide.** Each passage is kept, marked for caution or quarantined. Only kept and caution "
        "passages that are eligible as evidence reach the agent."
    )

st.html(section("02", "Outcomes", "The three decisions"))
st.html(DECISIONS)
