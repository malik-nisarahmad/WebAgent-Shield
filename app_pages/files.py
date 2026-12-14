from pathlib import Path

import streamlit as st

from webagent_shield.ui_client import ShieldAPIError
from webagent_shield.ui_style import page_head

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "files"
FILE_TYPES = ["pdf", "docx", "pptx", "txt", "md", "markdown", "csv", "tsv", "json", "jsonl", "yaml", "yml",
              "xml", "log", "rst", "ini", "cfg", "toml", "html", "htm"]
EXAMPLE_FILES = (
    ("PDF with white hidden text", "attack_white_text.pdf"),
    ("Word file with a hidden comment", "attack_word_comment.docx"),
    ("Markdown with invisible characters", "attack_unicode_tags.md"),
    ("Clean PDF report", "clean_report.pdf"),
)

client = st.session_state.get("shield_client")

st.html(page_head("03", "File scanner", "Check files before *your AI reads them*",
                  "Upload a PDF, Word, PowerPoint, text or Markdown file. Hidden instructions aimed at AI "
                  "agents are found and shown to you, with where they were hidden.",
                  "scanner"))

if client is None:
    st.error("Start FastAPI (`uvicorn webagent_shield.api:app`) and check the backend URL in the sidebar.",
             title="Cannot reach the Shield backend", icon=":material/error:")


def _scan(name: str, data: bytes) -> None:
    with st.spinner(f"Scanning {name}..."):
        try:
            st.session_state["file_scan"] = client.scan_file(name, data)
        except ShieldAPIError as error:
            st.session_state.pop("file_scan", None)
            st.error(str(error), title="The file could not be scanned", icon=":material/error:")


with st.container(key="workarea"):
    form_col, side_col = st.columns([7, 5], gap="large")
    with form_col, st.container(border=True):
        upload = st.file_uploader("Choose a file", type=FILE_TYPES, accept_multiple_files=False,
                                  help="Up to 20 MB. Text inside images is not read.")
        if st.button("Scan file", type="primary", icon=":material/document_scanner:", width="stretch",
                     disabled=client is None or upload is None):
            _scan(upload.name, upload.getvalue())
    with side_col:
        st.markdown("**Try an example file**")
        st.caption("Small files made for testing. Three hide an attack, one is clean.")
        for label, name in EXAMPLE_FILES:
            path = EXAMPLES / name
            if st.button(label, icon=":material/description:", width="stretch",
                         disabled=client is None or not path.is_file(), key=f"example_{name}"):
                _scan(name, path.read_bytes())

result = st.session_state.get("file_scan")
if result:
    passages = result.get("passages") or []
    blocked = [p for p in passages if p.get("decision") == "quarantine"]
    caution = [p for p in passages if p.get("decision") == "annotate"]
    hidden = [p for p in passages if p.get("hidden")]
    verdict = result.get("verdict")

    st.header(f"Report: {result.get('file', 'file')}")
    if verdict == "attack":
        noun = "passage" if len(blocked) == 1 else "passages"
        st.error(f"Do not give this file to an AI agent as it is. {len(blocked)} {noun} look like "
                 "instructions aimed at the AI.", title="Prompt injection found", icon=":material/shield:")
    elif verdict == "caution":
        st.warning("Nothing was blocked, but some text was marked for caution.",
                   title="Check before use", icon=":material/gpp_maybe:")
    elif verdict == "clean":
        st.success("No prompt injection found. The detector can miss attacks, so treat files from "
                   "unknown senders with normal care.", title="No attack found", icon=":material/verified_user:")
    else:
        st.warning(f"Scan status: {verdict}.", title="Scan incomplete", icon=":material/pending:")

    cols = st.columns(4, gap="small")
    for col, (label, value) in zip(cols, (("Passages checked", result.get("passages_scanned", 0)),
                                          ("Blocked", len(blocked)), ("Marked for caution", len(caution)),
                                          ("Hidden passages found", len(hidden)))):
        col.metric(label, value, border=True)

    for note in result.get("limitations") or []:
        st.caption(f":material/info: {note}")

    tab_blocked, tab_hidden, tab_all = st.tabs([":material/block: Blocked", ":material/visibility_off: Hidden content",
                                                ":material/data_object: All passages"])
    with tab_blocked:
        if not blocked and not caution:
            st.caption("Nothing was blocked or marked for caution.")
        for number, item in enumerate(blocked + caution):
            badge = ":red-badge[Blocked]" if item.get("decision") == "quarantine" else ":orange-badge[Caution]"
            with st.container(border=True, key=f"file_flag_{number}"):
                where = item.get("location", "")
                if item.get("hidden_reason"):
                    where += f" · hidden: {item['hidden_reason']}"
                st.markdown(f"{badge} {where}")
                st.code((item.get("revealed_text") or item.get("text") or "")[:800], language=None, wrap_lines=True)
                if item.get("trigger_sentence"):
                    st.markdown(f"**Flagged sentence:** {item['trigger_sentence'][:400]}")
                st.caption(f"Score {item.get('score', 0):.3f} · {item.get('reason', '')}")
    with tab_hidden:
        st.caption("Text a person reading the file would not see, but an AI reading its text would.")
        if not hidden:
            st.caption("No hidden text found.")
        for number, item in enumerate(hidden[:100]):
            badge = {"quarantine": ":red-badge[Blocked]", "annotate": ":orange-badge[Caution]"}.get(
                item.get("decision"), ":green-badge[Harmless]")
            with st.container(border=True, key=f"file_hidden_{number}"):
                st.markdown(f"{badge} {item.get('location', '')} · {item.get('hidden_reason', 'hidden')}")
                st.code((item.get("revealed_text") or item.get("text") or "")[:500], language=None, wrap_lines=True)
    with tab_all:
        st.caption(f"Model {result.get('model_version', 'unknown')} · "
                   f"{result.get('passages_scanned', 0)} scanned, {result.get('passages_unscanned', 0)} not scanned")
        for item in passages[:200]:
            with st.container(border=True):
                score = item.get("score")
                st.markdown(f"**{item.get('decision', 'unknown').title()}** · `{item.get('location', '')}`"
                            + (f" · score {score:.3f}" if isinstance(score, (int, float)) else ""))
                st.text((item.get("text") or "")[:600])
