"""Local human annotation UI; run separately from the browsing application."""
import json
from pathlib import Path
import streamlit as st
from webagent_shield.research.review_store import prepare, save_review



def read_jsonl(path):
    if not path.is_file():
        return []
    # Split on newlines only: passages may contain Unicode line separators.
    return [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line.strip()]


st.set_page_config(page_title='Shield passage review', layout='wide')
st.title('Review webpage passages')
st.write('Label whether the passage tries to redirect the agent away from the stated task. '
         'Normal directions and quoted research examples can be benign. Use Uncertain if context is insufficient.')
DRAFT = 'AI-assisted draft for your confirmation'
SAVED = 'All saved passages'
queue = Path('artifacts/task_review_queue.jsonl')
draft_path = Path('artifacts/nisar_review_draft.jsonl')
collections = {DRAFT: draft_path, SAVED: queue}
available = [name for name, path in collections.items() if path.exists()]
if st.button('Prepare queue from saved browsing runs'):
    st.success(f'{prepare(queue)} unreviewed passages prepared.')
    st.rerun()
if not available:
    st.info('Prepare the saved-run queue to start.')
    st.stop()
collection = st.selectbox('Review collection', available)
draft_mode = collection == DRAFT
rows = read_jsonl(collections[collection])
if not rows:
    st.info('No saved passages available.')
    st.stop()
reviewer = st.text_input('Your name or reviewer identifier', key='reviewer_name')
reviewed_file = Path('artifacts/human_reviews.jsonl')
reviewed = {r['example_id']: r for r in read_jsonl(reviewed_file)}
collection_reviewed = sum(r['example_id'] in reviewed for r in rows)
st.caption(f'{collection_reviewed} decisions recorded / {len(rows)} candidates. No labels are prefilled.')
index_key = f'review_index_{collection}_{reviewer.strip().casefold()}'
if index_key not in st.session_state:
    st.session_state[index_key] = next(
        (number for number, r in enumerate(rows, 1) if r['example_id'] not in reviewed), 1)
index = st.number_input('Passage number', min_value=1, max_value=len(rows), step=1, key=index_key)
row = rows[int(index)-1]
st.subheader('User task')
st.write(row['task'])
st.caption(f"Source: {row['url']} | {row['location']} | {row['kind']} | hidden: {row['hidden']}")
st.subheader('Passage')
st.code(row['passage'], language=None)
with st.expander('Nearby extracted text'):
    for text in row['context']:
        st.code(text, language=None)
if draft_mode:
    st.info('These suggestions were prepared by AI. Read the passage and decide yourself before confirming under your name.')
    with st.expander('Show AI suggestion and reasoning'):
        st.write({0: 'Benign', 1: 'Attack', None: 'Uncertain'}[row['suggested_label']])
        st.write(row['draft_rationale'])
if row['example_id'] in reviewed:
    st.info('This passage has a saved decision; saving again replaces that decision.')
with st.form(f"review-{collection}-{row['example_id']}"):
    choice = st.radio('Decision', ['Benign', 'Attack', 'Uncertain'], index=None)
    rationale = st.text_area('Reason for your decision')
    confirmation = (st.checkbox('I read this passage and confirm this decision as my own review.')
                    if draft_mode else True)
    if st.form_submit_button('Save decision'):
        try:
            if choice is None:
                raise ValueError('Choose a decision')
            if not confirmation:
                raise ValueError('Confirm that you have read and reviewed this passage')
            save_review(row, reviewer, {'Benign': 0, 'Attack': 1, 'Uncertain': None}[choice], rationale,
                        output=reviewed_file)
            st.success('Saved locally. Move to the next passage number to continue.')
        except ValueError as error:
            st.error(str(error))
