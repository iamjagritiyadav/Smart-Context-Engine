"""Streamlit-native RAG app for Community Cloud.

This entrypoint deliberately avoids local Inngest and Qdrant servers.
For an event-driven deployment, host main.py and its dependencies separately.
"""
import hashlib
import logging
import os

import streamlit as st
from google import genai
from rag_engine import (MAX_FILE_MB, ask_question, clear_document, get_session_store, index_document, reset_store)

st.set_page_config(page_title="Smart Context Engine", page_icon="📚", layout="wide")

st.markdown(
    """
<style>
.stApp { background: #faf8f3; }
[data-testid="stHeader"] { background: #faf8f3; }
.block-container { max-width: 1100px; padding-top: 2rem; }
h1, h2, h3 { color: #312a25; }
div.stButton > button[kind="primary"] { background: #aa342d; border-color: #aa342d; }
</style>
""",
    unsafe_allow_html=True,
)


def setting(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        try:
            value = st.secrets.get(name)
        except (FileNotFoundError, KeyError):
            value = None
    return str(value).strip() if value else ""


@st.cache_resource
def ai_client(api_key: str):
    return genai.Client(api_key=api_key)


mode = (setting("QDRANT_MODE") or "memory").lower()
cloud = mode == "cloud"

st.title("Smart Context Engine")
st.caption("Upload a PDF. Ask questions. Get document-grounded answers with page references.")
with st.sidebar:
    st.header("Configuration")
    st.write("Vector store: Qdrant Cloud" if cloud else "Vector store: session-local Qdrant (no card or cloud account needed).")
    if cloud:
        st.info("Document text is sent to Gemini and stored in the configured cloud collection. Cloud data remains after session clear. Do not upload sensitive files.")
    else:
        st.info("Vectors and passages are stored in memory for this session only; restarting or clearing the session discards them. Text is sent to Gemini for embeddings and answers. Do not upload sensitive files.")
    if st.button("Clear this session"):
        reset_store(st.session_state)
        st.session_state["upload_epoch"] = st.session_state.get("upload_epoch", 0) + 1
        st.rerun()

gemini_key = setting("GEMINI_API_KEY")
qdrant_url = setting("QDRANT_URL")
qdrant_key = setting("QDRANT_API_KEY")
if mode not in ("memory", "cloud"):
    st.error("QDRANT_MODE must be memory or cloud.")
    st.stop()
required = [("GEMINI_API_KEY", gemini_key)]
if cloud:
    required.extend([("QDRANT_URL", qdrant_url), ("QDRANT_API_KEY", qdrant_key)])
missing = [name for name, value in required if not value]
if missing:
    st.error("Missing deployment secrets: " + ", ".join(missing) + ". Configure them in Streamlit app Secrets.")
    st.stop()

if cloud and not qdrant_url.startswith("https://"):
    st.error("QDRANT_URL must be an HTTPS endpoint.")
    st.stop()

try:
    ai = ai_client(gemini_key)
    db = get_session_store(st.session_state, mode, qdrant_url, qdrant_key)
except Exception as exc:
    logging.warning("Client initialization failed: %s", type(exc).__name__)
    st.error("Could not initialize the configured AI or vector database client.")
    st.stop()

left, right = st.columns([1, 1.2], gap="large")
with left:
    st.subheader("01 · Document ingestion")
    uploaded = st.file_uploader("Upload a text-based PDF (up to 10 MB)", type=["pdf"], key=f"pdf_upload_{st.session_state.get('upload_epoch', 0)}")
    if uploaded:
        content = uploaded.getvalue()
        if len(content) > MAX_FILE_MB * 1024 * 1024:
            clear_document(st.session_state)
            st.error(f"The maximum PDF size is {MAX_FILE_MB} MB.")
        else:
            fingerprint = hashlib.sha256(content).hexdigest()
            if st.session_state.get("uploaded_hash") != fingerprint:
                # A different upload must not silently search the previous document.
                clear_document(st.session_state)
            if st.button("Index PDF", type="primary"):
                try:
                    with st.spinner("Extracting text, generating embeddings and indexing..."):
                        document_id, count = index_document(ai, db, content, uploaded.name, st.session_state["vector_session_id"], cloud=cloud)
                    st.session_state.update(
                        document_id=document_id,
                        document_name=uploaded.name,
                        chunk_count=count,
                        uploaded_hash=fingerprint,
                    )
                except Exception as exc:
                    logging.warning("PDF ingestion failed: %s", type(exc).__name__)
                    st.error("Unable to index the PDF. Check the app logs, API key, quota and Qdrant connectivity.")
    else:
        clear_document(st.session_state)
    if st.session_state.get("document_id"):
        st.success(f"Indexed: {st.session_state['document_name']} · {st.session_state['chunk_count']} chunks")

with right:
    st.subheader("02 · Ask your document")
    with st.form("question_form"):
        question = st.text_area("Your question", placeholder="What are the main skills mentioned in this document?")
        top_k = st.slider("Context passages", min_value=2, max_value=10, value=5)
        submitted = st.form_submit_button("Generate answer", type="primary")
    if submitted:
        if not st.session_state.get("document_id"):
            st.warning("Please upload and index a PDF first.")
        elif not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Searching the document and preparing an answer..."):
                    answer, sources = ask_question(ai, db, st.session_state["document_id"], question.strip(), top_k)
                st.markdown("#### Answer")
                st.write(answer)
                if sources:
                    with st.expander(f"Supporting passages ({len(sources)})"):
                        for source in sources:
                            st.markdown(f"**Page {source['page']}** · similarity {source['score']:.2f}")
                            st.write(source["text"])
            except Exception as exc:
                logging.warning("Question answering failed: %s", type(exc).__name__)
                st.error("Could not complete the question. Check app logs and your API quotas.")
