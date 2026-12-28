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

st.set_page_config(page_title="Smart Context Engine", page_icon="📚", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
<style>
.block-container { max-width: 930px; padding-top: 3rem; padding-bottom: 4rem; }
h1 { letter-spacing: -0.045em; font-weight: 700; }
h2, h3 { letter-spacing: -0.025em; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 14px; }
[data-testid="stFileUploaderDropzone"] { border: 1px dashed #B6C4D5; border-radius: 10px; }
[data-testid="stForm"] { border-radius: 14px; }
[data-testid="stMarkdownContainer"] p { line-height: 1.65; }
@media (max-width: 640px) {
  .block-container { padding-top: 2rem; }
  h1 { font-size: 2rem !important; }
}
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


def forget_document():
    clear_document(st.session_state)
    st.session_state.pop("last_answer", None)


def clear_session():
    reset_store(st.session_state)
    st.session_state.pop("last_answer", None)
    st.session_state["upload_epoch"] = st.session_state.get("upload_epoch", 0) + 1


mode = (setting("QDRANT_MODE") or "memory").lower()
cloud = mode == "cloud"

st.title("Smart Context Engine")
st.caption("A document-grounded AI research workspace. Upload a PDF and ask questions backed by its source pages.")

with st.sidebar:
    st.subheader("Workspace settings")
    st.caption("Vector storage: Qdrant Cloud" if cloud else "Vector storage: session-local memory")
    st.caption(
        "Cloud records persist after clearing the session."
        if cloud else
        "Indexed passages are temporary and cleared when you reset or lose this session."
    )
    st.caption("Document text is sent to Gemini. Avoid uploading sensitive files.")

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
    previous_store = st.session_state.get("vector_store")
    db = get_session_store(st.session_state, mode, qdrant_url, qdrant_key)
    if previous_store is not db:
        st.session_state.pop("last_answer", None)
except Exception as exc:
    logging.warning("Client initialization failed: %s", type(exc).__name__)
    st.error("Could not initialize the configured AI or vector database client.")
    st.stop()

with st.container(border=True):
    heading, action = st.columns([3, 1], vertical_alignment="center")
    with heading:
        st.subheader("Your document")
    with action:
        st.button("Reset", key="reset_workspace", on_click=clear_session, use_container_width=True)

    uploaded = st.file_uploader(
        "Upload a text-based PDF",
        type=["pdf"],
        key=f"pdf_upload_{st.session_state.get('upload_epoch', 0)}",
        help="Maximum 10 MB, 60 pages. Scanned-image PDFs need OCR.",
    )
    if uploaded:
        content = uploaded.getvalue()
        if len(content) > MAX_FILE_MB * 1024 * 1024:
            forget_document()
            st.error(f"The maximum PDF size is {MAX_FILE_MB} MB.")
        else:
            fingerprint = hashlib.sha256(content).hexdigest()
            if st.session_state.get("uploaded_hash") != fingerprint:
                forget_document()
            if st.session_state.get("document_id"):
                st.success(f"Ready to ask · {st.session_state['chunk_count']} indexed passages")
                st.caption(st.session_state["document_name"])
            elif st.button("Index PDF", type="primary", use_container_width=True):
                try:
                    with st.spinner("Extracting and indexing your document…"):
                        document_id, count = index_document(
                            ai, db, content, uploaded.name,
                            st.session_state["vector_session_id"], cloud=cloud,
                        )
                    st.session_state.update(
                        document_id=document_id,
                        document_name=uploaded.name,
                        chunk_count=count,
                        uploaded_hash=fingerprint,
                    )
                    st.rerun()
                except Exception as exc:
                    logging.warning("PDF ingestion failed: %s", type(exc).__name__)
                    st.error("Unable to index this PDF. Check the document, API key and quota.")
    else:
        forget_document()
        st.caption("Choose a PDF to start. Document text is sent to Gemini; avoid sensitive files.")

ready = bool(st.session_state.get("document_id"))
with st.container(border=True):
    st.subheader("Ask your document")
    with st.form(f"question_form_{st.session_state.get('upload_epoch', 0)}", border=False):
        question = st.text_area(
            "Your question",
            placeholder="What are the key findings in this document?",
            height=100,
            max_chars=2000,
            disabled=not ready,
            key=f"question_{st.session_state.get('upload_epoch', 0)}",
        )
        with st.expander("Retrieval settings"):
            top_k = st.slider("Context passages", min_value=2, max_value=10, value=5,
                              help="Number of passages retrieved to answer your question.")
        submitted = st.form_submit_button(
            "Generate answer", type="primary", use_container_width=True,
            disabled=not ready,
        )
    if not ready:
        st.caption("Index your PDF to enable questions.")
    elif submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Searching your document and preparing an answer…"):
                    answer, sources = ask_question(ai, db, st.session_state["document_id"], question.strip(), top_k)
                st.session_state["last_answer"] = {
                    "document_id": st.session_state["document_id"],
                    "question": question.strip(),
                    "answer": answer,
                    "sources": sources,
                }
            except Exception as exc:
                logging.warning("Question answering failed: %s", type(exc).__name__)
                st.error("Could not complete the question. Check the app logs and API quota.")

result = st.session_state.get("last_answer")
if ready and result and result["document_id"] == st.session_state.get("document_id"):
    with st.container(border=True):
        st.subheader("Answer")
        st.caption(result["question"])
        st.markdown(result["answer"])
        if result["sources"]:
            st.divider()
            st.markdown("#### Supporting sources")
            for i, source in enumerate(result["sources"], 1):
                with st.expander(f"Passage {i} · Page {source['page']} · Similarity {source['score']:.2f}"):
                    st.write(source["text"])
        st.download_button(
            "Download answer", data=result["answer"], file_name="smart-context-answer.md",
            mime="text/markdown", use_container_width=True,
        )
