# Smart Context Engine

A retrieval-augmented generation (RAG) application that turns a PDF into a searchable knowledge source. Ask questions in natural language and inspect the passages and page numbers supporting each answer.

[**Try the live application**](https://smart-context-engine.streamlit.app/)

## Features

- PDF ingestion and page-aware text chunking
- Gemini embeddings and document-grounded answer generation
- Semantic retrieval with page references and similarity scores
- Session-isolated, in-memory vector indexing; no external database account required
- Download answers as Markdown

## Quick start

### Using the live app

1. Open the [live application](https://smart-context-engine.streamlit.app/).
2. Upload a text-based PDF (up to 10 MB and 60 pages), then select **Index PDF**.
3. Enter a question and select **Generate answer**.
4. Review the answer and expandable supporting passages.

### Deploy your own instance

Deploy this repository to [Streamlit Community Cloud](https://share.streamlit.io/) using `main` and `app.py`. In **Manage app → Settings → Secrets**, add only:

```toml
GEMINI_API_KEY = "your-google-api-key"
```

Get an API key from [Google AI Studio](https://aistudio.google.com/apikey). Never commit it to GitHub.

**No Qdrant Cloud account, database URL, payment card, Inngest server, or Docker setup is required.** The app uses Qdrant's in-memory Python client by default. Gemini API access and quotas depend on your account.

### Run locally

```bash
python -m venv .venv
pip install -r requirements.txt
streamlit run app.py
```

Use `.streamlit/secrets.toml` (ignored by Git) for the same Gemini secret. Activate your virtual environment before installing dependencies.

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[Extract and chunk by page]
    B --> C[Gemini embeddings]
    C --> D[Session-local vector index]
    E[User question] --> F[Query embedding]
    F --> D
    D --> G[Relevant passages]
    G --> H[Gemini answer]
    H --> I[Answer and page references]
```

**Stack:** Python · Streamlit · Google GenAI · Qdrant Local · pypdf

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface and session workflow |
| `rag_engine.py` | PDF parsing, embeddings, indexing and retrieval |
| `test_rag_engine.py` | Offline RAG and session isolation tests |
| `.streamlit/config.toml` | App theme and upload configuration |
| `requirements.txt` | Python dependencies |

The original FastAPI/Inngest backend is retained as a reference in `main.py`, `data_loader.py`, and `vector_db.py`; it is **not required** for this deployment. For persistent storage, see the [optional cloud configuration](docs/cloud-mode.md).

## Testing

```bash
python -m unittest -v test_rag_engine
```

The regression tests use real PDF parsing and Qdrant Local with simulated Gemini responses. No API credentials are needed for these tests.

## Limitations

Indexed documents and answers are temporary. Clearing a session or restarting the app removes local vectors, so re-upload the PDF when needed. Only PDFs containing extractable text are supported; scanned PDFs require OCR. Model outputs should be verified against the source passages.

Document text is sent to Gemini. Avoid uploading confidential information to a public demo. This is not an authenticated, production-grade document service.
