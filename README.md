# Smart Context Engine

A document-grounded RAG demo with PDF ingestion, Gemini embeddings, Qdrant vector search, page-level sources, and a Streamlit interface.

## Streamlit Community Cloud (recommended demo deployment)

This deployment uses a **Streamlit-native RAG pipeline** rather than Inngest. It does **not** require a localhost event server, Docker, or an always-on FastAPI backend.

### Setup

1. Create a Google Gemini API key in Google AI Studio.
2. No Qdrant Cloud account or card is required for the default in-memory mode.
3. In Streamlit Community Cloud, create a deployment for this repository with main file path `app.py`. Choose a supported Python 3.12 version if available.
4. Under **Manage app → Settings → Secrets**, configure:

```toml
GEMINI_API_KEY = "your-google-api-key"
```

Do not commit secrets to GitHub. The default mode requires only the Gemini key. API availability and quotas depend on your Gemini account.

### Optional Qdrant Cloud

For persistent cloud vectors, provision your own cluster and explicitly opt in with these additional secrets:

```toml
QDRANT_MODE = "cloud"
QDRANT_URL = "https://your-cluster-url"
QDRANT_API_KEY = "your-qdrant-api-key"
```

Without `QDRANT_MODE = "cloud"`, the app uses a separate Qdrant `:memory:` instance for each Streamlit session. No Qdrant network service is used. Cloud mode requires both cloud credentials.

### Usage

- Upload a text-based PDF (max 10 MB and 60 pages).
- Click **Index PDF**.
- Ask questions; inspect supporting passages and page numbers.
- Re-uploading the same file uses deterministic vector IDs, so points are updated rather than duplicated.

### Security and operational limits

This is a public **demo**, not a private multi-tenant document service. Uploaded text is sent to Gemini for embeddings and answers. Default mode holds vectors and passages in a separate in-memory Qdrant client per Streamlit session; changing/removing the active PDF or clearing the session removes its local vectors. Restarting or losing the session requires re-uploading. Cloud mode uses session-scoped document IDs and filtered queries; cloud records persist even after clearing the UI and must be managed by the cluster owner. There is no authentication, comprehensive retention policy, or complete prompt-injection defense. **Do not upload sensitive documents**.

Scanned-image PDFs need an OCR pipeline; this version handles PDFs with extractable text. API quotas, paid usage, network failures, and cloud sleeps still apply.

## Architecture

```
Browser → Streamlit (app.py) → pypdf → Gemini Embeddings
                                      ↓
                         Session-local Qdrant (default)
                         or optional Qdrant Cloud
                                      ↓
User question → Gemini query embedding → Qdrant filtered retrieval
                                      ↓
                            Gemini answer + page references
```

## Advanced/legacy backend

The repository's `main.py`, `data_loader.py`, and `vector_db.py` are retained for reference to the original FastAPI + Inngest implementation. They are **not** used by the Streamlit-native deployment and are **not** automatically deployed. An event-driven architecture requires an independently hosted backend, accessible file/blob storage, Inngest production configuration, and a reachable Qdrant instance; local file paths and localhost server URLs cannot be shared across hosted services.

## Local development

```bash
python -m venv .venv
pip install -r requirements.txt
streamlit run app.py
```

For local secrets, use `.streamlit/secrets.toml` (ignored by Git), with the same keys as above.

## Offline regression tests

```bash
python -m unittest -v test_rag_engine
```

The tests use real PDF parsing and Qdrant Local with simulated Gemini responses, so they require no API keys. Live Gemini access and optional Qdrant Cloud connectivity must be tested separately.
