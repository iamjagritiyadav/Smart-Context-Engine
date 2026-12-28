# Smart Context Engine

A document-grounded RAG demo with PDF ingestion, Gemini embeddings, Qdrant Cloud search, page-level sources, and a Streamlit interface.

## Streamlit Community Cloud (recommended demo deployment)

This deployment uses a **Streamlit-native RAG pipeline** rather than Inngest. It does **not** require a localhost event server, Docker, or an always-on FastAPI backend.

### Setup

1. Create a Google Gemini API key in Google AI Studio.
2. Create a Qdrant Cloud cluster (or another publicly reachable Qdrant instance), and obtain its HTTPS URL and API key.
3. In Streamlit Community Cloud, create a deployment for this repository with main file path `app.py`. Choose a supported Python 3.12 version if available.
4. Under **Manage app → Settings → Secrets**, configure:

```toml
GEMINI_API_KEY = "your-google-api-key"
QDRANT_URL = "https://your-cluster-url"
QDRANT_API_KEY = "your-qdrant-api-key"
```

Do not commit secrets to GitHub. The app displays a clear configuration error if they are absent.

### Usage

- Upload a text-based PDF (max 10 MB and 60 pages).
- Click **Index PDF**.
- Ask questions; inspect supporting passages and page numbers.
- Re-uploading the same file uses deterministic vector IDs, so points are updated rather than duplicated.

### Security and operational limits

This is a public **demo**, not a private multi-tenant document service. Uploaded text is sent to Gemini for embeddings and answers and is stored in the Qdrant collection. The UI filters answers to a single uploaded PDF's SHA-256 ID, but it does **not** provide authentication, privacy isolation between users, document deletion, retention controls, or a complete document prompt-injection defense. **Do not upload sensitive documents**. Use separate per-user collections or authenticated namespaces and retention policies before exposing this to untrusted users.

Scanned-image PDFs need an OCR pipeline; this version handles PDFs with extractable text. API quotas, paid usage, network failures, and cloud sleeps still apply.

## Architecture

```
Browser → Streamlit (app.py) → pypdf → Gemini Embeddings
                                      ↓
                                  Qdrant Cloud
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
