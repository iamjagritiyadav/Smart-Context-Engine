# Optional persistent vector storage

The normal deployment requires **only GEMINI_API_KEY** and uses session-isolated Qdrant in-memory mode. No external database or payment card is needed. Only follow these instructions if you specifically want remote persistent vector storage.

Provision a reachable Qdrant Cloud instance and configure these **additional** Streamlit secrets:

```toml
QDRANT_MODE = "cloud"
QDRANT_URL = "https://your-cluster-url"
QDRANT_API_KEY = "your-qdrant-api-key"
```

Do not commit these values. Cloud mode preserves indexed records after session reset, uses session-scoped document IDs and filtered retrieval, and requires the cluster owner to manage retention. It is not a full authentication or authorization system. Avoid uploading confidential documents.
