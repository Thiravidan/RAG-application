# 📚 RAG Application (FastAPI + Chroma + Groq + Streamlit)

A production-ready Retrieval-Augmented Generation app:

- **FastAPI** backend with `/upload`, `/ingest`, `/query`, `/health`
- **ChromaDB** persistent vector store
- **Local embeddings** via `sentence-transformers` (no embedding API key needed)
- **LLM** via **Groq** (`llama-3.3-70b-versatile`) — switchable to OpenAI
- **Streamlit** chat frontend with streaming responses and source citations
- **SQLite** for documents + conversation history
- **Docker / docker-compose** for one-command deploy
- **Pytest** test suite

---

## 1. Quick start (Windows)

```bat
:: from project root
setup.bat
```

This will:
1. Create the folder structure
2. Create a `.venv` virtualenv
3. Install all dependencies from `requirements.txt`
4. Copy `.env.example` → `.env` (if missing)

Then add your Groq key in `.env`:

```
GROQ_API_KEY=gsk_...your-key...
```

(Get a free key at https://console.groq.com.)

### Run the API
```bat
.venv\Scripts\activate
uvicorn backend.api.main:app --reload
```
Visit http://localhost:8000/docs for Swagger UI.

### Run the frontend
In a second terminal:
```bat
.venv\Scripts\activate
streamlit run frontend/app.py
```
Visit http://localhost:8501.

### Ingest the sample docs
```bat
python scripts\ingest.py
```
or click **Re-ingest data/raw** in the Streamlit sidebar.

---

## 2. Docker

```bash
docker compose up --build
```
- API → http://localhost:8000
- Frontend → http://localhost:8501

`./data` and `./vectordb` are mounted as volumes so your index survives restarts.

---

## 3. Configuration (`.env`)

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `openai` |
| `GROQ_API_KEY` | — | required when provider=groq |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | any Groq chat model |
| `OPENAI_API_KEY` | — | required when provider=openai |
| `OPENAI_MODEL` | `gpt-4o-mini` | |
| `EMBEDDING_PROVIDER` | `sentence-transformers` | `sentence-transformers` or `openai` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | 384-dim, downloaded on first run |
| `CHROMA_PERSIST_DIR` | `./vectordb` | |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800 / 120` | characters |
| `TOP_K` | `4` | retrieved chunks per query |
| `API_PORT` | `8000` | |
| `LOG_LEVEL` | `INFO` | |

---

## 4. API reference

### `GET /health`
Returns provider info and current vector count.

### `POST /upload` (`multipart/form-data`)
Field: `file` (`.pdf` / `.txt` / `.md` / `.docx`).
Saves to `data/raw/` and indexes immediately.

### `POST /ingest`
```json
{ "directory": null, "reset": false }
```
Bulk-ingests a folder. `reset: true` wipes the collection first.

### `POST /query`
```json
{
  "question": "What is the leave policy?",
  "top_k": 4,
  "temperature": 0.2,
  "conversation_id": null,
  "stream": false
}
```
- `stream: false` → JSON `{answer, sources, conversation_id}`
- `stream: true`  → chunked text; final line is JSON `{"__final__":true, "conversation_id":..., "sources":[...]}`

---

## 5. Architecture

```
   ┌────────────┐    upload/query     ┌─────────────────────────────┐
   │ Streamlit  │ ──────────────────▶ │   FastAPI (backend.api)     │
   └────────────┘                     │  routes: upload/ingest/query│
                                      └────────────┬────────────────┘
                                                   │
                            ┌──────────────────────┼───────────────────────┐
                            ▼                      ▼                       ▼
                    ┌──────────────┐       ┌──────────────┐        ┌──────────────┐
                    │  Ingestion   │       │  RAG service │        │   SQLite     │
                    │  (chunk +    │       │  (retrieve + │        │  documents + │
                    │   embed)     │       │   LLM call)  │        │  history     │
                    └──────┬───────┘       └──────┬───────┘        └──────────────┘
                           │ vectors              │ context
                           ▼                      ▼
                    ┌──────────────┐       ┌──────────────┐
                    │   ChromaDB   │◀──────│  Retriever   │
                    └──────────────┘       └──────────────┘
```

Clean-architecture layering:
- `backend/core/` — config, embeddings, vector store, LLM, retriever (pure infra)
- `backend/services/` — ingestion + RAG orchestration (business logic)
- `backend/api/` — HTTP layer
- `backend/models/` — Pydantic schemas

All providers (LLM, embeddings) are abstract base classes with a `get_*()` factory, so swapping Groq ↔ OpenAI is one env-var change.

---

## 6. Testing

```bat
.venv\Scripts\activate
pytest -q
```

Tests use a temp Chroma directory and a fake LLM, so no API key is needed.
The first run downloads the `all-MiniLM-L6-v2` model (~80 MB).

---

## 7. Troubleshooting

- **`GROQ_API_KEY is missing`** — edit `.env` and restart the API.
- **First request is slow** — the embedding model is loaded lazily on first use.
- **`onnxruntime` install issues on Windows** — `pip install --upgrade pip setuptools wheel` then re-run `pip install -r requirements.txt`.
- **Stale answers after editing docs** — call `POST /ingest` with `{"reset": true}` or click *Reset vector store* in the sidebar.

---

## 8. License

MIT — use it however you like.
