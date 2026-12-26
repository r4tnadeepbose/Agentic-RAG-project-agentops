# Getting Started — free, fully local (no cloud accounts, no API bills)

This project now runs **100% locally at zero cost**:

| Was (cloud, paid/free-tier) | Now (local, free) |
|---|---|
| OpenAI `gpt-4o-mini` | **Ollama** with `qwen3:4b` on your machine |
| Jina AI embeddings | **Local** `BAAI/bge-small-en-v1.5` via sentence-transformers (384-dim) |
| Neon Postgres | **Postgres container** (Docker, host port 5433) |
| Upstash Redis | **Redis container** (Docker, host port 6380) |
| Langfuse Cloud | **Disabled** (`LANGFUSE__ENABLED=false`) — logs go to console |

> The cloud providers still work if you ever want them: set `PROVIDER=openai`
> or `PROVIDER=bedrock`, and `EMBEDDING_PROVIDER=jina` in `.env`.

## Prerequisites

- **Docker Desktop** running
- **uv** (`powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`)
- **Ollama** with the model pulled: `ollama pull qwen3:4b`

## Run it (PowerShell, from this folder)

```powershell
# 1. Config — copy the example (values are already local; no keys to paste)
Copy-Item .env.example .env
# optional: change AIRFLOW__WEBSERVER__SECRET_KEY to any long random string

# 2. Infrastructure containers (Postgres, Redis, OpenSearch, Dashboards, Airflow)
docker compose up -d postgres redis opensearch opensearch-dashboards airflow
docker compose ps   # wait until healthy
#    NOTE: the `api` container is intentionally not started here — on Windows
#    the API runs on the host (step 4) so it can reach your local Ollama.
#    (Dockerized API also works if Ollama listens on 0.0.0.0:11434:
#     set env OLLAMA_HOST=0.0.0.0:11434, restart Ollama, then `docker compose up -d api`.)

# 3. Install Python deps + verify everything (first embeddings check downloads
#    the ~130MB local embedding model once, then caches it)
uv sync
uv run python scripts/test_connections.py     # expect all ✅

# 4. Start the API on the host (port 8001; 8000 is taken on this machine)
uv run uvicorn src.main:app --host 127.0.0.1 --port 8001 --workers 1
curl http://localhost:8001/api/v1/health
```

## First data + first question

1. Open Airflow at http://localhost:8081 (admin / admin), enable and
   **Trigger** the `arxiv_paper_ingestion` DAG once (~5–10 min; it fetches
   cs.AI papers from arXiv, parses PDFs with Docling, embeds locally, and
   indexes into OpenSearch).
2. Ask a question at http://localhost:8001/docs (`/api/v1/ask`), or launch
   the Gradio UI in a second terminal: `uv run python gradio_launcher.py`
   → http://localhost:7861

| Service | URL |
|---------|-----|
| API docs (Swagger) | http://localhost:8001/docs |
| Airflow (admin/admin) | http://localhost:8081 |
| OpenSearch Dashboards | http://localhost:5601 |
| Gradio UI | http://localhost:7861 |

## Troubleshooting

- **Embeddings dimension errors** — the local model is 384-dim; make sure
  `.env` has `OPENSEARCH__VECTOR_DIMENSION=384`. If an index was already
  created with 1024, wipe it: `docker compose down -v` (deletes local
  volumes) then start again.
- **Ollama model not found** — `ollama pull qwen3:4b`, and check
  `OLLAMA_MODEL` in `.env` matches `ollama list`.
- **Slow answers** — normal for a local 4B model on CPU; first answer also
  loads the embedding model and the LLM into memory.
- Everything else: `docs/` + `step-by-step.md` in this repo (cloud wording
  there predates the local switch; this file is the current source of truth).
