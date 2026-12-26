# Getting Started — paste your 5 cloud keys into `.env`

The local stack (Docker) is already prepared. The app needs these real
values in `.env` (every `REPLACE_ME` line) before `docker compose up` works:

| # | Service | Where to get it | Goes into `.env` as |
|---|---------|-----------------|---------------------|
| 1 | **OpenAI** | platform.openai.com → API Keys → Create key. Needs billing: Settings → Billing → add ~$5 prepaid. | `OPENAI_API_KEY=sk-proj-...` |
| 2 | **Neon** (Postgres) | console.neon.tech → New project → Dashboard → **Connection string** (copy the *psycopg2 / pooled* one). Change prefix to `postgresql+psycopg2://` and keep `?sslmode=require`. | `POSTGRES_DATABASE_URL=...` **and** `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=` (same string, paste twice) |
| 3 | **Upstash** (Redis) | console.upstash.com → Create DB → **Connect → TCP tab** (not REST) → copy the `rediss://default:...@...:6379` URL | `REDIS__URL=rediss://...` |
| 4 | **Langfuse** | cloud.langfuse.com → New project → Settings → API Keys → create key pair | `LANGFUSE__PUBLIC_KEY=pk-lf-...` and `LANGFUSE__SECRET_KEY=sk-lf-...` (double underscore!) |
| 5 | **Jina AI** | jina.ai → sign up → API Keys | `JINA_API_KEY=jina_...` |

Also replace `AIRFLOW__WEBSERVER__SECRET_KEY` with any long random string.

## Then run (PowerShell, from this folder)

```powershell
uv run python scripts/test_connections.py   # expect 5 green checks
docker compose up --build -d                # first build: 5-15 min (pulls OpenSearch, builds api+airflow)
docker compose ps                           # wait until all 4 show healthy
curl http://localhost:8001/api/v1/health
```

> Ports 8000/8080 were already taken on this machine, so the API is on
> host port **8001** and Airflow on **8081** (see `compose.yml`).

| Service | URL |
|---------|-----|
| API docs (Swagger) | http://localhost:8001/docs |
| Airflow (admin/admin) | http://localhost:8081 |
| OpenSearch Dashboards | http://localhost:5601 |
| Gradio UI (after `uv run python gradio_launcher.py`) | http://localhost:7861 |

First real test: in Airflow (http://localhost:8081) enable + trigger the
`arxiv_paper_ingestion` DAG once, wait ~5-10 min, then use `/api/v1/ask`
in the Swagger docs. Full guide: `step-by-step.md`.
