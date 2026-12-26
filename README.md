# arXiv Paper Curator

<div align="center">
  <h3>Agentic RAG for research papers — grounded answers, guardrails, and full traceability.</h3>
  <p>Ask questions about arXiv papers and get answers backed by retrieved evidence, with a visible pipeline, safety guardrails, and observability built in.</p>
  <p><a href="https://github.com/r4tnadeepbose/Agentic-RAG-project-agentops"><strong>Repository</strong></a></p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-API-009688.svg" alt="FastAPI">
  <img src="https://img.shields.io/badge/OpenSearch-Hybrid_Search-005EB8.svg" alt="OpenSearch">
  <img src="https://img.shields.io/badge/RAG-Agentic-black.svg" alt="Agentic RAG">
  <img src="https://img.shields.io/badge/Guardrails-Colang-6E56CF.svg" alt="Guardrails">
  <img src="https://img.shields.io/badge/Observability-Logfire%20%2B%20Langfuse-111111.svg" alt="Observability">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
</p>

---

## What This Project Is

**arXiv Paper Curator** is a local-first, production-style **Agentic RAG** system for research. It ingests paper content, indexes it for hybrid retrieval, and answers user questions using an LLM **only in the context of retrieved evidence**.

It is built to solve the real problem with generic chatbots: **confident answers without proof**. This project adds the missing layers — retrieval, grounding, guardrails, pipeline visibility, and traces.

### What it’s useful for
- **Research Q&A:** Ask precise questions about a paper (methods, results, authors, benchmarks).
- **Grounded answers:** Responses are generated from retrieved paper chunks, with source metadata.
- **Safe behavior:** Off-topic/jailbreak/unsafe requests are blocked by guardrails.
- **Debuggable AI:** You can inspect the request, response, guardrail decision, pipeline steps, and traces.
- **Local/free development:** Runs with local models/infra by default (Ollama + local embeddings + Docker services).

---

## Core Features

- **Hybrid retrieval (BM25 + vectors):** OpenSearch-based search over chunked paper content.
- **Agentic RAG pipeline:** Guardrail → Retrieve → Grade/Rewrite → Generate → Output guardrail.
- **Colang guardrails (local):** Topic/scope control, jailbreak/prompt-injection blocking, and output grounding checks.
- **Provider flexibility:** Use `ollama` (local/default), `groq`, or `openai` per request.
- **Apple-style dashboard UI:** Ask questions, see pipeline state, inspect guardrails/trace details, and review history.
- **Observability:** Logfire tracing + local history; Langfuse integration supported.
- **Local ingestion path:** Script to chunk/embed/index local paper text into OpenSearch without manual dashboard work.
- **API-first design:** FastAPI endpoints for health, ask, agentic ask, streaming, history, etc.

---

## Interface Preview

<table>
  <tr>
    <td align="center" width="50%">
      <a href="./screenshots/dashboard.png">
        <img src="./screenshots/dashboard.png" alt="arXiv Paper Curator dashboard" width="100%">
      </a>
      <br>
      <strong>Research Dashboard</strong>
      <br>
      <sub>Ask grounded questions, inspect the agent pipeline, review guardrails, and explore request history.</sub>
    </td>
    <td align="center" width="50%">
      <a href="./screenshots/api-docs.png">
        <img src="./screenshots/api-docs.png" alt="arXiv Paper Curator API documentation" width="100%">
      </a>
      <br>
      <strong>Interactive API Documentation</strong>
      <br>
      <sub>Explore and exercise the health, search, ask, streaming, agentic, history, and A2A endpoints.</sub>
    </td>
  </tr>
</table>

---

## How It Works (End-to-End)

```mermaid
flowchart TD
    U[User / Dashboard UI<br/>http://localhost:8001/ui] --> API[FastAPI /api/v1/ask-agentic]

    API --> IG[Input Guardrail<br/>Colang rails]
    IG -->|blocked: off-topic / jailbreak / unsafe| BR[Blocked response<br/>score=0 + reason]
    IG -->|allowed| RET[Retrieve chunks<br/>OpenSearch hybrid search]

    RET --> GR[Grade relevance]
    GR -->|relevant| GEN[Generate answer with LLM]
    GR -->|not relevant & retries left| RW[Rewrite query]
    RW --> RET
    GR -->|no good evidence| GEN

    GEN --> OG[Output Guardrail / Grounding check]
    OG -->|not grounded / unsafe| SF[Safe fallback response]
    OG -->|grounded| OK[Answer + sources + reasoning]

    BR --> OBS[History + traces/logs]
    SF --> OBS
    OK --> OBS
    OBS --> LF[Logfire / Langfuse]
```

### Pipeline in plain English
1. **User asks a question** in the UI or API.
2. **Input guardrail checks intent/safety** (is this a research question? is it a jailbreak/off-topic?).
3. **Retriever searches OpenSearch** using hybrid retrieval (keyword + semantic vectors).
4. **Agentic logic grades results** and can rewrite the query if retrieval is weak.
5. **LLM generates an answer** using retrieved context.
6. **Output guardrail verifies grounding/safety** before returning the final response.
7. **Everything is recorded** (pipeline status, guardrail result, history, trace metadata).

---

## Example (Real)

**Question:** *What BLEU score did the Transformer get on WMT 2014 English-to-German and English-to-French?*

**Answer (grounded):**
- **EN-DE:** 28.4 BLEU
- **EN-FR:** 41.8 BLEU  
(Source: *Attention Is All You Need*, arXiv:1706.03762)

This is the kind of result the system is designed for: specific, sourced, and verifiable.

---

## Quick Start (Local)

### Prerequisites
- Python 3.12+
- Docker Desktop (for OpenSearch/Postgres/Redis services)
- Optional: Ollama (for local LLM), Groq/OpenAI key (for hosted LLMs)

### 1) Configure environment
```powershell
Copy-Item .env.example .env
```
Fill only the values you need in `.env` (local defaults work for most dev setup).  
**Do not commit `.env` or secrets.**

### 2) Start infrastructure (Docker services)
```powershell
docker compose up -d
```

### 3) Install dependencies
```powershell
uv sync
```

### 4) Run the API
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8001
```

### 5) Open the dashboard
- UI: `http://localhost:8001/ui/`
- Health: `http://localhost:8001/api/v1/health`
- Docs: `http://localhost:8001/docs`

---

## Ingest a Paper (Local Text/PDF Extract -> Index)

This project includes a local ingestion script that chunks, embeds, and indexes content into OpenSearch.

```powershell
.\.venv\Scripts\python.exe scripts/ingest_local_text.py `
  --file data/attention_is_all_you_need.txt `
  --arxiv-id 1706.03762 `
  --title "Attention Is All You Need" `
  --authors "Ashish Vaswani et al."
```

What this does:
- parses/splits text into chunks
- generates embeddings (local embedding model by default)
- indexes chunks + vectors into OpenSearch
- makes the paper queryable by the RAG API/UI immediately

---

## API Usage

### Agentic ask (recommended)
`POST /api/v1/ask-agentic`

```json
{
  "query": "What BLEU score did the Transformer get on WMT 2014 English-to-German?",
  "top_k": 3,
  "use_hybrid": true,
  "provider": "groq"
}
```

### Simple ask
`POST /api/v1/ask`

### History
- `GET /api/v1/history?limit=40`
- `DELETE /api/v1/history`

---

## Configuration (Important)

All runtime config is environment-driven (`.env` / env vars). Common settings:

- **LLM:** `PROVIDER`, `OLLAMA_*`, `GROQ_*`, `OPENAI_*`
- **Embeddings:** `EMBEDDING_PROVIDER`, `LOCAL_EMBEDDING_MODEL`
- **OpenSearch:** `OPENSEARCH__*`
- **Redis/Postgres:** `REDIS__*`, `POSTGRES_DATABASE_URL`
- **Langfuse:** `LANGFUSE__*`
- **Logfire:** `LOGFIRE__*`
- **Chunking:** `CHUNKING__*`

See `.env.example` for the full template.

---

## Guardrails & Safety (SSDLC-minded)

This project treats safety as a first-class feature, not an afterthought.

- **Input guardrails (Colang):** block off-topic/jailbreak/unsafe prompts before generation.
- **Output checks:** grounding/safety validation before returning answers.
- **Secret hygiene:** `.env` is ignored; `.env.example` is tracked; `.gitignore` blocks common credential/key/token dumps.
- **Traceability:** requests/guardrail outcomes are logged for audit/debug.

> Security note: never commit real API keys, tokens, passwords, or private certs. Use `.env` locally and secret managers in deployment environments.

---

## Observability

- **Logfire** for runtime tracing/logging
- **Langfuse** integration for LLM observability/evaluation workflows
- **Prometheus + Grafana** (optional local monitoring stack via compose.monitoring.yml)
- **/metrics** endpoint exposed by the API for Prometheus scraping
- **In-app history + pipeline view** for quick debugging without leaving the UI

This makes the system inspectable: you can see *what happened*, *why it was blocked*, and *how the answer was produced*.

### Optional monitoring stack
`powershell
docker compose -f compose.yml -f compose.monitoring.yml up -d
`
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (default dmin / dmin)

---

## Project Structure (High Level)

```text
src/
  routers/          # FastAPI endpoints (ask, agentic_ask, history, health, ...)
  services/
    agents/         # Agentic RAG graph + nodes (guardrail, retrieve, grade, generate)
    guardrails/     # Colang guardrails service
    opensearch/     # OpenSearch client/index/query
    embeddings/     # Embedding providers
    indexing/       # Chunking/indexing utilities
    intent.py       # Intent classification / golden query helpers
    sanitizer.py    # Output sanitization
gui/                # Dashboard UI (Apple-style)
scripts/            # Ingestion and utility scripts
config/guardrails/  # Colang rails
data/               # Local PDFs/datasets (ignored by git)
```

---

## Why This Is a Strong RAG Foundation

This project is more than a demo chatbot. It combines the pieces that matter in real systems:

- **Retrieval quality** (hybrid search)
- **Answer grounding** (evidence-based responses)
- **Safety controls** (input/output guardrails)
- **Operational visibility** (history + traces)
- **Local-first developer experience** (runs without mandatory paid services)

That makes it a solid base for production RAG workflows, research assistants, and internal knowledge tools.

---

## Credits

- **Ratnadeep Bose** ([@r4tnadeepbose](https://github.com/r4tnadeepbose)) — project author & maintainer.
- Built as part of hands-on learning in AI Guardrails, LLM Evals, Agentic Memory, and AgentOps.

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE).
