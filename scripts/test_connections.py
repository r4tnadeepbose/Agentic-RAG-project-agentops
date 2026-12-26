"""Quick connectivity check for all services used by the current PROVIDER /
EMBEDDING_PROVIDER configuration. Local (free) defaults: Ollama + local
embeddings + Postgres/Redis/OpenSearch from Docker; Langfuse only if enabled.
"""

import asyncio
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_settings


async def check_postgres(settings):
    from sqlalchemy import create_engine, text

    engine = create_engine(settings.postgres_database_url, pool_pre_ping=True, connect_args={"connect_timeout": 10})
    with engine.connect() as conn:
        result = conn.execute(text("SELECT version()")).scalar()
    engine.dispose()
    return f"OK — {result[:40]}..."


async def check_redis(settings):
    import redis as redis_lib

    client = redis_lib.from_url(settings.redis.url, decode_responses=True, socket_connect_timeout=10)
    pong = client.ping()
    info = client.info("server")
    version = info.get("redis_version", "unknown")
    client.close()
    return f"OK — PONG={pong}, Redis {version}"


async def check_opensearch(settings):
    import httpx

    url = f"{settings.opensearch.host.rstrip('/')}/_cluster/health"
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(url)
        r.raise_for_status()
        data = r.json()
    return f"OK — status={data.get('status')}, nodes={data.get('number_of_nodes')}"


async def check_llm_ollama(settings):
    from src.services.ollama.factory import make_ollama_client

    client = make_ollama_client()
    health = await client.health_check()
    models = [m.get("name") for m in await client.list_models()]
    wanted = settings.ollama_model
    present = any(m == wanted or m.startswith(wanted.split(":")[0]) for m in models)
    note = "" if present else f"  ⚠️ model {wanted!r} not pulled — run: ollama pull {wanted}"
    return f"OK — Ollama {health.get('version')}, models={models}{note}"


async def check_llm_groq(settings):
    from src.services.groq_llm.client import GROQ_BASE_URL
    from src.services.groq_llm.factory import make_groq_llm_client

    client = make_groq_llm_client()
    health = await client.health_check()
    models = await client._get_async_client().models.list()
    ids = [m.id for m in models.data]
    present = settings.groq_model in ids
    note = "" if present else f"  ⚠️ model {settings.groq_model!r} not available — available: {ids[:8]}"
    return f"OK — Groq ({GROQ_BASE_URL}), {len(ids)} models{note}"


async def check_llm_openai(settings):
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.openai_api_key, timeout=10)
    page = await client.models.list()
    return f"OK — {len(page.data)} models available"


async def check_llm_bedrock(settings):
    import boto3

    client = boto3.client(
        "bedrock",
        aws_access_key_id=settings.bedrock.aws_access_key_id or None,
        aws_secret_access_key=settings.bedrock.aws_secret_access_key.get_secret_value() or None,
        region_name=settings.bedrock.aws_region,
    )
    resp = client.list_foundation_models()
    return f"OK — {len(resp.get('modelSummaries', []))} Bedrock models visible"


async def check_embeddings_local(settings):
    from src.services.embeddings.factory import make_embeddings_service

    service = make_embeddings_service(settings)
    vector = await service.embed_query("hello world")
    return f"OK — local model {settings.local_embedding_model}, {len(vector)}-dim embedding returned"


async def check_embeddings_jina(settings):
    import httpx

    headers = {"Authorization": f"Bearer {settings.jina_api_key}", "Content-Type": "application/json"}
    payload = {"model": "jina-embeddings-v3", "input": ["hello world"], "dimensions": 1024}
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post("https://api.jina.ai/v1/embeddings", json=payload, headers=headers)
        r.raise_for_status()
        data = r.json()
    return f"OK — {len(data['data'][0]['embedding'])}-dim embedding returned"


async def check_langfuse(settings):
    import httpx

    url = f"{settings.langfuse.host}/api/public/health"
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(url)
        r.raise_for_status()
    return f"OK — {r.status_code} {r.json()}"


async def main():
    # Windows consoles default to cp1252, which cannot encode ─/✅ — force UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    settings = get_settings()
    provider = (settings.provider or "openai").lower()
    embedding_provider = (settings.embedding_provider or "local").lower()

    checks = [
        ("Postgres", check_postgres(settings)),
        ("Redis", check_redis(settings)),
        ("OpenSearch", check_opensearch(settings)),
    ]
    if provider == "ollama":
        checks.append((f"Ollama ({settings.ollama_model})", check_llm_ollama(settings)))
    elif provider == "groq":
        checks.append((f"Groq ({settings.groq_model})", check_llm_groq(settings)))
    elif provider == "bedrock":
        checks.append(("AWS Bedrock", check_llm_bedrock(settings)))
    else:
        checks.append(("OpenAI API", check_llm_openai(settings)))

    if embedding_provider == "jina":
        checks.append(("Jina AI", check_embeddings_jina(settings)))
    else:
        checks.append(("Local embeddings", check_embeddings_local(settings)))

    if settings.langfuse.enabled and settings.langfuse.public_key and settings.langfuse.secret_key:
        checks.append(("Langfuse Cloud", check_langfuse(settings)))

    print("\n── Connectivity Check ─────────────────────────────────────────")
    for name, coro in checks:
        try:
            result = await coro
            print(f"  ✅  {name:<24} {result}")
        except Exception as e:
            print(f"  ❌  {name:<24} FAILED — {e}")
    print()


if __name__ == "__main__":
    asyncio.run(main())
