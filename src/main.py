import logging

try:
    import fcntl  # Unix-only; used for the single-worker Telegram bot lock
except ImportError:  # Windows: no fcntl — bot lock is skipped (see lifespan)
    fcntl = None
import os
from contextlib import asynccontextmanager

import logfire
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from src.config import get_settings
from src.db.factory import make_database
from src.mcp_server.server import MCPContext, mcp, set_mcp_context
from src.routers import agentic_ask, history, hybrid_search, ping
from src.routers.a2a import router as a2a_router
from src.routers.ask import ask_router, stream_router
from src.routers.supervisor_ask import router as supervisor_router
from src.services.agents.factory import make_agentic_rag_service
from src.services.arxiv.factory import make_arxiv_client
from src.services.bedrock_guardrails.factory import make_bedrock_guardrails_service
from src.services.guardrails import ColangGuardrailsService
from src.services.bedrock_llm.factory import make_bedrock_llm_client
from src.services.cache.factory import make_cache_client
from src.services.embeddings.factory import make_embeddings_service
from src.services.langfuse.factory import make_langfuse_tracer
from src.services.logfire.factory import configure_logfire
from src.services.groq_llm.factory import make_groq_llm_client
from src.services.ollama.factory import make_ollama_client
from src.services.openai_llm.factory import make_openai_llm_client
from src.services.opensearch.factory import make_opensearch_client
from src.services.pdf_parser.factory import make_pdf_parser_service
from src.services.telegram.factory import make_telegram_service

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Create MCP HTTP app once at module level.
# path="/" places the route at "/" inside the sub-app so it matches when mounted at /mcp.
_mcp_http_app = mcp.http_app(path="/", stateless_http=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan for the API."""
    # MCP session manager must be started before any requests arrive.
    # All service init happens inside this context so the manager is alive
    # for the full duration the app is running.
    async with _mcp_http_app.lifespan(app):
        logger.info("Starting RAG API...")

        settings = get_settings()
        app.state.settings = settings

        # Configure Logfire first — wires stdlib logging bridge + auto-instrumentation.
        # Must run before any service factories so SQLAlchemy/Redis/httpx are instrumented
        # before their clients are created.
        configure_logfire(settings)
        if settings.logfire.enabled:
            logfire.instrument_fastapi(app, request_attributes_mapper=_skip_health)

        database = make_database()
        app.state.database = database
        logger.info("Database connected")

        # Initialize search service
        opensearch_client = make_opensearch_client()
        app.state.opensearch_client = opensearch_client

        if opensearch_client.health_check():
            logger.info("OpenSearch connected successfully")

            setup_results = opensearch_client.setup_indices(force=False)
            if setup_results.get("hybrid_index"):
                logger.info("Hybrid index created")
            else:
                logger.info("Hybrid index already exists")

            try:
                stats = opensearch_client.client.count(index=opensearch_client.index_name)
                logger.info(f"OpenSearch ready: {stats['count']} documents indexed")
            except Exception:
                logger.info("OpenSearch index ready (stats unavailable)")
        else:
            logger.warning("OpenSearch connection failed - search features will be limited")

        # Initialize other services
        app.state.arxiv_client = make_arxiv_client()
        app.state.pdf_parser = make_pdf_parser_service()
        app.state.embeddings_service = make_embeddings_service()
        # Registry of LLM clients selectable per-request via AskRequest.provider.
        # Construction is cheap/network-free (real clients connect lazily), so
        # build all local/cloud clients up front; PROVIDER env picks the default.
        llm_clients = {
            "ollama": make_ollama_client(),
            "groq": make_groq_llm_client(),
            "openai": make_openai_llm_client(),
        }
        if settings.provider == "bedrock":
            llm_clients["bedrock"] = make_bedrock_llm_client(settings)
        app.state.llm_clients = llm_clients
        default_provider = (settings.provider or "ollama").lower()
        app.state.llm_client = llm_clients.get(default_provider) or llm_clients["ollama"]
        logger.info(f"LLM providers available: {sorted(llm_clients)} (default={default_provider})")

        # Initialize guardrails (local Colang by default; Bedrock optional; fail-open when none)
        gp = (settings.guardrails_provider or "colang").lower()
        if gp == "bedrock":
            app.state.guardrails_service = make_bedrock_guardrails_service(settings)
            if settings.bedrock.guardrail_id:
                logger.info(
                    f"Guardrails: Bedrock enabled (id={settings.bedrock.guardrail_id}, version={settings.bedrock.guardrail_version})"
                )
            else:
                logger.info("Guardrails: Bedrock selected but no guardrail_id (fail-open)")
        elif gp == "none":
            app.state.guardrails_service = None
            logger.info("Guardrails: disabled (provider=none)")
        else:
            rails_dir = settings.guardrails_rails_dir
            if not os.path.isabs(rails_dir):
                rails_dir = os.path.join(os.path.dirname(__file__), "..", rails_dir)
            app.state.guardrails_service = ColangGuardrailsService(rails_dir=rails_dir)
            info = app.state.guardrails_service.describe()
            logger.info(f"Guardrails: Colang (local/free) loaded rails={info['rails_file']} loaded={info['rails_loaded']}")

        app.state.langfuse_tracer = make_langfuse_tracer()
        app.state.cache_client = make_cache_client(settings)
        logger.info("Services initialized: arXiv API client, PDF parser, OpenSearch, Embeddings, LLM, Guardrails, Langfuse, Cache")

        # Create shared agentic RAG service (used by both MCP and Telegram)
        agentic_rag_service = make_agentic_rag_service(
            opensearch_client=app.state.opensearch_client,
            llm_client=app.state.llm_client,
            embeddings_client=app.state.embeddings_service,
            langfuse_tracer=app.state.langfuse_tracer,
            guardrails_service=app.state.guardrails_service,
        )
        app.state.agentic_rag_service = agentic_rag_service

        # Supervisor agent — reuses existing agentic_rag_service and context
        from src.services.agents.context import Context
        from src.services.agents.supervisor_agent import SupervisorAgent

        supervisor_context = Context(
            llm_client=app.state.llm_client,
            opensearch_client=app.state.opensearch_client,
            embeddings_client=app.state.embeddings_service,
            langfuse_tracer=app.state.langfuse_tracer,
            guardrails_service=app.state.guardrails_service,
            model_name=(
                settings.bedrock.model_id
                if settings.provider == "bedrock"
                else settings.ollama_model
                if settings.provider == "ollama"
                else settings.groq_model
                if settings.provider == "groq"
                else settings.openai_model
            ),
        )
        app.state.supervisor_agent = SupervisorAgent(
            context=supervisor_context,
            agentic_rag_service=agentic_rag_service,
        )
        logger.info("SupervisorAgent initialized")

        # Wire MCP context so tools can reach all services
        if settings.mcp.enabled:
            set_mcp_context(
                MCPContext(
                    opensearch_client=app.state.opensearch_client,
                    embeddings_client=app.state.embeddings_service,
                    llm_client=app.state.llm_client,
                    langfuse_tracer=app.state.langfuse_tracer,
                    agentic_rag_service=agentic_rag_service,
                    database=app.state.database,
                )
            )
            logger.info(f"MCP server context (mounted at {settings.mcp.path})")

        # Initialize Telegram bot (Phase 7)
        # Only one worker process may run the polling bot; others skip.
        # fcntl.flock gives an exclusive non-blocking lock; kernel releases it when the
        # process exits, so a container restart cleanly re-acquires it.
        _telegram_lock_fd = None
        _telegram_lock_acquired = False
        if fcntl is None:
            # Windows: no file locking available; run the bot in this (single) process.
            _telegram_lock_acquired = True
        else:
            try:
                _telegram_lock_fd = open("/tmp/telegram_bot.lock", "w")
                fcntl.flock(_telegram_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                _telegram_lock_acquired = True
            except IOError:
                logger.info("Telegram bot lock held by another worker — skipping in this worker")

        if _telegram_lock_acquired:
            telegram_service = make_telegram_service(
                opensearch_client=app.state.opensearch_client,
                embeddings_client=app.state.embeddings_service,
                llm_client=app.state.llm_client,
                cache_client=app.state.cache_client,
                langfuse_tracer=app.state.langfuse_tracer,
                agentic_rag_service=agentic_rag_service,
            )

            if telegram_service:
                app.state.telegram_service = telegram_service
                try:
                    await telegram_service.start()
                    logger.info("Telegram bot started successfully")
                except Exception as e:
                    logger.error(f"Failed to start Telegram bot: {e}")
            else:
                logger.info("Telegram bot not configured - skipping initialization")

        logger.info("API ready")
        yield

        # Cleanup
        if hasattr(app.state, "telegram_service") and app.state.telegram_service:
            await app.state.telegram_service.stop()
            logger.info("Telegram bot stopped")

        if _telegram_lock_fd:
            fcntl.flock(_telegram_lock_fd, fcntl.LOCK_UN)
            _telegram_lock_fd.close()

        database.teardown()
        logger.info("API shutdown complete")


app = FastAPI(
    title="arXiv Paper Curator API",
    description="Personal arXiv CS.AI paper curator with RAG capabilities",
    version=os.getenv("APP_VERSION", "0.1.0"),
    lifespan=lifespan,
)

def _skip_health(request, attributes):
    return {} if request.url.path == "/api/v1/health" else attributes


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Last-resort error tracking: log unhandled exceptions (with traceback) to
    Logfire via logfire.exception + stdlib logger, then return a generic 500.
    Router-handled errors (HTTPException) are unaffected.
    """
    logger.error(
        "Unhandled exception on %s %s",
        request.method,
        request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    if get_settings().logfire.enabled:
        logfire.exception(
            "Unhandled exception on {method} {path}",
            method=request.method,
            path=request.url.path,
            _exc_info=exc,
        )
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})

# Include routers
app.include_router(ping.router, prefix="/api/v1")
app.include_router(hybrid_search.router, prefix="/api/v1")
app.include_router(ask_router, prefix="/api/v1")
app.include_router(stream_router, prefix="/api/v1")
app.include_router(agentic_ask.router)
app.include_router(history.router)
app.include_router(a2a_router)
app.include_router(supervisor_router)

# Custom single-file GUI served at /ui (gui/index.html; absent in Docker image -> skipped)
_gui_dir = os.path.join(os.path.dirname(__file__), "..", "gui")
if os.path.isdir(_gui_dir):
    app.mount("/ui", StaticFiles(directory=_gui_dir, html=True), name="gui")

# Prometheus metrics
try:
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
    from starlette.responses import Response as _MetricsResponse

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return _MetricsResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
except Exception:
    pass

# Mount MCP sub-app (lifespan is composed inside the main lifespan above)
_mcp_settings = get_settings().mcp
if _mcp_settings.enabled:
    app.mount(_mcp_settings.path, _mcp_http_app)


if __name__ == "__main__":
    uvicorn.run(app, port=8000, host="0.0.0.0")
