import json
import logging
import time
from typing import Dict, List

import logfire
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from src.dependencies import CacheDep, EmbeddingsDep, LangfuseDep, LLMDep, OpenSearchDep, get_llm_client_for_provider
from src.schemas.api.ask import AskRequest, AskResponse
from src.services.history import history_store
from src.services.langfuse.tracer import RAGTracer

logger = logging.getLogger(__name__)

# Two separate routers - one for regular ask, one for streaming
ask_router = APIRouter(tags=["ask"])
stream_router = APIRouter(tags=["stream"])


async def _prepare_chunks_and_sources(
    request: AskRequest,
    opensearch_client,
    embeddings_service,
    rag_tracer: RAGTracer,
    trace=None,
) -> tuple[List[Dict], List[str], List[str]]:
    """Retrieve and prepare chunks for RAG with clean tracing."""

    # Handle embeddings for hybrid search
    query_embedding = None
    if request.use_hybrid:
        with rag_tracer.trace_embedding(trace, request.query) as embedding_span:
            try:
                query_embedding = await embeddings_service.embed_query(request.query)
                logger.info("Generated query embedding for hybrid search")
            except Exception as e:
                logger.warning(f"Failed to generate embeddings, falling back to BM25: {e}")
                if embedding_span:
                    rag_tracer.tracer.update_span(embedding_span, output={"success": False, "error": str(e)})

    # Search with tracing
    with rag_tracer.trace_search(trace, request.query, request.top_k) as search_span:
        search_results = opensearch_client.search_unified(
            query=request.query,
            query_embedding=query_embedding,
            size=request.top_k,
            from_=0,
            categories=request.categories,
            use_hybrid=request.use_hybrid and query_embedding is not None,
            min_score=0.0,
        )

        # Extract essential data for LLM
        chunks = []
        arxiv_ids = []
        sources_set = set()

        for hit in search_results.get("hits", []):
            arxiv_id = hit.get("arxiv_id", "")

            # Minimal chunk data for LLM (include metadata useful for citation/author questions)
            chunk_text = hit.get("chunk_text", hit.get("abstract", ""))
            authors = hit.get("authors")
            if isinstance(authors, list):
                authors = ", ".join(str(a) for a in authors)
            chunks.append(
                {
                    "arxiv_id": arxiv_id,
                    "chunk_text": chunk_text,
                    "title": hit.get("title"),
                    "authors": authors,
                    "published_date": hit.get("published_date"),
                }
            )

            if arxiv_id:
                arxiv_ids.append(arxiv_id)
                arxiv_id_clean = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id
                sources_set.add(f"https://arxiv.org/pdf/{arxiv_id_clean}.pdf")

        # End search span with essential metadata
        rag_tracer.end_search(search_span, chunks, arxiv_ids, search_results.get("total", 0))

    return chunks, list(sources_set), arxiv_ids


@ask_router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    http_request: Request,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    llm_client: LLMDep,
    langfuse_tracer: LangfuseDep,
    cache_client: CacheDep,
) -> AskResponse:
    """Clean RAG endpoint with essential tracing and exact match caching."""

    if request.provider:
        try:
            llm_client = get_llm_client_for_provider(http_request, request.provider)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    rag_tracer = RAGTracer(langfuse_tracer)
    start_time = time.time()

    user_id = http_request.headers.get("X-User-Id", "anonymous")
    session_id = f"{hash(request.query + str(request.top_k) + str(request.use_hybrid)) & 0xFFFFFFFF:08x}"

    with rag_tracer.trace_request(user_id, request.query, session_id=session_id) as trace:
        try:
            # Check exact cache first
            cached_response = None
            if cache_client:
                try:
                    cached_response = await cache_client.find_cached_response(request)
                    if cached_response:
                        logger.info("Returning cached response for exact query match")
                        logfire.info(
                            "rag.ask cache_hit",
                            request=request.model_dump(),
                            response=cached_response.model_dump(),
                            cached=True,
                        )
                        history_store.add({
                            "type": "ask", "query": request.query, "provider": request.provider,
                            "request": request.model_dump(), "response": cached_response.model_dump(),
                            "answer": cached_response.answer, "sources": cached_response.sources,
                            "guardrail_blocked": False, "guardrail_filter": None, "output_guardrail_filter": None,
                            "pipeline": [
                                {"name": "Input guardrail (Colang)", "status": "skipped", "detail": "Ask mode (no guardrail node)"},
                                {"name": "Retrieve documents", "status": "pass", "detail": f"chunks={cached_response.chunks_used}"},
                                {"name": "Generate answer", "status": "pass", "detail": "cache hit"},
                                {"name": "Output guardrail (grounding)", "status": "skipped", "detail": "Ask mode"},
                            ],
                            "duration_s": 0.0, "cached": True,
                        })
                        return cached_response
                except Exception as e:
                    logger.warning(f"Cache check failed, proceeding with normal flow: {e}")

            # Generate query embedding for hybrid search if needed
            query_embedding = None

            # Retrieve chunks
            chunks, sources, _ = await _prepare_chunks_and_sources(
                request, opensearch_client, embeddings_service, rag_tracer, trace
            )

            if not chunks:
                response = AskResponse(
                    query=request.query,
                    answer="I couldn't find any relevant information in the papers to answer your question.",
                    sources=[],
                    chunks_used=0,
                    search_mode="bm25" if not request.use_hybrid else "hybrid",
                )
                rag_tracer.end_request(trace, response.answer, time.time() - start_time)
                return response

            # Build prompt
            with rag_tracer.trace_prompt_construction(trace, chunks) as prompt_span:
                from src.services.ollama.prompts import RAGPromptBuilder

                prompt_builder = RAGPromptBuilder()

                try:
                    prompt_data = prompt_builder.create_structured_prompt(request.query, chunks)
                    final_prompt = prompt_data["prompt"]
                except Exception:
                    final_prompt = prompt_builder.create_rag_prompt(request.query, chunks)

                rag_tracer.end_prompt(prompt_span, final_prompt)

            # Generate answer
            with rag_tracer.trace_generation(trace, request.model, final_prompt) as gen_span:
                rag_response = await llm_client.generate_rag_answer(query=request.query, chunks=chunks, model=request.model)
                answer = rag_response.get("answer", "Unable to generate answer")
                import re as _re
                answer = _re.sub(r"<think>.*?</think>\s*", "", answer, flags=_re.DOTALL | _re.IGNORECASE)
                answer = _re.sub(r"^.*?</think>\s*", "", answer, flags=_re.DOTALL | _re.IGNORECASE).strip() or answer
                rag_tracer.end_generation(gen_span, answer, request.model)
                # Pass token usage + model so Langfuse can calculate cost
                if rag_response.get("usage"):
                    langfuse_tracer.update_generation(
                        gen_span,
                        output=answer,
                        usage_metadata=rag_response["usage"],
                        model=request.model,
                    )

            # Prepare response
            response = AskResponse(
                query=request.query,
                answer=answer,
                sources=sources,
                chunks_used=len(chunks),
                search_mode="bm25" if not request.use_hybrid else "hybrid",
            )

            rag_tracer.end_request(trace, answer, time.time() - start_time)

            # Auto-score: chunks found = relevant answer, no chunks = low confidence
            if langfuse_tracer:
                score = 0.9 if len(chunks) > 0 else 0.2
                langfuse_tracer.score_current_trace(
                    score=score,
                    name="answer_relevance",
                    comment=f"chunks_used={len(chunks)} search_mode={response.search_mode}",
                )
                # Save to dataset for future evaluation
                langfuse_tracer.save_to_dataset(
                    query=request.query,
                    answer=answer,
                    dataset_name="rag_eval",
                    metadata={"chunks_used": len(chunks), "model": request.model, "user_id": user_id},
                )

            # Store response in exact match cache
            if cache_client:
                try:
                    await cache_client.store_response(request, response)
                except Exception as e:
                    logger.warning(f"Failed to store response in cache: {e}")

            logfire.info(
                "rag.ask response",
                request=request.model_dump(),
                response=response.model_dump(),
                duration_s=round(time.time() - start_time, 3),
                cached=False,
            )
            history_store.add({
                "type": "ask", "query": request.query, "provider": request.provider,
                "request": request.model_dump(), "response": response.model_dump(),
                "answer": response.answer, "sources": response.sources,
                "guardrail_blocked": False, "guardrail_filter": None, "output_guardrail_filter": None,
                "pipeline": [
                    {"name": "Input guardrail (Colang)", "status": "skipped", "detail": "Ask mode (no guardrail node)"},
                    {"name": "Retrieve documents", "status": "pass", "detail": f"chunks={response.chunks_used}"},
                    {"name": "Generate answer", "status": "pass", "detail": f"model={request.model or 'default'}"},
                    {"name": "Output guardrail (grounding)", "status": "skipped", "detail": "Ask mode"},
                ],
                "duration_s": round(time.time() - start_time, 3), "cached": False,
            })
            return response

        except Exception as e:
            logger.exception("Error processing request")
            raise HTTPException(status_code=500, detail=str(e))


@stream_router.post("/stream")
async def ask_question_stream(
    request: AskRequest,
    http_request: Request,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    llm_client: LLMDep,
    langfuse_tracer: LangfuseDep,
    cache_client: CacheDep,
) -> StreamingResponse:
    """Clean streaming RAG endpoint."""

    if request.provider:
        try:
            llm_client = get_llm_client_for_provider(http_request, request.provider)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    async def generate_stream():
        rag_tracer = RAGTracer(langfuse_tracer)
        start_time = time.time()

        with rag_tracer.trace_request("api_user", request.query) as trace:
            try:
                # Check exact cache first
                if cache_client:
                    try:
                        cached_response = await cache_client.find_cached_response(request)
                        if cached_response:
                            logger.info("Returning cached response for exact streaming query match")

                            # Send metadata first (same format as non-cached)
                            metadata_response = {
                                "sources": cached_response.sources,
                                "chunks_used": cached_response.chunks_used,
                                "search_mode": cached_response.search_mode,
                            }
                            yield f"data: {json.dumps(metadata_response)}\n\n"

                            # Stream the cached response in chunks
                            for chunk in cached_response.answer.split():
                                yield f"data: {json.dumps({'chunk': chunk + ' '})}\n\n"

                            # Send completion signal with just the final answer
                            yield f"data: {json.dumps({'answer': cached_response.answer, 'done': True})}\n\n"
                            logfire.info(
                                "rag.stream cache_hit",
                                request=request.model_dump(),
                                response=cached_response.model_dump(),
                                cached=True,
                            )
                            return
                    except Exception as e:
                        logger.warning(f"Cache check failed, proceeding with normal flow: {e}")

                # Retrieve chunks
                chunks, sources, _ = await _prepare_chunks_and_sources(
                    request, opensearch_client, embeddings_service, rag_tracer, trace
                )

                if not chunks:
                    yield f"data: {json.dumps({'answer': 'No relevant information found.', 'sources': [], 'done': True})}\n\n"
                    return

                # Send metadata first
                search_mode = "bm25" if not request.use_hybrid else "hybrid"
                metadata_response = {"sources": sources, "chunks_used": len(chunks), "search_mode": search_mode}
                yield f"data: {json.dumps(metadata_response)}\n\n"

                # Build prompt
                with rag_tracer.trace_prompt_construction(trace, chunks) as prompt_span:
                    from src.services.ollama.prompts import RAGPromptBuilder

                    prompt_builder = RAGPromptBuilder()
                    final_prompt = prompt_builder.create_rag_prompt(request.query, chunks)
                    rag_tracer.end_prompt(prompt_span, final_prompt)

                # Stream generation
                with rag_tracer.trace_generation(trace, request.model, final_prompt) as gen_span:
                    full_response = ""
                    async for chunk in llm_client.generate_rag_answer_stream(
                        query=request.query, chunks=chunks, model=request.model
                    ):
                        if chunk.get("response"):
                            text_chunk = chunk["response"]
                            full_response += text_chunk
                            yield f"data: {json.dumps({'chunk': text_chunk})}\n\n"

                        if chunk.get("done", False):
                            rag_tracer.end_generation(gen_span, full_response, request.model)
                            yield f"data: {json.dumps({'answer': full_response, 'done': True})}\n\n"
                            break

                rag_tracer.end_request(trace, full_response, time.time() - start_time)

                # Store response in exact match cache
                if cache_client and full_response:
                    try:
                        search_mode = "bm25" if not request.use_hybrid else "hybrid"
                        response_to_cache = AskResponse(
                            query=request.query,
                            answer=full_response,
                            sources=sources,
                            chunks_used=len(chunks),
                            search_mode=search_mode,
                        )
                        await cache_client.store_response(request, response_to_cache)
                    except Exception as e:
                        logger.warning(f"Failed to store streaming response in cache: {e}")

                logfire.info(
                    "rag.stream response",
                    request=request.model_dump(),
                    response={
                        "query": request.query,
                        "answer": full_response,
                        "sources": sources,
                        "chunks_used": len(chunks),
                        "search_mode": "bm25" if not request.use_hybrid else "hybrid",
                    },
                    duration_s=round(time.time() - start_time, 3),
                    cached=False,
                )

            except Exception as e:
                logger.exception("Streaming error")
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        generate_stream(), media_type="text/plain", headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )
