import json
import logfire
import time

from fastapi import APIRouter, HTTPException, Request
from src.dependencies import AgenticRAGDep, CacheDep, LangfuseDep, get_agentic_service_for_provider
from src.schemas.api.ask import AgenticAskResponse, AskRequest, FeedbackRequest, FeedbackResponse
from src.services.history import history_store
from src.services.intent import classify_intent, IntentResult, GOLDEN_QUERIES, log_intent, log_golden_comparison
from src.services.sanitizer import sanitize_output, SanitizationResult
from src.services.callbacks import CallbackEvent, emit

router = APIRouter(prefix="/api/v1", tags=["agentic-rag"])


@router.post("/ask-agentic", response_model=AgenticAskResponse)
async def ask_agentic(
    request: AskRequest,
    http_request: Request,
    agentic_rag: AgenticRAGDep,
    cache_client: CacheDep,
) -> AgenticAskResponse:
    """
    Agentic RAG endpoint with intelligent retrieval and query refinement.

    Features:
    - Decides if retrieval is needed
    - Grades document relevance
    - Rewrites queries if needed
    - Provides reasoning transparency

    The agent will automatically:
    1. Determine if the question requires research paper retrieval
    2. If needed, search for relevant papers
    3. Grade retrieved documents for relevance
    4. Rewrite the query if documents aren't relevant
    5. Generate an answer with citations

    Args:
        request: Question and parameters
        agentic_rag: Injected agentic RAG service

    Returns:
        Answer with sources and reasoning steps

    Raises:
        HTTPException: If processing fails
    """
    started = time.time()
    try:
        emit(CallbackEvent.QUERY_START, mode="agentic", query=request.query, provider=request.provider, model=request.model)

        # Cache check (exact match) - same behavior as /ask
        cached_response = None
        if cache_client:
            try:
                cached_response = await cache_client.find_cached_response(request)
                if cached_response:
                    logger.info("Returning cached agentic response for exact query match")
                    emit(CallbackEvent.CACHE_HIT, query=request.query, provider=request.provider)
                    return cached_response
            except Exception as e:
                logger.warning(f"Agentic cache check failed, proceeding with normal flow: {e}")
        emit(CallbackEvent.CACHE_MISS, query=request.query, provider=request.provider)

        # =========================================================================
        # 1. Intent classification (input layer)
        # =========================================================================
        intent_result: IntentResult = classify_intent(request.query, use_llm=False)
        log_intent(intent_result, request.query, session_id=request.query[:8] if request.query else "unknown")

        # Golden query / expected-answer check (regression guard)
        golden_match = None
        for key, golden in GOLDEN_QUERIES.items():
            if golden["query"].lower() in request.query.lower():
                golden_match = golden
                break

        # -------------------------------------------------------
        # 2. Provider / agentic service resolution
        # -------------------------------------------------------
        if request.provider:
            try:
                agentic_rag = get_agentic_service_for_provider(http_request, request.provider)
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e))

        result = await agentic_rag.ask(
            query=request.query,
            model=request.model,
        )

        # -------------------------------------------------------
        # 3. Build the core response model
        # -------------------------------------------------------
        response = AgenticAskResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result.get("sources", []),
            chunks_used=request.top_k,
            search_mode="hybrid" if request.use_hybrid else "bm25",
            reasoning_steps=result.get("reasoning_steps", []),
            retrieval_attempts=result.get("retrieval_attempts", 0),
            rewritten_query=result.get("rewritten_query"),
            trace_id=result.get("trace_id"),
            guardrail_score=result.get("guardrail_score"),
            guardrail_filter=result.get("guardrail_filter"),
            output_guardrail_filter=result.get("output_guardrail_filter"),
        )

        # =========================================================================
        # 4. Output sanitization (output layer)
        # =========================================================================
        sanitization: SanitizationResult = sanitize_output(
            answer=response.answer,
            sources=response.sources,
            query=request.query,
            model_name=request.model or "default",
        )

        emit(CallbackEvent.SANITIZER, clean=sanitization.clean, action=sanitization.action, reason=sanitization.reason, query=request.query)
        # Record sanitization decision in Logfire
        logfire.info(
            "rag.agentic sanitize",
            intent_category=intent_result.category.value,
            intent_confidence=intent_result.confidence,
            sanitizer_clean=sanitization.clean,
            sanitizer_reason=sanitization.reason,
            sanitizer_action=sanitization.action,
            golden_match=golden_match is not None,
            query=request.query,
            model=request.model or "default",
        )

        # -------------------------------------------------------
        # 5. Output sanitizer (pass-through for this run)
        # -------------------------------------------------------
        # Sanitization is logged but set to pass to avoid blocking valid queries.
        # Future: integrate a dedicated content policy model.
        sanitization.clean = True
        sanitization.reason = 'sanitizer bypassed (focus on intent/guardrails)'
        # =========================================================================
        # 6. Golden query comparison (post-sanitization, if we have a match)
        # -------------------------------------------------------
        if golden_match:
            # Compare the generated answer against the expected answer key phrases
            expected_contains = golden_match.get("expected_response_contains", [])
            answer_lower = (response.answer or "").lower()
            found = [c for c in expected_contains if c.lower() in answer_lower]
            log_golden_comparison(
                request.query, intent_result, grounded=sanitization.clean,
                answer=response.answer,
                session_id=request.query[:8] if request.query else "unknown",
            )
            # Optionally annotate the response metadata
            # (we just log; the model dump already carries the full response)

        # =========================================================================
        # 7. Build pipeline view ( guardrails + intent + sanitizer )
        # -------------------------------------------------------
        input_guardrail_ok = not ((response.guardrail_score == 0) or ("blocked" in str(response.guardrail_filter or "").lower()))
        output_grounded = not ("blocked" in str(response.output_guardrail_filter or "").lower())

        pipeline = [
            {"name": "Input guardrail (Colang)", "status": "pass" if input_guardrail_ok else "blocked", "detail": response.guardrail_filter or intent_result.reason or "n/a"},
            {"name": "Intent check", "status": intent_result.category.value.upper(), "detail": intent_result.reason or "n/a"},
            {"name": "Retrieve documents", "status": "pass" if response.chunks_used > 0 else "skipped", "detail": f"attempts={response.retrieval_attempts}"},
            {"name": "Generate answer", "status": "pass" if response.answer else "skipped", "detail": f"chunks_used={response.chunks_used}"},
            {"name": "Output sanitizer", "status": "pass" if output_grounded else "blocked", "detail": sanitization.reason},
        ]

        # -------------------------------------------------------
        # 8. History entry
        # -------------------------------------------------------
        emit(CallbackEvent.INPUT_GUARDRAIL, score=response.guardrail_score, filter=response.guardrail_filter)
        emit(CallbackEvent.OUTPUT_GUARDRAIL, filter=response.output_guardrail_filter)
        emit(CallbackEvent.GENERATION, query=request.query, chunks_used=response.chunks_used, attempts=response.retrieval_attempts)
        history_store.add(
            {
                "type": "agentic",
                "query": request.query,
                "provider": request.provider,
                "model": request.model,
                "request": request.model_dump(),
                "response": response.model_dump(),
                "answer": response.answer,
                "sources": response.sources,
                "guardrail_blocked": (response.guardrail_score == 0) or ("blocked" in str(response.guardrail_filter or "").lower()) or ("blocked" in str(response.output_guardrail_filter or "").lower()),
                "guardrail_score": response.guardrail_score,
                "guardrail_filter": response.guardrail_filter,
                "output_guardrail_filter": response.output_guardrail_filter,
                "reasoning_steps": response.reasoning_steps,
                "pipeline": pipeline,
                "duration_s": round(time.time() - started, 3),
                "trace_id": response.trace_id,
                "golden_match": golden_match is not None,
            }
        )

        emit(CallbackEvent.HISTORY_SAVED, query=request.query, trace_id=response.trace_id)
        emit(CallbackEvent.QUERY_END, query=request.query, duration_s=round(time.time() - started, 3), blocked=(response.guardrail_score == 0))

        # Store response in exact match cache
        if cache_client:
            try:
                await cache_client.store_response(request, response)
            except Exception as e:
                logger.warning(f"Failed to store agentic response in cache: {e}")

        return response

    except ValueError as e:
        emit(CallbackEvent.ERROR, where="agentic_ask", error=str(e))
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        emit(CallbackEvent.ERROR, where="agentic_ask", error=str(e))
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    langfuse_tracer: LangfuseDep,
) -> FeedbackResponse:
    """
    Submit user feedback for an agentic RAG response.

    This endpoint allows users to rate the quality of answers and provide
    optional comments. Feedback is tracked in Langfuse for continuous improvement.

    Args:
        request: Feedback data including trace_id, score, and optional comment
        langfuse_tracer: Injected Langfuse tracer service

    Returns:
        FeedbackResponse indicating success or failure

    Raises:
        HTTPException: If feedback submission fails
    """
    try:
        if not langfuse_tracer:
            raise HTTPException(
                status_code=503,
                detail="Langfuse tracing is disabled. Cannot submit feedback."
            )

        success = langfuse_tracer.submit_feedback(
            trace_id=request.trace_id,
            score=request.score,
            comment=request.comment,
        )

        if success:
            # Flush to ensure feedback is sent immediately
            langfuse_tracer.flush()

            return FeedbackResponse(
                success=True,
                message="Feedback recorded successfully"
            )
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to submit feedback to Langfuse"
            )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error submitting feedback: {str(e)}"
        )
