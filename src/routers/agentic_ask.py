import time

import logfire
from fastapi import APIRouter, HTTPException, Request
from src.dependencies import AgenticRAGDep, LangfuseDep, get_agentic_service_for_provider
from src.schemas.api.ask import AgenticAskResponse, AskRequest, FeedbackRequest, FeedbackResponse
from src.services.history import history_store

router = APIRouter(prefix="/api/v1", tags=["agentic-rag"])


@router.post("/ask-agentic", response_model=AgenticAskResponse)
async def ask_agentic(
    request: AskRequest,
    http_request: Request,
    agentic_rag: AgenticRAGDep,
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
        # Per-request provider override: use a cached agentic service bound to
        # that provider's client+model; otherwise the default injected service.
        if request.provider:
            try:
                agentic_rag = get_agentic_service_for_provider(http_request, request.provider)
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e))
        result = await agentic_rag.ask(
            query=request.query,
            model=request.model,
        )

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
        guardrail_blocked = (
            (response.guardrail_score is not None and response.guardrail_score < 100)
            or (isinstance(response.guardrail_filter, str) and "blocked" in response.guardrail_filter.lower())
            or (isinstance(response.output_guardrail_filter, str) and "blocked" in response.output_guardrail_filter.lower())
        )
        log_fn = logfire.error if guardrail_blocked else logfire.info
        log_fn(
            "rag.agentic guardrail_blocked" if guardrail_blocked else "rag.agentic response",
            request=request.model_dump(),
            response=response.model_dump(),
            guardrail_blocked=guardrail_blocked,
            guardrail_score=response.guardrail_score,
            guardrail_filter=response.guardrail_filter,
            output_guardrail_filter=response.output_guardrail_filter,
        )

        # Build a simple pipeline view for the GUI history.
        input_guardrail_ok = not (
            (response.guardrail_score is not None and response.guardrail_score < 100)
            or (isinstance(response.guardrail_filter, str) and "blocked" in response.guardrail_filter.lower())
        )
        output_guardrail_ok = not (isinstance(response.output_guardrail_filter, str) and "blocked" in (response.output_guardrail_filter or "").lower())
        retrieval_attempts = response.retrieval_attempts or 0
        had_retrieval = retrieval_attempts > 0
        had_rewrite = bool(response.rewritten_query) or any("Rewritten query" in s for s in (response.reasoning_steps or []))
        pipeline = [
            {"name": "Input guardrail (Colang)", "status": "pass" if input_guardrail_ok else "blocked", "detail": response.guardrail_filter or "n/a"},
            {"name": "Retrieve documents", "status": "pass" if had_retrieval else ("skipped" if not input_guardrail_ok else "skipped"), "detail": f"attempts={retrieval_attempts}"},
            {"name": "Grade / rewrite", "status": "pass" if had_retrieval else ("skipped" if not input_guardrail_ok else "skipped"), "detail": ("rewritten" if had_rewrite else "no rewrite")},
            {"name": "Generate answer", "status": "pass" if response.answer else "skipped", "detail": f"chunks_used={response.chunks_used}"},
            {"name": "Output guardrail (grounding)", "status": ("pass" if output_guardrail_ok else "blocked") if had_retrieval else "skipped", "detail": response.output_guardrail_filter or "n/a"},
        ]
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
                "guardrail_blocked": guardrail_blocked,
                "guardrail_score": response.guardrail_score,
                "guardrail_filter": response.guardrail_filter,
                "output_guardrail_filter": response.output_guardrail_filter,
                "reasoning_steps": response.reasoning_steps,
                "pipeline": pipeline,
                "duration_s": round(time.time() - started, 3),
                "trace_id": response.trace_id,
            }
        )
        return response

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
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
