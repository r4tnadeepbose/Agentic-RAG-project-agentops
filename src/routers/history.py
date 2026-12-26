from fastapi import APIRouter, Query

from src.services.history import history_store

router = APIRouter(prefix="/api/v1", tags=["history"])


@router.get("/history")
async def get_history(limit: int = Query(50, ge=1, le=200)):
    """Return recent ask/agentic runs for the GUI history panel."""
    return {"items": history_store.list(limit=limit)}


@router.delete("/history")
async def clear_history():
    history_store.clear()
    return {"ok": True}