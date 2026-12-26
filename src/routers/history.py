import os
from collections.abc import Iterator
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query

from src.services.history import history_store

# ---------------------------------------------------------------------------
# Logfire token detection
# ---------------------------------------------------------------------------
# The .env file defines LOGFIRE__TOKEN; an empty/blank value means only
# console logs are sent (the free default).  We read it once at import time.
_logfire_token: str | None = None
try:
    import logfire as _lf  # type: ignore[attr-defined]
    _t = os.getenv("LOGFIRE__TOKEN", "")
    _logfire_token = _t if _t else None
except Exception:
    _logfire_token = None


def _logfire_has_token() -> bool:
    return _logfire_token is not None


router = APIRouter(prefix="/api/v1", tags=["history"])


@router.get("/history")
async def get_history(limit: int = Query(50, ge=1, le=200)):
    """Return recent ask/agentic runs for the GUI history panel.

    If a Logfire ingestion token is configured (LOGFIRE__TOKEN in .env),
    the endpoint also pulls matching ``rag.history.entry`` events from
    Logfire server-side and merges them with the local in-memory history.
    When no token is set, only the local store is returned (existing behaviour).
    """
    local_items = history_store.list(limit=limit * 2)

    logfire_items: list = []
    if _logfire_has_token():
        try:
            # Query Logfire for the last N matching events.
            # The backend logs ``rag.history.entry`` with fields: query,
            # provider, type, guardrail_score, trace_id, golden_match.
            q = os.getenv("LOGFIRE_QUERY", "rag.history.entry")
            # ``logfire.query`` returns an iterator of event objects.
            for ev in _lf.query(q).limit(max(limit, 10)):  # type: ignore[attr-defined]
                d = dict(ev)
                logfire_items.append(
                    {
                        "type": d.get("intent_category", d.get("type", "ask")),
                        "query": d.get("query", ""),
                        "answer": (d.get("answer") or "")[:200],
                        "provider": d.get("provider", ""),
                        "guardrail_score": d.get("guardrail_score"),
                        "trace_id": d.get("trace_id", "")[:36],
                        "timestamp": d.get("timestamp", time.time()),
                        "golden_match": d.get("golden_match", False),
                    }
                )
        except Exception:
            # best-effort only – never break the request if Logfire is momentarily unavailable
            pass

    # Merge: prefer local items, append logfire items not already present
    seen_ids: set = {str(i.get("id") or "") for i in local_items}
    for li in logfire_items:
        lid = str(li.get("trace_id", ""))[:36]
        if lid and lid not in seen_ids:
            li["id"] = lid
            local_items.append(li)

    # Sort by timestamp descending and cap at limit
    local_items.sort(key=lambda x: x.get("timestamp", 0), reverse=True)
    return {"items": local_items[: limit]}


@router.delete("/history")
async def clear_history():
    history_store.clear()
    return {"ok": True}