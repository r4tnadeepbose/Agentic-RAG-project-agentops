import threading
import time
import uuid
from collections import deque
from typing import Any, Deque, Dict, List, Optional

try:
    import logfire
except ImportError:
    logfire = None


class HistoryStore:
    """Simple in-memory history for GUI inspection (single-process).
    When LOGFIRE__TOKEN is configured in the environment, entries are also
    pushed to Logfire so they can be queried server-side from the GUI.
    """

    def __init__(self, max_items: int = 200):
        self._items: Deque[Dict[str, Any]] = deque(maxlen=max_items)
        self._lock = threading.Lock()

    def add(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        record = {
            "id": entry.get("id") or str(uuid.uuid4()),
            "timestamp": entry.get("timestamp") or time.time(),
            **entry,
        }
        with self._lock:
            self._items.appendleft(record)
        # Push to Logfire if a token is configured
        if logfire is not None:
            try:
                logfire.info(
                    "rag.history.entry",
                    query=entry.get("query", "")[:200],
                    provider=entry.get("provider", ""),
                    type=entry.get("type", "ask"),
                    guardrail_score=entry.get("guardrail_score"),
                    trace_id=entry.get("trace_id", "")[:36],
                )
            except Exception:
                pass  # best-effort; do not break the request
        return record

    def list(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._items)[: max(0, limit)]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


history_store = HistoryStore()