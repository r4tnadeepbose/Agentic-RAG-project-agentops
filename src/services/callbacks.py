"""Lightweight callback/event hooks for RAG pipeline mechanisms.

This provides a single place to register callbacks for all major mechanisms
(guardrails, intent, retrieval, rewrite, generation/LLM, output checks, history,
errors). Callbacks are best-effort and must never break the request path.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class CallbackEvent(str, Enum):
    QUERY_START = "query_start"
    QUERY_END = "query_end"
    INTENT_CLASSIFIED = "intent_classified"
    INPUT_GUARDRAIL = "input_guardrail"
    RETRIEVAL = "retrieval"
    QUERY_REWRITE = "query_rewrite"
    LLM_START = "llm_start"
    LLM_END = "llm_end"
    GENERATION = "generation"
    OUTPUT_GUARDRAIL = "output_guardrail"
    SANITIZER = "sanitizer"
    CACHE_HIT = "cache_hit"
    CACHE_MISS = "cache_miss"
    HISTORY_SAVED = "history_saved"
    ERROR = "error"


@dataclass
class CallbackPayload:
    event: CallbackEvent
    data: Dict[str, Any] = field(default_factory=dict)


CallbackFn = Callable[[CallbackPayload], Any]


class CallbackManager:
    """Register and emit callbacks for pipeline events."""

    def __init__(self) -> None:
        self._handlers: Dict[CallbackEvent, List[CallbackFn]] = {e: [] for e in CallbackEvent}
        self._global_handlers: List[CallbackFn] = []

    def on(self, event: CallbackEvent, handler: CallbackFn) -> None:
        """Register a callback for a specific event."""
        self._handlers.setdefault(event, []).append(handler)

    def on_any(self, handler: CallbackFn) -> None:
        """Register a callback for all events."""
        self._global_handlers.append(handler)

    def clear(self) -> None:
        """Remove all callbacks (useful in tests)."""
        self._handlers = {e: [] for e in CallbackEvent}
        self._global_handlers = []

    def emit(self, event: CallbackEvent, **data: Any) -> None:
        """Emit an event to registered callbacks (best-effort)."""
        payload = CallbackPayload(event=event, data=data)
        handlers = list(self._global_handlers) + list(self._handlers.get(event, []))
        for handler in handlers:
            try:
                handler(payload)
            except Exception as e:  # pragma: no cover - callbacks must not break requests
                logger.warning("Callback failed for %s: %s", event.value, e)


# Global default manager used by the app.
callback_manager = CallbackManager()


def emit(event: CallbackEvent, **data: Any) -> None:
    """Convenience emitter using the global callback manager."""
    callback_manager.emit(event, **data)
