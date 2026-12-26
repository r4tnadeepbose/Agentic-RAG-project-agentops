import logging

from src.config import Settings
from src.services.openai_llm.client import OpenAILLMClient

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class GroqLLMClient(OpenAILLMClient):
    """Groq client — Groq's API is OpenAI-compatible, so this reuses
    OpenAILLMClient with Groq's base URL, API key, and default model.
    """

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.api_key = settings.groq_api_key
        self.timeout = settings.groq_timeout
        self.base_url = GROQ_BASE_URL
        self.default_model = settings.groq_model
        logger.info(f"Groq LLM client configured (model={self.default_model})")
