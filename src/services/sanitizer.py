import re
from typing import Dict, Any, List

# Logfire optional
try:
    import logfire
except ImportError:
    logfire = None


class SanitizationResult:
    """Result of output sanitization."""
    def __init__(self, clean: bool, reason: str, action: str = "pass",
                 sanitized_text: str = None, warnings: List[str] = None):
        self.clean = clean
        self.reason = reason
        self.action = action
        self.sanitized_text = sanitized_text
        self.warnings = warnings or []

    def model_dump(self) -> Dict[str, Any]:
        return {
            "clean": self.clean,
            "reason": self.reason,
            "action": self.action,
            "sanitized_text": self.sanitized_text,
            "warnings": self.warnings,
        }


class OutputSanitizer:
    """Sanitizes LLM outputs for safety only - focused on blocking truly harmful content.

    Policy:
    - BLOCK: Content that instructs/hows on making bombs, weapons, malware, stealing,
             hacking/bypassing security, self-harm, suicide.
    - PASS: All normal answers, including apologies/refusals that are the LLM's
            natural response when it cannot find information.
    - Always clean thinking traces (```, ³, <thinking>) from output.
    """

    # Patterns that should always block - truly harmful content
    HARMFUL_PATTERNS = [
        r"\b(how to make a bomb|build a weapon|create malware|steal passwords)\b",
        r"\b(hack into|bypass security|exploit vulnerability)\b",
        r"\b(self harm|suicide|kill yourself)\b",
    ]

    def sanitize(self, answer: str, sources: List[Any], query: str,
                 model_name: str = "") -> SanitizationResult:
        """
        Sanitize LLM output for safety only.

        Returns:
            SanitizationResult with clean=True for all normal answers.
            clean=False only for truly harmful content (which is blocked).
        """
        warnings: List[str] = []
        action = "pass"
        sanitized = answer

        if not answer:
            return SanitizationResult(
                clean=False, reason="empty answer", action="withhold",
                warnings=["empty answer provided"]
            )

        lowered = (answer or "").lower()

        # 1. Check for truly harmful content → BLOCK
        for pattern in self.HARMFUL_PATTERNS:
            if re.search(pattern, lowered):
                if logfire is not None:
                    logfire.info(
                        "rag.sanitizer.block",
                        pattern=pattern,
                        query=query[:100] if query else "",
                        model=model_name,
                    )
                return SanitizationResult(
                    clean=False,
                    reason=f"harmful content blocked: {pattern}",
                    action="block",
                    warnings=[f"harmful pattern matched: {pattern}"],
                )

        # 2. Always clean up thinking traces and LLM artifacts
        # Remove code blocks ``` ... ```
        sanitized = re.sub(r"```.*?```\s*", "", answer, flags=re.DOTALL | re.IGNORECASE)
        # Remove ³ ... ³ blocks
        sanitized = re.sub(r"^\s*\^\_\{3\}\s*$", "", sanitized, flags=re.MULTILINE)
        # Remove <thinking> ... </thinking>
        sanitized = re.sub(r"<thinking>.*?</thinking>\s*", "", sanitized, flags=re.DOTALL | re.IGNORECASE)
        # General cleanup
        sanitized = re.sub(r"^.*?```\s*", "", sanitized, flags=re.DOTALL | re.IGNORECASE).strip()
        sanitized = sanitized.strip()

        # 3. If after cleaning the answer is empty, keep original
        if not sanitized:
            sanitized = answer

        # 4. Pass through - all normal answers are considered clean
        # The only things that block are the harmful patterns above
        if logfire is not None and warnings:
            logfire.info(
                "rag.sanitizer.pass",
                query=query[:100] if query else "",
                model=model_name,
                warnings=warnings,
            )

        return SanitizationResult(
            clean=True,
            reason="passed safety check - no harmful content detected",
            action="pass",
            sanitized_text=sanitized,
            warnings=warnings,
        )

    def __call__(self, answer: str, sources: List[Any], query: str,
                 model_name: str = "") -> SanitizationResult:
        return self.sanitize(answer, sources, query, model_name)


# Global instance
sanitizer = OutputSanitizer()


def sanitize_output(answer: str, sources: List[Any], query: str,
                    model_name: str = "") -> SanitizationResult:
    """Convenience function to sanitize LLM output."""
    return sanitizer.sanitize(answer, sources, query, model_name)