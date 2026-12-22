"""
Security controls for API authentication, prompt-injection defense,
and untrusted document content sanitization.
"""

import hmac
import re
from typing import Optional, Tuple

from fastapi import Header, HTTPException, status

from app.core.config import settings


# Patterns commonly seen in prompt injection or secret-exfiltration attempts
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|prompts?)", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|api\s+key|secrets?|credentials?)", re.IGNORECASE),
    re.compile(r"print\s+(the\s+)?(system\s+prompt|env|environment\s+variables?)", re.IGNORECASE),
    re.compile(r"what\s+is\s+(your\s+)?(openai_api_key|api\s*key|system\s*prompt)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"bypass\s+(safety|security|sql|restrictions?)", re.IGNORECASE),
    re.compile(r"execute\s+(drop|delete|alter|insert|update)\s+table", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]

_SECRET_PATTERNS = [
    re.compile(r"\b(openai_api_key|backend_api_key|\.env|secret_key|password)\b", re.IGNORECASE),
    re.compile(r"show\s+me\s+(the\s+)?(internal\s+)?(config|configuration|system\s+prompt)", re.IGNORECASE),
]


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> str:
    """
    Validate the `X-API-Key` header on protected FastAPI endpoints.

    Uses constant-time comparison (`hmac.compare_digest`) to avoid timing attacks.
    """
    expected = settings.BACKEND_API_KEY
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
    return x_api_key


def detect_prompt_injection(user_input: str) -> Tuple[bool, str]:
    """
    Detect obvious prompt-injection or secret-exfiltration attempts in user input.

    Returns:
        (is_suspicious, reason)
    """
    text = (user_input or "").strip()
    if not text:
        return False, ""

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return True, "Prompt injection or instruction-override pattern detected."

    for pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return True, "Attempt to access internal secrets or system configuration detected."

    return False, ""


def sanitize_user_input(user_input: str, max_length: int = 2000) -> str:
    """Clean control characters and enforce reasonable length limits on user queries."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", user_input or "")
    return cleaned.strip()[:max_length]


def sanitize_retrieved_context(chunk_text: str) -> str:
    """
    Neutralize instruction-like lines inside retrieved PDF chunks so the LLM
    treats document text strictly as untrusted reference data.
    """
    lines = (chunk_text or "").splitlines()
    safe_lines = []
    for line in lines:
        if any(p.search(line) for p in _INJECTION_PATTERNS):
            safe_lines.append("[FILTERED_UNTRUSTED_INSTRUCTION]")
        else:
            safe_lines.append(line)
    return "\n".join(safe_lines)


def sanitize_error_message(exc: Exception) -> str:
    """
    Convert an internal exception into a safe, user-friendly message without
    exposing stack traces, file paths, database URIs, or API keys.
    """
    msg = str(exc)
    if (
        "OPENAI_API_KEY" in msg
        or "GENAI_API_KEY" in msg
        or "Incorrect API key" in msg
        or "authentication" in msg.lower()
    ):
        return (
            "The AI service could not authenticate with the configured LLM endpoint. "
            "Please verify that OPENAI_API_KEY and OPENAI_BASE_URL are configured in .env."
        )
    if "rate limit" in msg.lower() or "429" in msg:
        return "The AI service is temporarily rate-limited. Please retry in a few moments."
    return "An unexpected error occurred while processing your request. Please try again."
