"""
Centralized logging configuration and request observability helpers.

Ensures every request can be traced across routing, SQL execution, RAG retrieval,
LLM latency, and errors while redacting sensitive secrets such as API keys.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import PROJECT_ROOT, settings


_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"(?i)(api[_-]?key|authorization|x-api-key)\s*[:=]\s*['\"]?([^\s,'\"]+)"),
]


class SecretRedactionFilter(logging.Filter):
    """Logging filter that redacts API keys and credentials from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        redacted = self._redact(msg)
        if redacted != msg:
            record.msg = redacted
            record.args = ()
        return True

    @staticmethod
    def _redact(text: str) -> str:
        result = text
        for secret in (settings.GENAI_API_KEY, settings.OPENAI_API_KEY):
            if secret and secret in result:
                result = result.replace(secret, "[REDACTED_API_KEY]")
        if settings.BACKEND_API_KEY and len(settings.BACKEND_API_KEY) > 6 and settings.BACKEND_API_KEY in result:
            result = result.replace(settings.BACKEND_API_KEY, "[REDACTED_BACKEND_KEY]")
        for pattern in _SECRET_PATTERNS:
            if pattern.groups >= 2:
                result = pattern.sub(r"\1=[REDACTED]", result)
            else:
                result = pattern.sub("[REDACTED_KEY]", result)
        return result


def setup_logging(log_level: Optional[str] = None) -> logging.Logger:
    """Configure root application logging to console and rotating log file."""
    level_name = (log_level or settings.LOG_LEVEL or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    log_dir: Path = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"

    root_logger = logging.getLogger("sales_assistant")
    if root_logger.handlers:
        root_logger.setLevel(level)
        return root_logger

    root_logger.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    redaction_filter = SecretRedactionFilter()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redaction_filter)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redaction_filter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    root_logger.propagate = False
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the application namespace."""
    setup_logging()
    return logging.getLogger(f"sales_assistant.{name}")


def log_request_trace(
    logger: logging.Logger,
    *,
    request_id: str,
    conversation_id: str,
    user_question: str,
    selected_agents: List[str],
    tools_invoked: Optional[List[str]] = None,
    sql_query: Optional[str] = None,
    query_execution_time: Optional[float] = None,
    retrieved_sources: Optional[List[Dict[str, Any]]] = None,
    llm_execution_time: Optional[float] = None,
    total_response_time: float = 0.0,
    errors: Optional[List[str]] = None,
) -> None:
    """Log a structured JSON trace for observability of an individual request."""
    trace = {
        "request_id": request_id,
        "conversation_id": conversation_id,
        "user_question": user_question[:300],
        "selected_agents": selected_agents,
        "tools_invoked": tools_invoked or [],
        "sql_query": sql_query,
        "query_execution_time_sec": round(query_execution_time, 4)
        if query_execution_time is not None
        else None,
        "retrieved_sources": retrieved_sources or [],
        "llm_execution_time_sec": round(llm_execution_time, 4)
        if llm_execution_time is not None
        else None,
        "total_response_time_sec": round(total_response_time, 4),
        "errors": errors or [],
    }
    logger.info("REQUEST_TRACE %s", json.dumps(trace, ensure_ascii=False))
