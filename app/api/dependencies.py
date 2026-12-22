"""FastAPI dependency providers for services."""

from functools import lru_cache

from app.services.chat_service import ChatService
from app.services.report_service import ReportService


@lru_cache(maxsize=1)
def get_chat_service() -> ChatService:
    """Return shared ChatService instance."""
    return ChatService()


@lru_cache(maxsize=1)
def get_report_service() -> ReportService:
    """Return shared ReportService instance."""
    return ReportService()
