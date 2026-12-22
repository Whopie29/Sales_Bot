"""Pydantic schemas for conversational Q&A and conversation history endpoints."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    document: str
    page: int
    snippet: Optional[str] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[str] = Field(default=None, max_length=64)


class AskResponse(BaseModel):
    conversation_id: str
    request_id: str
    answer: str
    sources: List[SourceCitation] = Field(default_factory=list)
    sql_query: Optional[str] = None
    sql_results: Optional[List[Dict[str, Any]]] = None
    agent_used: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    execution_time: float = 0.0
    report_id: Optional[str] = None
    report_status: Optional[str] = None


class ConversationCreateRequest(BaseModel):
    title: Optional[str] = Field(default="New Conversation", max_length=200)


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class MessageItem(BaseModel):
    message_id: int
    role: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime


class ReportSummaryItem(BaseModel):
    report_id: str
    title: str
    report_status: str
    report_content: str
    feedback: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ConversationDetailResponse(BaseModel):
    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[MessageItem] = Field(default_factory=list)
    reports: List[ReportSummaryItem] = Field(default_factory=list)