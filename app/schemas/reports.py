"""Pydantic schemas for report generation, human approval, and export endpoints."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.chat import SourceCitation


class ReportRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    report_type: Optional[str] = Field(default="Custom", max_length=50)


class ReportRevisionRequest(BaseModel):
    feedback: str = Field(..., min_length=2, max_length=1500)


class ReportResponse(BaseModel):
    report_id: str
    conversation_id: str
    title: str
    report_content: str
    report_format: str = Field(default="markdown")
    report_status: str = Field(default="draft")
    supporting_data: Dict[str, Any] = Field(default_factory=dict)
    sources: List[SourceCitation] = Field(default_factory=list)
    sql_query: Optional[str] = None
    agent_used: List[str] = Field(default_factory=list)
    download_markdown_url: str
    download_pdf_url: str
    execution_time: float = 0.0
