"""
Shared LangGraph workflow state definition.

Kept flat and explicit using TypedDict so beginners can easily inspect how
data moves between the Supervisor, Data Analyst, Document Researcher, and Report Writer.
"""

from typing import Annotated, Any, Dict, List, Optional, TypedDict
import operator


class AgentState(TypedDict, total=False):
    """Shared state persisted per conversation thread via LangGraph SqliteSaver."""

    messages: Annotated[List[Dict[str, str]], operator.add]
    user_question: str
    standalone_question: str
    conversation_id: str
    request_id: str

    # Routing decision from Supervisor
    route: str  # data_analyst | document_researcher | multi_agent_report | report_revision | reject_or_clarify
    route_reason: str
    is_report_request: bool
    report_type: str
    revision_feedback: Optional[str]

    # Data Analyst outputs
    sales_data: Dict[str, Any]
    sql_query: Optional[str]
    sql_results: List[Dict[str, Any]]
    analyst_findings: Dict[str, Any]

    # Document Researcher outputs
    document_context: List[Dict[str, Any]]
    document_sources: List[Dict[str, Any]]
    research_findings: Dict[str, Any]

    # Report Writer & final outputs
    report_draft: str
    final_answer: str
    agent_used: List[str]
    tools_invoked: List[str]

    # Observability & errors
    query_execution_time: float
    llm_execution_time: float
    token_usage: Dict[str, int]
    errors: List[str]
