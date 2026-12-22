"""
Chat Service coordinating persistent conversation history, LangGraph multi-agent
execution, report draft tracking, and structured observability logging.
"""

import time
from typing import Any, Dict, List, Optional
import uuid

from app.agents.report_writer import export_report_files
from app.agents.supervisor import SalesSupervisorGraph
from app.core.logging_config import get_logger, log_request_trace
from app.core.security import sanitize_error_message, sanitize_user_input
from app.memory.conversation_store import ConversationStore
from app.schemas.chat import AskResponse, SourceCitation


logger = get_logger("chat_service")


class ChatService:
    """High-level service handling conversational Q&A and thread isolation."""

    def __init__(
        self,
        store: Optional[ConversationStore] = None,
        supervisor: Optional[SalesSupervisorGraph] = None,
    ) -> None:
        self.store = store or ConversationStore()
        self._supervisor = supervisor

    @property
    def supervisor(self) -> SalesSupervisorGraph:
        if self._supervisor is None:
            self._supervisor = SalesSupervisorGraph()
        return self._supervisor

    def process_ask(
        self,
        question: str,
        conversation_id: Optional[str] = None,
    ) -> AskResponse:
        """Process a user chat question end-to-end with persistent memory."""
        start_time = time.perf_counter()
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        clean_question = sanitize_user_input(question)

        conv = self.store.get_or_create_conversation(
            conversation_id=conversation_id,
            initial_question=clean_question,
        )
        cid = conv.conversation_id
        self.store.add_message(cid, "user", clean_question)

        # If this conversation already has a report, check if this is a report revision request
        latest_report = self.store.get_latest_report_for_conversation(cid)
        existing_draft = latest_report.report_content if latest_report else None

        try:
            state = self.supervisor.invoke_query(
                question=clean_question,
                conversation_id=cid,
                request_id=request_id,
                existing_report_draft=existing_draft,
            )
        except Exception as exc:
            logger.exception("ChatService execution error for request_id=%s", request_id)
            safe_err = sanitize_error_message(exc)
            elapsed = round(time.perf_counter() - start_time, 4)
            self.store.add_message(cid, "assistant", safe_err, metadata={"error": True})
            return AskResponse(
                conversation_id=cid,
                request_id=request_id,
                answer=safe_err,
                agent_used=["Supervisor"],
                execution_time=elapsed,
            )

        answer = state.get("final_answer") or "I could not generate a response."
        raw_sources = state.get("document_sources") or []
        citations = [
            SourceCitation(
                document=s.get("document", "Unknown.pdf"),
                page=int(s.get("page", 1)),
                snippet=s.get("snippet"),
            )
            for s in raw_sources
        ]
        sql_query = state.get("sql_query")
        sql_results = state.get("sql_results") or []
        agent_used = state.get("agent_used") or []
        metrics = (state.get("analyst_findings") or {}).get("metrics") or {}
        if state.get("token_usage"):
            metrics["token_usage"] = state["token_usage"]

        # Persist report draft if Report Writer generated or revised a report via /ask
        report_id: Optional[str] = None
        report_status: Optional[str] = None
        route = state.get("route", "")
        if "Report Writer" in agent_used and state.get("report_draft"):
            if route == "report_revision" and latest_report is not None:
                updated = self.store.update_report(
                    latest_report.report_id,
                    report_content=state["report_draft"],
                    report_status="draft",
                    feedback=clean_question,
                )
                if updated:
                    md_path, pdf_path = export_report_files(
                        updated.report_id, updated.title, updated.report_content, "DRAFT"
                    )
                    self.store.update_report(
                        updated.report_id,
                        markdown_path=str(md_path),
                        pdf_path=str(pdf_path),
                    )
                    report_id = updated.report_id
                    report_status = updated.report_status
            else:
                title = f"Sales Report — {clean_question[:70]}"
                saved = self.store.save_report(
                    conversation_id=cid,
                    title=title,
                    report_content=state["report_draft"],
                    report_status="draft",
                )
                md_path, pdf_path = export_report_files(
                    saved.report_id, saved.title, saved.report_content, "DRAFT"
                )
                self.store.update_report(
                    saved.report_id,
                    markdown_path=str(md_path),
                    pdf_path=str(pdf_path),
                )
                report_id = saved.report_id
                report_status = saved.report_status

        total_elapsed = round(time.perf_counter() - start_time, 4)

        self.store.add_message(
            cid,
            "assistant",
            answer,
            metadata={
                "request_id": request_id,
                "agent_used": agent_used,
                "sql_query": sql_query,
                "sources": [c.model_dump() for c in citations],
                "metrics": metrics,
                "report_id": report_id,
                "report_status": report_status,
                "execution_time": total_elapsed,
            },
        )

        log_request_trace(
            logger,
            request_id=request_id,
            conversation_id=cid,
            user_question=clean_question,
            selected_agents=agent_used,
            tools_invoked=state.get("tools_invoked"),
            sql_query=sql_query,
            query_execution_time=state.get("query_execution_time"),
            retrieved_sources=[c.model_dump() for c in citations],
            llm_execution_time=state.get("llm_execution_time"),
            total_response_time=total_elapsed,
            errors=state.get("errors"),
        )

        return AskResponse(
            conversation_id=cid,
            request_id=request_id,
            answer=answer,
            sources=citations,
            sql_query=sql_query,
            sql_results=sql_results[:25] if sql_results else None,
            agent_used=agent_used,
            metrics=metrics,
            execution_time=total_elapsed,
            report_id=report_id,
            report_status=report_status,
        )

    def list_conversations(self) -> List[Dict[str, Any]]:
        return self.store.list_conversations()

    def create_conversation(self, title: str = "New Conversation") -> Dict[str, Any]:
        conv = self.store.create_conversation(title=title)
        return {
            "conversation_id": conv.conversation_id,
            "title": conv.title,
            "created_at": conv.created_at,
            "updated_at": conv.updated_at,
            "message_count": 0,
        }

    def get_conversation_detail(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get_conversation_detail(conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        return self.store.delete_conversation(conversation_id)
