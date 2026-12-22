"""
Report Service managing multi-agent report generation, human-in-the-loop
approval/revision workflow, and Markdown/PDF file export.
"""

from pathlib import Path
import time
from typing import Optional, Tuple
import uuid

from app.agents.report_writer import export_report_files
from app.agents.supervisor import SalesSupervisorGraph
from app.core.logging_config import get_logger, log_request_trace
from app.core.security import sanitize_user_input
from app.memory.conversation_store import ConversationStore
from app.schemas.chat import SourceCitation
from app.schemas.reports import ReportResponse


logger = get_logger("report_service")


class ReportService:
    """Service layer for generating, approving, revising, and downloading reports."""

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

    @staticmethod
    def _build_report_response(
        *,
        report_id: str,
        conversation_id: str,
        title: str,
        report_content: str,
        report_status: str,
        supporting_data: dict,
        sources: list,
        sql_query: Optional[str],
        agent_used: list,
        execution_time: float,
    ) -> ReportResponse:
        return ReportResponse(
            report_id=report_id,
            conversation_id=conversation_id,
            title=title,
            report_content=report_content,
            report_format="markdown",
            report_status=report_status,
            supporting_data=supporting_data,
            sources=sources,
            sql_query=sql_query,
            agent_used=agent_used,
            download_markdown_url=f"/report/{report_id}/download?format=markdown",
            download_pdf_url=f"/report/{report_id}/download?format=pdf",
            execution_time=execution_time,
        )

    def generate_report(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        report_type: str = "Custom",
    ) -> ReportResponse:
        """Execute multi-agent workflow to generate an executive sales report draft."""
        start_time = time.perf_counter()
        request_id = f"rep-req-{uuid.uuid4().hex[:10]}"
        clean_q = sanitize_user_input(question)

        conv = self.store.get_or_create_conversation(
            conversation_id=conversation_id,
            initial_question=f"[{report_type} Report] {clean_q}",
        )
        cid = conv.conversation_id
        self.store.add_message(cid, "user", clean_q)

        state = self.supervisor.invoke_query(
            question=clean_q,
            conversation_id=cid,
            request_id=request_id,
            is_report_request=True,
            report_type=report_type,
        )

        report_content = state.get("report_draft") or state.get("final_answer") or ""
        title = f"{report_type} Sales Report — {clean_q[:70]}"
        saved = self.store.save_report(
            conversation_id=cid,
            title=title,
            report_content=report_content,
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

        raw_sources = state.get("document_sources") or []
        citations = [
            SourceCitation(
                document=s.get("document", "Unknown.pdf"),
                page=int(s.get("page", 1)),
                snippet=s.get("snippet"),
            )
            for s in raw_sources
        ]
        agent_used = state.get("agent_used") or ["Report Writer"]
        sql_query = state.get("sql_query")
        supporting_data = state.get("sales_data") or {}
        elapsed = round(time.perf_counter() - start_time, 4)

        self.store.add_message(
            cid,
            "assistant",
            report_content,
            metadata={
                "request_id": request_id,
                "agent_used": agent_used,
                "sql_query": sql_query,
                "sources": [c.model_dump() for c in citations],
                "report_id": saved.report_id,
                "report_status": "draft",
                "execution_time": elapsed,
            },
        )

        log_request_trace(
            logger,
            request_id=request_id,
            conversation_id=cid,
            user_question=clean_q,
            selected_agents=agent_used,
            tools_invoked=state.get("tools_invoked"),
            sql_query=sql_query,
            query_execution_time=state.get("query_execution_time"),
            retrieved_sources=[c.model_dump() for c in citations],
            llm_execution_time=state.get("llm_execution_time"),
            total_response_time=elapsed,
            errors=state.get("errors"),
        )

        return self._build_report_response(
            report_id=saved.report_id,
            conversation_id=cid,
            title=saved.title,
            report_content=saved.report_content,
            report_status=saved.report_status,
            supporting_data=supporting_data,
            sources=citations,
            sql_query=sql_query,
            agent_used=agent_used,
            execution_time=elapsed,
        )

    def approve_report(self, report_id: str) -> Optional[ReportResponse]:
        """Mark a generated report as approved after human review and update exports."""
        report = self.store.get_report(report_id)
        if not report:
            return None

        md_path, pdf_path = export_report_files(
            report.report_id, report.title, report.report_content, "APPROVED"
        )
        updated = self.store.update_report(
            report_id,
            report_status="approved",
            markdown_path=str(md_path),
            pdf_path=str(pdf_path),
        )
        assert updated is not None
        logger.info("Report %s explicitly approved by user.", report_id)
        return self._build_report_response(
            report_id=updated.report_id,
            conversation_id=updated.conversation_id,
            title=updated.title,
            report_content=updated.report_content,
            report_status=updated.report_status,
            supporting_data={},
            sources=[],
            sql_query=None,
            agent_used=["Report Writer"],
            execution_time=0.0,
        )

    def revise_report(
        self, report_id: str, feedback: str
    ) -> Optional[ReportResponse]:
        """Regenerate a report draft incorporating human review feedback."""
        start_time = time.perf_counter()
        report = self.store.get_report(report_id)
        if not report:
            return None

        clean_feedback = sanitize_user_input(feedback)
        request_id = f"rev-{uuid.uuid4().hex[:10]}"
        self.store.add_message(
            report.conversation_id,
            "user",
            f"Report revision feedback: {clean_feedback}",
        )

        state = self.supervisor.invoke_query(
            question=clean_feedback,
            conversation_id=report.conversation_id,
            request_id=request_id,
            revision_feedback=clean_feedback,
            existing_report_draft=report.report_content,
        )

        revised_content = state.get("report_draft") or state.get("final_answer") or report.report_content
        md_path, pdf_path = export_report_files(
            report.report_id, report.title, revised_content, "DRAFT (REVISED)"
        )
        updated = self.store.update_report(
            report_id,
            report_content=revised_content,
            report_status="draft",
            feedback=clean_feedback,
            markdown_path=str(md_path),
            pdf_path=str(pdf_path),
        )
        assert updated is not None
        elapsed = round(time.perf_counter() - start_time, 4)

        self.store.add_message(
            report.conversation_id,
            "assistant",
            revised_content,
            metadata={
                "request_id": request_id,
                "agent_used": state.get("agent_used") or ["Report Writer"],
                "report_id": updated.report_id,
                "report_status": "draft",
                "execution_time": elapsed,
            },
        )

        raw_sources = state.get("document_sources") or []
        citations = [
            SourceCitation(
                document=s.get("document", "Unknown.pdf"),
                page=int(s.get("page", 1)),
                snippet=s.get("snippet"),
            )
            for s in raw_sources
        ]
        return self._build_report_response(
            report_id=updated.report_id,
            conversation_id=updated.conversation_id,
            title=updated.title,
            report_content=updated.report_content,
            report_status=updated.report_status,
            supporting_data=state.get("sales_data") or {},
            sources=citations,
            sql_query=state.get("sql_query"),
            agent_used=state.get("agent_used") or ["Report Writer"],
            execution_time=elapsed,
        )

    def get_report_download(
        self, report_id: str, file_format: str = "pdf"
    ) -> Optional[Tuple[Path, str, str]]:
        """Return (path, media_type, filename) for downloading a generated report."""
        report = self.store.get_report(report_id)
        if not report:
            return None

        fmt = file_format.lower().strip()
        if fmt not in ("pdf", "markdown", "md"):
            raise ValueError("Unsupported format. Choose 'pdf' or 'markdown'.")

        md_path = Path(report.markdown_path) if report.markdown_path else None
        pdf_path = Path(report.pdf_path) if report.pdf_path else None

        if (md_path is None or not md_path.exists()) or (pdf_path is None or not pdf_path.exists()):
            md_path, pdf_path = export_report_files(
                report.report_id,
                report.title,
                report.report_content,
                report.report_status.upper(),
            )
            self.store.update_report(
                report.report_id,
                markdown_path=str(md_path),
                pdf_path=str(pdf_path),
            )

        if fmt == "pdf":
            return pdf_path, "application/pdf", f"{report.report_id}.pdf"
        return md_path, "text/markdown; charset=utf-8", f"{report.report_id}.md"
