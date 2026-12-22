"""
SQLAlchemy-backed persistent storage for conversations, chat messages,
and generated reports (isolated per conversation_id).
"""

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal, init_db
from app.database.models import Conversation, GeneratedReport, Message


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ConversationStore:
    """Manages isolated persistent conversation history and report records."""

    def __init__(self, session_factory=SessionLocal) -> None:
        init_db()
        self._session_factory = session_factory

    def _get_session(self) -> Session:
        return self._session_factory()

    @staticmethod
    def _derive_title(question: Optional[str]) -> str:
        if not question:
            return "New Conversation"
        clean = " ".join(question.strip().split())
        return clean[:60] + ("..." if len(clean) > 60 else "")

    def create_conversation(
        self,
        conversation_id: Optional[str] = None,
        title: str = "New Conversation",
    ) -> Conversation:
        cid = conversation_id or str(uuid.uuid4())
        now = _utcnow()
        with self._get_session() as db:
            conv = Conversation(
                conversation_id=cid,
                title=title or "New Conversation",
                created_at=now,
                updated_at=now,
            )
            db.add(conv)
            db.commit()
            db.refresh(conv)
            return conv

    def get_or_create_conversation(
        self,
        conversation_id: Optional[str],
        initial_question: Optional[str] = None,
    ) -> Conversation:
        if conversation_id:
            with self._get_session() as db:
                existing = db.get(Conversation, conversation_id)
                if existing:
                    return existing
        title = self._derive_title(initial_question)
        return self.create_conversation(conversation_id=conversation_id, title=title)

    def list_conversations(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._get_session() as db:
            stmt = (
                select(
                    Conversation.conversation_id,
                    Conversation.title,
                    Conversation.created_at,
                    Conversation.updated_at,
                    func.count(Message.message_id).label("message_count"),
                )
                .outerjoin(Message, Message.conversation_id == Conversation.conversation_id)
                .group_by(
                    Conversation.conversation_id,
                    Conversation.title,
                    Conversation.created_at,
                    Conversation.updated_at,
                )
                .order_by(desc(Conversation.updated_at))
                .limit(limit)
            )
            return [dict(row._mapping) for row in db.execute(stmt).all()]

    def get_conversation_detail(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._get_session() as db:
            conv = db.get(Conversation, conversation_id)
            if not conv:
                return None

            msgs = db.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.timestamp.asc(), Message.message_id.asc())
            ).all()

            reports = db.scalars(
                select(GeneratedReport)
                .where(GeneratedReport.conversation_id == conversation_id)
                .order_by(GeneratedReport.created_at.desc())
            ).all()

            return {
                "conversation_id": conv.conversation_id,
                "title": conv.title,
                "created_at": conv.created_at,
                "updated_at": conv.updated_at,
                "messages": [
                    {
                        "message_id": m.message_id,
                        "role": m.role,
                        "content": m.content,
                        "metadata": json.loads(m.metadata_json) if m.metadata_json else {},
                        "timestamp": m.timestamp,
                    }
                    for m in msgs
                ],
                "reports": [
                    {
                        "report_id": r.report_id,
                        "title": r.title,
                        "report_status": r.report_status,
                        "report_content": r.report_content,
                        "feedback": r.feedback,
                        "created_at": r.created_at,
                        "updated_at": r.updated_at,
                    }
                    for r in reports
                ],
            }

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._get_session() as db:
            conv = db.get(Conversation, conversation_id)
            if not conv:
                return False
            db.delete(conv)
            db.commit()
            return True

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Message:
        now = _utcnow()
        with self._get_session() as db:
            conv = db.get(Conversation, conversation_id)
            if conv:
                conv.updated_at = now
                if conv.title == "New Conversation" and role == "user":
                    conv.title = self._derive_title(content)

            msg = Message(
                conversation_id=conversation_id,
                role=role,
                content=content,
                metadata_json=json.dumps(metadata, ensure_ascii=False)
                if metadata
                else None,
                timestamp=now,
            )
            db.add(msg)
            db.commit()
            db.refresh(msg)
            return msg

    def get_recent_messages(
        self, conversation_id: str, limit: int = 10
    ) -> List[Dict[str, str]]:
        with self._get_session() as db:
            rows = db.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.message_id.desc())
                .limit(limit)
            ).all()
            rows.reverse()
            return [{"role": r.role, "content": r.content} for r in rows]

    def save_report(
        self,
        *,
        conversation_id: str,
        title: str,
        report_content: str,
        report_status: str = "draft",
        report_id: Optional[str] = None,
        pdf_path: Optional[str] = None,
        markdown_path: Optional[str] = None,
    ) -> GeneratedReport:
        now = _utcnow()
        rid = report_id or f"rep-{uuid.uuid4().hex[:12]}"
        with self._get_session() as db:
            report = GeneratedReport(
                report_id=rid,
                conversation_id=conversation_id,
                title=title,
                report_content=report_content,
                report_status=report_status,
                pdf_path=pdf_path,
                markdown_path=markdown_path,
                created_at=now,
                updated_at=now,
            )
            db.add(report)
            db.commit()
            db.refresh(report)
            return report

    def get_report(self, report_id: str) -> Optional[GeneratedReport]:
        with self._get_session() as db:
            return db.get(GeneratedReport, report_id)

    def get_latest_report_for_conversation(
        self, conversation_id: str
    ) -> Optional[GeneratedReport]:
        with self._get_session() as db:
            return db.scalar(
                select(GeneratedReport)
                .where(GeneratedReport.conversation_id == conversation_id)
                .order_by(GeneratedReport.updated_at.desc())
                .limit(1)
            )

    def update_report(
        self,
        report_id: str,
        *,
        report_status: Optional[str] = None,
        feedback: Optional[str] = None,
        report_content: Optional[str] = None,
        pdf_path: Optional[str] = None,
        markdown_path: Optional[str] = None,
    ) -> Optional[GeneratedReport]:
        with self._get_session() as db:
            report = db.get(GeneratedReport, report_id)
            if not report:
                return None
            if report_status is not None:
                report.report_status = report_status
            if feedback is not None:
                report.feedback = feedback
            if report_content is not None:
                report.report_content = report_content
            if pdf_path is not None:
                report.pdf_path = pdf_path
            if markdown_path is not None:
                report.markdown_path = markdown_path
            report.updated_at = _utcnow()
            db.commit()
            db.refresh(report)
            return report
