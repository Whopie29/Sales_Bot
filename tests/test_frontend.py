"""Smoke and integration tests for the Streamlit frontend using AppTest."""

import hashlib
from pathlib import Path
from typing import List
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
import pytest
from streamlit.testing.v1 import AppTest

from app.agents.supervisor import SalesSupervisorGraph
from app.api.dependencies import get_chat_service, get_report_service
from app.api.main import app
from app.core.config import settings
from app.database.seed_database import seed_database
from app.memory.checkpointer import get_sqlite_checkpointer
from app.memory.conversation_store import ConversationStore
from app.rag.ingestion import ingest_policy_documents
from app.rag.policy_generator import generate_synthetic_policy_pdfs
from app.rag.retriever import PolicyDocumentRetriever
from app.rag.vector_store import LocalFAISSVectorStore
from app.services.chat_service import ChatService
from app.services.report_service import ReportService


class _DeterministicEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline UI integration tests."""

    dim: int = 32

    def _embed(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(self.dim)]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class _ScriptedUILLM:
    """Deterministic LLM double for Streamlit + FastAPI integration tests."""

    def invoke(self, messages):
        sys_msg = messages[0].content.lower()
        if "sqlite sql generator" in sys_msg:
            return AIMessage(
                content=(
                    "SELECT r.region_name, ROUND(SUM(oi.total_amount), 2) AS revenue "
                    "FROM regions r JOIN customers c ON c.region_id = r.region_id "
                    "JOIN orders o ON o.customer_id = c.customer_id "
                    "JOIN order_items oi ON oi.order_id = o.order_id "
                    "WHERE o.order_status != 'Cancelled' "
                    "GROUP BY r.region_name ORDER BY revenue DESC LIMIT 5"
                )
            )
        if "langgraph supervisor" in sys_msg:
            return AIMessage(content='{"route": "data_analyst", "reason": "Sales query"}')
        if "executive, management-ready" in sys_msg:
            return AIMessage(
                content=(
                    "# Executive Summary\n"
                    "Pan-India sales report generated from SQLite and policy PDFs.\n\n"
                    "## Sources and References\n"
                    "- Regional_Sales_Targets.pdf, Page 1"
                )
            )
        return AIMessage(content="West region led sales performance across India.")


@pytest.fixture(scope="module")
def wired_api_client(tmp_path_factory):
    seed_database()
    generate_synthetic_policy_pdfs()
    tmp_dir: Path = tmp_path_factory.mktemp("ui_test_data")
    fake_emb = _DeterministicEmbeddings()
    vsm = LocalFAISSVectorStore(index_dir=tmp_dir / "faiss")
    ingest_policy_documents(vector_store_manager=vsm, embeddings=fake_emb)
    test_retriever = PolicyDocumentRetriever(vector_store_manager=vsm, embeddings=fake_emb)

    cp = get_sqlite_checkpointer(db_path=tmp_dir / "checkpoints.db")
    supervisor = SalesSupervisorGraph(checkpointer=cp)
    store = ConversationStore()

    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        store=store, supervisor=supervisor
    )
    app.dependency_overrides[get_report_service] = lambda: ReportService(
        store=store, supervisor=supervisor
    )

    with (
        patch("app.agents.supervisor.get_llm", return_value=_ScriptedUILLM()),
        patch("app.agents.data_analyst.get_llm", return_value=_ScriptedUILLM()),
        patch("app.agents.document_researcher.get_llm", return_value=_ScriptedUILLM()),
        patch("app.agents.report_writer.get_llm", return_value=_ScriptedUILLM()),
        patch(
            "app.agents.document_researcher.search_company_documents",
            side_effect=lambda query: __import__(
                "app.tools.document_search_tool", fromlist=["search_company_documents"]
            ).search_company_documents(query, retriever=test_retriever),
        ),
    ):
        with TestClient(app) as client:
            yield client

    app.dependency_overrides.clear()


STREAMLIT_APP_PATH = str(
    Path(__file__).resolve().parent.parent / "frontend" / "streamlit_app.py"
)


def test_streamlit_offline_graceful_state():
    """App renders cleanly with clear offline alert when backend is unreachable."""
    with patch("requests.get", side_effect=ConnectionError("offline")):
        at = AppTest.from_file(STREAMLIT_APP_PATH)
        at.run(timeout=10)
        assert len(at.exception) == 0
        assert any("Backend API is offline" in err.value for err in at.error)


def test_streamlit_all_pages_and_flows(wired_api_client):
    """Verify Chat Assistant, Sales Dashboard, Generate Report, and Settings via FastAPI."""
    base_url = f"http://localhost:{settings.BACKEND_PORT}"

    def _to_path(url: str) -> str:
        return url.replace(base_url, "") if url.startswith(base_url) else url

    def fake_get(url, headers=None, timeout=None):
        return wired_api_client.get(_to_path(url), headers=headers)

    def fake_post(url, headers=None, json=None, timeout=None):
        return wired_api_client.post(_to_path(url), headers=headers, json=json)

    def fake_delete(url, headers=None, timeout=None):
        return wired_api_client.delete(_to_path(url), headers=headers)

    with (
        patch("requests.get", side_effect=fake_get),
        patch("requests.post", side_effect=fake_post),
        patch("requests.delete", side_effect=fake_delete),
    ):
        at = AppTest.from_file(STREAMLIT_APP_PATH)
        at.run(timeout=10)
        assert len(at.exception) == 0

        # Submit a chat question on Chat Assistant page
        at.chat_input[0].set_value("Which region has the highest revenue?").run(timeout=10)
        assert len(at.exception) == 0
        assert any("West region led sales performance" in md.value for md in at.markdown)

        # Navigate to Sales Dashboard
        at.sidebar.radio[0].set_value("📊 Sales Dashboard").run(timeout=10)
        assert len(at.exception) == 0
        assert any("Revenue by Indian Region" in sub.value for sub in at.subheader)

        # Navigate to Generate Report and generate + approve a report
        at.sidebar.radio[0].set_value("📄 Generate Report").run(timeout=10)
        assert len(at.exception) == 0
        gen_btn = next(b for b in at.button if "Generate Report Draft" in b.label)
        gen_btn.click().run(timeout=10)
        assert len(at.exception) == 0
        assert any("Executive Summary" in md.value for md in at.markdown)

        approve_btn = next(b for b in at.button if "Approve Report" in b.label)
        approve_btn.click().run(timeout=10)
        assert len(at.exception) == 0
        assert any("Approved" in s.value for s in at.success)

        # Navigate to Settings
        at.sidebar.radio[0].set_value("⚙️ Settings").run(timeout=10)
        assert len(at.exception) == 0
        assert any("Backend API URL" in md.value for md in at.markdown)

        # Clean up the created conversation
        cid = at.session_state["conversation_id"]
        if cid:
            wired_api_client.delete(
                f"/conversations/{cid}",
                headers={"X-API-Key": settings.BACKEND_API_KEY},
            )
