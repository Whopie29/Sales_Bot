"""Integration tests for FastAPI endpoints, authentication, Swagger, and reports."""

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
import pytest

from app.api.dependencies import get_chat_service, get_report_service
from app.api.main import app
from app.core.config import settings
from app.database.seed_database import seed_database
from app.memory.conversation_store import ConversationStore
from app.rag.ingestion import ingest_policy_documents
from app.rag.policy_generator import generate_synthetic_policy_pdfs
from app.rag.retriever import PolicyDocumentRetriever
from app.rag.vector_store import LocalFAISSVectorStore
from app.services.chat_service import ChatService
from app.services.report_service import ReportService
from app.agents.supervisor import SalesSupervisorGraph
from tests.test_rag import DeterministicTestEmbeddings


class ScriptedTestLLM:
    """Deterministic test double returning valid SQL / routing / summaries."""

    def invoke(self, messages):
        sys_msg = messages[0].content.lower()
        human_msg = messages[-1].content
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
            if "gross margin" in human_msg.lower():
                return AIMessage(content='{"route": "document_researcher", "reason": "KPI policy"}')
            return AIMessage(content='{"route": "data_analyst", "reason": "Sales query"}')
        if "executive, management-ready" in sys_msg:
            return AIMessage(
                content="# Executive Summary\nWest region led sales with verified INR figures.\n\n## Sources and References\n- Regional_Sales_Targets.pdf, Page 1"
            )
        return AIMessage(content="Verified response based on retrieved context (Source: KPI_Definitions.pdf, Page 1).")


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    seed_database()
    generate_synthetic_policy_pdfs()
    tmp_dir: Path = tmp_path_factory.mktemp("api_test_data")
    fake_emb = DeterministicTestEmbeddings()
    vsm = LocalFAISSVectorStore(index_dir=tmp_dir / "faiss")
    ingest_policy_documents(vector_store_manager=vsm, embeddings=fake_emb)
    test_retriever = PolicyDocumentRetriever(vector_store_manager=vsm, embeddings=fake_emb)

    from app.memory.checkpointer import get_sqlite_checkpointer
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
        patch("app.agents.supervisor.get_llm", return_value=ScriptedTestLLM()),
        patch("app.agents.data_analyst.get_llm", return_value=ScriptedTestLLM()),
        patch("app.agents.document_researcher.get_llm", return_value=ScriptedTestLLM()),
        patch("app.agents.report_writer.get_llm", return_value=ScriptedTestLLM()),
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


def test_health_and_swagger_endpoints(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["application"] == "Sales Insights Assistant"

    docs_resp = api_client.get("/docs")
    assert docs_resp.status_code == 200


def test_auth_required_on_protected_endpoints(api_client):
    resp = api_client.get("/sales/summary")
    assert resp.status_code == 401

    resp_bad = api_client.get("/sales/summary", headers={"X-API-Key": "wrong-key"})
    assert resp_bad.status_code == 401


def test_sales_summary_endpoint(api_client):
    headers = {"X-API-Key": settings.BACKEND_API_KEY}
    resp = api_client.get("/sales/summary", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["currency"] == "INR"
    assert data["total_revenue"] > 0
    assert len(data["regional_performance"]) == 5
    assert len(data["monthly_trend"]) >= 12
    assert len(data["top_products"]) == 5


def test_ask_and_conversation_endpoints(api_client):
    headers = {"X-API-Key": settings.BACKEND_API_KEY}
    ask_resp = api_client.post(
        "/ask",
        headers=headers,
        json={"question": "Which region generated the highest revenue?"},
    )
    assert ask_resp.status_code == 200
    data = ask_resp.json()
    assert data["conversation_id"]
    assert "Data Analyst" in data["agent_used"]
    assert data["sql_query"] is not None

    cid = data["conversation_id"]
    detail = api_client.get(f"/conversations/{cid}", headers=headers)
    assert detail.status_code == 200
    assert len(detail.json()["messages"]) == 2

    del_resp = api_client.delete(f"/conversations/{cid}", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True


def test_report_generate_approve_revise_and_download(api_client):
    headers = {"X-API-Key": settings.BACKEND_API_KEY}
    rep_resp = api_client.post(
        "/report",
        headers=headers,
        json={
            "question": "Generate the October 2026 sales performance report",
            "report_type": "Monthly",
        },
    )
    assert rep_resp.status_code == 200
    rep = rep_resp.json()
    assert rep["report_status"] == "draft"
    assert "Report Writer" in rep["agent_used"]
    rid = rep["report_id"]

    # Revise
    rev_resp = api_client.post(
        f"/report/{rid}/revise",
        headers=headers,
        json={"feedback": "Add a section on regional observations."},
    )
    assert rev_resp.status_code == 200
    assert rev_resp.json()["report_status"] == "draft"

    # Approve
    app_resp = api_client.post(f"/report/{rid}/approve", headers=headers)
    assert app_resp.status_code == 200
    assert app_resp.json()["report_status"] == "approved"

    # Download PDF & Markdown
    pdf_dl = api_client.get(f"/report/{rid}/download?format=pdf", headers=headers)
    assert pdf_dl.status_code == 200
    assert pdf_dl.headers["content-type"] == "application/pdf"
    assert pdf_dl.content[:4] == b"%PDF"

    md_dl = api_client.get(f"/report/{rid}/download?format=markdown", headers=headers)
    assert md_dl.status_code == 200
    assert "Executive Summary" in md_dl.text
