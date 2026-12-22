"""Unit tests for PDF generation, PyMuPDF extraction, text splitting, and FAISS persistence."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock, patch

from langchain_core.embeddings import Embeddings
import pytest

from app.core.config import Settings
from app.llm.model_factory import get_embeddings, get_llm
from app.rag.embeddings import CapgeminiEmbedding
from app.rag.ingestion import ingest_policy_documents
from app.rag.pdf_loader import load_pdf_documents
from app.rag.policy_generator import generate_synthetic_policy_pdfs
from app.rag.retriever import PolicyDocumentRetriever
from app.rag.text_splitter import split_documents
from app.rag.vector_store import LocalFAISSVectorStore
from app.tools.document_search_tool import lookup_kpi_definition, search_company_documents


class DeterministicTestEmbeddings(Embeddings):
    """Lightweight deterministic character-trigram embeddings for offline unit testing."""

    dim = 64

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        lowered = text.lower()
        tokens = lowered.split()
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def test_generate_and_load_five_indian_policy_pdfs():
    generated = generate_synthetic_policy_pdfs(force=True)
    expected_names = {
        "KPI_Definitions.pdf",
        "Discount_Policy.pdf",
        "Return_Policy.pdf",
        "Regional_Sales_Targets.pdf",
        "Sales_Guidelines.pdf",
    }
    assert set(generated.keys()) == expected_names
    for pdf_path in generated.values():
        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 1000

    docs = load_pdf_documents(list(generated.values()))
    assert len(docs) == 10  # 5 PDFs x 2 pages each
    assert all("document" in d.metadata and "page" in d.metadata for d in docs)
    combined = "\n".join(d.page_content for d in docs)
    assert "Arjun Mehta" in combined
    assert "Enterprise" in combined
    assert "$" not in combined  # Strictly Indian Rupee theme


def test_text_splitter_respects_chunk_config():
    generated = generate_synthetic_policy_pdfs()
    docs = load_pdf_documents(list(generated.values()))
    chunks = split_documents(docs, chunk_size=500, chunk_overlap=80)
    assert len(chunks) > len(docs)
    assert all(len(c.page_content) <= 550 for c in chunks)


def test_faiss_persistence_skip_reembed_and_retrieval(tmp_path: Path):
    generate_synthetic_policy_pdfs()
    fake_emb = DeterministicTestEmbeddings()
    manager = LocalFAISSVectorStore(index_dir=tmp_path / "faiss_idx")

    # First run builds index
    res1 = ingest_policy_documents(
        vector_store_manager=manager,
        embeddings=fake_emb,
        force_rebuild=False,
    )
    assert res1["status"] == "rebuilt"
    assert res1["pdf_count"] == 5
    assert res1["chunks_indexed"] > 0
    assert manager.index_exists()

    # Second run detects unchanged hashes and skips embedding
    res2 = ingest_policy_documents(
        vector_store_manager=manager,
        embeddings=fake_emb,
        force_rebuild=False,
    )
    assert res2["status"] == "up_to_date"
    assert res2["chunks_indexed"] == 0

    # Retrieval returns chunks with document & page metadata
    retriever = PolicyDocumentRetriever(vector_store_manager=manager, embeddings=fake_emb)
    search_res = search_company_documents(
        "What is the maximum discount for Enterprise customers?",
        top_k=4,
        retriever=retriever,
    )
    assert len(search_res["chunks"]) == 4
    assert len(search_res["sources"]) >= 1
    assert all("document" in s and "page" in s for s in search_res["sources"])

    kpi_res = lookup_kpi_definition("Gross Margin", retriever=retriever)
    assert len(kpi_res["chunks"]) > 0


def test_capgemini_embedding_uses_env_base_url_and_titan_model(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://genai.example.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0")

    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = [
        SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])]),
        SimpleNamespace(data=[SimpleNamespace(embedding=[0.3, 0.4])]),
        SimpleNamespace(data=[SimpleNamespace(embedding=[0.5, 0.6])]),
    ]

    with patch("app.rag.embeddings.OpenAI", return_value=mock_client) as mock_openai:
        emb = CapgeminiEmbedding()
        mock_openai.assert_called_once_with(
            api_key="test-openai-key",
            base_url="https://genai.example.com/v1",
        )
        assert emb.model == "amazon.titan-embed-text-v2:0"

        doc_vecs = emb.embed_documents(["chunk one", "chunk two"])
        assert doc_vecs == [[0.1, 0.2], [0.3, 0.4]]
        query_vec = emb.embed_query("search query")
        assert query_vec == [0.5, 0.6]

        assert mock_client.embeddings.create.call_count == 3
        mock_client.embeddings.create.assert_any_call(
            input="chunk one", model="amazon.titan-embed-text-v2:0"
        )
        mock_client.embeddings.create.assert_any_call(
            input="chunk two", model="amazon.titan-embed-text-v2:0"
        )
        mock_client.embeddings.create.assert_any_call(
            input="search query", model="amazon.titan-embed-text-v2:0"
        )


def test_settings_and_model_factory_forward_base_url():
    custom_settings = Settings(
        OPENAI_BASE_URL="https://proxy.example.com/v1",
        OPENAI_API_KEY="proxy-key",
        EMBEDDING_MODEL="amazon.titan-embed-text-v2:0",
    )
    assert custom_settings.effective_base_url == "https://proxy.example.com/v1"
    assert custom_settings.effective_api_key == "proxy-key"
    assert custom_settings.effective_embedding_model == "amazon.titan-embed-text-v2:0"

    with (
        patch("app.llm.model_factory.settings", custom_settings),
        patch("app.rag.embeddings.settings", custom_settings),
        patch("app.llm.model_factory.ChatOpenAI") as mock_chat,
        patch("app.rag.embeddings.OpenAI") as mock_openai,
    ):
        get_llm(model_name="gpt-4o")
        _, llm_kwargs = mock_chat.call_args
        assert llm_kwargs["base_url"] == "https://proxy.example.com/v1"
        assert llm_kwargs["api_key"] == "proxy-key"

        emb = get_embeddings()
        assert isinstance(emb, CapgeminiEmbedding)
        assert emb.model == "amazon.titan-embed-text-v2:0"
        assert mock_openai.called
