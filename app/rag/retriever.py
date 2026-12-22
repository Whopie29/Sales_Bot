"""
Document Retriever over the local FAISS vector store.

Retrieves top-k relevant policy chunks, preserves source document & page metadata,
and sanitizes chunk text as untrusted reference data before passing to any LLM.
"""

from dataclasses import dataclass
from typing import List, Optional

from langchain_core.embeddings import Embeddings

from app.core.config import settings
from app.core.logging_config import get_logger
from app.core.security import sanitize_retrieved_context
from app.rag.ingestion import ensure_rag_index_ready
from app.rag.vector_store import LocalFAISSVectorStore


logger = get_logger("retriever")


@dataclass
class RetrievedChunk:
    """Single retrieved policy passage with verified citation metadata."""

    document: str
    page: int
    content: str
    score: float


class PolicyDocumentRetriever:
    """Similarity-search retriever backed by local FAISS CPU."""

    def __init__(
        self,
        vector_store_manager: Optional[LocalFAISSVectorStore] = None,
        embeddings: Optional[Embeddings] = None,
    ) -> None:
        self.manager = vector_store_manager or LocalFAISSVectorStore()
        self.embeddings = embeddings

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve the most relevant chunks from local FAISS with citations.
        """
        k = top_k or settings.RETRIEVER_TOP_K

        if not self.manager.index_exists():
            ensure_rag_index_ready(
                vector_store_manager=self.manager,
                embeddings=self.embeddings,
            )

        store = self.manager.load_existing_index(embeddings=self.embeddings)
        if store is None:
            logger.warning("FAISS index unavailable; returning empty retrieval results.")
            return []

        results_with_scores = store.similarity_search_with_score(query, k=k)
        chunks: List[RetrievedChunk] = []
        for doc, score in results_with_scores:
            meta = doc.metadata or {}
            safe_content = sanitize_retrieved_context(doc.page_content)
            chunks.append(
                RetrievedChunk(
                    document=str(meta.get("document") or meta.get("source") or "Unknown.pdf"),
                    page=int(meta.get("page") or 1),
                    content=safe_content,
                    score=float(score),
                )
            )
        logger.info(
            "Retrieved %d chunks from FAISS for query='%s'",
            len(chunks),
            query[:120],
        )
        return chunks
