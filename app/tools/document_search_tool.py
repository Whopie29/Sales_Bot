"""
Document Search & KPI Lookup Tool wrapping the FAISS RAG retriever.

Used by:
- Document Researcher Agent (policy Q&A, targets, discount/return rules)
- Data Analyst Agent (KPI Lookup Tool for official KPI formulas & thresholds)
"""

from typing import Any, Dict, List, Optional

from app.rag.retriever import PolicyDocumentRetriever, RetrievedChunk


def search_company_documents(
    query: str,
    top_k: Optional[int] = None,
    retriever: Optional[PolicyDocumentRetriever] = None,
) -> Dict[str, Any]:
    """
    Search company PDF policy documents and return chunks + structured citations.
    """
    active_retriever = retriever or PolicyDocumentRetriever()
    chunks: List[RetrievedChunk] = active_retriever.retrieve(query=query, top_k=top_k)

    seen_sources = set()
    sources: List[Dict[str, Any]] = []
    formatted_excerpts: List[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        formatted_excerpts.append(
            f"[Excerpt {idx} | Source: {chunk.document}, Page {chunk.page}]\n"
            f"{chunk.content}"
        )
        key = (chunk.document, chunk.page)
        if key not in seen_sources:
            seen_sources.add(key)
            sources.append(
                {
                    "document": chunk.document,
                    "page": chunk.page,
                    "snippet": chunk.content[:240],
                }
            )

    return {
        "query": query,
        "chunks": chunks,
        "context_text": "\n\n---\n\n".join(formatted_excerpts),
        "sources": sources,
    }


def lookup_kpi_definition(
    kpi_query: str, retriever: Optional[PolicyDocumentRetriever] = None
) -> Dict[str, Any]:
    """
    KPI Lookup Tool for the Data Analyst Agent to fetch official KPI formulas
    and corporate benchmarks from `KPI_Definitions.pdf` / company docs.
    """
    return search_company_documents(
        query=f"KPI definition formula benchmark: {kpi_query}",
        top_k=3,
        retriever=retriever,
    )
