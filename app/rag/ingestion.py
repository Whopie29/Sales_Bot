"""
PDF Ingestion pipeline: generates synthetic Indian policy PDFs if absent,
detects file changes via SHA-256 manifest, chunks documents, and builds/updates
the local FAISS vector store without re-embedding unchanged documents.
"""

from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.embeddings import Embeddings

from app.core.config import settings
from app.core.logging_config import get_logger
from app.rag.pdf_loader import load_pdf_documents
from app.rag.policy_generator import generate_synthetic_policy_pdfs
from app.rag.text_splitter import split_documents
from app.rag.vector_store import LocalFAISSVectorStore


logger = get_logger("ingestion")


def ingest_policy_documents(
    *,
    documents_dir: Optional[Path] = None,
    vector_store_manager: Optional[LocalFAISSVectorStore] = None,
    embeddings: Optional[Embeddings] = None,
    force_rebuild: bool = False,
) -> Dict[str, object]:
    """
    Run incremental PDF ingestion into local FAISS.

    1. Ensures synthetic policy PDFs exist in `data/documents/`.
    2. Compares current PDF SHA-256 hashes against persisted `manifest.json`.
    3. Skips embedding entirely if FAISS index exists and no PDF changed.
    4. Adds newly added PDFs incrementally, or rebuilds if an existing PDF changed.
    """
    target_docs_dir = documents_dir or settings.documents_dir
    if target_docs_dir == settings.documents_dir:
        generate_synthetic_policy_pdfs(force=False)

    manager = vector_store_manager or LocalFAISSVectorStore()
    pdf_files = sorted(target_docs_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF documents found in {target_docs_dir}")

    current_hashes: Dict[str, str] = {
        pdf.name: manager.compute_file_hash(pdf) for pdf in pdf_files
    }
    previous_hashes = manager.load_manifest()

    if (
        not force_rebuild
        and manager.index_exists()
        and current_hashes == previous_hashes
    ):
        logger.info("FAISS index is up to date (%d PDFs unchanged). Skipping re-embedding.", len(pdf_files))
        return {
            "status": "up_to_date",
            "pdf_count": len(pdf_files),
            "chunks_indexed": 0,
        }

    # Check if only brand-new PDFs were added while existing PDFs stayed identical
    existing_modified_or_removed = any(
        previous_hashes.get(name) != h
        for name, h in previous_hashes.items()
        if name not in current_hashes or current_hashes[name] != h
    )

    if not force_rebuild and manager.index_exists() and previous_hashes and not existing_modified_or_removed:
        new_pdfs = [pdf for pdf in pdf_files if pdf.name not in previous_hashes]
        pages = load_pdf_documents(new_pdfs)
        chunks = split_documents(pages)
        manager.add_documents(chunks, embeddings=embeddings)
        manager.save_manifest(current_hashes)
        return {
            "status": "updated_incremental",
            "pdf_count": len(new_pdfs),
            "chunks_indexed": len(chunks),
        }

    pages = load_pdf_documents(pdf_files)
    chunks = split_documents(pages)
    if force_rebuild or not manager.index_exists():
        manager.rebuild_index(chunks, embeddings=embeddings)
    else:
        manager.create_index(chunks, embeddings=embeddings)

    manager.save_manifest(current_hashes)
    return {
        "status": "rebuilt",
        "pdf_count": len(pdf_files),
        "chunks_indexed": len(chunks),
    }


def ensure_rag_index_ready(
    *,
    vector_store_manager: Optional[LocalFAISSVectorStore] = None,
    embeddings: Optional[Embeddings] = None,
) -> Dict[str, object]:
    """Ensure policy PDFs and FAISS index exist before retrieval."""
    return ingest_policy_documents(
        vector_store_manager=vector_store_manager,
        embeddings=embeddings,
        force_rebuild=False,
    )
