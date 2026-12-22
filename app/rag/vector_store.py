"""
Local FAISS CPU vector store management.

Supports creating, saving, loading, rebuilding, and incrementally adding
document chunks to a persisted local FAISS index without redundant re-embedding.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import settings
from app.core.logging_config import get_logger
from app.rag.embeddings import get_rag_embeddings


logger = get_logger("vector_store")

MANIFEST_FILENAME = "manifest.json"


class LocalFAISSVectorStore:
    """Manages local FAISS index lifecycle and document hash manifest."""

    def __init__(self, index_dir: Optional[Path] = None) -> None:
        self.index_dir = index_dir or settings.faiss_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.index_dir / MANIFEST_FILENAME

    def index_exists(self) -> bool:
        """Check whether persisted FAISS index files exist locally."""
        return (self.index_dir / "index.faiss").exists() and (
            self.index_dir / "index.pkl"
        ).exists()

    def load_manifest(self) -> Dict[str, str]:
        """Load mapping of PDF filename -> SHA-256 hash."""
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_manifest(self, manifest: Dict[str, str]) -> None:
        """Persist document hash manifest to disk."""
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @staticmethod
    def compute_file_hash(file_path: Path) -> str:
        """Compute SHA-256 checksum of a file to detect changes."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def create_index(
        self,
        chunks: List[Document],
        embeddings: Optional[Embeddings] = None,
    ) -> FAISS:
        """Build a new FAISS index from chunked Documents."""
        if not chunks:
            raise ValueError("Cannot create FAISS index from empty chunk list.")
        embed_model = embeddings or get_rag_embeddings()
        store = FAISS.from_documents(chunks, embed_model)
        self.save_index(store)
        logger.info("Created and saved FAISS index with %d chunks.", len(chunks))
        return store

    def save_index(self, vector_store: FAISS) -> None:
        """Persist FAISS index locally."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(self.index_dir))

    def load_existing_index(
        self, embeddings: Optional[Embeddings] = None
    ) -> Optional[FAISS]:
        """Load persisted FAISS index if it exists locally."""
        if not self.index_exists():
            return None
        embed_model = embeddings or get_rag_embeddings()
        return FAISS.load_local(
            str(self.index_dir),
            embed_model,
            allow_dangerous_deserialization=True,
        )

    def rebuild_index(
        self,
        chunks: List[Document],
        embeddings: Optional[Embeddings] = None,
    ) -> FAISS:
        """Clear and rebuild the FAISS index from scratch."""
        for fname in ("index.faiss", "index.pkl", MANIFEST_FILENAME):
            target = self.index_dir / fname
            if target.exists():
                target.unlink()
        return self.create_index(chunks, embeddings=embeddings)

    def add_documents(
        self,
        chunks: List[Document],
        embeddings: Optional[Embeddings] = None,
    ) -> FAISS:
        """Add new document chunks into an existing FAISS index (or create if absent)."""
        if not chunks:
            existing = self.load_existing_index(embeddings=embeddings)
            if existing is None:
                raise ValueError("No existing FAISS index and no chunks supplied.")
            return existing

        embed_model = embeddings or get_rag_embeddings()
        existing = self.load_existing_index(embeddings=embed_model)
        if existing is None:
            return self.create_index(chunks, embeddings=embed_model)

        existing.add_documents(chunks)
        self.save_index(existing)
        logger.info("Added %d new chunks to existing FAISS index.", len(chunks))
        return existing
