"""
Document chunking module using LangChain RecursiveCharacterTextSplitter.

Why chunking is required:
1. Embedding models and LLM context windows perform best on focused, self-contained passages.
2. Splitting long policy PDFs into smaller overlapping chunks (default 800 chars,
   120 char overlap) improves semantic similarity accuracy while preventing rules
   that span chunk boundaries from being cut in half.
"""

from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.logging_config import get_logger


logger = get_logger("text_splitter")


def split_documents(
    documents: List[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    """Split extracted PDF page Documents into overlapping semantic chunks."""
    size = chunk_size or settings.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(
        "Split %d page documents into %d chunks (chunk_size=%d, overlap=%d)",
        len(documents),
        len(chunks),
        size,
        overlap,
    )
    return chunks
