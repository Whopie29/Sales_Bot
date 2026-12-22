"""
PDF text extraction and cleaning using PyMuPDF (fitz).

Preserves document filename and 1-based page number metadata for every page
so downstream RAG answers can provide accurate citations.
"""

from pathlib import Path
import re
from typing import List

import pymupdf
from langchain_core.documents import Document

from app.core.logging_config import get_logger


logger = get_logger("pdf_loader")


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and line breaks in extracted PDF text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_documents(pdf_paths: List[Path]) -> List[Document]:
    """
    Extract text page-by-page from PDF files using PyMuPDF.

    Each returned LangChain Document carries metadata:
    - `document`: filename (e.g., "Discount_Policy.pdf")
    - `source`: filename
    - `page`: 1-based page number
    """
    documents: List[Document] = []

    for pdf_path in sorted(pdf_paths):
        if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
            continue

        with pymupdf.open(str(pdf_path)) as pdf_doc:
            page_count = len(pdf_doc)
            for page_index in range(page_count):
                page = pdf_doc[page_index]
                raw_text = page.get_text("text")
                cleaned = clean_extracted_text(raw_text)
                if not cleaned:
                    continue
                documents.append(
                    Document(
                        page_content=cleaned,
                        metadata={
                            "document": pdf_path.name,
                            "source": pdf_path.name,
                            "page": page_index + 1,
                        },
                    )
                )
        logger.info("Loaded PDF %s (%d pages)", pdf_path.name, page_count)

    return documents
