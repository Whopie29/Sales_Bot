"""
Embeddings wrapper for the RAG pipeline using CapgeminiEmbedding.

Connects via the official OpenAI Python SDK configured with `OPENAI_BASE_URL`,
`OPENAI_API_KEY`, and `EMBEDDING_MODEL` (default: `amazon.titan-embed-text-v2:0`),
with fallback support for `GENAI_BASE_URL` / `GENAI_API_KEY`.
"""

import os
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from openai import OpenAI

from app.core.config import PROJECT_ROOT, settings


load_dotenv(PROJECT_ROOT / ".env")


class CapgeminiEmbedding(Embeddings):
    """LangChain-compatible embedding client using OpenAI SDK with custom base_url."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        resolved_base_url = (
            (base_url or "").strip()
            or (os.getenv("OPENAI_BASE_URL") or "").strip()
            or (os.getenv("GENAI_BASE_URL") or "").strip()
            or (os.getenv("BASE_URL") or "").strip()
            or settings.effective_base_url
        )
        resolved_api_key = (
            (api_key or "").strip()
            or (os.getenv("OPENAI_API_KEY") or "").strip()
            or (os.getenv("GENAI_API_KEY") or "").strip()
            or settings.effective_api_key
        )
        self.model = (
            (model_name or "").strip()
            or (os.getenv("EMBEDDING_MODEL") or "").strip()
            or settings.effective_embedding_model
        )

        client_kwargs = {"api_key": resolved_api_key}
        if resolved_base_url:
            client_kwargs["base_url"] = resolved_base_url
        self.client = OpenAI(**client_kwargs)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed each document chunk individually (required by Titan v2 proxy)."""
        embeddings: List[List[float]] = []
        for text in texts:
            response = self.client.embeddings.create(
                input=text,
                model=self.model,
            )
            embeddings.append(response.data[0].embedding)
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        response = self.client.embeddings.create(
            input=text,
            model=self.model,
        )
        return response.data[0].embedding


def get_rag_embeddings(model_name: Optional[str] = None) -> CapgeminiEmbedding:
    """Validate API credentials and return a configured CapgeminiEmbedding instance."""
    settings.validate_openai_key()
    return CapgeminiEmbedding(model_name=model_name)
