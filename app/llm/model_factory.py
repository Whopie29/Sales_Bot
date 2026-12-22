"""
Centralized LLM and Embedding factory using LangChain OpenAI integrations.

All agents and RAG components obtain their ChatOpenAI and OpenAIEmbeddings
instances from this module so configuration remains consistent and secure.
"""

from typing import Dict, Optional, Tuple

from langchain_openai import ChatOpenAI

from app.core.config import settings
from app.core.logging_config import get_logger
from app.rag.embeddings import CapgeminiEmbedding, get_rag_embeddings


logger = get_logger("model_factory")

# Approximate public pricing (USD per 1M input/output tokens) for evaluation cost tracking
MODEL_PRICING_USD_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-5": (1.25, 10.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}


def get_llm(
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout: int = 60,
    max_retries: int = 2,
) -> ChatOpenAI:
    """
    Create a configured ChatOpenAI instance.

    Validates that OPENAI_API_KEY exists before constructing the client,
    and forwards OPENAI_BASE_URL when configured.
    """
    settings.validate_openai_key()
    target_model = (model_name or settings.OPENAI_MODEL).strip()

    kwargs: dict = {
        "model": target_model,
        "api_key": settings.effective_api_key,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    if settings.effective_base_url:
        kwargs["base_url"] = settings.effective_base_url

    # GPT-5 reasoning models only accept default temperature unless omitted;
    # non-GPT-5 models can safely accept explicit deterministic temperature=0.0.
    if temperature is not None and not target_model.startswith("gpt-5"):
        kwargs["temperature"] = temperature
    elif temperature is None and not target_model.startswith("gpt-5"):
        kwargs["temperature"] = 0.0

    logger.debug("Initialized ChatOpenAI with model=%s", target_model)
    return ChatOpenAI(**kwargs)


def get_embeddings(model_name: Optional[str] = None) -> CapgeminiEmbedding:
    """
    Create a configured CapgeminiEmbedding instance.

    Uses amazon.titan-embed-text-v2:0 by default from settings.effective_embedding_model.
    """
    target_model = (model_name or settings.effective_embedding_model).strip()
    logger.debug(
        "Initialized CapgeminiEmbedding with model=%s base_url=%s",
        target_model,
        settings.effective_base_url or "default",
    )
    return get_rag_embeddings(model_name=target_model)


def estimate_token_cost_usd(
    model_name: str, input_tokens: int, output_tokens: int
) -> float:
    """Estimate API cost in USD from token counts for benchmarking."""
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(model_name, (2.0, 8.0))
    cost = (input_tokens / 1_000_000.0) * in_price + (
        output_tokens / 1_000_000.0
    ) * out_price
    return round(cost, 6)
