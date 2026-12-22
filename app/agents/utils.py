"""Shared helper utilities for LangChain/LangGraph agents."""

from typing import Any, Dict, List

from langchain_core.messages import AIMessage


def extract_token_usage(response: Any) -> Dict[str, int]:
    """Extract input, output, and total token counts from a ChatOpenAI AIMessage."""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0

    if isinstance(response, AIMessage):
        usage = getattr(response, "usage_metadata", None) or {}
        if usage:
            input_tokens = int(usage.get("input_tokens", 0) or 0)
            output_tokens = int(usage.get("output_tokens", 0) or 0)
            total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens) or 0)
        else:
            token_usage = (
                (getattr(response, "response_metadata", None) or {}).get("token_usage") or {}
            )
            input_tokens = int(token_usage.get("prompt_tokens", 0) or 0)
            output_tokens = int(token_usage.get("completion_tokens", 0) or 0)
            total_tokens = int(token_usage.get("total_tokens", input_tokens + output_tokens) or 0)

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def merge_token_usage(
    existing: Dict[str, int], addition: Dict[str, int]
) -> Dict[str, int]:
    """Accumulate token usage across multiple LLM calls within a graph execution."""
    return {
        "input_tokens": existing.get("input_tokens", 0) + addition.get("input_tokens", 0),
        "output_tokens": existing.get("output_tokens", 0) + addition.get("output_tokens", 0),
        "total_tokens": existing.get("total_tokens", 0) + addition.get("total_tokens", 0),
    }


def format_chat_history(messages: List[Dict[str, str]], max_turns: int = 8) -> str:
    """Format recent user/assistant turns into readable plain text for context prompts."""
    if not messages:
        return "No prior conversation history."
    recent = messages[-max_turns:]
    lines = []
    for msg in recent:
        role = msg.get("role", "user").capitalize()
        content = (msg.get("content") or "").strip()
        if len(content) > 600:
            content = content[:600] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)
