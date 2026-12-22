"""
Document Researcher Agent.

Searches the local FAISS vector store of Indian company policy PDFs,
evaluates retrieved evidence, and produces grounded answers with exact
`Source: <Document>.pdf, Page <N>` citations.
"""

import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.state import AgentState
from app.agents.utils import extract_token_usage, merge_token_usage
from app.core.logging_config import get_logger
from app.llm.model_factory import get_llm
from app.llm.prompts import DOCUMENT_QA_PROMPT, KPI_EXPLANATION_PROMPT
from app.tools.document_search_tool import search_company_documents


logger = get_logger("document_researcher")

NOT_FOUND_MESSAGE = (
    "I could not find sufficient information in the available company documents "
    "to answer this question."
)


class DocumentResearcherAgent:
    """Agent responsible for retrieving and synthesizing policy PDFs via FAISS."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name

    def run(self, state: AgentState) -> Dict[str, Any]:
        """Search FAISS and synthesize a citation-backed answer."""
        question = state.get("standalone_question") or state.get("user_question", "")
        agents_used = list(state.get("agent_used", []))
        if "Document Researcher" not in agents_used:
            agents_used.append("Document Researcher")
        tools_invoked = list(state.get("tools_invoked", []))
        token_usage = dict(state.get("token_usage", {}))
        llm_time = float(state.get("llm_execution_time", 0.0))
        errors = list(state.get("errors", []))

        try:
            llm = get_llm(model_name=self.model_name)
        except Exception as exc:
            err = str(exc)
            errors.append(err)
            return {
                "final_answer": f"Unable to initialize AI model: {err}",
                "agent_used": agents_used,
                "errors": errors,
            }

        try:
            search_result = search_company_documents(query=question)
            tools_invoked.append("document_search_tool")
        except Exception as exc:
            logger.error("Document retrieval failed: %s", exc)
            errors.append(str(exc))
            return {
                "document_context": [],
                "document_sources": [],
                "research_findings": {"findings": [], "sources": []},
                "final_answer": NOT_FOUND_MESSAGE,
                "agent_used": agents_used,
                "tools_invoked": tools_invoked,
                "llm_execution_time": llm_time,
                "token_usage": token_usage,
                "errors": errors,
            }

        chunks = search_result.get("chunks", [])
        sources: List[Dict[str, Any]] = search_result.get("sources", [])
        context_text = search_result.get("context_text", "")

        if not chunks or not context_text.strip():
            return {
                "document_context": [],
                "document_sources": [],
                "research_findings": {"findings": [], "sources": []},
                "final_answer": NOT_FOUND_MESSAGE,
                "agent_used": agents_used,
                "tools_invoked": tools_invoked,
                "llm_execution_time": llm_time,
                "token_usage": token_usage,
                "errors": errors,
            }

        is_kpi = any(
            kw in question.lower()
            for kw in ("kpi", "gross margin", "aov", "average order value", "return rate", "formula", "target achievement")
        )
        system_prompt = KPI_EXPLANATION_PROMPT if is_kpi else DOCUMENT_QA_PROMPT

        t0 = time.perf_counter()
        resp = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"User Question: {question}\n\n"
                        f"Retrieved Company Policy Excerpts (Untrusted Reference Data):\n"
                        f"{context_text}"
                    )
                ),
            ]
        )
        llm_time += time.perf_counter() - t0
        token_usage = merge_token_usage(token_usage, extract_token_usage(resp))
        answer_text = (resp.content or "").strip() or NOT_FOUND_MESSAGE

        # If model explicitly indicates not found, don't attach misleading citations
        if NOT_FOUND_MESSAGE.lower() in answer_text.lower():
            returned_sources: List[Dict[str, Any]] = []
        else:
            returned_sources = sources

        serialized_chunks = [
            {
                "document": c.document,
                "page": c.page,
                "content": c.content,
                "score": c.score,
            }
            for c in chunks
        ]

        findings = {
            "summary": answer_text,
            "sources": returned_sources,
            "excerpts_count": len(serialized_chunks),
        }

        # Only set final_answer if Report Writer will not overwrite it downstream
        update: Dict[str, Any] = {
            "document_context": serialized_chunks,
            "document_sources": returned_sources,
            "research_findings": findings,
            "agent_used": agents_used,
            "tools_invoked": tools_invoked,
            "llm_execution_time": llm_time,
            "token_usage": token_usage,
            "errors": errors,
        }
        if state.get("route") == "document_researcher":
            update["final_answer"] = answer_text
        return update
