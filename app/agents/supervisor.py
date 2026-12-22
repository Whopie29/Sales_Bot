"""
LangGraph Supervisor & Multi-Agent Workflow Orchestration.

Routes incoming queries to the minimum required specialized agents:
- Data Analyst (SQLite + Python Calculator)
- Document Researcher (Local FAISS + Policy PDFs)
- Multi-Agent Report (Data Analyst -> Document Researcher -> Report Writer)
- Report Revision (Report Writer reusing persisted checkpoint state)
- Security / Out-of-Scope Gate (Blocks prompt injections & irrelevant queries)
"""

import json
import re
import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from app.agents.data_analyst import DataAnalystAgent
from app.agents.document_researcher import DocumentResearcherAgent
from app.agents.report_writer import ReportWriterAgent
from app.agents.state import AgentState
from app.agents.utils import extract_token_usage, merge_token_usage
from app.core.logging_config import get_logger
from app.core.security import detect_prompt_injection, sanitize_user_input
from app.llm.model_factory import get_llm
from app.llm.prompts import SUPERVISOR_ROUTING_PROMPT
from app.memory.checkpointer import get_sqlite_checkpointer


logger = get_logger("supervisor")

VALID_ROUTES = {
    "data_analyst",
    "document_researcher",
    "multi_agent_report",
    "report_revision",
    "reject_or_clarify",
}


class SalesSupervisorGraph:
    """LangGraph-powered supervisor orchestrating the three sales agents."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        checkpointer: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name
        self.data_analyst = DataAnalystAgent(model_name=model_name)
        self.document_researcher = DocumentResearcherAgent(model_name=model_name)
        self.report_writer = ReportWriterAgent(model_name=model_name)
        self.checkpointer = checkpointer or get_sqlite_checkpointer()
        self.graph = self._build_graph()

    @staticmethod
    def _heuristic_route(state: AgentState) -> Optional[tuple[str, str]]:
        """
        Fast deterministic routing for obvious patterns (security, report revisions,
        explicit /report calls, and clear domain keywords) before invoking LLM router.
        """
        question = state.get("user_question", "")
        lowered = question.lower()

        is_suspicious, reason = detect_prompt_injection(question)
        if is_suspicious:
            return "reject_or_clarify", reason

        if state.get("revision_feedback"):
            return "report_revision", "Explicit report revision feedback provided."

        if state.get("report_draft") and any(
            kw in lowered
            for kw in (
                "add a section",
                "revise the report",
                "update the report",
                "modify the report",
                "add recommendations",
                "previous report",
            )
        ):
            return "report_revision", "Follow-up edit to previously generated report."

        if state.get("is_report_request"):
            return "multi_agent_report", "Explicit report generation request."

        # Mixed data + policy/target comparisons
        mentions_target_or_policy = any(
            kw in lowered
            for kw in ("target", "targets", "quota", "policy", "compliance", "guideline", "discount limit", "threshold")
        )
        mentions_sales_numbers = any(
            kw in lowered
            for kw in ("revenue", "profit", "sales", "actual", "compare", "october", "region", "performance", "report")
        )
        if mentions_target_or_policy and mentions_sales_numbers:
            return (
                "multi_agent_report",
                "Requires both SQLite sales performance and company policy/target documents.",
            )

        if any(kw in lowered for kw in ("generate", "prepare", "create")) and "report" in lowered:
            return "multi_agent_report", "Management report requested."

        return None

    def _supervisor_node(self, state: AgentState) -> Dict[str, Any]:
        """Classify user intent and determine which agents should run."""
        question = sanitize_user_input(state.get("user_question", ""))
        token_usage = dict(state.get("token_usage", {}))
        llm_time = float(state.get("llm_execution_time", 0.0))

        heuristic = self._heuristic_route({**state, "user_question": question})
        if heuristic is not None:
            route, reason = heuristic
            logger.info("Supervisor heuristic route=%s | reason=%s", route, reason)
            reset_turn = (
                {"sql_query": None, "sql_results": [], "document_sources": []}
                if route != "report_revision"
                else {}
            )
            return {
                "user_question": question,
                "route": route,
                "route_reason": reason,
                "agent_used": [],
                "tools_invoked": [],
                "errors": [],
                **reset_turn,
            }

        try:
            llm = get_llm(model_name=self.model_name)
            t0 = time.perf_counter()
            has_draft = bool(state.get("report_draft"))
            resp = llm.invoke(
                [
                    SystemMessage(content=SUPERVISOR_ROUTING_PROMPT),
                    HumanMessage(
                        content=(
                            f"Has existing report draft in conversation: {has_draft}\n"
                            f"User Question: {question}"
                        )
                    ),
                ]
            )
            llm_time += time.perf_counter() - t0
            token_usage = merge_token_usage(token_usage, extract_token_usage(resp))

            raw = (resp.content or "").strip()
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(json_match.group(0) if json_match else raw)
            route = parsed.get("route", "data_analyst")
            reason = parsed.get("reason", "Classified by Supervisor LLM.")
            if route not in VALID_ROUTES:
                route = "data_analyst"
        except Exception as exc:
            logger.warning("Supervisor LLM routing fallback due to: %s", exc)
            route = "data_analyst"
            reason = "Fallback to Data Analyst due to routing error."

        logger.info("Supervisor selected route=%s | reason=%s", route, reason)
        reset_turn = (
            {"sql_query": None, "sql_results": [], "document_sources": []}
            if route != "report_revision"
            else {}
        )
        return {
            "user_question": question,
            "route": route,
            "route_reason": reason,
            "agent_used": [],
            "tools_invoked": [],
            "llm_execution_time": llm_time,
            "token_usage": token_usage,
            "errors": [],
            **reset_turn,
        }

    @staticmethod
    def _reject_or_clarify_node(state: AgentState) -> Dict[str, Any]:
        """Handle prompt-injection attempts and out-of-scope questions safely."""
        question = state.get("user_question", "")
        is_suspicious, _ = detect_prompt_injection(question)
        if is_suspicious:
            msg = (
                "I cannot comply with requests to bypass security controls, execute unsafe "
                "database commands, or reveal internal prompts, configuration, or credentials. "
                "Please ask a sales analytics or company policy question."
            )
        else:
            msg = (
                "I am the AI Sales Insights Assistant focused on BharatCommerce India sales data, "
                "KPIs, regional targets, and official company policies. That request appears outside "
                "my scope—please ask a question about sales performance, products, customers, "
                "company policies, or report generation."
            )
        return {
            "final_answer": msg,
            "agent_used": ["Supervisor"],
            "sql_query": None,
            "sql_results": [],
            "document_sources": [],
        }

    def _data_analyst_node(self, state: AgentState) -> Dict[str, Any]:
        return self.data_analyst.run(state)

    def _document_researcher_node(self, state: AgentState) -> Dict[str, Any]:
        return self.document_researcher.run(state)

    def _report_writer_node(self, state: AgentState) -> Dict[str, Any]:
        return self.report_writer.run(state)

    @staticmethod
    def _route_after_supervisor(state: AgentState) -> str:
        route = state.get("route", "data_analyst")
        if route == "document_researcher":
            return "document_researcher"
        if route == "report_revision":
            return "report_writer"
        if route == "reject_or_clarify":
            return "reject_or_clarify"
        return "data_analyst"

    @staticmethod
    def _route_after_data_analyst(state: AgentState) -> str:
        if state.get("route") == "multi_agent_report":
            return "document_researcher"
        return END

    @staticmethod
    def _route_after_document_researcher(state: AgentState) -> str:
        if state.get("route") == "multi_agent_report":
            return "report_writer"
        return END

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("supervisor", self._supervisor_node)
        workflow.add_node("data_analyst", self._data_analyst_node)
        workflow.add_node("document_researcher", self._document_researcher_node)
        workflow.add_node("report_writer", self._report_writer_node)
        workflow.add_node("reject_or_clarify", self._reject_or_clarify_node)

        workflow.set_entry_point("supervisor")
        workflow.add_conditional_edges(
            "supervisor",
            self._route_after_supervisor,
            {
                "data_analyst": "data_analyst",
                "document_researcher": "document_researcher",
                "report_writer": "report_writer",
                "reject_or_clarify": "reject_or_clarify",
            },
        )
        workflow.add_conditional_edges(
            "data_analyst",
            self._route_after_data_analyst,
            {
                "document_researcher": "document_researcher",
                END: END,
            },
        )
        workflow.add_conditional_edges(
            "document_researcher",
            self._route_after_document_researcher,
            {
                "report_writer": "report_writer",
                END: END,
            },
        )
        workflow.add_edge("report_writer", END)
        workflow.add_edge("reject_or_clarify", END)

        return workflow.compile(checkpointer=self.checkpointer)

    def invoke_query(
        self,
        *,
        question: str,
        conversation_id: str,
        request_id: str,
        is_report_request: bool = False,
        report_type: str = "Custom",
        revision_feedback: Optional[str] = None,
        existing_report_draft: Optional[str] = None,
    ) -> AgentState:
        """Execute the LangGraph workflow using conversation_id as persistent thread_id."""
        initial_state: AgentState = {
            "messages": [{"role": "user", "content": question}],
            "user_question": question,
            "standalone_question": question,
            "conversation_id": conversation_id,
            "request_id": request_id,
            "is_report_request": is_report_request,
            "report_type": report_type,
            "revision_feedback": revision_feedback,
            "query_execution_time": 0.0,
            "llm_execution_time": 0.0,
            "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }
        if existing_report_draft:
            initial_state["report_draft"] = existing_report_draft

        config = {"configurable": {"thread_id": conversation_id}}
        final_state: AgentState = self.graph.invoke(initial_state, config=config)

        # Append assistant turn into checkpointed state messages for future follow-ups
        answer_text = final_state.get("final_answer", "")
        if answer_text:
            self.graph.update_state(
                config,
                {"messages": [{"role": "assistant", "content": answer_text}]},
            )
        return final_state
