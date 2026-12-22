"""
Data Analyst Agent.

Translates natural-language sales questions into safe read-only SQLite queries,
runs deterministic Python financial calculations, optionally looks up KPI rules,
and explains actual database results in INR (₹) using GPT-5.
"""

import json
import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.state import AgentState
from app.agents.utils import extract_token_usage, format_chat_history, merge_token_usage
from app.core.logging_config import get_logger
from app.database.connection import SessionLocal
from app.database.repositories import OrderRepository, ProductRepository, ReturnRepository
from app.llm.model_factory import get_llm
from app.llm.prompts import (
    CONVERSATION_CONTEXT_PROMPT,
    SQL_GENERATION_PROMPT,
    SQL_RESULT_EXPLANATION_PROMPT,
)
from app.tools.calculator_tool import FinancialCalculator, format_inr
from app.tools.document_search_tool import lookup_kpi_definition
from app.tools.sql_tool import SQLQueryResult, execute_safe_sql


logger = get_logger("data_analyst")


class DataAnalystAgent:
    """Agent responsible for structured sales data analysis over SQLite."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name
        self.calculator = FinancialCalculator()

    def _resolve_standalone_question(
        self,
        question: str,
        messages: List[Dict[str, str]],
        llm: Any,
        token_usage: Dict[str, int],
    ) -> tuple[str, float, Dict[str, int]]:
        """Resolve follow-up pronouns ('those', 'that region') using conversation history."""
        # Exclude the just-appended latest user message if present
        prior = messages[:-1] if messages and messages[-1].get("content") == question else messages
        if not prior:
            return question, 0.0, token_usage

        t0 = time.perf_counter()
        history_text = format_chat_history(prior, max_turns=6)
        resp = llm.invoke(
            [
                SystemMessage(content=CONVERSATION_CONTEXT_PROMPT),
                HumanMessage(
                    content=f"Conversation History:\n{history_text}\n\nLatest Question: {question}"
                ),
            ]
        )
        elapsed = time.perf_counter() - t0
        token_usage = merge_token_usage(token_usage, extract_token_usage(resp))
        resolved = (resp.content or "").strip() or question
        return resolved, elapsed, token_usage

    def _generate_sql(
        self,
        question: str,
        llm: Any,
        token_usage: Dict[str, int],
        previous_error: Optional[str] = None,
        previous_sql: Optional[str] = None,
    ) -> tuple[str, float, Dict[str, int]]:
        t0 = time.perf_counter()
        user_prompt = f"User Question: {question}"
        if previous_error and previous_sql:
            user_prompt += (
                f"\n\nYour previous SQL failed with error: {previous_error}\n"
                f"Previous SQL:\n{previous_sql}\n"
                "Please fix the SQL query strictly following the schema and SELECT-only rules."
            )
        resp = llm.invoke(
            [
                SystemMessage(content=SQL_GENERATION_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        elapsed = time.perf_counter() - t0
        token_usage = merge_token_usage(token_usage, extract_token_usage(resp))
        return (resp.content or "").strip(), elapsed, token_usage

    def _compute_python_metrics(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute deterministic financial summary metrics over SQL result rows."""
        if not rows:
            return {}

        metrics: Dict[str, Any] = {"row_count": len(rows)}
        numeric_keys = set()
        for row in rows:
            for k, v in row.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    numeric_keys.add(k)

        for key in sorted(numeric_keys):
            lowered = key.lower()
            if any(term in lowered for term in ("revenue", "profit", "amount", "sales", "refund")):
                total = round(sum(float(r.get(key) or 0) for r in rows), 2)
                metrics[f"sum_{key}"] = total
                metrics[f"sum_{key}_formatted"] = format_inr(total)

        # If both revenue and profit appear in rows, compute exact overall margin %
        rev_key = next((k for k in numeric_keys if "revenue" in k.lower()), None)
        prof_key = next((k for k in numeric_keys if "profit" in k.lower()), None)
        if rev_key and prof_key:
            total_rev = sum(float(r.get(rev_key) or 0) for r in rows)
            total_prof = sum(float(r.get(prof_key) or 0) for r in rows)
            metrics["computed_gross_margin_pct"] = self.calculator.profit_margin(
                total_rev, total_prof
            )
        return metrics

    @staticmethod
    def _gather_report_baseline_data() -> Dict[str, Any]:
        """Collect verified baseline KPIs from repositories for comprehensive reports."""
        with SessionLocal() as session:
            order_repo = OrderRepository(session)
            prod_repo = ProductRepository(session)
            ret_repo = ReturnRepository(session)
            return {
                "overall_summary": order_repo.get_sales_summary(),
                "regional_performance": order_repo.get_regional_performance(),
                "monthly_trend": order_repo.get_monthly_revenue_trend(),
                "top_products": prod_repo.get_top_products_by_revenue(limit=10),
                "returns_by_reason": ret_repo.get_returns_by_reason(),
            }

    def run(self, state: AgentState) -> Dict[str, Any]:
        """Execute Data Analyst workflow on the shared LangGraph state."""
        question = state.get("user_question", "")
        messages = state.get("messages", [])
        is_report = bool(state.get("is_report_request", False))
        agents_used = list(state.get("agent_used", []))
        if "Data Analyst" not in agents_used:
            agents_used.append("Data Analyst")
        tools_invoked = list(state.get("tools_invoked", []))
        token_usage = dict(state.get("token_usage", {}))
        llm_time = float(state.get("llm_execution_time", 0.0))
        query_time = float(state.get("query_execution_time", 0.0))
        errors = list(state.get("errors", []))

        try:
            llm = get_llm(model_name=self.model_name)
        except Exception as exc:
            err_msg = str(exc)
            errors.append(err_msg)
            return {
                "final_answer": f"Unable to initialize AI model: {err_msg}",
                "agent_used": agents_used,
                "errors": errors,
            }

        standalone_q, dt, token_usage = self._resolve_standalone_question(
            question, messages, llm, token_usage
        )
        llm_time += dt

        # 1. Generate and execute SQL safely
        raw_sql, dt, token_usage = self._generate_sql(standalone_q, llm, token_usage)
        llm_time += dt
        tools_invoked.append("sql_tool")

        sql_res: SQLQueryResult = execute_safe_sql(raw_sql)
        query_time += sql_res.execution_time_sec

        # Retry once if SQL syntax/validation failed
        if not sql_res.success:
            retry_sql, dt, token_usage = self._generate_sql(
                standalone_q,
                llm,
                token_usage,
                previous_error=sql_res.error,
                previous_sql=raw_sql,
            )
            llm_time += dt
            sql_res = execute_safe_sql(retry_sql)
            query_time += sql_res.execution_time_sec

        if not sql_res.success:
            errors.append(sql_res.error or "SQL execution failed.")
            err_answer = (
                "I could not retrieve the requested sales data from the database. "
                f"Reason: {sql_res.error}"
            )
            return {
                "standalone_question": standalone_q,
                "sql_query": sql_res.sql_query,
                "sql_results": [],
                "analyst_findings": {"error": sql_res.error},
                "final_answer": err_answer,
                "agent_used": agents_used,
                "tools_invoked": tools_invoked,
                "query_execution_time": query_time,
                "llm_execution_time": llm_time,
                "token_usage": token_usage,
                "errors": errors,
            }

        # 2. Deterministic Python financial calculations
        computed_metrics = self._compute_python_metrics(sql_res.rows)
        if computed_metrics:
            tools_invoked.append("calculator_tool")

        # 3. Optional KPI lookup if question explicitly mentions KPI/margin/target benchmark
        kpi_note = ""
        if any(kw in standalone_q.lower() for kw in ("kpi", "margin", "benchmark", "threshold", "healthy")):
            try:
                kpi_data = lookup_kpi_definition(standalone_q)
                if kpi_data.get("context_text"):
                    kpi_note = f"\n\nOfficial KPI Reference:\n{kpi_data['context_text']}"
                    tools_invoked.append("kpi_lookup_tool")
            except Exception as exc:
                logger.warning("KPI lookup skipped: %s", exc)

        # 4. Baseline repository snapshot when generating multi-section reports
        baseline_data: Dict[str, Any] = {}
        if is_report:
            baseline_data = self._gather_report_baseline_data()

        # 5. Explain actual results using GPT-5
        t0 = time.perf_counter()
        explain_prompt = (
            f"User Question: {standalone_q}\n\n"
            f"Executed SQL Query:\n{sql_res.sql_query}\n\n"
            f"Query Results ({sql_res.row_count} rows):\n"
            f"{json.dumps(sql_res.rows[:40], ensure_ascii=False, indent=2)}\n\n"
            f"Verified Python Calculations:\n"
            f"{json.dumps(computed_metrics, ensure_ascii=False, indent=2)}"
            f"{kpi_note}"
        )
        explanation_resp = llm.invoke(
            [
                SystemMessage(content=SQL_RESULT_EXPLANATION_PROMPT),
                HumanMessage(content=explain_prompt),
            ]
        )
        llm_time += time.perf_counter() - t0
        token_usage = merge_token_usage(token_usage, extract_token_usage(explanation_resp))
        explanation_text = (explanation_resp.content or "").strip()

        findings: Dict[str, Any] = {
            "question": standalone_q,
            "sql_query": sql_res.sql_query,
            "row_count": sql_res.row_count,
            "rows": sql_res.rows,
            "metrics": computed_metrics,
            "summary": explanation_text,
        }
        if baseline_data:
            findings["baseline_report_data"] = baseline_data

        return {
            "standalone_question": standalone_q,
            "sales_data": {
                "rows": sql_res.rows,
                "metrics": computed_metrics,
                **({"baseline": baseline_data} if baseline_data else {}),
            },
            "sql_query": sql_res.sql_query,
            "sql_results": sql_res.rows,
            "analyst_findings": findings,
            "final_answer": explanation_text,
            "agent_used": agents_used,
            "tools_invoked": tools_invoked,
            "query_execution_time": query_time,
            "llm_execution_time": llm_time,
            "token_usage": token_usage,
            "errors": errors,
        }
