"""
Report Writer Agent and Report Exporter (Markdown + ReportLab PDF).

Synthesizes Data Analyst findings, Document Researcher findings, and conversation
context into executive, management-ready Indian sales reports with INR formatting.
Supports human-in-the-loop revision cycles.
"""

import json
from pathlib import Path
import re
import time
from typing import Any, Dict, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from app.agents.state import AgentState
from app.agents.utils import extract_token_usage, merge_token_usage
from app.core.config import settings
from app.core.logging_config import get_logger
from app.llm.model_factory import get_llm
from app.llm.prompts import REPORT_WRITER_PROMPT
from app.rag.policy_generator import _register_font


logger = get_logger("report_writer")


class ReportWriterAgent:
    """Agent responsible for generating and revising executive sales reports."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name

    def run(self, state: AgentState) -> Dict[str, Any]:
        """Generate a new report draft or revise an existing report using human feedback."""
        question = state.get("standalone_question") or state.get("user_question", "")
        analyst_findings = state.get("analyst_findings") or {}
        research_findings = state.get("research_findings") or {}
        sources = state.get("document_sources") or []
        previous_draft = state.get("report_draft") or ""
        revision_feedback = state.get("revision_feedback") or ""
        route = state.get("route", "multi_agent_report")

        agents_used = list(state.get("agent_used", []))
        if "Report Writer" not in agents_used:
            agents_used.append("Report Writer")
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

        is_revision = route == "report_revision" or bool(revision_feedback)
        if is_revision and previous_draft:
            instruction = revision_feedback or question
            user_prompt = (
                f"REVISION REQUEST: {instruction}\n\n"
                f"Existing Report Draft to Update (preserve verified numbers and structure unless modifying them):\n"
                f"{previous_draft}\n\n"
                f"Previously Verified Data Analyst Findings:\n"
                f"{json.dumps(analyst_findings, ensure_ascii=False, indent=2)[:8000]}\n\n"
                f"Previously Verified Document Researcher Findings:\n"
                f"{json.dumps(research_findings, ensure_ascii=False, indent=2)[:4000]}\n\n"
                f"Sources:\n{json.dumps(sources, ensure_ascii=False)}"
            )
        else:
            user_prompt = (
                f"User Request: {question}\n\n"
                f"Data Analyst Verified Findings (SQLite):\n"
                f"{json.dumps(analyst_findings, ensure_ascii=False, indent=2)[:9000]}\n\n"
                f"Document Researcher Verified Findings (FAISS PDFs):\n"
                f"{json.dumps(research_findings, ensure_ascii=False, indent=2)[:5000]}\n\n"
                f"Cited Sources:\n{json.dumps(sources, ensure_ascii=False)}"
            )

        t0 = time.perf_counter()
        resp = llm.invoke(
            [
                SystemMessage(content=REPORT_WRITER_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        llm_time += time.perf_counter() - t0
        token_usage = merge_token_usage(token_usage, extract_token_usage(resp))
        report_markdown = (resp.content or "").strip()

        return {
            "report_draft": report_markdown,
            "final_answer": report_markdown,
            "agent_used": agents_used,
            "llm_execution_time": llm_time,
            "token_usage": token_usage,
            "errors": errors,
        }


def _markdown_line_to_html(line: str) -> str:
    """Convert basic inline Markdown bold/code into safe ReportLab Paragraph markup."""
    escaped = (
        line.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", escaped)
    return escaped


def export_report_files(
    report_id: str,
    title: str,
    markdown_content: str,
    status_label: str = "DRAFT",
) -> Tuple[Path, Path]:
    """
    Save the report as both a Markdown (`.md`) file and a clean PDF (`.pdf`) via ReportLab.
    """
    settings.ensure_directories()
    md_path = settings.reports_dir / f"{report_id}.md"
    pdf_path = settings.reports_dir / f"{report_id}.pdf"

    md_path.write_text(markdown_content, encoding="utf-8")

    font_name = _register_font()
    use_rupee = font_name == "ArialUnicode"

    def fmt(text: str) -> str:
        return text if use_rupee else text.replace("₹", "INR ")

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RepTitle",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=17,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "RepMeta",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "RepH2",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=13,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=10,
        spaceAfter=4,
    )
    h3_style = ParagraphStyle(
        "RepH3",
        parent=styles["Heading3"],
        fontName=font_name,
        fontSize=11,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=6,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "RepBody",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )

    story = [
        Paragraph(fmt(_markdown_line_to_html(title)), title_style),
        Paragraph(
            fmt(f"Report ID: {report_id} | Status: {status_label.upper()} | BharatCommerce India Analytics"),
            meta_style,
        ),
    ]

    for raw_line in markdown_content.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 5))
            continue
        if line.startswith("# "):
            story.append(Paragraph(fmt(_markdown_line_to_html(line[2:])), h2_style))
        elif line.startswith("## "):
            story.append(Paragraph(fmt(_markdown_line_to_html(line[3:])), h2_style))
        elif line.startswith("### "):
            story.append(Paragraph(fmt(_markdown_line_to_html(line[4:])), h3_style))
        elif line.startswith(("- ", "* ")):
            bullet = "• " + _markdown_line_to_html(line[2:])
            story.append(Paragraph(fmt(bullet), body_style))
        elif line.startswith("|") and set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        else:
            story.append(Paragraph(fmt(_markdown_line_to_html(line)), body_style))

    doc.build(story)
    logger.info("Exported report files: %s, %s", md_path.name, pdf_path.name)
    return md_path, pdf_path
