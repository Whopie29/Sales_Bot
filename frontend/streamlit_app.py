"""
AI Sales Insights Assistant — Streamlit Presentation Layer.

Communicates strictly with the FastAPI backend over HTTP (`requests`).
Never directly accesses internal LangGraph agents, SQLite, or OpenAI secrets.
Designed with a crisp white/slate canvas, vibrant royal-blue accents, and
high-contrast text/background pairings for maximum readability.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
import pandas as pd
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
BACKEND_API_KEY = os.getenv("BACKEND_API_KEY", "sales-insights-local-key")


st.set_page_config(
    page_title="AI Sales Insights Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_vibrant_theme_css() -> None:
    """Apply crisp high-contrast vibrant blue business theme CSS."""
    st.markdown(
        """
        <style>
        /* Main canvas & typography */
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #EFF6FF 0%, #FFFFFF 100%);
            border-right: 1px solid #BFDBFE;
        }
        [data-testid="stSidebar"] * {
            color: #0F172A;
        }

        /* Hero banner */
        .hero-banner {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 60%, #0EA5E9 100%);
            color: #FFFFFF !important;
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 20px rgba(37, 99, 235, 0.22);
        }
        .hero-banner h1, .hero-banner p {
            color: #FFFFFF !important;
            margin: 0;
        }
        .hero-banner p {
            opacity: 0.94;
            margin-top: 0.35rem;
            font-size: 0.96rem;
        }

        /* Vibrant KPI cards with guaranteed contrast */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-top: 4px solid #2563EB;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.75rem;
        }
        .kpi-card.emerald { border-top-color: #059669; }
        .kpi-card.indigo  { border-top-color: #4F46E5; }
        .kpi-card.cyan    { border-top-color: #0284C7; }
        .kpi-card.amber   { border-top-color: #D97706; }

        .kpi-label {
            color: #475569 !important;
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            color: #0F172A !important;
            font-size: 1.55rem;
            font-weight: 800;
            margin-top: 0.25rem;
        }
        .kpi-sub {
            color: #1D4ED8 !important;
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 0.2rem;
        }

        /* Status pills */
        .status-pill {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .pill-ok {
            background-color: #D1FAE5;
            color: #065F46 !important;
            border: 1px solid #6EE7B7;
        }
        .pill-warn {
            background-color: #FEF3C7;
            color: #92400E !important;
            border: 1px solid #FCD34D;
        }
        .pill-err {
            background-color: #FEE2E2;
            color: #991B1B !important;
            border: 1px solid #FCA5A5;
        }
        .pill-blue {
            background-color: #DBEAFE;
            color: #1E40AF !important;
            border: 1px solid #93C5FD;
        }

        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            border-radius: 9px;
            font-weight: 600;
            border: 1px solid #2563EB;
            transition: all 0.15s ease;
        }
        .stButton > button[kind="primary"] {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8 !important;
            color: #FFFFFF !important;
        }
        .stButton > button:not([kind="primary"]), .stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #1E3A8A !important;
            border: 1px solid #93C5FD !important;
        }
        .stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover {
            background-color: #EFF6FF !important;
            border-color: #2563EB !important;
        }

        /* Chat messages & expanders */
        [data-testid="stChatMessage"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
            color: #0F172A;
        }
        [data-testid="stExpander"] {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
        }
        [data-testid="stExpander"] summary, [data-testid="stExpander"] p {
            color: #0F172A !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_inr(amount: float) -> str:
    """Format INR cleanly in Indian numbering system."""
    val = float(amount)
    neg = val < 0
    val = abs(val)
    s = f"{val:.2f}"
    int_p, _, frac_p = s.partition(".")
    if len(int_p) > 3:
        last3 = int_p[-3:]
        rest = int_p[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.insert(0, rest)
        int_p = ",".join(parts) + "," + last3
    return f"{'-' if neg else ''}₹{int_p}.{frac_p}"


def format_inr_compact(amount: float) -> str:
    val = abs(float(amount))
    sign = "-" if amount < 0 else ""
    if val >= 1_00_00_000:
        return f"{sign}₹{val / 1_00_00_000:.2f} Cr"
    if val >= 1_00_000:
        return f"{sign}₹{val / 1_00_000:.2f} L"
    return format_inr(amount)


def api_headers() -> Dict[str, str]:
    return {"X-API-Key": BACKEND_API_KEY, "Content-Type": "application/json"}


def api_get(path: str, timeout: int = 30) -> requests.Response:
    return requests.get(f"{BACKEND_URL}{path}", headers=api_headers(), timeout=timeout)


def api_post(path: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 120) -> requests.Response:
    return requests.post(
        f"{BACKEND_URL}{path}",
        headers=api_headers(),
        json=payload or {},
        timeout=timeout,
    )


def api_delete(path: str, timeout: int = 30) -> requests.Response:
    return requests.delete(f"{BACKEND_URL}{path}", headers=api_headers(), timeout=timeout)


def check_backend_health() -> Dict[str, Any]:
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=2)
        if resp.status_code == 200:
            return {"online": True, **resp.json()}
    except Exception:
        pass
    return {"online": False, "openai_configured": False}


def init_session_state() -> None:
    defaults = {
        "page": "Chat Assistant",
        "conversation_id": None,
        "messages": [],
        "active_report": None,
        "pending_prompt": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def load_conversation(conversation_id: str) -> None:
    """Fetch conversation messages and latest report from FastAPI."""
    try:
        resp = api_get(f"/conversations/{conversation_id}")
        if resp.status_code == 200:
            data = resp.json()
            st.session_state.conversation_id = data["conversation_id"]
            st.session_state.messages = data.get("messages", [])
            reports = data.get("reports", [])
            if reports:
                latest = reports[0]
                st.session_state.active_report = {
                    "report_id": latest["report_id"],
                    "conversation_id": data["conversation_id"],
                    "title": latest["title"],
                    "report_content": latest["report_content"],
                    "report_status": latest["report_status"],
                    "sources": [],
                }
            else:
                st.session_state.active_report = None
    except Exception as exc:
        st.error(f"Could not load conversation: {exc}")


def render_sidebar(health: Dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown("## 📊 AI Sales Insights")

        if health["online"]:
            st.markdown('<span class="status-pill pill-ok">● API Connected</span>', unsafe_allow_html=True)
            if health.get("openai_configured"):
                st.markdown('<span class="status-pill pill-blue" style="margin-top:6px;">● GPT-5 Ready</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="status-pill pill-warn" style="margin-top:6px;">● OpenAI Key Needed</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-pill pill-err">● API Offline</span>', unsafe_allow_html=True)

        st.divider()

        nav_options = [
            "💬 Chat Assistant",
            "📊 Sales Dashboard",
            "📄 Generate Report",
            "⚙️ Settings",
        ]
        if st.session_state.get("_nav_target") in nav_options:
            st.session_state.nav_radio = st.session_state.pop("_nav_target")
        elif "nav_radio" not in st.session_state:
            st.session_state.nav_radio = next(
                (opt for opt in nav_options if st.session_state.page in opt),
                "💬 Chat Assistant",
            )
        selected = st.radio("Navigation", nav_options, key="nav_radio")
        st.session_state.page = selected.split(" ", 1)[1]

        st.divider()

        if st.button("➕ New Chat", type="primary", width="stretch"):
            try:
                resp = api_post("/conversations", {"title": "New Conversation"})
                if resp.status_code in (200, 201):
                    conv = resp.json()
                    st.session_state.conversation_id = conv["conversation_id"]
                    st.session_state.messages = []
                    st.session_state.active_report = None
                    st.session_state.page = "Chat Assistant"
                    st.session_state["_nav_target"] = "💬 Chat Assistant"
                    st.rerun()
            except Exception as exc:
                st.error(f"Unable to create new chat: {exc}")

        st.markdown("### 🕘 Previous Conversations")
        if health["online"]:
            try:
                conv_resp = api_get("/conversations")
                if conv_resp.status_code == 200:
                    conversations = conv_resp.json()
                    if not conversations:
                        st.caption("No saved conversations yet.")
                    for conv in conversations[:15]:
                        cid = conv["conversation_id"]
                        is_active = cid == st.session_state.conversation_id
                        col1, col2 = st.columns([4, 1])
                        label = f"{'▶ ' if is_active else ''}{conv['title'][:26]}"
                        with col1:
                            if st.button(label, key=f"sel_{cid}", width="stretch"):
                                load_conversation(cid)
                                st.session_state.page = "Chat Assistant"
                                st.session_state["_nav_target"] = "💬 Chat Assistant"
                                st.rerun()
                        with col2:
                            if st.button("🗑️", key=f"del_{cid}", help="Delete conversation"):
                                api_delete(f"/conversations/{cid}")
                                if is_active:
                                    st.session_state.conversation_id = None
                                    st.session_state.messages = []
                                    st.session_state.active_report = None
                                st.rerun()
            except Exception:
                st.caption("Unable to load history.")


def render_report_review_controls(report: Dict[str, Any], key_prefix: str = "rep") -> None:
    """Render report approval status, human review controls, and PDF/Markdown downloads."""
    rid = report["report_id"]
    status = report.get("report_status", "draft")
    pill_cls = "pill-ok" if status == "approved" else "pill-warn"
    st.markdown(
        f'<span class="status-pill {pill_cls}">Report Status: {status.upper()}</span>',
        unsafe_allow_html=True,
    )

    col_app, col_md, col_pdf = st.columns([1.2, 1, 1])
    with col_app:
        if status != "approved":
            if st.button("✅ Approve Report", key=f"{key_prefix}_approve_{rid}", type="primary", width="stretch"):
                with st.spinner("Approving report and stamping PDF..."):
                    resp = api_post(f"/report/{rid}/approve")
                    if resp.status_code == 200:
                        st.session_state.active_report = resp.json()
                        st.success("Report approved and ready for official distribution.")
                        st.rerun()
                    else:
                        st.error("Failed to approve report.")
        else:
            st.success("Approved ✓")

    with col_md:
        try:
            md_res = api_get(f"/report/{rid}/download?format=markdown")
            if md_res.status_code == 200:
                st.download_button(
                    "⬇️ Markdown",
                    data=md_res.content,
                    file_name=f"{rid}.md",
                    mime="text/markdown",
                    key=f"{key_prefix}_dl_md_{rid}",
                    width="stretch",
                )
        except Exception:
            pass

    with col_pdf:
        try:
            pdf_res = api_get(f"/report/{rid}/download?format=pdf")
            if pdf_res.status_code == 200:
                st.download_button(
                    "⬇️ Download PDF",
                    data=pdf_res.content,
                    file_name=f"{rid}.pdf",
                    mime="application/pdf",
                    key=f"{key_prefix}_dl_pdf_{rid}",
                    width="stretch",
                )
        except Exception:
            pass

    with st.expander("✏️ Request Changes / Revise Report", expanded=False):
        feedback = st.text_input(
            "Revision instructions",
            placeholder="e.g., Add a section highlighting the three most important regional observations.",
            key=f"{key_prefix}_fb_{rid}",
        )
        if st.button("🔄 Regenerate Report", key=f"{key_prefix}_regen_{rid}"):
            if not feedback.strip():
                st.warning("Please enter revision instructions first.")
            else:
                with st.spinner("Report Writer is revising the report..."):
                    rev_resp = api_post(f"/report/{rid}/revise", {"feedback": feedback.strip()})
                    if rev_resp.status_code == 200:
                        st.session_state.active_report = rev_resp.json()
                        if st.session_state.conversation_id == rev_resp.json().get("conversation_id"):
                            load_conversation(st.session_state.conversation_id)
                        st.success("Report revised! Please review the updated draft.")
                        st.rerun()
                    else:
                        st.error("Could not revise report.")


def render_chat_assistant(health: Dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🇮🇳 AI Sales Insights Assistant</h1>
            <p>Ask natural-language questions about Indian sales data, KPIs, company policies, or generate management-ready reports.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not health["online"]:
        st.error("Backend API is offline. Start it with `python run_backend.py` and refresh.")
        return

    # Quick demo prompt buttons
    st.markdown("**Quick Questions:**")
    q_cols = st.columns(4)
    quick_prompts = [
        "What are the top 5 products by revenue in the North region?",
        "What does gross margin mean according to company policy?",
        "Compare North region revenue against its target.",
        "Generate the October 2026 sales performance report.",
    ]
    for idx, qp in enumerate(quick_prompts):
        with q_cols[idx]:
            if st.button(qp[:44] + ("..." if len(qp) > 44 else ""), key=f"qp_{idx}", width="stretch"):
                st.session_state.pending_prompt = qp

    # Render message history
    for msg_idx, msg in enumerate(st.session_state.messages):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        meta = msg.get("metadata") or {}

        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant" and meta:
                agents = meta.get("agent_used") or []
                sql_q = meta.get("sql_query")
                sources = meta.get("sources") or []
                metrics = meta.get("metrics") or {}
                elapsed = meta.get("execution_time")

                if agents or elapsed:
                    agent_str = " → ".join(agents) if agents else "Assistant"
                    time_str = f" | ⏱️ {elapsed:.2f}s" if isinstance(elapsed, (int, float)) else ""
                    st.caption(f"Agents: {agent_str}{time_str}")

                if sql_q:
                    with st.expander("🔍 SQL Query Transparency"):
                        st.code(sql_q, language="sql")
                        if msg.get("sql_results"):
                            st.dataframe(pd.DataFrame(msg["sql_results"]), width="stretch")

                if sources:
                    with st.expander(f"📚 Document Citations ({len(sources)})"):
                        for src in sources:
                            st.markdown(
                                f"- **Source:** `{src.get('document')}`, **Page {src.get('page')}**"
                            )
                            if src.get("snippet"):
                                st.caption(src["snippet"])

                if metrics:
                    with st.expander("📈 Execution & Financial Metrics"):
                        st.json(metrics)

                if meta.get("report_id") and st.session_state.active_report:
                    if st.session_state.active_report.get("report_id") == meta.get("report_id"):
                        render_report_review_controls(
                            st.session_state.active_report,
                            key_prefix=f"chat_{msg_idx}",
                        )

    user_input = st.chat_input("Ask about Indian sales performance, KPIs, policies, or report revisions...")
    prompt_to_send = st.session_state.pending_prompt or user_input
    st.session_state.pending_prompt = None

    if prompt_to_send:
        st.session_state.messages.append({"role": "user", "content": prompt_to_send, "metadata": {}})
        with st.chat_message("user"):
            st.markdown(prompt_to_send)

        with st.chat_message("assistant"):
            with st.spinner("Supervisor is routing across specialized agents..."):
                try:
                    resp = api_post(
                        "/ask",
                        {
                            "question": prompt_to_send,
                            "conversation_id": st.session_state.conversation_id,
                        },
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state.conversation_id = data["conversation_id"]
                        assistant_meta = {
                            "agent_used": data.get("agent_used", []),
                            "sql_query": data.get("sql_query"),
                            "sources": data.get("sources", []),
                            "metrics": data.get("metrics", {}),
                            "execution_time": data.get("execution_time", 0.0),
                            "report_id": data.get("report_id"),
                            "report_status": data.get("report_status"),
                        }
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": data["answer"],
                                "metadata": assistant_meta,
                                "sql_results": data.get("sql_results"),
                            }
                        )
                        if data.get("report_id"):
                            st.session_state.active_report = {
                                "report_id": data["report_id"],
                                "conversation_id": data["conversation_id"],
                                "title": f"Sales Report — {prompt_to_send[:60]}",
                                "report_content": data["answer"],
                                "report_status": data.get("report_status", "draft"),
                            }
                        st.rerun()
                    else:
                        st.error(f"Backend returned status {resp.status_code}: {resp.text}")
                except Exception as exc:
                    st.error(f"Failed to contact backend: {exc}")


def render_sales_dashboard(health: Dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>📊 Pan-India Sales Executive Dashboard</h1>
            <p>Live metrics aggregated directly from the SQLite sales database (All values in INR ₹).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not health["online"]:
        st.error("Backend API is offline. Start it with `python run_backend.py`.")
        return

    with st.spinner("Loading live sales metrics from SQLite..."):
        resp = api_get("/sales/summary")
        if resp.status_code != 200:
            st.error("Could not load sales summary from backend.")
            return
        data = resp.json()

    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "", "Total Revenue", format_inr_compact(data["total_revenue"]), format_inr(data["total_revenue"])),
        (c2, "emerald", "Total Gross Profit", format_inr_compact(data["total_profit"]), f"Margin: {data['gross_margin_pct']}%"),
        (c3, "indigo", "Active Orders", f"{data['total_orders']:,}", f"Customers: {data['total_customers']:,}"),
        (c4, "cyan", "Avg Order Value", format_inr(data["average_order_value"]), "Benchmark >= ₹30,000"),
        (c5, "amber", "Return Rate", f"{data['return_rate']}%", "Target <= 5.0%"),
    ]
    for col, cls, lbl, val, sub in cards:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card {cls}">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("🗺️ Revenue by Indian Region (INR)")
        reg_df = pd.DataFrame(data["regional_performance"])
        if not reg_df.empty:
            st.bar_chart(
                reg_df.set_index("region_name")[["revenue", "profit"]],
                color=["#2563EB", "#10B981"],
            )
            display_reg = reg_df.copy()
            display_reg["revenue"] = display_reg["revenue"].apply(format_inr_compact)
            display_reg["profit"] = display_reg["profit"].apply(format_inr_compact)
            st.dataframe(display_reg, width="stretch", hide_index=True)

    with col_right:
        st.subheader("📈 Monthly Revenue Trend (INR)")
        trend_df = pd.DataFrame(data["monthly_trend"])
        if not trend_df.empty:
            st.line_chart(
                trend_df.set_index("month")[["revenue", "profit"]],
                color=["#1D4ED8", "#0EA5E9"],
            )
            st.caption("Festive Diwali peaks visible in Oct/Nov and FY-end corporate surge in March.")

    st.subheader("🏆 Top 5 Products by Revenue")
    prod_df = pd.DataFrame(data["top_products"])
    if not prod_df.empty:
        prod_display = prod_df.copy()
        prod_display["revenue"] = prod_display["revenue"].apply(format_inr)
        prod_display["profit"] = prod_display["profit"].apply(format_inr)
        st.dataframe(prod_display, width="stretch", hide_index=True)


def render_report_generator(health: Dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>📄 Executive Sales Report Generator</h1>
            <p>Orchestrate Data Analyst + Document Researcher + Report Writer with Human-in-the-Loop approval and PDF/Markdown export.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not health["online"]:
        st.error("Backend API is offline.")
        return

    templates = {
        "Monthly Sales Report": "Generate the monthly sales performance report for October 2026.",
        "Quarterly Sales Report": "Generate the Q3 2026 (July-September) sales performance report comparing actuals with regional targets.",
        "Regional Sales Report": "Generate a comprehensive regional sales comparison report across North, South, East, West, and Central India.",
        "Product Performance Report": "Generate a product performance and return-rate compliance report across all categories.",
        "Custom Sales Report": "",
    }

    col1, col2 = st.columns([1, 2])
    with col1:
        report_type = st.selectbox("Report Type", list(templates.keys()))
    with col2:
        default_prompt = templates[report_type]
        custom_prompt = st.text_input(
            "Report Request",
            value=default_prompt,
            placeholder="Describe the report you want to generate...",
        )

    if st.button("🚀 Generate Report Draft", type="primary"):
        if not custom_prompt.strip():
            st.warning("Please enter a report prompt.")
        else:
            with st.spinner("Running multi-agent LangGraph pipeline (Data Analyst → Document Researcher → Report Writer)..."):
                resp = api_post(
                    "/report",
                    {
                        "question": custom_prompt.strip(),
                        "conversation_id": st.session_state.conversation_id,
                        "report_type": report_type.replace(" Report", ""),
                    },
                )
                if resp.status_code == 200:
                    rep = resp.json()
                    st.session_state.conversation_id = rep["conversation_id"]
                    st.session_state.active_report = rep
                    load_conversation(rep["conversation_id"])
                    st.success("Report draft generated! Review and approve below.")
                    st.rerun()
                else:
                    st.error(f"Report generation failed: {resp.text}")

    active = st.session_state.active_report
    if active:
        st.divider()
        st.subheader(active.get("title", "Generated Sales Report"))
        render_report_review_controls(active, key_prefix="rep_tab")
        st.markdown("---")
        st.markdown(active.get("report_content", ""))


def render_settings(health: Dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>⚙️ Application Settings & Status</h1>
            <p>Runtime health and security posture (secrets remain strictly on the backend).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"- **Backend API URL:** `{BACKEND_URL}`")
    st.markdown(f"- **Swagger Documentation:** `{BACKEND_URL}/docs`")
    st.markdown(f"- **Backend Online:** `{health['online']}`")
    st.markdown(f"- **OpenAI API Key Configured (Backend):** `{health.get('openai_configured', False)}`")



def main() -> None:
    inject_vibrant_theme_css()
    init_session_state()
    health = check_backend_health()
    render_sidebar(health)

    page = st.session_state.page
    if page == "Sales Dashboard":
        render_sales_dashboard(health)
    elif page == "Generate Report":
        render_report_generator(health)
    elif page == "Settings":
        render_settings(health)
    else:
        render_chat_assistant(health)


if __name__ == "__main__":
    main()
