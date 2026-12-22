# AI-Powered Sales Insights Assistant

Enterprise-style multi-agent RAG analytics platform for Pan-India sales data (**BharatCommerce India**), powered by **FastAPI**, **LangGraph**, **LangChain**, **OpenAI GPT-5**, **SQLite**, **local FAISS (CPU)**, and **Streamlit**.

## Architecture

- **FastAPI Backend (`app/api/`)**: Exposes authenticated REST endpoints (`X-API-Key`), Swagger UI (`/docs`), CORS restriction to local Streamlit origins, and automatic startup initialization for SQLite seeding, policy PDF generation, and FAISS indexing.
- **LangGraph Multi-Agent Supervisor (`app/agents/supervisor.py`)**:
  - **Data Analyst (`app/agents/data_analyst.py`)**: Generates guarded read-only `SELECT` SQLite queries (`app/tools/sql_tool.py`) and performs verified financial math (`app/tools/calculator_tool.py`).
  - **Document Researcher (`app/agents/document_researcher.py`)**: Retrieves relevant chunks with page-level citations from local policy PDFs indexed in FAISS (`app/rag/`).
  - **Report Writer (`app/agents/report_writer.py`)**: Synthesizes SQL analytics and policy targets into executive Markdown & PDF reports (`data/reports/`) with human-in-the-loop **Draft → Revise → Approve** controls.
  - **Security Gate**: Blocks prompt injections and out-of-scope requests before agent execution.
- **Persistence (`app/database/`, `app/memory/`)**:
  - `data/database/sales.db`: Seeded Pan-India sales dataset (50,000 orders, regions, customers, products, order items) plus conversation/message/report history.
  - `data/database/checkpoints.db`: LangGraph `SqliteSaver` checkpoints for multi-turn state and report revisions.
- **Streamlit Frontend (`frontend/streamlit_app.py`)**:
  - Communicates strictly with FastAPI over HTTP (never holds `OPENAI_API_KEY` or accesses SQLite directly).
  - Pages: **Chat Assistant**, **Sales Dashboard**, **Generate Report**, and **Settings**.

## Setup

1. **Create & activate virtual environment** (if not already present):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set your API credentials:
   ```env
   OPENAI_BASE_URL=https://your-genai-gateway.example.com/v1
   OPENAI_API_KEY=your-api-key
   OPENAI_MODEL=gpt-5
   EMBEDDING_MODEL=amazon.titan-embed-text-v2:0
   ```

## Running the Application

Start the FastAPI backend and Streamlit frontend in two separate terminals:

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**:
```bash
python run_backend.py
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

**Terminal 2 — Streamlit Frontend (`http://localhost:8501`)**:
```bash
python run_frontend.py
```

## API Endpoints

All endpoints except `/health` and `/docs` require the `X-API-Key` header matching `BACKEND_API_KEY` in `.env` (default: `sales-insights-local-key`).

- `GET /health` — Backend readiness & OpenAI key status
- `GET /sales/summary` — Overall KPIs, regional breakdown, monthly revenue trend, and top 5 products (INR)
- `POST /ask` — Conversational multi-agent Q&A
- `GET /conversations` / `POST /conversations` — List or create isolated conversation threads
- `GET /conversations/{conversation_id}` / `DELETE /conversations/{conversation_id}` — Fetch or delete thread history
- `POST /report` — Generate an executive sales report draft
- `POST /report/{report_id}/revise` — Revise a draft report with human feedback
- `POST /report/{report_id}/approve` — Approve a report and stamp final PDF
- `GET /report/{report_id}/download?format=pdf|markdown` — Download report artifact

## Running Tests

Run the full test suite (database, SQL safety, RAG/FAISS, memory, agents, FastAPI routes, reports, and Streamlit UI):
```bash
.venv/bin/pytest -v
```

## Project Structure

```text
├── app/
│   ├── agents/       # Supervisor, Data Analyst, Document Researcher, Report Writer
│   ├── api/          # FastAPI entrypoint, dependencies, and route modules
│   ├── core/         # Pydantic settings, logging, and security guardrails
│   ├── database/     # SQLAlchemy models, connection, repositories, and seeder
│   ├── llm/          # OpenAI model factory and system prompts
│   ├── memory/       # Conversation store and LangGraph SQLite checkpointer
│   ├── rag/          # Policy PDF generator, loader, splitter, embeddings, FAISS store
│   ├── schemas/      # Pydantic request/response schemas
│   ├── services/     # ChatService and ReportService orchestration
│   └── tools/        # Read-only SQL tool, calculator tool, and document search tool
├── data/
│   ├── database/     # SQLite sales DB and LangGraph checkpoints
│   ├── documents/    # Generated Indian corporate & sales policy PDFs
│   ├── reports/      # Exported Markdown & PDF reports
│   └── vector_store/ # Local FAISS CPU index
├── frontend/
│   └── streamlit_app.py
├── tests/            # Pytest suite covering backend, agents, RAG, security, and UI
├── run_backend.py
├── run_frontend.py
└── requirements.txt
```
