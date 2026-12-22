"""
FastAPI Backend Application Entrypoint.

Configures:
- Automatic startup initialization (directories, SQLite seed, policy PDFs, FAISS index)
- Local-origin CORS restriction
- Safe global exception handling (never exposes internal secrets or stack traces)
- OpenAPI / Swagger UI at /docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import chat, health, reports, sales
from app.core.config import settings
from app.core.logging_config import get_logger, setup_logging
from app.database.connection import init_db
from app.database.seed_database import seed_database
from app.rag.ingestion import ensure_rag_index_ready
from app.rag.policy_generator import generate_synthetic_policy_pdfs


setup_logging()
logger = get_logger("api")


def initialize_application_data() -> None:
    """Run one-time safe local initialization for DB, policy PDFs, and FAISS."""
    settings.ensure_directories()
    init_db()
    seed_database(force=False)
    generate_synthetic_policy_pdfs(force=False)

    if settings.has_valid_openai_key():
        try:
            res = ensure_rag_index_ready()
            logger.info("FAISS startup check result: %s", res)
        except Exception as exc:
            logger.warning("FAISS startup initialization deferred: %s", exc)
    else:
        logger.warning(
            "OPENAI_API_KEY is not set yet. Database and policy PDFs are ready, "
            "but LLM and FAISS embeddings require OPENAI_API_KEY (and OPENAI_BASE_URL if using a proxy) in .env."
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_application_data()
    yield


app = FastAPI(
    title="AI-Powered Sales Insights Assistant API",
    description=(
        "Enterprise-style multi-agent RAG backend powered by FastAPI, GPT-5, "
        "LangChain, LangGraph, SQLite, and local FAISS CPU for Indian sales analytics."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.exception_handler(Exception)
async def safe_global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Catch unhandled errors safely without leaking internal details to clients."""
    logger.exception("Unhandled backend exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal error occurred while processing your request."
        },
    )


app.include_router(health.router)
app.include_router(sales.router)
app.include_router(chat.router)
app.include_router(reports.router)
