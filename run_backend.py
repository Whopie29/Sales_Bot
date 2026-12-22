"""Startup script for the FastAPI backend (Uvicorn on http://localhost:8000)."""

import uvicorn

from app.core.config import settings


if __name__ == "__main__":
    print(f"Starting FastAPI backend at http://{settings.BACKEND_HOST}:{settings.BACKEND_PORT}")
    print(f"Swagger UI available at http://{settings.BACKEND_HOST}:{settings.BACKEND_PORT}/docs")
    uvicorn.run(
        "app.api.main:app",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        reload=settings.APP_ENV == "development",
    )
