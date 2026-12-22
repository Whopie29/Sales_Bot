"""
SQLite database engine, session management, and read-only agent connection helper.
"""

import sqlite3
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.close()


def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """Create a configured SQLAlchemy Engine."""
    url = database_url or settings.DATABASE_URL
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    eng = create_engine(url, connect_args=connect_args, echo=False, future=True)
    if url.startswith("sqlite"):
        event.listen(eng, "connect", _enable_sqlite_foreign_keys)
    return eng


engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db(target_engine: Optional[Engine] = None) -> None:
    """Create all database tables defined on Base metadata."""
    # Import models so SQLAlchemy registers every table before create_all
    from app.database import models  # noqa: F401

    settings.ensure_directories()
    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_readonly_sqlite_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """
    Open a strictly read-only SQLite connection for Data Analyst SQL queries.

    Uses SQLite URI `mode=ro` so write statements fail at the database driver
    level in addition to Python query validation.
    """
    target_path = (db_path or settings.sqlite_db_path).resolve()
    uri = f"file:{target_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(
        uri,
        uri=True,
        timeout=settings.SQL_TIMEOUT_SECONDS,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    return conn
