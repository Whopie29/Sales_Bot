"""
Persistent SQLite-backed LangGraph checkpointer.

Uses `conversation_id` as the LangGraph `thread_id` so every conversation
retains its own isolated workflow state across follow-up questions and restarts.
"""

from pathlib import Path
import sqlite3
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from app.core.config import settings
from app.core.logging_config import get_logger


logger = get_logger("checkpointer")

_CHECKPOINTER_INSTANCE: Optional[SqliteSaver] = None
_CHECKPOINTER_PATH: Optional[Path] = None


def get_sqlite_checkpointer(db_path: Optional[Path] = None) -> SqliteSaver:
    """
    Create or return a persistent SqliteSaver backed by a local SQLite file.
    """
    global _CHECKPOINTER_INSTANCE, _CHECKPOINTER_PATH
    target_path = (db_path or settings.checkpoint_db_path).resolve()

    if _CHECKPOINTER_INSTANCE is not None and _CHECKPOINTER_PATH == target_path:
        return _CHECKPOINTER_INSTANCE

    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()

    if db_path is None:
        _CHECKPOINTER_INSTANCE = saver
        _CHECKPOINTER_PATH = target_path

    logger.info("Initialized persistent LangGraph SqliteSaver at %s", target_path.name)
    return saver
