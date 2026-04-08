"""
Ferramentas de persistência executadas pelo ToolNode (LangGraph).
O owner_id vem de ContextVar definido no nó memory_prepare antes do ToolNode.
"""

import contextvars
import os

from langchain_core.tools import tool

from src.database import SessionLocal
from src.services.ai_engine import AIEngine
from src.services.memory_service import MemoryService

_memory_owner_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "_memory_owner_ctx", default=""
)

_ai = AIEngine()


def set_memory_tool_owner_id(owner_id: str) -> None:
    _memory_owner_ctx.set((owner_id or "").strip() or "default")


@tool
def save_episodic_memory(content: str) -> str:
    """Grava um fato biográfico na tabela episodic_memories (Postgres + pgvector). Só deve ser chamada após o patrão pedir para registrar."""
    oid = _memory_owner_ctx.get() or os.getenv("MEMORY_DEFAULT_OWNER_ID", "default")
    text = (content or "").strip()
    if not text:
        return "ERROR:conteúdo vazio"
    db = SessionLocal()
    try:
        MemoryService(db, _ai).save_memory(content=text, owner_id=oid)
    except Exception as e:
        return f"ERROR:{e!s}"
    finally:
        db.close()
    return "SUCCESS"
