import os
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import Boolean, Column, Integer, String, Text, DateTime, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker
from pgvector.sqlalchemy import Vector

load_dotenv()

# Pegando a URL do .env ou usando o padrão da porta 5435
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://admin:agente_senha@localhost:5435/agente_db"
)

# echo=True (padrão via env) para inspecionar INSERT/UPDATE no terminal; defina SQLALCHEMY_ECHO=0 para desligar.
_SQL_ECHO = os.getenv("SQLALCHEMY_ECHO", "true").lower() in ("1", "true", "yes")
engine = create_engine(DATABASE_URL, echo=_SQL_ECHO)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def _ensure_episodic_memory_owner_id_column() -> None:
    """Bancos antigos sem owner_id (escopo por usuário / sessão)."""
    try:
        with engine.connect() as conn:
            conn.execute(
                text(
                    "ALTER TABLE episodic_memories ADD COLUMN IF NOT EXISTS owner_id VARCHAR(64)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_episodic_memories_owner_id "
                    "ON episodic_memories (owner_id)"
                )
            )
            conn.commit()
    except Exception:
        pass


def _ensure_reminders_sent_column() -> None:
    """Bancos criados antes de `sent` existir recebem a coluna via ALTER."""
    try:
        with engine.connect() as conn:
            conn.execute(
                text(
                    "ALTER TABLE reminders ADD COLUMN IF NOT EXISTS sent BOOLEAN "
                    "NOT NULL DEFAULT FALSE"
                )
            )
            conn.commit()
    except Exception:
        pass


class EpisodicMemory(Base):
    """Fatos e eventos episódicos guardados como memória de longo prazo (não confundir com a tabela reminders)."""

    __tablename__ = "episodic_memories"
    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)
    event_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    # Alinha gravação e busca ao mesmo patrão (WhatsApp sender id, CLI, etc.).
    owner_id = Column(String(64), nullable=True, index=True)
    embedding = Column(Vector(768))


class Reminder(Base):
    """Agendamentos pontuais (lembretes com data/hora), separados da memória biográfica."""

    __tablename__ = "reminders"
    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)
    remind_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    sent = Column(Boolean, nullable=False, default=False)


class BehavioralProfile(Base):
    """Learned behavioral patterns (preferences, habits)."""

    __tablename__ = "behavioral_profile"
    id = Column(Integer, primary_key=True, index=True)
    insight = Column(Text, nullable=False)
    weight = Column(Integer, default=1)
    updated_at = Column(DateTime, default=datetime.utcnow)
    embedding = Column(Vector(768))


def init_db():
    """Inicializa a extensão pgvector e garante que as tabelas existam.

    `create_all` equivale a CREATE TABLE com checagem implícita: só cria tabelas
    que ainda não estão no banco; não apaga nem recria tabelas existentes
    (dados permanecem). Para mudar colunas de tabelas já criadas, use migrações
    (ex.: Alembic), não apenas este script.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
        Base.metadata.create_all(bind=engine)
        _ensure_episodic_memory_owner_id_column()
        _ensure_reminders_sent_column()
        print("✅ Tabelas de memória e extensão pgvector prontas!")
    except Exception as e:
        print(f"❌ Erro ao iniciar o banco: {e}")


if __name__ == "__main__":
    init_db()
