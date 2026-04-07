import os
import sys
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import Column, Integer, Text, DateTime, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker
from pgvector.sqlalchemy import Vector

load_dotenv()

# Pegando a URL do .env ou usando o padrão da porta 5435
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://admin:agente_senha@localhost:5435/agente_db"
)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class EpisodicMemory(Base):
    """Facts and events (e.g. meetings, dated reminders)."""

    __tablename__ = "episodic_memories"
    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)
    event_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    embedding = Column(Vector(768))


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
        print("✅ Tabelas de memória e extensão pgvector prontas!")
    except Exception as e:
        print(f"❌ Erro ao iniciar o banco: {e}")


if __name__ == "__main__":
    init_db()
