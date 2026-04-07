from sqlalchemy.orm import Session
from sqlalchemy import text
from src.database import EpisodicMemory
from typing import List, Optional


class MemoryService:
    def __init__(self, db: Session, ai_engine):
        self.db = db
        self.ai = ai_engine

    def check_for_conflicts(
        self, new_text: str, threshold: float = 0.4
    ) -> List[EpisodicMemory]:
        """
        Busca memórias semanticamente similares para alertar o usuário.
        Threshold: 0.0 (Idêntico) até 1.0 (Oposto). 0.4 é um bom equilíbrio.
        """
        # 1. Gera o embedding do novo fato
        query_vector = self.ai.get_embedding(new_text)

        # 2. Busca no Postgres usando o operador de distância L2 (<->)
        # Poderíamos usar distância de Cosseno (<=>) também.
        results = (
            self.db.query(EpisodicMemory)
            .order_by(EpisodicMemory.embedding.l2_distance(query_vector))
            .limit(3)
            .all()
        )

    def save_memory(self, content: str, event_at: Optional[datetime] = None):
        """Salva o fato com seu respectivo embedding de 768 posições"""
        vector = self.ai.get_embedding(content)
        new_memory = EpisodicMemory(
            content=content, event_at=event_at, embedding=vector
        )
        self.db.add(new_memory)
        self.db.commit()
        return new_memory
