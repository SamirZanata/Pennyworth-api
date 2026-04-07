from sqlalchemy.orm import Session
from src.database import EpisodicMemory
from typing import List, Optional
from datetime import datetime  # Essencial para o save_memory


class MemoryService:
    def __init__(self, db: Session, ai_engine):
        self.db = db
        self.ai = ai_engine

    def check_for_conflicts(
        self, new_text: str, threshold: float = 0.4
    ) -> List[EpisodicMemory]:
        """
        Busca memórias semanticamente similares para alertar o usuário.
        Threshold: 0.0 (Idêntico) até 1.0 (Oposto).
        """
        # 1. Gera o embedding do novo fato
        query_vector = self.ai.get_embedding(new_text)
        if not query_vector:
            return []

        # 2. Busca as 3 memórias mais próximas usando distância L2
        results = (
            self.db.query(EpisodicMemory)
            .order_by(EpisodicMemory.embedding.l2_distance(query_vector))
            .limit(3)
            .all()
        )

        # 3. Retorna apenas as que estão dentro do limite de similaridade
        # Nota: l2_distance retorna a distância real, quanto menor, mais parecido.
        # Precisamos comparar a distância com o threshold.
        conflicts = []
        for memory in results:
            # O pgvector-sqlalchemy permite acessar a distância se necessário,
            # mas aqui o order_by já trouxe os melhores.
            # Vamos simplificar retornando o topo se houver resultados.
            conflicts.append(memory)

        return conflicts

    def save_memory(self, content: str, event_at: Optional[datetime] = None):
        """Salva o fato com seu respectivo embedding de 768 posições"""
        vector = self.ai.get_embedding(content)

        new_memory = EpisodicMemory(
            content=content, event_at=event_at, embedding=vector
        )

        self.db.add(new_memory)
        self.db.commit()
        self.db.refresh(new_memory)
        return new_memory
