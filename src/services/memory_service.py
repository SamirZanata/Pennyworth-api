import json
import re
from datetime import datetime
from typing import List, Optional

from sqlalchemy import or_
from sqlalchemy.orm import Query, Session

from src.database import EpisodicMemory


def _strip_json_block(raw: str) -> str:
    return raw.replace("```json", "").replace("```", "").strip()


_EMB_DIM = 768

# Palavras muito comuns em perguntas PT-BR (busca textual ampla).
_KEYWORD_STOP_PT = frozenset(
    """
    que qual quais quando onde como porque pra para pelo pelos pela pelas com sem seu sua
    seus suas meu minha meus minhas teu tua isso isto aquilo ele ela eles elas um uma uns
    uns foi são era ser estar tem ter tinha há ja já sei saber sabe sabem dos das nos nas pelo
    pelo pela sobre entre dentro fora muito pouco mais menos algo alguma alguns algumas todo
    todos toda todas foi foi das dos pode podem você voce vc the a o as os de da do em no na
    """.split()
)


def _keyword_tokens_pt(text: str) -> List[str]:
    raw = re.findall(
        r"[a-záàâãéèêíïóôõöúçù0-9]+",
        (text or "").lower(),
    )
    out: List[str] = []
    for t in raw:
        if len(t) < 3 or t in _KEYWORD_STOP_PT:
            continue
        if t not in out:
            out.append(t)
        if len(out) >= 8:
            break
    return out


class MemoryService:
    def __init__(self, db: Session, ai_engine):
        self.db = db
        self.ai = ai_engine

    def _apply_owner_filter(self, q: Query, owner_id: Optional[str]) -> Query:
        """Mesmo escopo em gravação e leitura; linhas antigas sem owner contam para qualquer um."""
        if not owner_id:
            return q
        return q.filter(
            or_(
                EpisodicMemory.owner_id == owner_id,
                EpisodicMemory.owner_id.is_(None),
            )
        )

    def check_for_conflicts(
        self,
        new_text: str,
        threshold: float = 0.55,
        max_results: int = 5,
        owner_id: Optional[str] = None,
    ) -> List[EpisodicMemory]:
        """
        Busca memórias com embedding próximo ao texto (L2). Só retorna linhas cuja
        distância L2 ao vetor da consulta é <= `threshold` (quanto menor a distância,
        mais parecido). Sem isso, os 3 vizinhos mais próximos podem ser irrelevantes
        e “inventam” contexto (ex.: outro assunto no arquivo).
        """
        query_vector = self.ai.get_embedding(new_text, for_query=True)
        if not query_vector or len(query_vector) != _EMB_DIM:
            return []

        dist = EpisodicMemory.embedding.l2_distance(query_vector)
        q = self.db.query(EpisodicMemory).filter(EpisodicMemory.embedding.isnot(None))
        q = self._apply_owner_filter(q, owner_id)
        q = q.filter(dist <= threshold).order_by(dist).limit(max_results)
        return list(q.all())

    def search_by_content_keywords(
        self,
        question: str,
        owner_id: Optional[str] = None,
        limit: int = 15,
    ) -> List[EpisodicMemory]:
        """Fallback textual (ILIKE) quando o vetor não encontra vizinhos dentro do threshold."""
        tokens = _keyword_tokens_pt(question)
        if not tokens:
            return []
        q = self.db.query(EpisodicMemory)
        q = self._apply_owner_filter(q, owner_id)
        conds = [EpisodicMemory.content.ilike(f"%{tok}%") for tok in tokens[:5]]
        rows = (
            q.filter(or_(*conds))
            .order_by(EpisodicMemory.created_at.desc())
            .limit(limit)
            .all()
        )
        return rows

    def filter_relevant_to_question(
        self, question: str, memories: List[EpisodicMemory]
    ) -> List[EpisodicMemory]:
        """Só mantém trechos que respondem de fato à pergunta (evita citar memórias aleatórias)."""
        if not memories:
            return []
        lines = "\n".join(f"{i}: {m.content}" for i, m in enumerate(memories))
        prompt = f"""
Pergunta do usuário: "{question}"

Trechos recuperados do arquivo (podem ser vizinhos espaciais mas semanticamente fora do tópico):
{lines}

Para cada índice, responda true somente se aquele trecho ajuda a responder a pergunta de forma direta.
Se NENHUM trecho for sobre o assunto da pergunta, marque todos false.

Responda APENAS JSON: {{"0": true/false, "1": true/false, ...}} com uma chave por índice listado.
"""
        raw = self.ai.llm.invoke(prompt).content
        try:
            flags = json.loads(_strip_json_block(raw))
        except json.JSONDecodeError:
            return []
        out: List[EpisodicMemory] = []
        for i, m in enumerate(memories):
            if flags.get(str(i)) is True:
                out.append(m)
        return out

    def save_memory(
        self,
        content: str,
        event_at: Optional[datetime] = None,
        owner_id: Optional[str] = None,
    ):
        """Salva o fato com embedding de 768 posições; falha sem commit se o embedding for inválido."""
        vector = self.ai.get_embedding(content, for_query=False)
        if not vector or len(vector) != _EMB_DIM:
            self.db.rollback()
            raise RuntimeError(
                f"Embedding inválido ao gravar memória (dim={len(vector) if vector else 0}); "
                "nada foi persistido."
            )

        new_memory = EpisodicMemory(
            content=content,
            event_at=event_at,
            owner_id=owner_id,
            embedding=vector,
        )
        try:
            self.db.add(new_memory)
            self.db.commit()
            self.db.refresh(new_memory)
        except Exception:
            self.db.rollback()
            raise

        print(
            f"💾 EpisodicMemory gravada com sucesso | id={new_memory.id} "
            f"owner_id={owner_id!r} | texto={content!r}"
        )
        return new_memory
