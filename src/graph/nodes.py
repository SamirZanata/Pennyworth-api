import json
from src.services.ai_engine import AIEngine
from src.services.memory_service import MemoryService
from src.graph.state import AgentState
from src.database import SessionLocal
from langchain_core.messages import AIMessage

ai = AIEngine()


def analyze_and_check_conflicts(state: AgentState):
    """Analisa a intenção e busca memórias relevantes se necessário."""
    user_msg = state["messages"][-1].content
    ai = AIEngine()
    db = next(get_db())
    memory_service = MemoryService(db, ai)

    # 1. Prompt de Classificação de Intenção e Extração
    prompt = f"""
    Você é o Alfred, o mordomo de Bruce Wayne. Analise a frase do usuário: "{user_msg}"
    
    Determine a INTENÇÃO:
    - Se for uma pergunta sobre informações passadas, responda 'INTENÇÃO: QUERY'.
    - Se for uma nova informação para guardar, extraia o fato e responda 'INTENÇÃO: FACT | FATO: <fato extraído>'.
    - Se for apenas saudação ou conversa, responda 'INTENÇÃO: CHITCHAT'.

    Responda apenas nesse formato.
    """

    res = ai.llm.invoke(prompt).content

    # 2. Lógica de Roteamento baseada na Intenção
    if "INTENÇÃO: QUERY" in res:
        # Busca no banco para responder
        memories = memory_service.check_for_conflicts(user_msg, threshold=0.5)
        if memories:
            context = "\n".join([f"- {m.content}" in memories])
            return {
                "messages": [f"🤵 Alfred: Baseado no que recordo, senhor:\n{context}"]
            }
        return {
            "messages": [
                f"🤵 Alfred: Perdoe-me, patrão, mas não encontrei registros sobre isso."
            ]
        }

    if "INTENÇÃO: FACT" in res:
        fato = res.split("FATO:")[1].strip()
        # Busca conflitos antes de confirmar
        conflicts = memory_service.check_for_conflicts(fato, threshold=0.3)

        if conflicts:
            conflict_text = conflicts[0].content
            return {
                "fact_to_save": fato,
                "messages": [
                    f"🤵 Alfred: Senhor, você já mencionou algo semelhante: '{conflict_text}'. Deseja que eu atualize ou ignore?"
                ],
            }

        return {
            "fact_to_save": fato,
            "messages": [
                f"🤵 Alfred: Compreendido. Devo registrar que '{fato}' em sua memória?"
            ],
        }

    # Default para Chitchat ou outros
    return {"messages": [ai.llm.invoke(user_msg).content]}


# ESTA FUNÇÃO DEVE ESTAR FORA DA ANTERIOR (MESMO NÍVEL DE INDENTAÇÃO)
def save_confirmed_memory(state: AgentState):
    """Executa a gravação após o 'Sim' do usuário."""
    pending = state.get("pending_memory")
    if not pending or not pending.get("fact"):
        return {"next_step": "idle"}

    db = SessionLocal()
    memory_service = MemoryService(db, ai)

    memory_service.save_memory(content=pending["fact"])

    return {
        "messages": [
            AIMessage(content="Registrado com sucesso em seus arquivos, senhor.")
        ],
        "pending_memory": None,
        "next_step": "idle",
    }
