from src.services.ai_engine import AIEngine
from src.services.memory_service import MemoryService
from src.graph.state import AgentState
from src.database import SessionLocal
from langchain_core.messages import AIMessage

ai = AIEngine()


def analyze_and_check_conflicts(state: AgentState):
    """Analisa a intenção e busca memórias relevantes se necessário."""
    user_msg = state["messages"][-1].content
    db = SessionLocal()
    try:
        memory_service = MemoryService(db, ai)

        # 1. Classificação de intenção (ainda sem buscar o banco — não use contexto aqui)
        prompt = f"""
    Você é o Alfred, o mordomo de Bruce Wayne. Analise a frase do usuário: "{user_msg}"

    Determine a INTENÇÃO:
    - Se for uma pergunta sobre informações passadas, responda 'INTENÇÃO: QUERY'.
    - Se for uma nova informação para guardar, extraia o fato e responda 'INTENÇÃO: FACT | FATO: <fato extraído>'.
    - Se for apenas saudação ou conversa, responda 'INTENÇÃO: CHITCHAT'.

    Responda apenas nesse formato. Use português na linha do fato, se houver.
    """

        res = ai.llm.invoke(prompt).content

        # 2. Lógica de Roteamento baseada na Intenção
        if "INTENÇÃO: QUERY" in res:
            memories = memory_service.check_for_conflicts(user_msg, threshold=0.5)

            if memories:
                contexto = "\n".join([f"- {m.content}" for m in memories])

                prompt_polido = f"""
            Você é o Alfred, o mordomo de Bruce Wayne.
            O usuário perguntou: "{user_msg}"
            Nos seus arquivos, você encontrou estes fatos:
            {contexto}

            Responda de forma extremamente educada, britânica e útil,
            usando as informações encontradas. Se houver algo sobre preferências
            alimentares, soe atencioso.

            Regras adicionais:
            1. Responda obrigatoriamente em PORTUGUÊS.
            2. Seja curto, direto e educado.
            3. Evite parágrafos longos; vá direto ao ponto.
            """
                resposta_final = ai.llm.invoke(prompt_polido).content
                return {
                    "messages": [AIMessage(content=resposta_final)],
                    "next_step": "idle",
                    "pending_memory": None,
                }

            return {
                "messages": [
                    AIMessage(
                        content=(
                            "Sinto muito, patrão, mas meus registros atuais não contêm "
                            "essa informação específica. Devo pesquisar mais a fundo?"
                        )
                    )
                ],
                "next_step": "idle",
                "pending_memory": None,
            }

        if "INTENÇÃO: FACT" in res:
            fato = res.split("FATO:")[1].strip()
            conflicts = memory_service.check_for_conflicts(fato, threshold=0.3)

            if conflicts:
                conflict_text = conflicts[0].content
                return {
                    "pending_memory": {"fact": fato},
                    "messages": [
                        AIMessage(
                            content=(
                                f"Senhor, você já mencionou algo semelhante: '{conflict_text}'. "
                                "Deseja que eu atualize ou ignore?"
                            )
                        )
                    ],
                    "next_step": "awaiting_confirmation",
                }

            return {
                "pending_memory": {"fact": fato},
                "messages": [
                    AIMessage(
                        content=(
                            f"Compreendido. Devo registrar que '{fato}' em sua memória?"
                        )
                    )
                ],
                "next_step": "awaiting_confirmation",
            }

        # Default: conversa geral
        reply = ai.llm.invoke(user_msg)
        return {
            "messages": [AIMessage(content=reply.content)],
            "next_step": "idle",
            "pending_memory": None,
        }
    finally:
        db.close()


def save_confirmed_memory(state: AgentState):
    """Executa a gravação após o 'Sim' do usuário."""
    pending = state.get("pending_memory")
    if not pending or not pending.get("fact"):
        return {"next_step": "idle"}

    db = SessionLocal()
    try:
        memory_service = MemoryService(db, ai)
        memory_service.save_memory(content=pending["fact"])
    finally:
        db.close()

    return {
        "messages": [
            AIMessage(content="Registrado com sucesso em seus arquivos, senhor.")
        ],
        "pending_memory": None,
        "next_step": "idle",
    }
