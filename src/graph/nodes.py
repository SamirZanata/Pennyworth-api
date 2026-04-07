import json
from src.services.ai_engine import AIEngine
from src.services.memory_service import MemoryService
from src.graph.state import AgentState
from src.database import SessionLocal
from langchain_core.messages import AIMessage

ai = AIEngine()


def analyze_and_check_conflicts(state: AgentState):
    """Extrai o fato e verifica se o patrão já mencionou algo parecido."""
    last_msg = state["messages"][-1].content
    db = SessionLocal()
    memory_service = MemoryService(db, ai)

    # 1. Extração via LLM
    prompt = f"""
    Contexto: Você é o Alfred, assistente pessoal.
    Usuário disse: "{last_msg}"
    Responda APENAS o JSON no formato: {{"fact": "descrição", "pattern": "hábito"}}
    """
    res = ai.llm.invoke(prompt)

    # Limpeza básica caso a LLM mande markdown
    content = res.content.replace("```json", "").replace("```", "").strip()
    data = json.loads(content)

    fact = data.get("fact")
    response_text = (
        "Em que posso ajudá-lo hoje, senhor?"  # Resposta padrão se não houver fato
    )

    if fact:
        conflicts = memory_service.check_for_conflicts(fact, threshold=0.35)
        if conflicts:
            conflict_msg = conflicts[0].content
            response_text = f"Perdoe-me a interrupção, patrão, mas você já mencionou algo semelhante: '{conflict_msg}'. Deseja que eu anote este novo fato assim mesmo?"
        else:
            response_text = f"Compreendido. Devo registrar que '{fact}' na sua memória?"

    return {
        "pending_memory": data,
        "messages": [AIMessage(content=response_text)],
        "next_step": "awaiting_confirmation" if fact else "idle",
    }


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
