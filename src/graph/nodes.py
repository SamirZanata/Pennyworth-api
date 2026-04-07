import json
from src.services.ai_engine import AIEngine
from src.graph.state import AgentState
from langchain_core.messages import AIMessage

ai = AIEngine()


def analyze_and_propose(state: AgentState):
    """Analisa a mensagem e propõe uma nova memória se relevante."""
    last_msg = state["messages"][-1].content

    prompt = f"""
    Você é o Alfred (Pennyworth). O usuário disse: "{last_msg}"
    
    Se houver um fato (ex: compromisso) ou padrão (ex: hábito), extraia.
    Responda em JSON:
    {{
        "fact": "string ou null",
        "pattern": "string ou null",
        "suggestion": "Como você perguntaria ao patrão se deve anotar isso? (Seja educado)"
    }}
    """

    # Chamada ao Gemini
    res = ai.llm.invoke(prompt)
    data = json.loads(res.content)

    if data.get("fact") or data.get("pattern"):
        return {
            "pending_memory": data,
            "messages": [AIMessage(content=data["suggestion"])],
            "next_step": "awaiting_confirmation",
        }

    return {"next_step": "idle"}
