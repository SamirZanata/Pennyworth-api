from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from src.graph.memory_tools import save_episodic_memory
from src.graph.nodes import (
    analyze_and_check_conflicts,
    memory_finalize,
    memory_prepare,
)
from src.graph.state import AgentState


def create_graph():
    # 1. Inicializa o Grafo com o nosso esquema de Estado
    workflow = StateGraph(AgentState)

    # 2. Nós: "analyze" cobre QUERY, FACT, CHITCHAT e lembretes.
    workflow.add_node("analyze", analyze_and_check_conflicts)
    # Persistência obrigatória via ToolNode (executa save_episodic_memory antes da resposta ao usuário).
    workflow.add_node("memory_prepare", memory_prepare)
    workflow.add_node("memory_tools", ToolNode([save_episodic_memory]))
    workflow.add_node("memory_finalize", memory_finalize)

    # 3. Define a Entrada
    workflow.set_entry_point("analyze")

    # 4. Roteamento após analyze
    workflow.add_conditional_edges(
        "analyze",
        lambda x: x["next_step"],
        {
            "awaiting_confirmation": END,
            "save_memory_now": "memory_prepare",
            "memory_prepare": "memory_prepare",
            "idle": END,
        },
    )

    workflow.add_edge("memory_prepare", "memory_tools")
    workflow.add_edge("memory_tools", "memory_finalize")
    workflow.add_edge("memory_finalize", END)

    # Memória de conversa + pending_memory entre requisições (mesmo thread_id).
    return workflow.compile(checkpointer=MemorySaver())


# Instância pronta para uso
app = create_graph()
