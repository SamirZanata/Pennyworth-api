from langgraph.graph import StateGraph, END
from src.graph.state import AgentState
from src.graph.nodes import analyze_and_check_conflicts, save_confirmed_memory


def create_graph():
    # 1. Inicializa o Grafo com o nosso esquema de Estado
    workflow = StateGraph(AgentState)

    # 2. Adiciona os Nós
    workflow.add_node("analyze", analyze_and_check_conflicts)
    workflow.add_node("save_memory", save_confirmed_memory)

    # 3. Define a Entrada
    workflow.set_entry_point("analyze")

    # 4. Define as Arestas (Roteamento)
    # Aqui criamos uma lógica condicional simples:
    # Se o 'next_step' for 'awaiting_confirmation', o grafo para e espera o usuário.
    # Se for 'idle', ele encerra.

    workflow.add_conditional_edges(
        "analyze",
        lambda x: x["next_step"],
        {
            "awaiting_confirmation": END,  # Para aqui para o usuário responder
            "idle": END,
        },
    )

    # Quando o usuário confirmar (isso faremos no controlador principal),
    # chamaremos o nó "save_memory" manualmente ou via flag.
    workflow.add_edge("save_memory", END)

    return workflow.compile()


# Instância pronta para uso
app = create_graph()
