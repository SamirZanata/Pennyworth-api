import uuid
from pathlib import Path

from dotenv import load_dotenv

# Carrega o .env da raiz do projeto antes de importar o grafo (que instancia o LLM).
# override=True: valores do .env substituem GOOGLE_API_KEY etc. já exportados no shell
# (sem isso, uma chave inválida no ambiente ignora o .env e o erro continua igual).
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

from langchain_core.messages import HumanMessage

# ADICIONE O PREFIXO 'src.' NESTAS LINHAS:
from src.graph.builder import app
from src.graph.nodes import save_confirmed_memory


def run_alfred():
    print("🤵 Alfred: Às suas ordens, patrão Bruce. Como posso ser útil hoje?")

    # ID da conversa para o LangGraph (podemos usar para persistência depois)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # Estado inicial
    state = {"messages": [], "context": [], "pending_memory": None, "next_step": "idle"}

    while True:
        user_input = input("\nVocê: ")

        if user_input.lower() in ["sair", "exit", "quit"]:
            print("🤵 Alfred: Tenha uma excelente noite, senhor.")
            break

        # Se houver algo pendente e o usuário confirmar
        if state.get("pending_memory") and user_input.lower() in [
            "sim",
            "pode",
            "ok",
            "confirmado",
            "claro",
        ]:
            # Chamamos diretamente o nó de salvar
            from src.graph.nodes import save_confirmed_memory

            state = save_confirmed_memory(state)
            print(f"🤵 Alfred: {state['messages'][-1].content}")
            state["pending_memory"] = None  # Limpa após salvar
            continue

        # Fluxo normal: análise de nova mensagem
        input_message = HumanMessage(content=user_input)

        # Executa o Grafo (Nó de Análise)
        output = app.invoke({"messages": [input_message]}, config)

        # Atualiza o estado local com o que o Alfred pensou
        state.update(output)

        # Alfred responde
        if output["messages"]:
            print(f"🤵 Alfred: {output['messages'][-1].content}")


if __name__ == "__main__":
    run_alfred()
