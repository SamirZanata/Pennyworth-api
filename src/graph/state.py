from typing import Annotated, List, NotRequired, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    context: List[str]

    # Informação aguardando aprovação
    pending_memory: Optional[dict]

    # Status do fluxo: "idle", "awaiting_confirmation"
    next_step: str

    # Mesmo valor em gravação e busca (ex.: WhatsApp sender id).
    owner_id: NotRequired[str]
