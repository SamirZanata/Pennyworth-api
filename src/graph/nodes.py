import json
import os
import re
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, ToolMessage

from src.database import SessionLocal
from src.graph.state import AgentState
from src.services.ai_engine import AIEngine
from src.services.memory_service import MemoryService
from src.services.reminder_service import ReminderService

ai = AIEngine()
_TZ = ZoneInfo("America/Sao_Paulo")

def _heuristic_imperative_biographical_save(text: str) -> bool:
    """Pedido explícito para arquivar fato: 'registre que ...', 'anote que ...', etc."""
    t = (text or "").lower()
    return bool(
        re.search(
            r"\b(registre|registrar|anote|anotar|grave|gravar|guarde|guardar)\s+que\b",
            t,
        )
    )


_CONFIRM_AFFIRMATIVE = re.compile(
    r"(?i)\b("
    r"sim|só\s*confirm|confirmo|confirmado|certo|exato|isso\s+mesmo|"
    r"ok+|beleza|pode|claro|"
    r"por\s+favor[,\s]+regist|"
    r"regist(r(?:e|ar|ra)?|o)|grav(?:e|ar|a)"
    r")\b"
)


def _is_affirmative_confirmation(text: str) -> bool:
    """Confirmação para gravar o pending_memory (frases curtas ou 'registre isso')."""
    t = (text or "").strip().lower()
    if not t:
        return False
    if _heuristic_imperative_biographical_save(text):
        return False
    if t.rstrip("?.!") in (
        "sim",
        "s",
        "si",
        "ok",
        "okay",
        "pode",
        "claro",
        "confirmo",
        "certo",
        "pode ser",
        "pode sim",
    ):
        return True
    if _CONFIRM_AFFIRMATIVE.search(text):
        return True
    if len(t) < 100 and (
        "registre" in t or "registrar" in t or "grave" in t or "gravar" in t
    ):
        if "não" not in t and "nao " not in t and not t.startswith("não"):
            return True
    return False


def _is_negative_confirmation(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    if re.search(
        r"\b(não|nao|cancela|deixa|esquece|não\s+quero|prefiro\s+não|mantenha\s+o\s+anterior)\b",
        t,
    ):
        if _is_affirmative_confirmation(text):
            return False
        return True
    return False


def _memory_owner_id(state: AgentState) -> str:
    oid = (state.get("owner_id") or "").strip()
    return oid or os.getenv("MEMORY_DEFAULT_OWNER_ID", "default").strip()


def _retain_pending_if_waiting(state: AgentState, out: dict) -> dict:
    """
    Evita perder pending_memory quando o patrão faz uma pergunta ou conversa
    enquanto ainda há registro aguardando confirmação.
    """
    if (
        state.get("next_step") == "awaiting_confirmation"
        and (state.get("pending_memory") or {}).get("fact")
        and out.get("next_step") == "idle"
        and out.get("pending_memory") is None
    ):
        return {
            **out,
            "next_step": "awaiting_confirmation",
            "pending_memory": state["pending_memory"],
        }
    return out


def _heuristic_is_reminder_intent(text: str) -> bool:
    """Sinais fortes de pedido de lembrete (prioridade sobre memória biográfica)."""
    t = text.lower()
    if (
        re.search(r"\b(me\s+)?(lembre|lembrar|lembra)\b", t)
        or "lembra-me" in t
        or "lembrar-me" in t
    ):
        return True
    if re.search(r"\b(alarme|notifique|notificar|avis[ea](-me)?)\b", t):
        return True
    if ("amanhã" in t or "amanha" in t or "hoje" in t) and re.search(
        r"\b(às|as)\s*\d{1,2}", t
    ):
        return True
    if re.search(r"\b(agendar|agenda)\b", t) and (
        re.search(r"\d{1,2}\s*[h:]", t) or "às" in t or "amanh" in t
    ):
        return True
    return False


def _strip_json_block(raw: str) -> str:
    s = raw.replace("```json", "").replace("```", "").strip()
    return s


def _parse_reminder_with_llm(user_msg: str) -> tuple[str, datetime] | None:
    now = datetime.now(_TZ)
    prompt = f"""
Data/hora atual (America/Sao_Paulo): {now.strftime("%Y-%m-%d %H:%M:%S")} (dia da semana: {now.strftime("%A")}).

O usuário pediu: "{user_msg}"

Extraia um lembrete agendável. Responda APENAS JSON:
{{"what": "texto curto do que lembrar", "when_local_iso": "YYYY-MM-DDTHH:MM:SS", "valid": true}}

Regras:
- when_local_iso é horário local São Paulo (sem fuso no string).
- "amanhã" = dia seguinte à data atual.
- "hoje" = data atual.
- Se não der para inferir data e hora com segurança, use "valid": false e when_local_iso pode ser vazio.
"""
    raw = ai.llm.invoke(prompt).content
    try:
        data = json.loads(_strip_json_block(raw))
    except json.JSONDecodeError:
        return None
    if not data.get("valid"):
        return None
    what = (data.get("what") or "").strip()
    when_s = (data.get("when_local_iso") or "").strip()
    if not what or not when_s:
        return None
    try:
        when = datetime.fromisoformat(when_s)
        if when.tzinfo is not None:
            when = when.astimezone(_TZ).replace(tzinfo=None)
    except ValueError:
        return None
    return what, when


def _memories_same_domain_for_conflict(
    new_fact: str, memories: list, max_check: int = 3
) -> list:
    """Só mantém memórias cujo domínio tópico justifica comparar com o novo fato."""
    if not memories:
        return []
    chunk = memories[:max_check]
    lines = "\n".join(f"{i}: {m.content}" for i, m in enumerate(chunk))
    prompt = f"""
Novo fato que o usuário pode querer guardar: "{new_fact}"

Memórias já existentes:
{lines}

Para cada índice, responda true somente se o novo fato e essa memória forem do MESMO tipo de informação biográfica persistente
onde faz sentido perguntar se deve "atualizar" ou substituir (ex.: duas preferências de comida, dois nomes de parente).

Responda false para pares claramente diferentes (ex.: elogio/brincadeira vs comida, humor momentâneo vs alergia, lembrete vs gosto).

Responda APENAS JSON: {{"0": true/false, "1": true/false, ...}} com uma chave por índice listado.
"""
    raw = ai.llm.invoke(prompt).content
    try:
        flags = json.loads(_strip_json_block(raw))
    except json.JSONDecodeError:
        return []
    out = []
    for i, m in enumerate(chunk):
        if flags.get(str(i)) is True:
            out.append(m)
    return out


def _is_persistent_biographical_fact(fact: str) -> bool:
    """Filtra piadas, estados passageiros e opiniões sobre si que não devem virar memória."""
    prompt = f"""
O texto abaixo é algo que um mordomo deveria guardar como FATO BIográfico estável sobre o patrão
(alergias, nomes de familiares, preferências de trabalho, comidas favoritas estáveis, endereços úteis)?

Texto: "{fact}"

Responda APENAS: SIM ou NÃO.
NÃO é biográfico persistente: elogios sobre si ("sou lindo"), cansaço/humor do dia, piadas, pedidos de lembrete, opiniões passageiras.
"""
    ans = ai.llm.invoke(prompt).content.strip().upper()
    return ans.startswith("SIM")


def _process_reminder(user_msg: str, db) -> dict:
    """Cria lembrete no banco; resposta só sobre o agendamento (sem memória de longo prazo)."""
    parsed = _parse_reminder_with_llm(user_msg)
    if not parsed:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Peço desculpas, patrão; não consegui interpretar com segurança "
                        "data e hora do lembrete. Pode repetir, indicando dia e horário?"
                    )
                )
            ],
            "next_step": "idle",
            "pending_memory": None,
        }
    what, when = parsed
    svc = ReminderService(db)
    svc.create(what, when)
    human_when = when.strftime("%d/%m/%Y às %Hh%M")
    return {
        "messages": [
            AIMessage(
                content=(
                    f"Perfeitamente, senhor. Registrei o lembrete para {human_when}: "
                    f"«{what}». Estarei atento."
                )
            )
        ],
        "next_step": "idle",
        "pending_memory": None,
    }


def _extract_fact_imperative_save_llm(user_msg: str) -> str | None:
    """Extrai o fato a arquivar de frases 'registre que ...'."""
    prompt = f"""
O patrão pediu para guardar algo nos arquivos biográficos.
Mensagem: "{user_msg}"

Extraia um único fato estável para arquivo (frase curta em português; preserve nomes próprios e títulos).
Responda APENAS JSON: {{"fact": "...", "valid": true}}
Se não houver fato arquivável, use "valid": false e "fact": "".
"""
    raw = ai.llm.invoke(prompt).content
    try:
        data = json.loads(_strip_json_block(raw))
    except json.JSONDecodeError:
        return None
    if not data.get("valid"):
        return None
    fact = (data.get("fact") or "").strip()
    return fact or None


def _extract_fact_from_classification_line(res: str) -> str:
    """Extrai o texto após FATO: preservando o máximo literal da mensagem do patrão."""
    m = re.search(r"FATO:\s*(.+)$", res, flags=re.I | re.S)
    if not m:
        return ""
    return m.group(1).strip().strip('"\'')


def analyze_and_check_conflicts(state: AgentState):
    """Classifica intenção; lembretes têm prioridade e não passam pelo fluxo de memória episódica."""
    user_msg = state["messages"][-1].content
    owner_id = _memory_owner_id(state)
    db = SessionLocal()
    try:
        memory_service = MemoryService(db, ai)

        pending = state.get("pending_memory") or {}
        fact_pending = (pending.get("fact") or "").strip()
        waiting = state.get("next_step") == "awaiting_confirmation" and bool(fact_pending)

        if waiting:
            if _is_negative_confirmation(user_msg):
                return {
                    "messages": [
                        AIMessage(
                            content="Como desejar, senhor. Não alterei seus arquivos."
                        )
                    ],
                    "next_step": "idle",
                    "pending_memory": None,
                }
            if _is_affirmative_confirmation(user_msg):
                # Roteamento para save_memory (checkpointer mantém pending_memory intacto).
                return {"next_step": "save_memory_now"}

        # --- Prioridade: lembretes temporais (não comparar com memória biográfica) ---
        if _heuristic_is_reminder_intent(user_msg):
            return _process_reminder(user_msg, db)

        # --- Registro imperativo ("registre que ..."): vai ao ToolNode na mesma requisição ---
        if _heuristic_imperative_biographical_save(user_msg):
            extracted = _extract_fact_imperative_save_llm(user_msg)
            if extracted and _is_persistent_biographical_fact(extracted):
                candidates = memory_service.check_for_conflicts(
                    extracted, threshold=0.42, owner_id=owner_id
                )
                domain_matches = _memories_same_domain_for_conflict(
                    extracted, candidates
                )
                if domain_matches:
                    conflict_text = domain_matches[0].content
                    return {
                        "pending_memory": {"fact": extracted},
                        "messages": [
                            AIMessage(
                                content=(
                                    f"Senhor, há algo nas suas anotações na mesma linha: «{conflict_text}». "
                                    "Deseja que eu atualize o registro ou mantenha o anterior?"
                                )
                            )
                        ],
                        "next_step": "awaiting_confirmation",
                    }
                return {
                    "pending_memory": {"fact": extracted},
                    "next_step": "memory_prepare",
                }

        # --- Classificação: QUERY / FACT / CHITCHAT (FACT restrito a biografia estável) ---
        prompt = f"""
Você é o Alfred, mordomo de Bruce Wayne. Analise a mensagem do patrão (uma única mensagem):
"{user_msg}"

INTENÇÕES — responda com UMA linha exatamente neste formato:
- INTENÇÃO: QUERY — pergunta sobre algo que já foi dito ou guardado antes.
- INTENÇÃO: FACT | FATO: <texto> — use APENAS para fatos biográficos ESTÁVEIS (gostos duradouros,
  música/filmes favoritos, alergias, nomes de familiares, preferências de trabalho, dados de contato).
  Em FATO, copie a informação essencial em uma frase curta, preferindo as PALAVRAS do próprio patrão
  (não parafraseie com exemplos genéricos). Se ele disser várias coisas, extraia só o fato de arquivo.
  Se o patrão pedir para REGISTRAR/ANOTAR um fato (ex.: "registre que minha música preferida é X"),
  isso é FACT com o fato após "que", NUNCA CHITCHAT.
  NÃO use FACT para: pedidos de lembrete com horário, elogios passageiros ("sou lindo"), cansaço do dia,
  piadas, ou confirmações vazias ("sim", "pode gravar") — estas últimas não são FACT.
- INTENÇÃO: CHITCHAT — saudação, conversa, opinião passageira, ou o que não for QUERY nem FACT.
  NUNCA use CHITCHAT para fingir que arquivou algo; sem FACT não há gravação.

Se a mensagem for claramente um fato biográfico estável, escolha FACT imediatamente (não espere outra mensagem).

Responda apenas a linha da intenção escolhida.
"""
        res = ai.llm.invoke(prompt).content

        if "INTENÇÃO: QUERY" in res:
            memories = memory_service.check_for_conflicts(
                user_msg, threshold=0.52, owner_id=owner_id
            )
            memories = memory_service.filter_relevant_to_question(user_msg, memories)
            keyword_fallback = False
            kw_rows: list = []
            if not memories:
                kw_rows = memory_service.search_by_content_keywords(
                    user_msg, owner_id=owner_id
                )
                memories = memory_service.filter_relevant_to_question(
                    user_msg, kw_rows
                )
                if not memories and kw_rows:
                    memories = kw_rows[:3]
                    keyword_fallback = True

            if memories:
                contexto = "\n".join([f"- {m.content}" for m in memories])
                extra_kw = ""
                if keyword_fallback:
                    extra_kw = (
                        "\n            (Estes trechos foram localizados por busca textual "
                        "ampla nas suas notas; use só o que for claramente pertinente à pergunta.)\n"
                    )

                prompt_polido = f"""
            Você é o Alfred, o mordomo de Bruce Wayne.
            O usuário perguntou: "{user_msg}"
            Você já consultou o arquivo por similaridade vetorial e, se necessário, por palavras-chave.
            Fatos recuperados (pertinentes ou candidatos textuais):
            {contexto}
            {extra_kw}

            Responda de forma extremamente educada, britânica e útil,
            usando SOMENTE o que for compatível com a pergunta. Não invente outros detalhes.

            Regras adicionais:
            1. Responda obrigatoriamente em PORTUGUÊS.
            2. Seja curto, direto e educado.
            3. Evite parágrafos longos; vá direto ao ponto.
            4. Se nenhum trecho responder à pergunta, diga honestamente que não encontrou isso nos arquivos.
            """
                resposta_final = ai.llm.invoke(prompt_polido).content
                return _retain_pending_if_waiting(
                    state,
                    {
                        "messages": [AIMessage(content=resposta_final)],
                        "next_step": "idle",
                        "pending_memory": None,
                    },
                )

            return _retain_pending_if_waiting(
                state,
                {
                    "messages": [
                        AIMessage(
                            content=(
                                "Sinto muito, patrão; após busca vetorial e por palavras-chave "
                                "nos meus arquivos, não encontrei essa informação. "
                                "Deseja que eu registre algo novo sobre o assunto?"
                            )
                        )
                    ],
                    "next_step": "idle",
                    "pending_memory": None,
                },
            )

        if "INTENÇÃO: FACT" in res:
            fato = _extract_fact_from_classification_line(res)

            if not fato:
                reply = ai.llm.invoke(user_msg)
                return _retain_pending_if_waiting(
                    state,
                    {
                        "messages": [AIMessage(content=reply.content)],
                        "next_step": "idle",
                        "pending_memory": None,
                    },
                )

            if not _is_persistent_biographical_fact(fato):
                reply = ai.llm.invoke(
                    f"O usuário disse: {user_msg}\n"
                    "Responda de forma breve, educada e britânica, em português. "
                    "Não diga que guardou um fato no arquivo; trate como conversa natural."
                )
                return _retain_pending_if_waiting(
                    state,
                    {
                        "messages": [AIMessage(content=reply.content)],
                        "next_step": "idle",
                        "pending_memory": None,
                    },
                )

            candidates = memory_service.check_for_conflicts(
                fato, threshold=0.42, owner_id=owner_id
            )
            domain_matches = _memories_same_domain_for_conflict(fato, candidates)

            if domain_matches:
                conflict_text = domain_matches[0].content
                return {
                    "pending_memory": {"fact": fato},
                    "messages": [
                        AIMessage(
                            content=(
                                f"Senhor, há algo nas suas anotações na mesma linha: «{conflict_text}». "
                                "Deseja que eu atualize o registro ou mantenha o anterior?"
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
                            f"Compreendido. Devo registrar nos seus arquivos biográficos que «{fato}»?"
                        )
                    )
                ],
                "next_step": "awaiting_confirmation",
            }

        reply = ai.llm.invoke(
            f"O usuário disse: {user_msg}\n"
            "Responda de forma breve, educada e britânica, em português. "
            "NÃO diga que registrou, anotou ou arquivou nada nos arquivos biográficos "
            "a menos que o sistema já tenha confirmado uma gravação; aqui é só conversa."
        )
        return _retain_pending_if_waiting(
            state,
            {
                "messages": [AIMessage(content=reply.content)],
                "next_step": "idle",
                "pending_memory": None,
            },
        )
    finally:
        db.close()


def memory_prepare(state: AgentState):
    """
    Injeta tool_call para save_episodic_memory. O ToolNode executa o INSERT antes de memory_finalize.
    """
    from src.graph.memory_tools import set_memory_tool_owner_id

    set_memory_tool_owner_id(_memory_owner_id(state))
    pending = state.get("pending_memory") or {}
    fact = (pending.get("fact") or "").strip()
    if not fact:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Peço desculpas, senhor; não encontrei o trecho pendente para registrar."
                    )
                )
            ],
            "next_step": "idle",
            "pending_memory": None,
        }

    tc_id = str(uuid.uuid4())
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_episodic_memory",
                        "args": {"content": fact},
                        "id": tc_id,
                    }
                ],
            )
        ],
        "next_step": "idle",
    }


def memory_finalize(state: AgentState):
    """Resposta ao patrão somente após o ToolNode (commit já ocorreu ou falhou)."""
    msgs = state.get("messages") or []
    last = msgs[-1] if msgs else None
    err = (
        "Senhor, tive um problema técnico ao acessar os arquivos."
    )
    if isinstance(last, ToolMessage):
        body = (str(last.content) or "").strip()
        if body.startswith("ERROR"):
            return {
                "messages": [AIMessage(content=err)],
                "pending_memory": None,
                "next_step": "idle",
            }
        if body == "SUCCESS":
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "Perfeitamente, senhor. O registro foi gravado nos arquivos "
                            "e já pode ser consultado."
                        )
                    )
                ],
                "pending_memory": None,
                "next_step": "idle",
            }
    return {
        "messages": [AIMessage(content=err)],
        "pending_memory": None,
        "next_step": "idle",
    }
