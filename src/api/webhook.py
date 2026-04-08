import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from langchain_core.messages import HumanMessage

from src.graph.builder import app as alfred_graph
from src.scheduler import shutdown_scheduler, start_scheduler

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

api = FastAPI()

# --- CONFIGURAÇÕES (antes de startup / rotas) ---
PATRAO_NUMBER = "234814619832568"
EVOLUTION_URL = (
    os.getenv("EVOLUTION_URL", "").strip()
    or os.getenv("EVOLUTION_API_URL", "http://127.0.0.1:8080")
).rstrip("/")
EVOLUTION_API_KEY = (
    os.getenv("EVOLUTION_API_KEY", "").strip()
    or os.getenv("AUTHENTICATION_API_KEY", "").strip()
    or os.getenv("AUTH_API_KEY", "").strip()
)
INSTANCE_NAME = os.getenv(
    "EVOLUTION_INSTANCE_NAME", os.getenv("EVOLUTION_INSTANCE", "Alfred")
).strip()


@api.on_event("startup")
def _on_startup() -> None:
    """Scheduler em thread separada (BackgroundScheduler) para não bloquear o webhook."""
    print(
        f"⚙️ Evolution: URL={EVOLUTION_URL} | instância={INSTANCE_NAME!r} | "
        f"apikey={'(definida)' if EVOLUTION_API_KEY else '(AUSENTE — defina AUTH_API_KEY ou EVOLUTION_API_KEY)'}"
    )
    start_scheduler()


@api.on_event("shutdown")
def _on_shutdown() -> None:
    shutdown_scheduler()


def _resolve_recipient_jid(webhook_body: dict) -> tuple[str, str]:
    """
    WhatsApp às vezes manda remoteJid em ...@lid; sendText não aceita (exists: false).
    Usa remoteJidAlt, senderPn ou sender do evento quando existirem.
    """
    inner = webhook_body.get("data") or {}
    key = inner.get("key") or {}
    remote = (key.get("remoteJid") or "").strip()
    if not remote:
        return "", ""

    if not remote.endswith("@lid"):
        return remote, remote

    alt = (key.get("remoteJidAlt") or "").strip()
    if alt:
        return alt, f"{remote} → {alt}"

    pn = (key.get("senderPn") or "").strip().lstrip("+")
    if pn:
        jid = pn if "@" in pn else f"{pn}@s.whatsapp.net"
        return jid, f"{remote} → {jid}"

    top = (webhook_body.get("sender") or "").strip().lstrip("+")
    if top:
        jid = top if "@" in top else f"{top}@s.whatsapp.net"
        return jid, f"{remote} → {jid}"

    return remote, remote


@api.post("/webhook")
async def receive_whatsapp(request: Request):
    data = await request.json()

    try:
        # 1. Extração de dados
        remote_jid = data.get("data", {}).get("key", {}).get("remoteJid", "")
        sender_id = remote_jid.split("@")[0]

        message_obj = data.get("data", {}).get("message", {})
        message_text = message_obj.get("conversation") or message_obj.get(
            "extendedTextMessage", {}
        ).get("text", "")

        if not message_text:
            return {"status": "no_text_content"}

        print(f"📩 Mensagem recebida de {sender_id}: {message_text}")

        # 2. Segurança
        if sender_id != PATRAO_NUMBER:
            print(f"🚫 Bloqueado: {sender_id} não é o Patrão.")
            return {"status": "ignored"}

        # 3. CÉREBRO
        print("🧠 Alfred está processando...")
        config = {"configurable": {"thread_id": f"wa_{sender_id}"}}
        output = alfred_graph.invoke(
            {
                "messages": [HumanMessage(content=message_text)],
                "owner_id": sender_id,
            },
            config,
        )
        response_text = output["messages"][-1].content
        print(f"🤖 Alfred respondeu: {response_text}")

        # 4. Evolution API v1.x: textMessage.text. JID @lid → resolver para @s.whatsapp.net quando possível.
        send_jid, jid_note = _resolve_recipient_jid(data)
        if not send_jid:
            return {"status": "error", "detail": "remoteJid ausente"}
        if send_jid.endswith("@lid"):
            print(
                "⚠️ Só há @lid no webhook (sem remoteJidAlt/senderPn/sender). "
                "Atualize a Evolution (ex. v2.3.7+) ou confira o payload do evento."
            )

        send_url = f"{EVOLUTION_URL}/message/sendText/{INSTANCE_NAME}"

        payload = {
            "number": send_jid,
            "textMessage": {"text": response_text},
        }

        headers = {"Content-Type": "application/json", "apikey": EVOLUTION_API_KEY}

        print(f"📤 Enviando via sendText ({jid_note})...")
        r = requests.post(send_url, json=payload, headers=headers)

        print(f"📡 Status da Evolution API: {r.status_code}")
        if r.status_code not in [200, 201]:
            print(f"⚠️ Detalhes do erro: {r.text}")

        return {"status": "success"}

    except Exception as e:
        print(f"❌ Erro crítico: {e}")
        import traceback

        traceback.print_exc()
        return {"status": "error"}
