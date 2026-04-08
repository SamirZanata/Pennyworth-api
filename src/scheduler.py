"""
Disparo automático de lembretes via Evolution API (BackgroundScheduler).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import requests
from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
from zoneinfo import ZoneInfo

from src.database import Reminder, SessionLocal

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)

logger = logging.getLogger(__name__)

_TZ = ZoneInfo("America/Sao_Paulo")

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

_scheduler: BackgroundScheduler | None = None


def _reminder_delivery_jid() -> str:
    """
    sendText na Evolution falha com ...@lid (exists: false). Use o JID @s.whatsapp.net
    (o mesmo que funciona no webhook após remoteJidAlt).
    """
    for key in ("REMINDER_DELIVERY_JID", "PATRAO_WHATSAPP_JID"):
        v = os.getenv(key, "").strip()
        if not v:
            continue
        if v.endswith("@lid"):
            logger.warning(
                "%s=%r termina em @lid; ignorando (Evolution costuma rejeitar no sendText).",
                key,
                v[:40],
            )
            continue
        return v if "@" in v else f"{v}@s.whatsapp.net"

    legacy = os.getenv("REMINDER_WHATSAPP_JID", "").strip()
    if legacy and not legacy.endswith("@lid"):
        return legacy if "@" in legacy else f"{legacy}@s.whatsapp.net"

    num = os.getenv("PATRAO_WHATSAPP_NUMBER", "").strip().lstrip("+")
    if num and num.isdigit():
        return f"{num}@s.whatsapp.net"

    logger.error(
        "Lembretes: configure REMINDER_DELIVERY_JID (ou PATRAO_WHATSAPP_JID) com "
        "um JID terminando em @s.whatsapp.net."
    )
    return ""


def _send_evolution_text(jid: str, text: str) -> bool:
    """POST /message/sendText (payload v1.x: textMessage). Retorna True se 200/201."""
    if not EVOLUTION_API_KEY:
        logger.error("EVOLUTION_API_KEY ausente; não é possível enviar lembrete.")
        return False

    url = f"{EVOLUTION_URL}/message/sendText/{INSTANCE_NAME}"
    headers = {"Content-Type": "application/json", "apikey": EVOLUTION_API_KEY}
    payload = {"number": jid, "textMessage": {"text": text}}

    try:
        r = requests.post(url, json=payload, headers=headers, timeout=30)
    except requests.RequestException as e:
        logger.exception("Falha de rede ao enviar lembrete: %s", e)
        return False

    if r.status_code in (200, 201):
        return True

    logger.warning(
        "Evolution sendText falhou: status=%s body=%s", r.status_code, r.text[:500]
    )
    return False


def check_reminders() -> None:
    """Lembretes vencidos e não enviados → WhatsApp; marca sent=True se ok."""
    jid = _reminder_delivery_jid()
    if not jid:
        return

    now = datetime.now(_TZ).replace(tzinfo=None)
    db = SessionLocal()
    try:
        due = (
            db.query(Reminder)
            .filter(Reminder.remind_at <= now, Reminder.sent.is_(False))
            .order_by(Reminder.remind_at.asc())
            .all()
        )
        for row in due:
            body = (
                f"🔔 Lembrete, senhor: {row.content}\n\n"
                "Permaneço à disposição."
            )
            if _send_evolution_text(jid, body):
                row.sent = True
                db.commit()
                logger.info("Lembrete id=%s enviado e marcado como sent.", row.id)
            else:
                db.rollback()
    except Exception:
        logger.exception("Erro em check_reminders")
        db.rollback()
    finally:
        db.close()


def start_scheduler() -> None:
    """Inicia o APScheduler em thread de fundo (não bloqueia o event loop do FastAPI)."""
    global _scheduler
    if _scheduler is not None:
        return

    sched = BackgroundScheduler()
    sched.add_job(
        check_reminders,
        "interval",
        seconds=30,
        id="check_reminders",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    sched.start()
    _scheduler = sched
    dest = _reminder_delivery_jid() or "(configure REMINDER_DELIVERY_JID)"
    logger.info(
        "BackgroundScheduler iniciado (check_reminders a cada 30s → %s).",
        dest,
    )


def shutdown_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None
        logger.info("BackgroundScheduler encerrado.")
