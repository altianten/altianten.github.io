"""Channels that tell me a new message arrived. Each one returns True when it delivered."""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from .config import Settings
from .schemas import NEED_LABELS, MessageIn

log = logging.getLogger("porto.notify")

TIMEOUT = httpx.Timeout(10.0)


class Notifier(Protocol):
    name: str

    async def send(self, message: MessageIn) -> bool: ...


def format_text(message: MessageIn) -> str:
    """Plain-text summary, written in Indonesian because I'm the one reading it."""
    needs = ", ".join(NEED_LABELS[key] for key in message.needs) or "-"
    lines = [
        "Pesan baru dari portfolio",
        "",
        f"Nama: {message.name or '-'}",
        f"Balas ke: {message.reply_to}",
        f"Butuh: {needs}",
        f"Bahasa situs: {message.lang.upper()}",
    ]
    if message.details:
        lines += ["", message.details]
    return "\n".join(lines)


class TelegramNotifier:
    name = "telegram"

    def __init__(self, token: str, chat_id: str) -> None:
        self._url = f"https://api.telegram.org/bot{token}/sendMessage"
        self._chat_id = chat_id

    async def send(self, message: MessageIn) -> bool:
        payload = {"chat_id": self._chat_id, "text": format_text(message), "disable_web_page_preview": True}
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                response = await client.post(self._url, json=payload)
            response.raise_for_status()
            return True
        except httpx.HTTPError as error:
            log.warning("Telegram delivery failed: %s", error)
            return False


class ResendNotifier:
    name = "email"

    def __init__(self, api_key: str, sender: str, recipient: str) -> None:
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._sender = sender
        self._recipient = recipient

    async def send(self, message: MessageIn) -> bool:
        subject = f"Pesan portfolio dari {message.name}" if message.name else "Pesan baru dari portfolio"
        payload = {
            "from": self._sender,
            "to": [self._recipient],
            "subject": subject,
            "text": format_text(message),
        }
        if message.reply_is_email:
            payload["reply_to"] = message.reply_to
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                response = await client.post("https://api.resend.com/emails", json=payload, headers=self._headers)
            response.raise_for_status()
            return True
        except httpx.HTTPError as error:
            log.warning("Email delivery failed: %s", error)
            return False


def notifiers_from(settings: Settings) -> list[Notifier]:
    notifiers: list[Notifier] = []
    if settings.telegram_enabled:
        notifiers.append(TelegramNotifier(settings.telegram_bot_token, settings.telegram_chat_id))
    if settings.email_enabled:
        notifiers.append(ResendNotifier(settings.resend_api_key, settings.resend_from, settings.notify_email))
    return notifiers
