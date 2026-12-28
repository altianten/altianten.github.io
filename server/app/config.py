"""Settings read from environment variables, so the same code runs locally and on Render."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _split(value: str) -> list[str]:
    return [item.strip().rstrip("/") for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # Sites allowed to call the API from a browser.
    allowed_origins: list[str] = field(default_factory=list)

    # Where new messages are announced. Either channel is optional; set at least one in production.
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    resend_api_key: str = ""
    resend_from: str = "Portfolio <onboarding@resend.dev>"
    notify_email: str = ""

    # SQLite file that keeps a copy of every message. Empty turns storage off.
    # On Render's free plan the disk is wiped on each deploy, so treat it as a log, not an inbox.
    database_path: str = "messages.db"

    # Messages one address may send per window.
    rate_limit: int = 5
    rate_window_seconds: int = 15 * 60

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    @property
    def email_enabled(self) -> bool:
        return bool(self.resend_api_key and self.notify_email)

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        return cls(
            allowed_origins=_split(env("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:4173")),
            telegram_bot_token=env("TELEGRAM_BOT_TOKEN", ""),
            telegram_chat_id=env("TELEGRAM_CHAT_ID", ""),
            resend_api_key=env("RESEND_API_KEY", ""),
            resend_from=env("RESEND_FROM", cls.resend_from),
            notify_email=env("NOTIFY_EMAIL", ""),
            database_path=env("DATABASE_PATH", cls.database_path),
            rate_limit=int(env("RATE_LIMIT", str(cls.rate_limit))),
            rate_window_seconds=int(env("RATE_WINDOW_SECONDS", str(cls.rate_window_seconds))),
        )
