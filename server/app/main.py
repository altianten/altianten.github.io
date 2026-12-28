"""Small API behind the portfolio's contact form.

POST /messages  takes a message from the letter form and passes it on to me.
GET  /health    lets the site wake the server before someone hits send.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings
from .notify import Notifier, notifiers_from
from .ratelimit import RateLimiter
from .schemas import MessageIn
from .store import MessageStore

log = logging.getLogger("porto")


def create_app(settings: Settings | None = None, notifiers: list[Notifier] | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    notifiers = notifiers_from(settings) if notifiers is None else notifiers
    store = MessageStore(settings.database_path) if settings.database_path else None
    limiter = RateLimiter(settings.rate_limit, settings.rate_window_seconds)

    if not notifiers:
        log.warning("No notification channel set; messages are only stored.")

    app = FastAPI(title="Portfolio API", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        max_age=86400,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/messages", status_code=status.HTTP_201_CREATED)
    async def create_message(message: MessageIn, request: Request) -> JSONResponse:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            return JSONResponse(
                {"error": "rate_limited"},
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": str(limiter.retry_after(client))},
            )

        # Answer bots like a normal send so they don't learn to skip the hidden field.
        if message.is_spam:
            return JSONResponse({"status": "sent"}, status_code=status.HTTP_201_CREATED)

        message_id = await asyncio.to_thread(store.add, message) if store else None
        results = await asyncio.gather(*(notifier.send(message) for notifier in notifiers))
        delivered = any(results) if notifiers else store is not None

        if not delivered:
            return JSONResponse({"error": "delivery_failed"}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
        if store and message_id is not None and notifiers:
            await asyncio.to_thread(store.mark_delivered, message_id)
        return JSONResponse({"status": "sent"}, status_code=status.HTTP_201_CREATED)

    return app


app = create_app()
