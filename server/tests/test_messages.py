import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.notify import format_text
from app.ratelimit import RateLimiter
from app.schemas import MessageIn

ORIGIN = "https://altianten.github.io"

VALID = {
    "name": "Rina",
    "reply_to": "rina@example.com",
    "needs": ["dashboard", "data"],
    "details": "Kami butuh dashboard penjualan bulanan.",
    "lang": "id",
}


class FakeNotifier:
    name = "fake"

    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.sent: list[MessageIn] = []

    async def send(self, message: MessageIn) -> bool:
        self.sent.append(message)
        return self.ok


def make_client(notifiers=None, **overrides) -> TestClient:
    settings = Settings(allowed_origins=[ORIGIN], database_path=":memory:", **overrides)
    return TestClient(create_app(settings, notifiers=[FakeNotifier()] if notifiers is None else notifiers))


def test_health():
    assert make_client().get("/health").json() == {"status": "ok"}


def test_valid_message_is_delivered():
    notifier = FakeNotifier()
    response = make_client([notifier]).post("/messages", json=VALID)
    assert response.status_code == 201
    assert response.json() == {"status": "sent"}
    assert notifier.sent[0].name == "Rina"


@pytest.mark.parametrize("reply_to", ["+62 812-3456-7890", "081234567890", "rina@example.co.id"])
def test_accepts_phone_numbers_and_emails(reply_to):
    assert make_client().post("/messages", json={**VALID, "reply_to": reply_to}).status_code == 201


@pytest.mark.parametrize(
    "change",
    [
        {"reply_to": "besok saja"},
        {"reply_to": "123"},
        {"needs": [], "details": ""},
        {"needs": ["crypto"]},
        {"details": "x" * 2001},
        {"lang": "fr"},
    ],
)
def test_rejects_invalid_messages(change):
    assert make_client().post("/messages", json={**VALID, **change}).status_code == 422


def test_honeypot_looks_sent_but_is_dropped():
    notifier = FakeNotifier()
    response = make_client([notifier]).post("/messages", json={**VALID, "website": "http://spam.example"})
    assert response.status_code == 201
    assert notifier.sent == []


def test_failed_delivery_returns_503():
    response = make_client([FakeNotifier(ok=False)]).post("/messages", json=VALID)
    assert response.status_code == 503


def test_one_working_channel_is_enough():
    response = make_client([FakeNotifier(ok=False), FakeNotifier(ok=True)]).post("/messages", json=VALID)
    assert response.status_code == 201


def test_rate_limit():
    client = make_client(rate_limit=2)
    assert client.post("/messages", json=VALID).status_code == 201
    assert client.post("/messages", json=VALID).status_code == 201
    response = client.post("/messages", json=VALID)
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0


def test_cors_allows_the_site_only():
    client = make_client()
    preflight = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    allowed = client.options("/messages", headers={"Origin": ORIGIN, **preflight})
    blocked = client.options("/messages", headers={"Origin": "https://evil.example", **preflight})
    assert allowed.headers.get("access-control-allow-origin") == ORIGIN
    assert "access-control-allow-origin" not in blocked.headers


def test_rate_limiter_window_slides():
    now = [0.0]
    limiter = RateLimiter(limit=1, window_seconds=10, clock=lambda: now[0])
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")
    now[0] = 10.0
    assert limiter.allow("a")


def test_format_text_reads_well():
    text = format_text(MessageIn(**VALID))
    assert "Balas ke: rina@example.com" in text
    assert "Butuh: Dashboard, Analisis data" in text
    assert text.endswith("Kami butuh dashboard penjualan bulanan.")
