from __future__ import annotations

import base64

from fastapi import FastAPI
from fastapi.testclient import TestClient

from bot.auth import AuthMiddleware


def _app(password: str = "s3cret", allow_no_auth: bool = False) -> TestClient:
    app = FastAPI()

    @app.get("/api/state")
    async def state():
        return {"ok": True}

    @app.post("/api/bot/arm")
    async def arm():
        return {"armed": True}

    app.add_middleware(AuthMiddleware, username="admin", password=password, allow_no_auth=allow_no_auth)
    return TestClient(app)


def _basic(user: str, pw: str) -> dict:
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()}


def test_requests_without_credentials_are_rejected():
    c = _app()
    assert c.get("/api/state").status_code == 401
    assert c.post("/api/bot/arm").status_code == 401
    assert c.get("/api/state", headers=_basic("admin", "wrong")).status_code == 401


def test_valid_basic_auth_reads_and_csrf_header_required_for_writes():
    c = _app()
    assert c.get("/api/state", headers=_basic("admin", "s3cret")).status_code == 200
    assert c.post("/api/bot/arm", headers=_basic("admin", "s3cret")).status_code == 403
    ok = c.post("/api/bot/arm", headers={**_basic("admin", "s3cret"), "X-Requested-With": "mlbot"})
    assert ok.status_code == 200


def test_session_cookie_from_basic_login_is_accepted():
    c = _app()
    r = c.get("/api/state", headers=_basic("admin", "s3cret"))
    assert "mlbot_session" in r.headers.get("set-cookie", "")
    assert c.get("/api/state").status_code == 200  # cookie jar now holds the session


def test_no_password_refuses_everything_unless_explicitly_allowed():
    assert _app(password="").get("/api/state").status_code == 503
    assert _app(password="", allow_no_auth=True).get("/api/state").status_code == 200
