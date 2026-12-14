"""
Authentication for the dashboard and control API (C4).

- Pure ASGI middleware, so it covers both HTTP routes and the /ws/live WebSocket.
- HTTP Basic credentials (BOT_UI_USER / BOT_UI_PASSWORD). After a successful Basic login the browser also
  gets an HttpOnly, SameSite=Strict session cookie, which the WebSocket upgrade can present.
- State-changing requests (POST/PUT/PATCH/DELETE) must carry `X-Requested-With: mlbot`: a custom header
  cannot be sent cross-site without a CORS preflight, which this app never grants (CSRF guard).
- With no password configured, every request is refused unless BOT_ALLOW_NO_AUTH=true is set explicitly.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
from typing import Awaitable, Callable

COOKIE_NAME = "mlbot_session"
CSRF_HEADER = b"x-requested-with"
CSRF_VALUE = b"mlbot"
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def session_token(username: str, password: str) -> str:
    return hmac.new(password.encode("utf-8"), f"mlbot-session:{username}".encode("utf-8"), hashlib.sha256).hexdigest()


def _headers(scope) -> dict[bytes, bytes]:
    return {k.lower(): v for k, v in scope.get("headers") or []}


def _cookie(headers: dict[bytes, bytes], name: str) -> str:
    raw = headers.get(b"cookie", b"").decode("latin-1")
    for part in raw.split(";"):
        k, _, v = part.strip().partition("=")
        if k == name:
            return v
    return ""


class AuthMiddleware:
    def __init__(self, app, username: str, password: str, allow_no_auth: bool = False):
        self.app = app
        self.username = username
        self.password = password
        self.allow_no_auth = allow_no_auth
        self._token = session_token(username, password) if password else ""

    def _check_basic(self, headers: dict[bytes, bytes]) -> bool:
        auth = headers.get(b"authorization", b"").decode("latin-1")
        if not auth.lower().startswith("basic "):
            return False
        try:
            user, _, pw = base64.b64decode(auth[6:].strip()).decode("utf-8").partition(":")
        except Exception:
            return False
        return hmac.compare_digest(user, self.username) and hmac.compare_digest(pw, self.password)

    def _check_cookie(self, headers: dict[bytes, bytes]) -> bool:
        tok = _cookie(headers, COOKIE_NAME)
        return bool(tok) and hmac.compare_digest(tok, self._token)

    async def __call__(self, scope, receive: Callable[[], Awaitable[dict]], send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        if not self.password:
            if self.allow_no_auth:
                return await self.app(scope, receive, send)
            return await self._deny(scope, send, 503, "Dashboard disabled: set BOT_UI_PASSWORD (or BOT_ALLOW_NO_AUTH=true for local use).")

        headers = _headers(scope)
        basic_ok = self._check_basic(headers)
        if not (basic_ok or self._check_cookie(headers)):
            return await self._deny(scope, send, 401, "Authentication required")

        if scope["type"] == "http" and scope.get("method", "GET").upper() in UNSAFE_METHODS:
            if headers.get(CSRF_HEADER, b"") != CSRF_VALUE:
                return await self._deny(scope, send, 403, "Missing X-Requested-With: mlbot header")

        if scope["type"] == "http" and basic_ok:
            cookie = f"{COOKIE_NAME}={self._token}; HttpOnly; SameSite=Strict; Path=/".encode("latin-1")

            async def send_with_cookie(message):
                if message["type"] == "http.response.start":
                    message.setdefault("headers", [])
                    message["headers"] = list(message["headers"]) + [(b"set-cookie", cookie)]
                await send(message)

            return await self.app(scope, receive, send_with_cookie)
        return await self.app(scope, receive, send)

    async def _deny(self, scope, send, status: int, detail: str):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4401 if status == 401 else 4403})
            return
        body = json.dumps({"detail": detail}).encode("utf-8")
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        if status == 401:
            headers.append((b"www-authenticate", b'Basic realm="ml-bot", charset="UTF-8"'))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
