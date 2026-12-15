"""Out-of-band alerts for ERROR events (H13). Optional: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request

log = logging.getLogger("notifier")


class Notifier:
    def __init__(self, token: str = "", chat_id: str = "", min_interval_sec: float = 10.0, prefix: str = "ML-BOT"):
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
        self.min_interval_sec = min_interval_sec
        self.prefix = prefix
        self._last_sent = 0.0
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, message: str) -> None:
        """Fire-and-forget; never raises and never blocks the event loop."""
        if not self.enabled:
            return
        with self._lock:
            now = time.monotonic()
            if now - self._last_sent < self.min_interval_sec:
                return
            self._last_sent = now
        threading.Thread(target=self._post, args=(f"[{self.prefix}] {message}",), daemon=True).start()

    def _post(self, text: str) -> None:
        try:
            body = json.dumps({"chat_id": self.chat_id, "text": text[:3500]}).encode("utf-8")
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as exc:  # pragma: no cover - network
            log.warning("Alert send failed: %s", exc)
