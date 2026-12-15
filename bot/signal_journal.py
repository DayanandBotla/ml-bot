"""
H11: one row per scored bar, whether or not a trade was taken, so that filters can later be
measured on what the bot actually saw (features, probabilities, decision, reason, option quote).
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

log = logging.getLogger("ml_bot.signal_journal")

FIELDS = [
    "date",
    "bar_time",
    "scored_at",
    "mode",
    "bar_source",
    "spot_close",
    "long_prob",
    "short_prob",
    "entry_threshold",
    "side",
    "decision",
    "reason",
    "option_symbol",
    "option_strike",
    "option_expiry",
    "option_ltp",
    "option_spread_pct",
    "qty",
    "features",
]


def new_record(mode: str, bar_time: datetime, scored_at: datetime) -> dict:
    rec = {k: "" for k in FIELDS}
    rec.update(
        {
            "date": bar_time.strftime("%Y-%m-%d"),
            "bar_time": bar_time.strftime("%H:%M"),
            "scored_at": scored_at.strftime("%H:%M:%S"),
            "mode": mode,
            "decision": "NO_SIGNAL",
        }
    )
    return rec


def features_json(row) -> str:
    try:
        return json.dumps({k: (None if v != v else round(float(v), 5)) for k, v in dict(row).items()})
    except Exception:
        return ""


class SignalJournal:
    def __init__(self, logs_dir: str, mode: str):
        self.logs_dir = Path(logs_dir)
        self.mode = mode

    def path_for(self, day: str) -> Path:
        return self.logs_dir / f"signals_{self.mode.lower()}_{day}.csv"

    def write(self, record: dict) -> Optional[Path]:
        """Never raises: a journal failure must not stop trading, but it is logged."""
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            path = self.path_for(record.get("date") or "unknown")
            exists = path.exists()
            with path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                if not exists:
                    w.writeheader()
                w.writerow(record)
            return path
        except Exception:
            log.exception("Signal journal write failed")
            return None
