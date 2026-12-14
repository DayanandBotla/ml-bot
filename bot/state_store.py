"""
Crash-safe persistence of the execution engine's daily risk state and open position (H6).

The file is rewritten atomically (write temp + os.replace) on every state transition, so a crash or a
systemd restart mid-day restores: realized PnL, trades taken, consecutive losses, loss cooldown, the
kill-switch state and any open position with its broker stop order id.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, fields
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

_DT_FIELDS_POS = ("entry_time",)
_DT_FIELDS_STATS = ("last_loss_time",)


def _to_jsonable(v: Any) -> Any:
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    return v


def dump_state(path: str, *, state: str, stats: Any, position: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    stats_d = {k: _to_jsonable(v) for k, v in asdict(stats).items()}
    pos_d = None
    if position is not None:
        pos_d = {k: _to_jsonable(v) for k, v in asdict(position).items()}
        # monotonic clocks are meaningless across processes
        pos_d["last_sl_modify_monotonic"] = 0.0
        pos_d["sl_breach_since_monotonic"] = 0.0
    payload = {"version": 1, "saved_at": datetime.now().isoformat(), "state": state, "stats": stats_d, "position": pos_d}
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def load_state(path: str) -> Optional[dict]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def rebuild_stats(stats_cls, d: dict):
    kwargs = {}
    names = {f.name for f in fields(stats_cls)}
    for k, v in d.items():
        if k not in names:
            continue
        if k == "trading_day" and isinstance(v, str):
            v = date.fromisoformat(v)
        elif k in _DT_FIELDS_STATS and isinstance(v, str):
            v = datetime.fromisoformat(v)
        kwargs[k] = v
    return stats_cls(**kwargs)


def rebuild_position(pos_cls, d: dict):
    names = {f.name for f in fields(pos_cls)}
    kwargs = {}
    for k, v in d.items():
        if k not in names:
            continue
        if k in _DT_FIELDS_POS and isinstance(v, str):
            v = datetime.fromisoformat(v)
        kwargs[k] = v
    return pos_cls(**kwargs)
