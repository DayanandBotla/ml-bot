"""
Model provenance checks (C5): refuse to trade PAPER/LIVE on a model trained on synthetic data, on a different
instrument, with different label parameters than the running config, or (LIVE) on too little history.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def _norm(sym: str) -> str:
    return "".join(ch for ch in str(sym or "").upper() if ch.isalnum())


def read_sidecar_meta(csv_path: str) -> dict:
    """Metadata written next to a CSV by the fetch/generate scripts (<csv>.meta.json)."""
    p = Path(str(csv_path) + ".meta.json")
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def expected_signal_symbol(cfg) -> str:
    return cfg.signal_symbol if cfg.signal_underlying_mode else cfg.symbol


def validate_bundle(bundle: Optional[dict], cfg, mode: Optional[str] = None) -> tuple[list[str], list[str]]:
    """Returns (blocking_problems, warnings) for running `bundle` under `cfg` in `mode`."""
    mode = (mode or cfg.mode).upper()
    blocking: list[str] = []
    warnings: list[str] = []
    if not bundle:
        return ["no model loaded"], warnings
    meta = bundle.get("meta") or {}
    strict = mode in ("PAPER", "LIVE")

    def problem(msg: str) -> None:
        (blocking if strict else warnings).append(msg)

    if not meta:
        problem("model has no provenance metadata (trained by an older version) -> retrain")
        return blocking, warnings
    if meta.get("synthetic"):
        problem(f"model was trained on SYNTHETIC data ({meta.get('source_csv')})")
    want = _norm(expected_signal_symbol(cfg))
    got = _norm(meta.get("instrument", ""))
    if not got or got == "UNKNOWN":
        problem("model's training instrument is unknown (pass --instrument or use fetch_sahi_history output)")
    elif got != want:
        problem(f"model trained on {meta.get('instrument')!r} but the bot signals on {expected_signal_symbol(cfg)!r}")
    for key, cur in (("sl_pct", cfg.sl_pct), ("target_pct", cfg.target_pct)):
        if bundle.get(key) is not None and abs(float(bundle[key]) - float(cur)) > 1e-9:
            problem(f"label {key}={bundle[key]} differs from config {cur} -> retrain or restore the config")
    hb = bundle.get("horizon_bars")
    if hb is not None and int(hb) != int(cfg.label_horizon_bars):
        problem(f"label horizon {hb} bars differs from LABEL_HORIZON_BARS={cfg.label_horizon_bars}")
    days = int(meta.get("trading_days") or 0)
    if days < cfg.min_training_days:
        msg = f"model trained on only {days} trading days (< MIN_TRAINING_DAYS={cfg.min_training_days})"
        if mode == "LIVE":
            blocking.append(msg)
        else:
            warnings.append(msg + "; results are not statistically meaningful")
    return blocking, warnings
