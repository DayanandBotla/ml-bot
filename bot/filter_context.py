"""
Phase 2 filter context (F2, F4, F5, F7, F8).

These values are NOT model features: they feed the optional no-trade filters only, so the model's
training data and bundle stay unchanged. Every column uses closed bars up to and including the bar
being scored (no look-ahead). All filters that read them default OFF and are unmeasured.
"""

from __future__ import annotations

from datetime import datetime, time as dt_time
from typing import Mapping, Optional

import numpy as np
import pandas as pd

CONTEXT_COLS = ["ret5_atr", "efficiency_ratio_10", "atr_pctile_100", "gap_pct", "dist_ema9"]


def build_filter_context(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if df.empty:
        return out
    eps = 1e-9
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().clip(lower=eps)

    # F2: how far price already moved over the last 5 bars, in ATRs (signed)
    out["ret5_atr"] = (close - close.shift(5)) / atr

    # F5: Kaufman efficiency ratio over 10 bars (1 = straight line, ~0 = chop)
    path = close.diff().abs().rolling(10, min_periods=10).sum()
    out["efficiency_ratio_10"] = ((close - close.shift(10)).abs() / path.clip(lower=eps)).clip(0.0, 1.0)

    # F5: where today's volatility sits in the last 100 bars (0..1)
    atr_pct = atr / close.clip(lower=eps)
    out["atr_pctile_100"] = atr_pct.rolling(100, min_periods=50).apply(
        lambda w: float((w[:-1] < w[-1]).mean()) if len(w) > 1 else np.nan, raw=True
    )

    # F8: opening gap of the session (first open vs previous session's last close), constant within a day
    day = pd.Series(df.index.date, index=df.index)
    first_open = df["open"].groupby(day).transform("first")
    last_close_by_day = close.groupby(day).last()
    prev_day_close = day.map(last_close_by_day.shift(1))
    out["gap_pct"] = (first_open / prev_day_close - 1.0).astype(float)

    # F4: signed distance from EMA9 (re-cross detection)
    ema9 = close.ewm(span=9, adjust=False).mean()
    out["dist_ema9"] = close - ema9
    return out


def recrossed_ema9_since(ctx: pd.DataFrame, since: Optional[datetime], loss_side: Optional[str]) -> Optional[bool]:
    """F4: after a losing LONG, has any closed bar since the loss closed below EMA9 (above, for SHORT)?"""
    if since is None or loss_side is None or ctx.empty or "dist_ema9" not in ctx:
        return None
    after = ctx.loc[ctx.index > pd.Timestamp(since), "dist_ema9"]
    if after.empty:
        return False
    return bool((after < 0).any()) if loss_side == "LONG" else bool((after > 0).any())


def is_index_expiry_day(ts: datetime, expiry_weekday: int) -> bool:
    """F8: approximate weekly expiry by weekday (holiday-shifted expiries are not detected)."""
    return ts.weekday() == int(expiry_weekday)


def evaluate_context_filters(
    side: str,
    ctx_row: Optional[Mapping[str, float]],
    cfg,
    bar_time: datetime,
    *,
    recrossed_ema9: Optional[bool] = None,
    option_ltp: Optional[float] = None,
    option_spread_pct: Optional[float] = None,
) -> tuple[bool, str]:
    """Returns (allowed, reason). Each check runs only if its flag is on."""
    t = bar_time.time()
    row = ctx_row or {}

    def val(k: str) -> Optional[float]:
        v = row.get(k) if hasattr(row, "get") else None
        if v is None:
            return None
        v = float(v)
        return None if np.isnan(v) else v

    if cfg.enable_time_window_filter:  # F7
        if t < cfg.filter_window_start or t > cfg.filter_window_end:
            return False, f"F7 outside {cfg.filter_window_start:%H:%M}-{cfg.filter_window_end:%H:%M}"

    if cfg.enable_gap_expiry_filter:  # F8
        gap = val("gap_pct")
        if gap is not None and abs(gap) > cfg.gap_skip_pct and t < cfg.gap_skip_until:
            return False, f"F8 gap {gap:+.2%} before {cfg.gap_skip_until:%H:%M}"
        if is_index_expiry_day(bar_time, cfg.expiry_weekday) and t >= cfg.expiry_day_cutoff:
            return False, f"F8 expiry day after {cfg.expiry_day_cutoff:%H:%M}"

    if cfg.enable_extension_filter:  # F2
        r = val("ret5_atr")
        if r is not None and ((side == "LONG" and r > cfg.max_ret5_atr) or (side == "SHORT" and r < -cfg.max_ret5_atr)):
            return False, f"F2 move already run ret5={r:+.2f} ATR"

    if cfg.enable_chop_filter:  # F5
        er = val("efficiency_ratio_10")
        if er is not None and er < cfg.min_efficiency_ratio:
            return False, f"F5 chop ER={er:.2f}"
        ap = val("atr_pctile_100")
        if ap is not None and ap < cfg.min_atr_pctile:
            return False, f"F5 low volatility pctile={ap:.2f}"

    if cfg.enable_ema9_recross_guard and recrossed_ema9 is False:  # F4
        return False, "F4 no EMA9 re-cross since last same-side loss"

    if cfg.enable_option_quality_filter:  # F6
        if option_spread_pct is not None and option_spread_pct > cfg.max_option_spread_pct:
            return False, f"F6 option spread {option_spread_pct:.2%}"
        if option_ltp is not None and 0 < option_ltp < cfg.min_option_premium:
            return False, f"F6 premium Rs{option_ltp:.2f} < Rs{cfg.min_option_premium:.0f}"

    return True, ""
