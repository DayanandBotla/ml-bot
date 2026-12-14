from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from bot.config import BotConfig
from bot.filter_context import build_filter_context, evaluate_context_filters, recrossed_ema9_since


def _df(n=150, seed=0, drift=0.0):
    idx = pd.date_range("2026-12-14 09:15", periods=n, freq="5min")
    rng = np.random.default_rng(seed)
    c = 24000 + np.cumsum(rng.normal(drift, 5, n))
    return pd.DataFrame({"open": c, "high": c + 5, "low": c - 5, "close": c, "volume": 0.0}, index=idx)


def test_all_context_filters_default_off():
    cfg = BotConfig()
    ok, why = evaluate_context_filters("LONG", {"ret5_atr": 9, "efficiency_ratio_10": 0.0, "gap_pct": 0.05},
                                       cfg, datetime(2026, 12, 15, 9, 20), recrossed_ema9=False,
                                       option_ltp=5.0, option_spread_pct=0.5)
    assert ok and why == ""


def test_context_has_no_lookahead():
    df = _df()
    full = build_filter_context(df)
    part = build_filter_context(df.iloc[:100])
    pd.testing.assert_frame_equal(full.iloc[:100], part, check_freq=False)


def test_each_filter_triggers_only_when_enabled():
    t = datetime(2026, 12, 14, 11, 0)  # Monday
    base = {"ret5_atr": 0.2, "efficiency_ratio_10": 0.6, "atr_pctile_100": 0.5, "gap_pct": 0.0}
    assert evaluate_context_filters("LONG", {**base, "ret5_atr": 2.0}, BotConfig(enable_extension_filter=True), t)[1].startswith("F2")
    assert evaluate_context_filters("SHORT", {**base, "ret5_atr": 2.0}, BotConfig(enable_extension_filter=True), t)[0]
    assert evaluate_context_filters("LONG", {**base, "efficiency_ratio_10": 0.1}, BotConfig(enable_chop_filter=True), t)[1].startswith("F5")
    assert evaluate_context_filters("LONG", base, BotConfig(enable_ema9_recross_guard=True), t, recrossed_ema9=False)[1].startswith("F4")
    assert evaluate_context_filters("LONG", base, BotConfig(enable_option_quality_filter=True), t, option_ltp=40.0)[1].startswith("F6")
    assert evaluate_context_filters("LONG", base, BotConfig(enable_time_window_filter=True), datetime(2026, 12, 14, 9, 30))[1].startswith("F7")
    gap = {**base, "gap_pct": 0.01}
    assert evaluate_context_filters("LONG", gap, BotConfig(enable_gap_expiry_filter=True), datetime(2026, 12, 14, 9, 50))[1].startswith("F8")
    assert evaluate_context_filters("LONG", gap, BotConfig(enable_gap_expiry_filter=True), datetime(2026, 12, 14, 10, 30))[0]
    tue = datetime(2026, 12, 15, 13, 5)
    assert evaluate_context_filters("LONG", base, BotConfig(enable_gap_expiry_filter=True, expiry_weekday=1), tue)[1].startswith("F8")


def test_gap_and_recross():
    df = _df(n=150)
    df.loc[df.index.date == df.index[-1].date()] += 0  # single day -> gap is NaN
    ctx = build_filter_context(df)
    assert ctx["gap_pct"].isna().all()
    two = pd.concat([_df(n=75), _df(n=75, seed=2).set_index(pd.date_range("2026-12-15 09:15", periods=75, freq="5min")) + 200])
    ctx2 = build_filter_context(two)
    assert ctx2["gap_pct"].iloc[-1] == ctx2["gap_pct"].iloc[-50]
    assert not np.isnan(ctx2["gap_pct"].iloc[-1])
    assert recrossed_ema9_since(ctx2, two.index[10].to_pydatetime(), "LONG") in (True, False)
    assert recrossed_ema9_since(ctx2, None, "LONG") is None
