from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.config import BotConfig
from bot.train_model import purged_three_way, train_single_side, wilson_interval


def _synthetic(n_days: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2026-01-05") + pd.Timedelta(days=d)
        px = 25000.0
        for b in range(75):
            ts = day + pd.Timedelta(hours=9, minutes=15 + 5 * b)
            r = rng.normal(0, 0.0012)
            o, c = px, px * (1 + r)
            rows.append((ts, o, max(o, c) * 1.0006, min(o, c) * 0.9994, c, 0.0))
            px = c
    return pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"]).set_index("datetime")


def test_purged_three_way_slices_are_disjoint_and_ordered():
    idx = np.arange(1000)
    tr, es, cal = purged_three_way(idx, purge=12)
    assert tr[-1] < es[0] - 11 and es[-1] < cal[0] - 11
    assert len(set(tr) & set(es)) == 0 and len(set(es) & set(cal)) == 0


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(45, 100)
    assert 0.35 < lo < 0.45 < hi < 0.55
    assert wilson_interval(0, 0) == (None, None)


def test_training_keeps_untouched_holdout(tmp_path):
    cfg = BotConfig(sl_pct=0.002, target_pct=0.003, min_signal_prob=0.3)
    rep = train_single_side(_synthetic(), cfg, "LONG", str(tmp_path / "m.joblib"), horizon_bars=12)
    import joblib

    bundle = joblib.load(tmp_path / "m.joblib")
    assert bundle["holdout_start"] == rep["holdout_start"]
    assert pd.Timestamp(bundle["holdout_start"]) > pd.Timestamp("2026-01-25")
    assert "holdout" in rep and rep["holdout"]["val_bars"] > 0


def test_index_data_without_volume_drops_volume_features(tmp_path):
    from bot.features import VOLUME_FEATURES, select_feature_cols

    df = _synthetic(10)
    assert not set(VOLUME_FEATURES) & set(select_feature_cols(df))
    df2 = df.copy()
    df2["volume"] = 1000.0
    assert set(VOLUME_FEATURES) <= set(select_feature_cols(df2))

    cfg = BotConfig(sl_pct=0.002, target_pct=0.003, min_signal_prob=0.3)
    rep = train_single_side(_synthetic(), cfg, "LONG", str(tmp_path / "m.joblib"), horizon_bars=12)
    assert "vol_zscore_20" not in rep["feature_cols"]


def test_volume_filter_ignored_when_volume_invalid():
    from bot.signal_filter import evaluate_signal_filters

    cfg = BotConfig(enable_volume_filter=True, min_vol_zscore=-0.5, enable_trend_filter=False,
                    enable_spread_filter=False, enable_reentry_guard=False)
    row = {"vol_zscore_20": -3.0, "ema_spread_atr": 0.5, "dist_ema21_atr": 0.5, "range_atr_ratio": 1.0, "body_ratio": 0.5}
    assert evaluate_signal_filters("LONG", 0.6, row, cfg).allowed is False
    assert evaluate_signal_filters("LONG", 0.6, row, cfg, volume_valid=False).allowed is True


def _bundle(**meta_kw):
    meta = {"synthetic": False, "instrument": "NIFTY 50", "trading_days": 250, "source_csv": "x.csv"}
    meta.update(meta_kw)
    return {"model": object(), "sl_pct": 0.002, "target_pct": 0.003, "horizon_bars": 12, "meta": meta}


def _guard_cfg(mode="PAPER"):
    return BotConfig(mode=mode, signal_underlying_mode=True, signal_symbol="NIFTY 50", sl_pct=0.002,
                     target_pct=0.003, label_horizon_bars=12, min_training_days=120)


def test_model_guard_blocks_synthetic_wrong_instrument_and_label_mismatch():
    from bot.model_guard import validate_bundle

    assert validate_bundle(_bundle(), _guard_cfg())[0] == []
    assert any("SYNTHETIC" in m for m in validate_bundle(_bundle(synthetic=True), _guard_cfg())[0])
    assert any("signals on" in m for m in validate_bundle(_bundle(instrument="BANKNIFTY"), _guard_cfg())[0])
    b = _bundle()
    b["sl_pct"] = 0.004
    assert any("sl_pct" in m for m in validate_bundle(b, _guard_cfg())[0])
    legacy = {"model": object()}
    assert validate_bundle(legacy, _guard_cfg())[0]
    # SIMULATOR only warns
    blocking, warnings = validate_bundle(_bundle(synthetic=True), _guard_cfg("SIMULATOR"))
    assert blocking == [] and warnings


def test_model_guard_short_history_blocks_live_warns_paper():
    from bot.model_guard import validate_bundle

    short = _bundle(trading_days=35)
    assert validate_bundle(short, _guard_cfg("PAPER"))[0] == []
    assert validate_bundle(short, _guard_cfg("PAPER"))[1]
    assert validate_bundle(short, _guard_cfg("LIVE"))[0]


def test_engine_refuses_arm_and_entries_when_model_blocked():
    import asyncio
    from bot.execution_engine import BotState, ExecutionEngine
    from tests.fakes import FakeLiveBroker

    async def _run():
        eng = ExecutionEngine(BotConfig(mode="PAPER", min_signal_prob=0.5), FakeLiveBroker())
        eng.entry_block_reason = "model was trained on SYNTHETIC data"
        eng.state = BotState.PAUSED
        assert await eng.arm() == "PAUSED"
        eng.state = BotState.FLAT
        assert await eng.on_signal("LONG", 0.99, pd.Timestamp("2026-11-03 10:00").to_pydatetime()) is False

    asyncio.run(_run())


def test_train_all_records_provenance(tmp_path, monkeypatch):
    from bot import train_model

    csv = tmp_path / "nifty50_5m.csv"
    _synthetic(30).reset_index().to_csv(csv, index=False)
    (tmp_path / "nifty50_5m.csv.meta.json").write_text('{"synthetic": false, "source": "SAHI", "instrument": "NIFTY 50"}')
    monkeypatch.setenv("SL_PCT", "0.002")
    monkeypatch.setenv("TARGET_PCT", "0.003")
    orig = BotConfig.__init__

    def patched(self, *a, **k):
        orig(self, *a, **k)
        self.long_model_path = str(tmp_path / "l.joblib")
        self.short_model_path = str(tmp_path / "s.joblib")
        self.validation_report_path = str(tmp_path / "r.json")

    monkeypatch.setattr(BotConfig, "__init__", patched)
    rep = train_model.train_all(str(csv), horizon_bars=12, include_short=False)
    assert rep["meta"]["instrument"] == "NIFTY 50" and rep["meta"]["synthetic"] is False
    assert rep["meta"]["trading_days"] == 30


def test_option_overlay_is_path_dependent_and_scale_aware():
    from datetime import datetime as dt
    from bot.backtest import BacktestReport, simulate_spot_to_option_overlay

    idx = pd.date_range("2026-11-03 10:00", periods=6, freq="5min")
    spot = pd.DataFrame(
        {"open": [25000, 25000, 24700, 24900, 25060, 25075], "high": [25010, 25010, 24750, 24950, 25080, 25080],
         "low": [24990, 24990, 24600, 24880, 25050, 25070], "close": [25000, 24990, 24700, 24950, 25075, 25075],
         "volume": 0.0}, index=idx)
    trade = {"entry_time": "2026-11-03 10:00:00", "exit_time": "2026-11-03 10:25:00", "side": "LONG",
             "entry": 25000.0, "exit": 25075.0, "ml_prob_pct": 60.0, "reason": "SPOT_TARGET"}
    rep = BacktestReport(**{f: None for f in BacktestReport.__dataclass_fields__ if f not in ("trades",)}, trades=[trade])
    cfg = BotConfig(signal_underlying_mode=True, exit_mode="SPOT", option_disaster_sl_pct=0.35, cost_model="NONE")
    endpoints = simulate_spot_to_option_overlay(rep, cfg)
    with_path = simulate_spot_to_option_overlay(rep, cfg, spot_df=spot)
    assert endpoints["valid"] is True
    assert endpoints["mapped_trades"][0]["pnl"] > 0                       # endpoints alone look like a win
    assert with_path["mapped_trades"][0]["reason"] == "OPTION_DISASTER_STOP"  # the -400pt dip hit the stop first
    assert with_path["mapped_trades"][0]["pnl"] < 0


def _bt_frame(n=80):
    import numpy as np
    idx = pd.date_range("2026-12-14 09:15", periods=n, freq="5min")
    base = 24000 + np.cumsum(np.random.default_rng(3).normal(0, 3, n))
    return pd.DataFrame({"open": base, "high": base + 4, "low": base - 4, "close": base, "volume": 0.0}, index=idx)


def _bt_cfg(**kw):
    from bot.config import BotConfig
    base = dict(mode="SIMULATOR", signal_underlying_mode=False, cost_model="NONE", enforce_session_hours=False,
                min_signal_prob=0.5, enable_ev_gate=False, sl_pct=0.002, target_pct=0.003,
                slippage_and_cost_pct=0.001, min_history_bars=30, enable_time_stop=False, allow_short=True,
                breakeven_trigger_pct=0.5)
    base.update(kw)
    return BotConfig(**base)


def test_m1_backtest_sl_exit_pays_slippage():
    import numpy as np
    from bot.backtest import simulate_on_scored_bars

    df = _bt_frame()
    j = 50
    entry_open = df["open"].iloc[j + 1]
    df.iloc[j + 2, df.columns.get_loc("low")] = entry_open * 0.99  # crash through the stop
    lp = pd.Series(np.nan, index=df.index)
    lp.iloc[j] = 0.99
    sp = pd.Series(np.nan, index=df.index)
    rep = simulate_on_scored_bars(df, lp, sp, _bt_cfg())
    t = [t for t in rep.trades if t["reason"] == "SL_HIT"][0]
    stop_px = min(t["final_sl"], df["open"].iloc[j + 2])
    assert t["exit"] == round(stop_px * (1 - 0.001), 2)


def test_m11_backtest_skips_conflicting_signals():
    import numpy as np
    from bot.backtest import simulate_on_scored_bars

    df = _bt_frame()
    both = pd.Series(np.nan, index=df.index)
    both.iloc[50] = 0.9
    rep = simulate_on_scored_bars(df, both, both.copy(), _bt_cfg())
    assert rep.trades == []
