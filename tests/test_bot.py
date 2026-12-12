from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from bot.backtest import simulate_on_scored_bars
from bot.candle_aggregator import LiveCandleAggregator
from bot.config import BotConfig
from bot.execution_engine import BotState, ExecutionEngine
from bot.features import FEATURE_COLS, build_features
from bot.sahi_broker import PaperBrokerAdapter, from_paise, to_paise
from bot.train_model import create_triple_barrier_labels


def _make_ohlcv(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    base = datetime(2026, 11, 2, 9, 15)
    idx = [base + timedelta(minutes=5 * i) for i in range(n)]
    close = 200.0 + np.cumsum(rng.normal(0.05, 0.8, size=n))
    open_ = np.roll(close, 1)
    open_[0] = 200.0
    high = np.maximum(open_, close) + np.abs(rng.normal(0.3, 0.2, size=n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.3, 0.2, size=n))
    vol = rng.integers(5000, 20000, size=n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=pd.DatetimeIndex(idx))


def test_paise_and_tick_snapping():
    assert to_paise(249.53, 0.05) == 24955
    assert to_paise(249.52, 0.05) == 24950
    assert from_paise(24955) == 249.55
    assert to_paise(0.01, 0.05) == 5


def test_zero_lookahead_feature_parity():
    df = _make_ohlcv(100)
    full = build_features(df)
    truncated = build_features(df.iloc[:80])

    row_full = full[FEATURE_COLS].iloc[79].to_numpy()
    row_trunc = truncated[FEATURE_COLS].iloc[79].to_numpy()
    np.testing.assert_allclose(row_full, row_trunc, rtol=1e-9, atol=1e-9)


def test_triple_barrier_same_bar_tie_is_loss():
    idx = pd.DatetimeIndex([datetime(2026, 11, 2, 9, 15) + timedelta(minutes=5 * i) for i in range(20)])
    df = pd.DataFrame(
        {
            "open": [100.0] * 20,
            "high": [100.0, 105.0] + [100.0] * 18,
            "low": [100.0, 95.0] + [100.0] * 18,
            "close": [100.0] * 20,
            "volume": [1000.0] * 20,
        },
        index=idx,
    )
    labels = create_triple_barrier_labels(df, sl_pct=0.01, target_pct=0.01, cost_pct=0.0, horizon_bars=5, side="LONG")
    assert labels.iloc[0] == 0.0


def test_candle_aggregator_emits_strictly_on_close():
    agg = LiveCandleAggregator(timeframe_minutes=5)
    t0 = datetime(2026, 11, 2, 9, 15, 10)
    assert agg.add_tick(t0, 100.0, 10) is None
    assert agg.add_tick(t0 + timedelta(minutes=2), 102.0, 20) is None
    assert agg.add_tick(t0 + timedelta(minutes=4), 99.0, 15) is None

    closed = agg.add_tick(datetime(2026, 11, 2, 9, 20, 1), 101.0, 5)
    assert closed is not None
    assert len(closed) == 1
    bar = closed.iloc[0]
    assert bar["open"] == 100.0
    assert bar["high"] == 102.0
    assert bar["low"] == 99.0
    assert bar["close"] == 99.0
    assert bar["volume"] == 45.0


def test_execution_discipline_breakeven_trail_and_kill_switch():
    async def _run():
        cfg = BotConfig(
            mode="SIMULATOR",
            symbol="NIFTY_TEST",
            qty=50,
            min_signal_prob=0.80,
            sl_pct=0.01,
            target_pct=0.02,
            breakeven_trigger_pct=0.008,
            trail_step_pct=0.004,
            slippage_and_cost_pct=0.0,
            brokerage_per_order_inr=0.0,
            statutory_cost_pct=0.0,
            sl_modify_min_interval_sec=0.0,
            max_consecutive_losses=2,
            cooldown_seconds_after_loss=600,
            enforce_session_hours=True,
        )
        broker = PaperBrokerAdapter(cfg)
        engine = ExecutionEngine(cfg, broker)
        t_open = datetime(2026, 11, 2, 10, 0, 0)

        await engine.on_tick(200.0, t_open)

        assert await engine.on_signal("LONG", 0.72, t_open) is False
        assert engine.state == BotState.FLAT

        assert await engine.on_signal("LONG", 0.85, t_open) is True
        assert engine.state == BotState.IN_POSITION
        assert engine.position.sl_price == 198.0
        assert engine.position.target_price == 204.0

        await engine.on_tick(202.0, t_open + timedelta(seconds=10))
        assert engine.position.breakeven_locked is True
        assert engine.position.sl_price >= 200.0

        await engine.on_tick(203.0, t_open + timedelta(seconds=20))
        assert engine.position.sl_price > 201.5

        await engine.on_tick(204.0, t_open + timedelta(seconds=30))
        assert engine.state == BotState.FLAT
        assert engine.stats.wins == 1
        assert engine.stats.realized_pnl == pytest.approx(200.0, abs=1.0)

        await engine.trigger_kill_switch(t_open + timedelta(seconds=40))
        assert engine.state == BotState.KILL_SWITCH

    asyncio.run(_run())


def test_backtest_conservative_tiebreak_and_daily_guardrails():
    # Build 70 bars across 2 trading days: Day 1 has 65 bars (60 warm-up + 5 trading bars), Day 2 has 5 bars
    day1 = [datetime(2026, 11, 2, 9, 15) + timedelta(minutes=5 * i) for i in range(65)]
    day2 = [datetime(2026, 11, 3, 10, 0) + timedelta(minutes=5 * i) for i in range(5)]
    idx = pd.DatetimeIndex(day1 + day2)
    n = len(idx)

    opens = np.full(n, 100.0)
    highs = np.full(n, 100.5)
    lows = np.full(n, 99.5)
    closes = np.full(n, 100.0)
    vols = np.full(n, 1000.0)

    # Bar 60 closes with signal -> enters at Bar 61 open (100.0)
    # Bar 61 hits BOTH SL (99.0) and Target (102.0) -> conservative tie-break MUST pick SL_HIT
    highs[61] = 103.0
    lows[61] = 98.5

    # Bar 62 signals again on Day 1 -> must be skipped because max_consecutive_losses=1 halted Day 1
    highs[63] = 103.0

    # Day 2: Bar 65 signals -> enters at Bar 66 open (100.0) because daily guard resets on Day 2
    # Bar 66 rallies to 101.0 (locks breakeven > 100.0), Bar 67 hits Target (102.0)
    highs[66] = 101.0
    lows[66] = 99.8
    highs[67] = 102.5
    lows[67] = 100.5

    df = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)
    p_long = pd.Series(0.1, index=idx)
    p_long.iloc[60] = 0.90
    p_long.iloc[62] = 0.90
    p_long.iloc[65] = 0.90
    p_short = pd.Series(0.0, index=idx)

    cfg = BotConfig(
        mode="SIMULATOR",
        qty=10,
        min_signal_prob=0.80,
        sl_pct=0.01,
        target_pct=0.02,
        breakeven_trigger_pct=0.008,
        trail_step_pct=0.004,
        slippage_and_cost_pct=0.0,
        brokerage_per_order_inr=0.0,
        statutory_cost_pct=0.0,
        max_consecutive_losses=1,
        cooldown_seconds_after_loss=0,
        enforce_session_hours=True,
    )

    rep = simulate_on_scored_bars(df, p_long, p_short, cfg)
    assert rep.total_trades == 2
    assert rep.trades[0]["reason"] == "SL_HIT"
    assert rep.trades[0]["pnl"] == -10.0
    assert rep.skipped_signals.get("Daily kill switch active", 0) == 1
    assert rep.trades[1]["reason"] == "TARGET_HIT"
    assert rep.trades[1]["breakeven_locked"] is True
    assert rep.trades[1]["pnl"] == 20.0
    assert rep.net_pnl_inr == 10.0

