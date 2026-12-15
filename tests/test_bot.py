from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from bot.backtest import simulate_on_scored_bars, simulate_spot_to_option_overlay
from bot.candle_aggregator import LiveCandleAggregator
from bot.config import BotConfig
from bot.execution_engine import BotState, ExecutionEngine
from bot.features import FEATURE_COLS, build_features
from bot.sahi_broker import BrokerAdapter, MarketFillResult, PaperBrokerAdapter, SahiBrokerAdapter, from_paise, to_paise
from bot.signal_filter import compute_position_qty, evaluate_signal_filters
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
            cost_model="NONE",
            sl_modify_min_interval_sec=0.0,
            paper_option_slippage_pct=0.0,  # this test checks SL/target arithmetic, not fill realism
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
        cost_model="NONE",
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


def test_sahi_order_ids_partial_fill_and_qty_validation(monkeypatch):
    cfg = BotConfig(mode="LIVE", symbol="NIFTY29DEC26C24500", qty=65, lot_size=65, freeze_quantity=130)
    adapter = SahiBrokerAdapter(cfg)

    class FakeAPI:
        def __init__(self):
            self.cancelled = []
            self.calls = 0

        def place_order(self, **kwargs):
            return {"order_ids": ["ORD-901"]}

        def get_order_detail(self, order_id):
            self.calls += 1
            if self.calls <= 10:
                return {"order_id": order_id, "status": "OpenPartial", "filled_qty": 65, "average_price": 20050}
            return {"order_id": order_id, "status": "Cancelled", "filled_qty": 65, "average_price": 20050}

        def get_trade_list_for_order(self, order_id):
            return {"trades": [{"qty": 65, "price": 20050}]}

        def cancel_order(self, order_id):
            self.cancelled.append(order_id)

    monkeypatch.setattr("time.sleep", lambda _: None)
    adapter.api = FakeAPI()
    res = adapter._place_and_verify_market_sync("NFO", "NIFTY29DEC26C24500", "LONG", 130, "I")
    assert res.order_id == "ORD-901"
    assert res.filled_qty == 65
    assert res.fill_price_inr == 200.50
    assert adapter.api.cancelled == ["ORD-901"]

    with pytest.raises(ValueError, match="freeze_quantity"):
        adapter._validate_order_qty(195)
    with pytest.raises(ValueError, match="lot_size"):
        adapter._validate_order_qty(50)


def test_execution_race_breakeven_failure_and_kill_switch_safety():
    class LiveRaceBroker(BrokerAdapter):
        is_live = True

        def __init__(self):
            self.exit_orders = 0
            self.fail_modify = True
            self.fail_exit = False
            self.sl_completed_on_race = False

        async def connect(self):
            return {}

        async def place_market_order(self, exchange_segment, symbol, side, qty, product):
            res = await self.place_market_order_verified(exchange_segment, symbol, side, qty, product)
            return res.order_id, res.fill_price_inr

        async def place_market_order_verified(self, exchange_segment, symbol, side, qty, product):
            if side == "SHORT":
                self.exit_orders += 1
                if self.fail_exit:
                    raise RuntimeError("Exit rejected")
            return MarketFillResult(order_id="MKT-1", fill_price_inr=200.0, filled_qty=qty)

        async def place_sl_order(self, exchange_segment, symbol, side, qty, trigger_price_inr, product, tick_size_inr=0.05):
            return "SL-1"

        async def modify_sl_order(self, sl_order_id, new_trigger_price_inr, tick_size_inr=0.05, exit_side="SHORT"):
            if self.fail_modify:
                raise RuntimeError("Rate limit")
            return True

        async def cancel_order(self, order_id):
            if self.sl_completed_on_race:
                raise RuntimeError("Already completed")
            return True

        async def search_instruments(self, query, segment=None, limit=25):
            return []

        async def get_order_status(self, order_id):
            if self.sl_completed_on_race:
                return {"order_id": order_id, "status": "COMPLETED", "filled_qty": 50, "avg_price_inr": 198.0}
            return {"order_id": order_id, "status": "OPEN", "filled_qty": 0, "avg_price_inr": 0.0}

        async def get_open_positions(self):
            return [{"symbol": "NIFTY_TEST", "net_qty": 50}]

    async def _run():
        cfg = BotConfig(
            mode="LIVE",
            symbol="NIFTY_TEST",
            qty=50,
            min_signal_prob=0.80,
            sl_pct=0.01,
            target_pct=0.02,
            breakeven_trigger_pct=0.005,
            brokerage_per_order_inr=0.0,
            statutory_cost_pct=0.0,
            cost_model="NONE",
            max_daily_loss_inr=100.0,
            enforce_session_hours=True,
        )
        broker = LiveRaceBroker()
        engine = ExecutionEngine(cfg, broker)
        t0 = datetime(2026, 11, 2, 10, 0, 0)

        assert await engine.on_signal("LONG", 0.85, t0) is True
        # 1. Failed modify_sl_order must NOT flip breakeven_locked=True
        await engine.on_tick(201.5, t0 + timedelta(seconds=5))
        assert engine.position.breakeven_locked is False

        # 2. If SL already filled on broker when TARGET_HIT tries to cancel SL, do NOT double-exit
        broker.sl_completed_on_race = True
        await engine.on_tick(204.5, t0 + timedelta(seconds=10))
        assert broker.exit_orders == 0
        assert engine.state == BotState.KILL_SWITCH  # -100 loss hits max_daily_loss_inr=100

        # 3. reset_kill_switch -> arm must block if daily loss limit was hit
        await engine.reset_kill_switch()
        assert await engine.arm() == "PAUSED"

        # 4. Failed market exit keeps position tracked in KILL_SWITCH (never FLAT)
        broker2 = LiveRaceBroker()
        broker2.fail_exit = True
        eng2 = ExecutionEngine(cfg, broker2)
        assert await eng2.on_signal("LONG", 0.85, t0) is True
        await eng2.on_broker_order_update({"order_id": "SL-1", "status": "REJECTED"})
        assert eng2.position is not None
        assert eng2.state == BotState.KILL_SWITCH

        # 5. Startup reconciliation detects untracked open broker position
        eng3 = ExecutionEngine(cfg, LiveRaceBroker())
        await eng3.reconcile_broker_state()
        assert eng3.state == BotState.KILL_SWITCH

    asyncio.run(_run())


def test_vwap_zero_volume_guard_and_quiet_bar_flush():
    df = _make_ohlcv(80)
    df.iloc[:5, df.columns.get_loc("volume")] = 0.0
    feat = build_features(df)
    assert np.isfinite(feat["dist_vwap_atr"].iloc[0])
    assert abs(feat["dist_vwap_atr"].iloc[0]) < 10.0

    agg = LiveCandleAggregator(timeframe_minutes=5)
    t0 = datetime(2026, 11, 2, 9, 15, 10)
    assert agg.add_tick(t0, 100.0, 50.0) is None
    assert agg.flush_if_due(datetime(2026, 11, 2, 9, 19, 59)) is None
    flushed = agg.flush_if_due(datetime(2026, 11, 2, 9, 20, 0))
    assert flushed is not None
    assert len(flushed) == 1
    assert agg.current_bar is None


def test_signal_filters_and_dynamic_sizing():
    cfg = BotConfig(
        qty=65,
        lot_size=65,
        freeze_quantity=260,
        sl_pct=0.005,
        enable_volume_filter=True,
        min_vol_zscore=-0.5,
        enable_trend_filter=True,
        enable_anti_fomo_filter=True,
        enable_reentry_guard=True,
        min_bars_after_sl=3,
        enable_spread_filter=True,
        max_spread_pct=0.002,
        max_tick_staleness_sec=15.0,
        enable_dynamic_sizing=True,
        max_risk_per_trade_inr=500.0,
    )
    good = {
        "vol_zscore_20": 0.4,
        "ema_spread_atr": 0.25,
        "dist_ema21_atr": 0.8,
        "range_atr_ratio": 1.1,
        "body_ratio": 0.45,
    }
    assert evaluate_signal_filters("LONG", 0.85, good, cfg, spread_pct=0.001, tick_age_sec=1.0).allowed is True
    assert evaluate_signal_filters("LONG", 0.85, {**good, "vol_zscore_20": -0.9}, cfg).reason == "Low-volume chop"
    assert evaluate_signal_filters("LONG", 0.85, {**good, "ema_spread_atr": -0.2}, cfg).reason == "Counter-trend LONG"
    assert evaluate_signal_filters("LONG", 0.85, {**good, "dist_ema21_atr": 2.8}, cfg).reason == "Extended move from EMA21"
    assert evaluate_signal_filters("LONG", 0.85, {**good, "body_ratio": 0.02}, cfg).reason == "Weak LONG candle close"
    assert (
        evaluate_signal_filters("LONG", 0.85, good, cfg, bars_since_last_loss=1, last_loss_side="LONG").reason
        == "Same-direction re-entry cooldown"
    )
    assert evaluate_signal_filters("LONG", 0.85, good, cfg, spread_pct=0.005).reason == "Wide bid-ask spread"
    assert evaluate_signal_filters("LONG", 0.85, good, cfg, tick_age_sec=20.0).reason == "Stale tick feed"

    # At price=200, sl_pct=0.005 -> stop_dist=1.0 INR, 1 lot=65 INR risk -> 500 // 65 = 7 lots -> cap 4 lots (260 freeze)
    assert compute_position_qty(200.0, cfg) == 260
    # At price=1000, stop_dist=5.0 INR -> 500 // (5*65) = 1 lot = 65
    assert compute_position_qty(1000.0, cfg) == 65


def test_spot_to_option_resolver_and_execution_routing():
    cfg = BotConfig(
        mode="PAPER",
        min_signal_prob=0.50,
        paper_option_slippage_pct=0.0,  # routing/level test; fill realism is tested in test_safety
        signal_underlying_mode=True,
        signal_instrument_id=10854,
        option_sl_pct=0.15,
        option_target_pct=0.25,
        option_breakeven_trigger_pct=0.12,
        option_trail_step_pct=0.08,
        brokerage_per_order_inr=0.0,
        statutory_cost_pct=0.0,
        cost_model="NONE",
        slippage_and_cost_pct=0.0,
    )
    adapter = SahiBrokerAdapter(cfg)

    class FakeOptionAPI:
        def get_option_expiries(self, uid):
            return {"expiries": ["2026-12-15", "2026-12-22"]}

        def get_option_chain(self, uid, expiry=None):
            return {
                "expiry": expiry,
                "last_price": 2591000,  # 25910.00
                "strikes": [
                    {
                        "strike": 2585000,
                        "ce": {"instrument_id": 101, "last_trade_price": 19500, "top_bid_price": 19450, "top_ask_price": 19550},
                        "pe": {"instrument_id": 102, "last_trade_price": 9500, "top_bid_price": 9450, "top_ask_price": 9550},
                    },
                    {
                        "strike": 2590000,
                        "ce": {"instrument_id": 201, "last_trade_price": 16000, "top_bid_price": 15950, "top_ask_price": 16050},
                        "pe": {"instrument_id": 202, "last_trade_price": 12000, "top_bid_price": 11950, "top_ask_price": 12050},
                    },
                    {
                        "strike": 2595000,
                        "ce": {"instrument_id": 301, "last_trade_price": 13000, "top_bid_price": 12950, "top_ask_price": 13050},
                        "pe": {"instrument_id": 302, "last_trade_price": 15000, "top_bid_price": 14950, "top_ask_price": 15050},
                    },
                ],
            }

        def get_instrument_by_id(self, iid):
            syms = {
                201: "NIFTY15DEC26C25900",
                202: "NIFTY15DEC26P25900",
                301: "NIFTY15DEC26C25950",
                102: "NIFTY15DEC26P25850",
            }
            return {"id": iid, "symbol": syms[iid], "segment": "NFO", "lot_size": 65, "tick_size": "0.05", "freeze_quantity": 1755}

    adapter.api = FakeOptionAPI()
    atm_pe = adapter._resolve_option_contract_sync(10854, "PE", strike_offset_steps=0, min_dte_days=0)
    assert atm_pe["symbol"] == "NIFTY15DEC26P25900"
    assert atm_pe["ltp_inr"] == 120.0
    otm_ce = adapter._resolve_option_contract_sync(10854, "CE", strike_offset_steps=1, min_dte_days=0)
    assert otm_ce["symbol"] == "NIFTY15DEC26C25950"

    async def _run():
        broker = PaperBrokerAdapter(cfg)
        broker.update_ltp(atm_pe["symbol"], 120.0)
        engine = ExecutionEngine(cfg, broker)
        t0 = datetime(2026, 12, 11, 10, 0, 0)
        assert await engine.on_signal(
            side="LONG",
            prob=0.55,
            now=t0,
            qty_override=65,
            trade_symbol=atm_pe["symbol"],
            trade_segment="NFO",
            trade_instrument_id=atm_pe["instrument_id"],
            trade_tick_size_inr=0.05,
            sl_pct_override=0.15,
            target_pct_override=0.25,
            be_trigger_override=0.12,
            trail_step_override=0.08,
            signal_direction="SHORT",
        )
        assert engine.position.sl_price == 102.0
        assert engine.position.target_price == 150.0
        # Spot ticks (id=10854) must be ignored for option SL/Target
        await engine.on_tick(25900.0, t0 + timedelta(seconds=5), instrument_id=10854)
        assert engine.state == BotState.IN_POSITION
        # Option tick hitting SL=102.0 closes PE and records last_loss_side="SHORT"
        await engine.on_tick(101.5, t0 + timedelta(seconds=10), instrument_id=atm_pe["instrument_id"])
        assert engine.state == BotState.FLAT
        assert engine.stats.last_loss_side == "SHORT"

    asyncio.run(_run())
    # Sanity check option overlay helper
    df = _make_ohlcv(80)
    p_l = pd.Series(0.0, index=df.index)
    p_l.iloc[60] = 0.9
    spot_rep = simulate_on_scored_bars(df, p_l, pd.Series(0.0, index=df.index), BotConfig(min_signal_prob=0.8))
    overlay = simulate_spot_to_option_overlay(spot_rep, cfg)
    assert overlay["trades"] == spot_rep.total_trades
    assert overlay["valid"] is False  # Rs200 "spot" is not index-like: flagged, never silently trusted

