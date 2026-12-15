from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import pandas as pd
import pytest

from bot.config import BotConfig
from bot.execution_engine import BotState, ExecutionEngine
from bot.sahi_broker import PaperBrokerAdapter, SahiBrokerAdapter, sl_limit_price_inr
from tests.fakes import FakeLiveBroker

T0 = datetime(2026, 11, 3, 10, 0, 0)


def _cfg(**kw) -> BotConfig:
    base = dict(
        mode="LIVE",
        symbol="NIFTY_TEST",
        qty=65,
        min_signal_prob=0.5,
        sl_pct=0.15,
        target_pct=0.25,
        breakeven_trigger_pct=0.5,
        brokerage_per_order_inr=0.0,
        statutory_cost_pct=0.0,
        cost_model="NONE",
        max_daily_loss_inr=100000.0,
        max_consecutive_losses=5,
    )
    base.update(kw)
    return BotConfig(**base)


# ---------------------------------------------------------------- C1: SL-LMT stop
def test_sl_limit_price_buffer_direction():
    # SELL stop: limit below trigger by max(3 ticks, 2%)
    assert sl_limit_price_inr(100.0, "SHORT", 0.05, 0.02, 3) == 98.0
    assert sl_limit_price_inr(5.0, "SHORT", 0.05, 0.02, 3) == 4.85
    # BUY stop: limit above trigger
    assert sl_limit_price_inr(100.0, "LONG", 0.05, 0.02, 3) == 102.0


def test_live_adapter_places_sl_limit_on_options(monkeypatch):
    cfg = _cfg()
    adapter = SahiBrokerAdapter(cfg)
    captured = {}

    class FakeAPI:
        def place_order(self, **kwargs):
            captured.update(kwargs)
            return {"order_ids": ["SL-9"]}

        def get_order_detail(self, oid):
            return {"order_id": oid, "status": "Open"}

    monkeypatch.setattr("time.sleep", lambda _: None)
    adapter.api = FakeAPI()
    oid = adapter._place_sl_sync("NFO", "NIFTY26DEC24500CE", "SHORT", 65, 100.0, "I", 0.05)
    assert oid == "SL-9"
    assert captured["order_type"] == "SL-LMT"
    assert captured["trigger_price"] == 10000
    assert captured["price"] == 9800


def test_paper_adapter_rejects_sl_market_on_options():
    cfg = _cfg(mode="PAPER", sl_order_type="SL-MKT")
    paper = PaperBrokerAdapter(cfg)
    with pytest.raises(RuntimeError, match="blocked"):
        asyncio.run(paper.place_sl_order("NFO", "X", "SHORT", 65, 90.0, "I"))


def test_sl_limit_fallback_market_exits_when_limit_skipped():
    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        eng = ExecutionEngine(_cfg(sl_fallback_sec=0.0), broker)
        assert await eng.on_signal("LONG", 0.9, T0)
        # Price gaps through the 85.00 stop; broker SL-LMT still OPEN (limit skipped)
        await eng.on_tick(80.0, T0 + timedelta(seconds=30))
        assert eng.position is None
        assert broker.cancels == ["SL-1"]
        assert len(broker.market_orders) == 2  # entry + fallback exit
        assert eng.stats.trade_log[-1]["reason"] == "SL_LIMIT_FALLBACK"

    asyncio.run(_run())


# ---------------------------------------------------------------- C2: ambiguous entries
def test_entry_timeout_adopts_order_found_in_book(monkeypatch):
    cfg = _cfg()
    adapter = SahiBrokerAdapter(cfg)

    class FakeAPI:
        def __init__(self):
            self.book = [{"order_id": "OLD-1", "symbol": "OPT", "txn_type": "B", "qty": 65}]

        def get_order_list(self):
            return {"orders": list(self.book)}

        def place_order(self, **kwargs):
            # Request reached the broker, but the response was lost.
            self.book.append({"order_id": "NEW-7", "symbol": "OPT", "txn_type": "B", "qty": 65})
            raise TimeoutError("read timeout")

        def get_order_detail(self, oid):
            return {"order_id": oid, "status": "Completed", "filled_qty": 65, "average_price": 15000}

        def get_trade_list_for_order(self, oid):
            return {"trades": [{"qty": 65, "price": 15000}]}

    monkeypatch.setattr("time.sleep", lambda _: None)
    adapter.api = FakeAPI()
    res = adapter._place_and_verify_market_sync("NFO", "OPT", "LONG", 65, "I")
    assert res.order_id == "NEW-7"
    assert res.filled_qty == 65 and res.fill_price_inr == 150.0


def test_entry_timeout_with_no_order_in_book_is_not_placed(monkeypatch):
    from bot.sahi_broker import OrderNotPlaced

    adapter = SahiBrokerAdapter(_cfg())

    class FakeAPI:
        def get_order_list(self):
            return {"orders": []}

        def place_order(self, **kwargs):
            raise ConnectionError("connection reset")

    monkeypatch.setattr("time.sleep", lambda _: None)
    adapter.api = FakeAPI()
    with pytest.raises(OrderNotPlaced):
        adapter._place_and_verify_market_sync("NFO", "OPT", "LONG", 65, "I")


def test_poll_errors_after_placement_raise_unknown_not_failed(monkeypatch):
    from bot.sahi_broker import OrderStateUnknown

    adapter = SahiBrokerAdapter(_cfg())

    class FakeAPI:
        def get_order_list(self):
            return {"orders": []}

        def place_order(self, **kwargs):
            return {"order_ids": ["ORD-1"]}

        def get_order_detail(self, oid):
            raise RuntimeError("429")

    monkeypatch.setattr("time.sleep", lambda _: None)
    adapter.api = FakeAPI()
    with pytest.raises(OrderStateUnknown):
        adapter._place_and_verify_market_sync("NFO", "OPT", "LONG", 65, "I")


def test_engine_adopts_unknown_entry_and_places_stop():
    from bot.sahi_broker import OrderStateUnknown

    async def _run():
        broker = FakeLiveBroker()
        broker.entry_exception = OrderStateUnknown("lost", order_id="ORD-5")
        broker.open_positions = [{"symbol": "NIFTY_TEST", "net_qty": 65, "average_price": 12000}]
        eng = ExecutionEngine(_cfg(), broker)
        assert await eng.on_signal("LONG", 0.9, T0) is True
        assert eng.position is not None and eng.position.entry_price == 120.0
        assert len(broker.sl_orders) == 1

        broker2 = FakeLiveBroker()
        broker2.entry_exception = OrderStateUnknown("lost")
        eng2 = ExecutionEngine(_cfg(), broker2)
        assert await eng2.on_signal("LONG", 0.9, T0) is False
        assert eng2.state == BotState.KILL_SWITCH

    asyncio.run(_run())


def test_engine_protects_fill_with_missing_price():
    async def _run():
        broker = FakeLiveBroker(fill_price=0.0)
        eng = ExecutionEngine(_cfg(), broker)
        assert await eng.on_signal("LONG", 0.9, T0, ref_price=150.0) is True
        assert eng.position.entry_price == 150.0
        assert broker.sl_orders and broker.sl_orders[0]["trigger"] == 127.5

    asyncio.run(_run())


# ---------------------------------------------------------------- C3: no double exit
def test_unconfirmed_sl_cancel_never_sends_market_exit(monkeypatch):
    async def _no_sleep(_):
        return None

    monkeypatch.setattr("bot.execution_engine.asyncio.sleep", _no_sleep)

    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        eng = ExecutionEngine(_cfg(), broker)
        assert await eng.on_signal("LONG", 0.9, T0)
        broker.cancel_failures = 10  # cancel keeps failing, SL stays OPEN
        await eng.on_tick(126.0, T0 + timedelta(minutes=5))  # target 125
        assert len(broker.market_orders) == 1  # entry only: no exit while SL may be live
        assert eng.position is not None
        assert eng.state == BotState.KILL_SWITCH

    asyncio.run(_run())


def test_partially_filled_sl_exits_only_remaining_qty():
    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        eng = ExecutionEngine(_cfg(qty=130), broker)
        assert await eng.on_signal("LONG", 0.9, T0)

        async def cancel(order_id):
            broker.order_status[order_id] = {"order_id": order_id, "status": "CANCELLED", "filled_qty": 65, "avg_price_inr": 85.0}
            return True

        broker.cancel_order = cancel
        await eng.trigger_kill_switch(T0 + timedelta(minutes=1))
        assert broker.market_orders[-1]["qty"] == 65
        assert eng.position is None
        assert eng.stats.trade_log[-1]["exit"] == round((65 * 85.0 + 65 * 100.0) / 130, 2)

    asyncio.run(_run())


# ---------------------------------------------------------------- H13: flatten retries
def test_kill_switch_keeps_retrying_flatten_until_closed():
    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        eng = ExecutionEngine(_cfg(), broker)
        assert await eng.on_signal("LONG", 0.9, T0)
        broker.exit_exception = RuntimeError("exchange busy")
        await eng.trigger_kill_switch(T0 + timedelta(minutes=1))
        assert eng.state == BotState.KILL_SWITCH and eng.position is not None

        broker.exit_exception = None
        eng._flatten_next_mono = 0.0
        assert await eng.retry_flatten(T0 + timedelta(minutes=2)) is True
        assert eng.position is None
        assert eng.state == BotState.KILL_SWITCH  # entries stay locked
        assert eng.stats.trade_log[-1]["reason"] == "KILL_SWITCH_FLATTEN"

    asyncio.run(_run())


# ---------------------------------------------------------------- H6: restart restores risk state
def test_restart_restores_daily_risk_state_and_open_position(tmp_path):
    path = str(tmp_path / "state.json")
    now = datetime.now().replace(hour=10, minute=0, second=0, microsecond=0)

    async def _run():
        cfg = _cfg(mode="PAPER", max_consecutive_losses=5)
        from bot.sahi_broker import PaperBrokerAdapter

        paper = PaperBrokerAdapter(cfg)
        paper.update_ltp("NIFTY_TEST", 100.0)
        eng = ExecutionEngine(cfg, paper, state_path=path)
        assert await eng.on_signal("LONG", 0.9, now)
        await eng.on_tick(80.0, now + timedelta(minutes=1))  # stop-out, loss booked
        assert eng.stats.consecutive_losses == 1
        paper.update_ltp("NIFTY_TEST", 100.0)
        assert await eng.on_signal("LONG", 0.9, now + timedelta(minutes=20))

        # "Crash": new engine from the same file
        eng2 = ExecutionEngine(cfg, PaperBrokerAdapter(cfg), state_path=path)
        assert eng2.restore(now + timedelta(minutes=21)) is True
        assert eng2.stats.trades_taken == 2
        assert eng2.stats.consecutive_losses == 1
        assert eng2.stats.realized_pnl == eng.stats.realized_pnl
        assert eng2.state == BotState.IN_POSITION
        assert eng2.position.sl_order_id == eng.position.sl_order_id

    asyncio.run(_run())


def test_restored_position_missing_at_broker_halts(tmp_path):
    path = str(tmp_path / "state.json")
    now = datetime.now().replace(hour=10, minute=0, second=0, microsecond=0)

    async def _run():
        broker = FakeLiveBroker()
        eng = ExecutionEngine(_cfg(), broker, state_path=path)
        assert await eng.on_signal("LONG", 0.9, now)
        broker2 = FakeLiveBroker()
        broker2.order_status = {"SL-1": {"order_id": "SL-1", "status": "CANCELLED", "filled_qty": 0, "avg_price_inr": 0.0}}
        eng2 = ExecutionEngine(_cfg(), broker2, state_path=path)
        eng2.restore(now)
        await eng2.reconcile_broker_state()
        assert eng2.state == BotState.KILL_SWITCH

    asyncio.run(_run())


# ---------------------------------------------------------------- H7: handler errors are surfaced
def test_feed_runner_surfaces_handler_exceptions():
    from bot.sahi_broker import SahiFeedRunner

    errors: list[str] = []

    async def _run():
        loop = asyncio.get_running_loop()

        async def boom(*_a, **_k):
            raise ValueError("model exploded")

        runner = SahiFeedRunner(
            sahi_adapter=None, loop=loop, on_tick=boom, on_order_update=boom,
            on_status=lambda _s: None, on_error=errors.append,
        )
        await loop.run_in_executor(None, runner._submit, boom(), "Tick")
        await asyncio.sleep(0.05)

    asyncio.run(_run())
    assert errors and "model exploded" in errors[0]


# ---------------------------------------------------------------- H8: throttled SL polling
def test_sl_status_polling_is_throttled_beyond_stop():
    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        calls = {"n": 0}
        orig = broker.get_order_status

        async def counting(oid):
            calls["n"] += 1
            return await orig(oid)

        broker.get_order_status = counting
        eng = ExecutionEngine(_cfg(sl_fallback_sec=60.0, sl_status_poll_sec=1.0), broker)
        assert await eng.on_signal("LONG", 0.9, T0)
        for i in range(25):  # burst of ticks beyond the 85.00 stop
            await eng.on_tick(84.0, T0 + timedelta(seconds=i))
        assert calls["n"] == 1
        assert eng.position is not None  # still waiting on the broker SL-LMT

    asyncio.run(_run())


# ---------------------------------------------------------------- H12: REST token expiry
def test_rest_401_triggers_single_relogin_and_retry(monkeypatch):
    from sahiapi.sahi.exceptions import SahiAuthenticationException

    adapter = SahiBrokerAdapter(_cfg())

    class ExpiredAPI:
        def get_positions(self):
            raise SahiAuthenticationException("token expired", status=401)

    class FreshAPI:
        def get_positions(self):
            return {"positions": [{"symbol": "X", "net_qty": 65}]}

    adapter.api = ExpiredAPI()
    minted = []
    monkeypatch.setattr(adapter, "_mint_client", lambda: minted.append(1) or FreshAPI())
    rows = adapter._get_open_positions_sync()
    assert rows == [{"symbol": "X", "net_qty": 65}]
    assert minted == [1]


def test_token_staleness_follows_six_am_expiry():
    adapter = SahiBrokerAdapter(_cfg())
    adapter._last_login = datetime(2026, 12, 14, 9, 0)
    assert adapter.token_is_stale(datetime(2026, 12, 14, 14, 0)) is False
    assert adapter.token_is_stale(datetime(2026, 12, 15, 5, 59)) is False
    assert adapter.token_is_stale(datetime(2026, 12, 15, 8, 50)) is True


# ---------------------------------------------------------------- H5: itemized costs
def test_option_round_trip_costs_match_hand_calculation():
    from bot.costs import OPTION_RATES, round_trip_costs

    # 130 qty bought at 150, sold at 150: turnover 39,000
    c = round_trip_costs(19500.0, 19500.0, OPTION_RATES, 20.0)
    assert round(c.stt, 2) == 29.25          # 0.15% of sell premium
    assert round(c.exchange, 2) == 13.66     # 0.03503% of turnover
    assert abs(c.stamp - 0.585) < 1e-9     # 0.003% of buy
    assert round(c.gst, 2) == round((40 + c.exchange + c.sebi) * 0.18, 2)
    assert 92.0 < c.total < 94.0


def test_engine_books_itemized_option_costs():
    async def _run():
        broker = FakeLiveBroker(fill_price=150.0)
        cfg = _cfg(cost_model="ITEMIZED", brokerage_per_order_inr=20.0, qty=130)
        eng = ExecutionEngine(cfg, broker)
        assert await eng.on_signal("LONG", 0.9, T0, trade_segment="NFO", trade_symbol="NIFTY26DEC24500CE")
        await eng.trigger_kill_switch(T0 + timedelta(minutes=1))
        assert 92.0 < eng.stats.trade_log[-1]["fees_inr"] < 94.0

    asyncio.run(_run())


# ---------------------------------------------------------------- H1: exits match the label
def test_spot_mode_exits_on_spot_levels_and_time_stop():
    async def _run():
        cfg = _cfg(sl_pct=0.002, target_pct=0.003, option_disaster_sl_pct=0.35, label_horizon_bars=12, timeframe_minutes=5)
        broker = FakeLiveBroker(fill_price=150.0)
        eng = ExecutionEngine(cfg, broker)
        ok = await eng.on_signal(
            "LONG", 0.9, T0, trade_symbol="OPT_CE", trade_segment="NFO", trade_instrument_id=7,
            sl_pct_override=0.35, signal_direction="LONG", exit_mode="SPOT", spot_ref=25000.0,
        )
        assert ok
        pos = eng.position
        assert pos.spot_target == 25000.0 * 1.003 and pos.spot_sl == 25000.0 * 0.998
        assert pos.sl_price == 97.5  # option disaster stop, not the premium target logic
        await eng.on_tick(185.0, T0 + timedelta(minutes=1), instrument_id=7)  # +23% premium: no premium target in SPOT mode
        assert eng.position is not None
        await eng.on_underlying_tick(25080.0, T0 + timedelta(minutes=2))
        assert eng.position is None and eng.stats.trade_log[-1]["reason"] == "SPOT_TARGET"

        broker2 = FakeLiveBroker(fill_price=150.0)
        eng2 = ExecutionEngine(cfg, broker2)
        await eng2.on_signal("LONG", 0.9, T0, trade_symbol="OPT_PE", trade_segment="NFO", trade_instrument_id=8,
                             sl_pct_override=0.35, signal_direction="SHORT", exit_mode="SPOT", spot_ref=25000.0)
        await eng2.on_underlying_tick(25010.0, T0 + timedelta(minutes=30))
        assert eng2.position is not None
        await eng2.on_underlying_tick(25010.0, T0 + timedelta(minutes=60))  # 12 bars x 5 min
        assert eng2.position is None and eng2.stats.trade_log[-1]["reason"] == "TIME_STOP"

    asyncio.run(_run())


# ---------------------------------------------------------------- H2: EV gate
def test_ev_gate_raises_threshold_to_break_even():
    cfg = _cfg(min_signal_prob=0.35, sl_pct=0.002, target_pct=0.003, ev_cost_pct=0.0002, ev_margin=0.02)
    assert abs(cfg.breakeven_prob() - 0.44) < 1e-9
    assert abs(cfg.entry_threshold() - 0.46) < 1e-9
    cfg.enable_ev_gate = False
    assert cfg.entry_threshold() == 0.35

    async def _run():
        eng = ExecutionEngine(_cfg(min_signal_prob=0.35, sl_pct=0.002, target_pct=0.003), FakeLiveBroker())
        assert await eng.on_signal("LONG", 0.40, T0) is False  # below break-even: skipped
        assert await eng.on_signal("LONG", 0.47, T0) is True

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# H10 / M6 / M7 / M10: bar construction
# ---------------------------------------------------------------------------
def test_h10_merge_history_overrides_tick_bars_but_not_forming_bar():
    from datetime import datetime
    from bot.candle_aggregator import LiveCandleAggregator

    agg = LiveCandleAggregator(timeframe_minutes=5)
    agg.add_tick(datetime(2026, 12, 14, 9, 15, 0), 100.0)
    agg.add_tick(datetime(2026, 12, 14, 9, 17, 0), 101.0)
    closed = agg.add_tick(datetime(2026, 12, 14, 9, 20, 1), 102.0)
    assert closed is not None and closed["high"].iloc[-1] == 101.0

    rest = pd.DataFrame(
        {"open": [99.0, 102.0], "high": [105.0, 103.0], "low": [98.0, 101.0], "close": [101.5, 102.5], "volume": [0, 0]},
        index=pd.to_datetime(["2026-12-14 09:15", "2026-12-14 09:20"]),
    )
    changed = agg.merge_history(rest)
    assert changed == 1  # 09:20 is the forming bar and must not be touched
    df = agg.history_df()
    assert list(df.index) == [pd.Timestamp("2026-12-14 09:15")]
    assert df["high"].iloc[-1] == 105.0 and df["close"].iloc[-1] == 101.5
    assert agg.current_bar["datetime"] == datetime(2026, 12, 14, 9, 20)


def test_m7_flush_waits_for_grace():
    from datetime import datetime
    from bot.candle_aggregator import LiveCandleAggregator

    agg = LiveCandleAggregator(timeframe_minutes=5, flush_grace_sec=2.0)
    agg.add_tick(datetime(2026, 12, 14, 9, 15, 0), 100.0)
    assert agg.flush_if_due(datetime(2026, 12, 14, 9, 20, 1)) is None
    assert agg.flush_if_due(datetime(2026, 12, 14, 9, 20, 3)) is not None


def test_m10_first_bar_after_start_is_flagged_partial():
    from datetime import datetime
    from bot.candle_aggregator import LiveCandleAggregator

    agg = LiveCandleAggregator(timeframe_minutes=5)
    agg.add_tick(datetime(2026, 12, 14, 9, 17, 30), 100.0)
    agg.add_tick(datetime(2026, 12, 14, 9, 20, 0), 101.0)
    assert agg.last_closed_is_partial()
    agg.add_tick(datetime(2026, 12, 14, 9, 25, 0), 101.0)
    assert not agg.last_closed_is_partial()
    # REST copy repairs it
    agg2 = LiveCandleAggregator(timeframe_minutes=5)
    agg2.add_tick(datetime(2026, 12, 14, 9, 17, 30), 100.0)
    agg2.add_tick(datetime(2026, 12, 14, 9, 20, 0), 101.0)
    rest = pd.DataFrame({"open": [99.0], "high": [100.5], "low": [98.0], "close": [100.0], "volume": [0]},
                        index=pd.to_datetime(["2026-12-14 09:15"]))
    agg2.merge_history(rest)
    assert not agg2.last_closed_is_partial()


def test_h10_runtime_scores_on_rest_bar_and_waits_for_it(monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace
    from bot.main import BotRuntime

    rt = BotRuntime()
    rt.cfg.mode = "PAPER"
    rt.cfg.signal_underlying_mode = True
    rt.cfg.signal_instrument_id = 26000
    rt.cfg.rest_bar_wait_sec = 0.0
    rt.aggregator.add_tick(datetime(2026, 12, 14, 9, 15, 0), 100.0)
    closed = rt.aggregator.add_tick(datetime(2026, 12, 14, 9, 20, 0), 101.0)

    calls = []

    async def fake_hist(iid, tf, bars=30):
        calls.append(iid)
        return pd.DataFrame({"open": [99.0], "high": [110.0], "low": [90.0], "close": [100.0], "volume": [0]},
                            index=pd.to_datetime(["2026-12-14 09:15"]))

    rt.engine = SimpleNamespace(broker=SimpleNamespace(get_historical_candles=fake_hist))
    df, confirmed = asyncio.run(rt._refresh_closed_bars(closed))
    assert confirmed and calls == [26000]
    assert df["high"].iloc[-1] == 110.0

    async def missing(iid, tf, bars=30):
        return pd.DataFrame()

    rt.engine = SimpleNamespace(broker=SimpleNamespace(get_historical_candles=missing))
    df2, confirmed2 = asyncio.run(rt._refresh_closed_bars(closed))
    assert not confirmed2


# ---------------------------------------------------------------------------
# H11: journals
# ---------------------------------------------------------------------------
def test_h11_trade_journal_has_slippage_mfe_mae(tmp_path):
    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        eng = ExecutionEngine(_cfg(logs_dir=str(tmp_path)), broker)
        assert await eng.on_signal("LONG", 0.9, T0, ref_price=99.0)
        await eng.on_tick(110.0, T0 + timedelta(minutes=1))
        await eng.on_tick(95.0, T0 + timedelta(minutes=2))
        await eng.on_tick(126.0, T0 + timedelta(minutes=3))
        assert eng.position is None
        rec = eng.stats.trade_log[-1]
        assert rec["date"] == "2026-11-03"
        assert rec["signal_ref_price"] == 99.0 and rec["entry_slippage_inr"] == 1.0
        assert rec["mfe_per_unit"] == 26.0 and rec["mae_per_unit"] == 5.0
        assert list(tmp_path.glob("trades_*.csv"))

    asyncio.run(_run())


def test_h11_skip_reason_exposed_for_signal_journal():
    async def _run():
        eng = ExecutionEngine(_cfg(min_signal_prob=0.95), FakeLiveBroker(fill_price=100.0))
        assert await eng.on_signal("LONG", 0.6, T0) is False
        assert "threshold" in eng.last_skip_reason

    asyncio.run(_run())


def test_h11_signal_journal_writes_fixed_columns(tmp_path):
    import csv as _csv
    from bot.signal_journal import FIELDS, SignalJournal, new_record

    j = SignalJournal(str(tmp_path), "PAPER")
    r = new_record("PAPER", datetime(2026, 12, 14, 9, 20), datetime(2026, 12, 14, 9, 25, 3))
    r.update(decision="FILTERED", reason="x", long_prob=0.51)
    j.write(r)
    j.write(new_record("PAPER", datetime(2026, 12, 14, 9, 25), datetime(2026, 12, 14, 9, 30, 2)))
    rows = list(_csv.DictReader((tmp_path / "signals_paper_2026-12-14.csv").open()))
    assert len(rows) == 2 and list(rows[0].keys()) == FIELDS
    assert rows[0]["decision"] == "FILTERED" and rows[1]["decision"] == "NO_SIGNAL"


def test_m11_conflicting_signals_do_not_trade(tmp_path):
    from types import SimpleNamespace
    from bot.main import BotRuntime
    import numpy as np

    rt = BotRuntime()
    rt.cfg.mode = "SIMULATOR"
    rt.cfg.allow_short = True
    rt.cfg.min_signal_prob = 0.5
    rt.cfg.enable_ev_gate = False
    rt.signal_journal.logs_dir = tmp_path

    class Always:
        def predict_proba(self, X):
            return np.array([[0.1, 0.9]])

    rt.long_model = Always()
    rt.short_model = Always()
    called = []

    async def on_signal(*a, **k):
        called.append(a)
        return True

    rt.engine = SimpleNamespace(on_signal=on_signal, stats=SimpleNamespace(last_loss_time=None, last_loss_side=None))
    idx = pd.date_range("2026-12-14 09:15", periods=80, freq="5min")
    base = 24000 + np.cumsum(np.random.default_rng(1).normal(0, 5, len(idx)))
    df = pd.DataFrame({"open": base, "high": base + 5, "low": base - 5, "close": base + 1, "volume": 0.0}, index=idx)
    asyncio.run(rt._score_closed_candle(df, idx[-1].to_pydatetime()))
    assert called == []
    rows = list((tmp_path).glob("signals_*.csv"))
    assert rows and "conflicting" in rows[0].read_text()


# ---------------------------------------------------------------------------
# M2: sliced orders and broker-truth quantity
# ---------------------------------------------------------------------------
def test_m2_sliced_order_counts_every_slice(monkeypatch):
    adapter = SahiBrokerAdapter(_cfg())

    class FakeAPI:
        def place_order(self, **kwargs):
            return {"order_ids": ["A", "B"]}

        def get_order_detail(self, oid):
            return {"order_id": oid, "status": "Completed"}

        def get_trade_list_for_order(self, oid):
            return {"trades": [{"qty": 65, "price": 10000 if oid == "A" else 10200}]}

        def get_order_list(self):
            return {"orders": []}

    monkeypatch.setattr("time.sleep", lambda _: None)
    adapter.api = FakeAPI()
    res = adapter._place_and_verify_market_sync("NFO", "NIFTY26DEC24500CE", "LONG", 130, "I")
    assert res.filled_qty == 130 and res.fill_price_inr == 101.0
    assert res.order_ids == ("A", "B")


def test_m2_sl_covers_broker_net_qty():
    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        broker.open_positions = [{"symbol": "NIFTY_TEST", "net_qty": 130}]
        eng = ExecutionEngine(_cfg(), broker)
        assert await eng.on_signal("LONG", 0.9, T0)
        assert eng.position.qty == 130
        assert broker.sl_orders[0]["qty"] == 130

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# M3: breakeven covers costs
# ---------------------------------------------------------------------------
def test_m3_breakeven_stop_covers_costs():
    from bot.costs import breakeven_stop_price, trade_costs_inr

    cfg = _cfg(cost_model="ITEMIZED", brokerage_per_order_inr=20.0)
    be = breakeven_stop_price(cfg, "LONG", 150.0, 130, 0.05, segment="NFO", symbol="NIFTY26DEC24500CE")
    net = (be - 150.0) * 130 - trade_costs_inr(cfg, "LONG", 150.0, be, 130, segment="NFO", symbol="NIFTY26DEC24500CE")
    assert net > 0, (be, net)
    assert be > 150.0 + 0.05
    assert breakeven_stop_price(_cfg(), "LONG", 100.0, 65, 0.05) == 100.05
    assert breakeven_stop_price(_cfg(), "SHORT", 100.0, 65, 0.05) == 99.95


def test_m3_engine_lock_uses_cost_aware_price():
    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        eng = ExecutionEngine(_cfg(cost_model="ITEMIZED", brokerage_per_order_inr=20.0, breakeven_trigger_pct=0.05), broker)
        assert await eng.on_signal("LONG", 0.9, T0)
        await eng.on_tick(106.0, T0 + timedelta(minutes=1))
        assert eng.position.breakeven_locked
        assert eng.position.sl_price > 100.6  # ~0.7/unit costs on 65 x 100 with Rs20 brokerage per side
        rec_sl = eng.position.sl_price
        from bot.costs import trade_costs_inr
        assert (rec_sl - 100.0) * 65 > trade_costs_inr(eng.cfg, "LONG", 100.0, rec_sl, 65, "NFO", "NIFTY_TEST")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# M4: size from rupee risk
# ---------------------------------------------------------------------------
def test_m4_option_sizing_refuses_unknown_lot_and_over_cap():
    from bot.signal_filter import option_qty_for_risk

    cfg = _cfg(exit_mode="SPOT", sl_pct=0.002, enable_dynamic_sizing=True, max_risk_per_trade_inr=2000.0, qty=65)
    assert option_qty_for_risk(cfg, 150.0, 0, 0, 24000.0)[0] == 0
    # 0.5 * 24000 * 0.2% = 24/unit -> 1560/lot -> 1 lot under a 2000 cap
    qty, risk, _ = option_qty_for_risk(cfg, 150.0, 65, 1755, 24000.0)
    assert qty == 65 and abs(risk - 1560.0) < 1e-6
    cfg.max_risk_per_trade_inr = 1000.0
    qty, _, reason = option_qty_for_risk(cfg, 150.0, 65, 1755, 24000.0)
    assert qty == 0 and "MAX_RISK_PER_TRADE_INR" in reason
    # fixed qty mode still never guesses a lot
    cfg.enable_dynamic_sizing = False
    assert option_qty_for_risk(cfg, 150.0, 75, 0, 24000.0)[0] == 75


def test_m4_premium_mode_uses_option_stop():
    from bot.signal_filter import option_qty_for_risk

    cfg = _cfg(exit_mode="PREMIUM", option_sl_pct=0.15, enable_dynamic_sizing=True, max_risk_per_trade_inr=3000.0)
    qty, risk, _ = option_qty_for_risk(cfg, 100.0, 65, 0, 24000.0)
    assert qty == 195 and abs(risk - 15.0 * 195) < 1e-6


def test_m4_dynamic_sizing_does_not_force_a_lot():
    from bot.signal_filter import compute_position_qty

    cfg = _cfg(enable_dynamic_sizing=True, sl_pct=0.01, lot_size=65, max_risk_per_trade_inr=100.0)
    assert compute_position_qty(1000.0, cfg) == 0


def test_m5_daily_loss_counts_open_trade():
    async def _run():
        broker = FakeLiveBroker(fill_price=100.0)
        eng = ExecutionEngine(_cfg(max_daily_loss_inr=500.0, sl_pct=0.5), broker)
        assert await eng.on_signal("LONG", 0.9, T0)
        eng.stats.realized_pnl = -300.0
        await eng.on_tick(98.0, T0 + timedelta(minutes=1))  # open -130: total -430, still inside
        assert eng.position is not None
        await eng.on_tick(96.0, T0 + timedelta(minutes=2))  # open -260: total -560
        assert eng.position is None
        assert eng.state == BotState.KILL_SWITCH
        assert eng.stats.trade_log[-1]["reason"] == "DAILY_LOSS_LIMIT"

    asyncio.run(_run())


def test_m8_expiry_day_policy():
    assert _cfg(option_min_dte_days=0).effective_min_dte_days() == 1
    assert _cfg(option_min_dte_days=0, expiry_day_policy="ALLOW").effective_min_dte_days() == 0
    assert _cfg(option_min_dte_days=3).effective_min_dte_days() == 3


def test_m9_label_params_cannot_be_changed_from_ui():
    import pydantic
    from bot.main import UpdateConfigRequest

    with pytest.raises(pydantic.ValidationError):
        UpdateConfigRequest(sl_pct=0.004)
    with pytest.raises(pydantic.ValidationError):
        UpdateConfigRequest(target_pct=0.01)
    ok = UpdateConfigRequest(option_sl_pct=0.2, option_target_pct=0.3)
    assert ok.model_dump(exclude_none=True) == {"option_sl_pct": 0.2, "option_target_pct": 0.3}


# ---------------------------------------------------------------------------
# PAPER: live data only, simulated orders
# ---------------------------------------------------------------------------
def test_paper_never_calls_broker_order_endpoints(tmp_path):
    class ReaderOnly(SahiBrokerAdapter):
        """Market-data reader: any order or account call is a test failure."""

        def __init__(self, cfg):
            super().__init__(cfg)
            self.forbidden = []

        def _call(self, method, *a, **k):
            if method in ("place_order", "modify_order", "cancel_order", "get_order_detail",
                          "get_trade_list_for_order", "get_positions", "get_order_list"):
                self.forbidden.append(method)
                raise AssertionError(f"PAPER called broker endpoint {method}")
            return {}

    async def _run():
        cfg = _cfg(mode="PAPER", logs_dir=str(tmp_path), breakeven_trigger_pct=0.05)
        reader = ReaderOnly(cfg)
        reader.api = object()
        broker = PaperBrokerAdapter(cfg, sahi_reader=reader)
        broker.update_ltp("NIFTY26DEC24500CE", 100.0, 0.01)
        eng = ExecutionEngine(cfg, broker)
        assert await eng.on_signal(
            "LONG", 0.9, T0, trade_symbol="NIFTY26DEC24500CE", trade_segment="NFO", trade_instrument_id=0, ref_price=100.0
        )
        await eng.reconcile_broker_state()
        await eng.on_tick(108.0, T0 + timedelta(minutes=1))  # breakeven lock -> modify
        await eng.on_tick(130.0, T0 + timedelta(minutes=2))  # target -> cancel SL + market exit
        assert eng.position is None
        assert reader.forbidden == []
        rec = eng.stats.trade_log[-1]
        # entry: 100 + max(0.4% = 0.40, half spread 0.50, tick) = 100.50; exit: 130 - max(0.52, 0.65) = 129.35
        assert rec["entry"] == 100.5 and rec["exit"] == 129.35
        assert rec["entry_slippage_inr"] == 0.5
        assert list(tmp_path.glob("paper_trades_*.csv"))

    asyncio.run(_run())


def test_out_of_session_ticks_never_build_bars():
    from bot.candle_aggregator import LiveCandleAggregator
    from bot.main import MARKET_CLOSE, MARKET_OPEN

    agg = LiveCandleAggregator(timeframe_minutes=5)
    agg.session = (MARKET_OPEN, MARKET_CLOSE)
    d = datetime(2026, 12, 15)
    # pre-open ticks (flat 08:10-09:14) are ignored
    for m in range(0, 60, 5):
        assert agg.add_tick(d.replace(hour=8, minute=10 + m // 5), 100.0) is None
    assert agg.current_bar is None
    agg.add_tick(d.replace(hour=9, minute=15), 101.0)
    closed = agg.add_tick(d.replace(hour=9, minute=20), 102.0)
    assert list(closed.index) == [pd.Timestamp("2026-12-15 09:15")]
    # post-close ticks are ignored too
    assert agg.add_tick(d.replace(hour=15, minute=31), 103.0) is None
    # REST warm-up and refresh drop out-of-session candles
    idx = pd.to_datetime(["2026-12-14 15:25", "2026-12-14 15:30", "2026-12-15 09:10", "2026-12-15 09:15"])
    df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 0.0}, index=idx)
    agg2 = LiveCandleAggregator(timeframe_minutes=5)
    agg2.session = (MARKET_OPEN, MARKET_CLOSE)
    assert agg2.preload_history(df) == 2
    assert list(agg2.history_df().index) == [pd.Timestamp("2026-12-14 15:25"), pd.Timestamp("2026-12-15 09:15")]
