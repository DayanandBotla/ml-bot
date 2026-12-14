from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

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
