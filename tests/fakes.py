"""Shared fake brokers for execution/state tests."""
from __future__ import annotations

from typing import Optional

from bot.sahi_broker import BrokerAdapter, MarketFillResult


class FakeLiveBroker(BrokerAdapter):
    """Scriptable live-like broker: every call is recorded, failures are injected per test."""

    is_live = True

    def __init__(self, fill_price: float = 100.0):
        self.fill_price = fill_price
        self.market_orders: list[dict] = []
        self.sl_orders: list[dict] = []
        self.modifies: list[tuple] = []
        self.cancels: list[str] = []
        self.cancel_failures = 0          # number of cancel calls that raise before succeeding
        self.order_status: dict[str, dict] = {}
        self.open_positions: list[dict] = []
        self.order_book: list[dict] = []
        self.entry_exception: Optional[Exception] = None
        self.exit_exception: Optional[Exception] = None
        self.sl_exception: Optional[Exception] = None
        self._n = 0

    async def connect(self):
        return {}

    async def place_market_order(self, exchange_segment, symbol, side, qty, product):
        res = await self.place_market_order_verified(exchange_segment, symbol, side, qty, product)
        return res.order_id, res.fill_price_inr

    async def place_market_order_verified(self, exchange_segment, symbol, side, qty, product):
        self._n += 1
        self.market_orders.append({"symbol": symbol, "side": side, "qty": qty, "segment": exchange_segment})
        is_exit = len(self.market_orders) > 1 or bool(self.sl_orders)
        if is_exit and self.exit_exception is not None:
            raise self.exit_exception
        if not is_exit and self.entry_exception is not None:
            raise self.entry_exception
        return MarketFillResult(order_id=f"MKT-{self._n}", fill_price_inr=self.fill_price, filled_qty=qty)

    async def place_sl_order(self, exchange_segment, symbol, side, qty, trigger_price_inr, product, tick_size_inr=0.05):
        if self.sl_exception is not None:
            raise self.sl_exception
        oid = f"SL-{len(self.sl_orders) + 1}"
        self.sl_orders.append({"oid": oid, "side": side, "qty": qty, "trigger": trigger_price_inr})
        self.order_status[oid] = {"order_id": oid, "status": "OPEN", "filled_qty": 0, "avg_price_inr": 0.0}
        return oid

    async def modify_sl_order(self, sl_order_id, new_trigger_price_inr, tick_size_inr=0.05, exit_side="SHORT"):
        self.modifies.append((sl_order_id, new_trigger_price_inr, exit_side))
        return True

    async def cancel_order(self, order_id):
        self.cancels.append(order_id)
        if self.cancel_failures > 0:
            self.cancel_failures -= 1
            raise RuntimeError("429 rate limited")
        st = self.order_status.get(order_id)
        if st is not None and st["status"] == "OPEN":
            st["status"] = "CANCELLED"
        return True

    async def search_instruments(self, query, segment=None, limit=25):
        return []

    async def get_order_status(self, order_id):
        return self.order_status.get(order_id)

    async def get_open_positions(self):
        return list(self.open_positions)

    async def get_open_orders(self):
        return [o for o in self.order_status.values() if o["status"] in ("OPEN", "OPENPARTIAL")]
