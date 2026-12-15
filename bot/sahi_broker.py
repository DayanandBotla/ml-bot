from __future__ import annotations

import asyncio
import logging
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Awaitable, Callable, Optional

import pandas as pd

from bot.config import IST, BotConfig, now_ist

log = logging.getLogger("sahi_broker")


# ---------------------------------------------------------------------------
# Sahi Unit Conversion Helpers (CRITICAL: Sahi API uses integer PAISE!)
# ---------------------------------------------------------------------------
def to_paise(price_inr: float, tick_size_inr: float = 0.05) -> int:
    """
    Convert an INR float to Sahi integer paise, snapped to valid exchange tick size.
    Example: 249.53 with 0.05 tick -> 249.55 INR -> 24955 paise.
    Prevents Sahi 422 VALIDATION_FAILED & tick-size rejections.
    """
    tick_paise = max(1, int(round(tick_size_inr * 100)))
    raw_paise = int(round(price_inr * 100))
    snapped = int(round(raw_paise / tick_paise)) * tick_paise
    return max(tick_paise, snapped)


def from_paise(paise_val: int | float | None) -> float:
    if paise_val is None:
        return 0.0
    return round(float(paise_val) / 100.0, 2)


OPTION_SEGMENTS = ("NFO", "BFO")


def sl_limit_price_inr(
    trigger_price_inr: float,
    exit_side: str,
    tick_size_inr: float,
    buffer_pct: float,
    buffer_ticks: int,
) -> float:
    """
    Limit price for an SL-LMT stop: a buffer beyond the trigger so the order still fills in a fast move.
    SELL stop (exit_side SHORT) -> limit below trigger; BUY stop (exit_side LONG) -> limit above trigger.
    """
    buffer = max(buffer_ticks * tick_size_inr, trigger_price_inr * buffer_pct)
    if exit_side == "SHORT":
        raw = max(tick_size_inr, trigger_price_inr - buffer)
    else:
        raw = trigger_price_inr + buffer
    return from_paise(to_paise(raw, tick_size_inr))


class OrderNotPlaced(RuntimeError):
    """The broker confirmed no order exists / nothing was filled. Safe to stay flat."""


class OrderStateUnknown(RuntimeError):
    """An order may be live or filled at the broker, but its state could not be confirmed."""

    def __init__(self, message: str, order_id: Optional[str] = None):
        super().__init__(message)
        self.order_id = order_id


@dataclass
class MarketFillResult:
    order_id: str
    fill_price_inr: float
    filled_qty: int
    order_ids: tuple = ()  # M2: every exchange order the broker created for this request (freeze-qty slicing)


# ---------------------------------------------------------------------------
# Broker Interface
# ---------------------------------------------------------------------------
class BrokerAdapter(ABC):
    is_live: bool = False

    @abstractmethod
    async def connect(self) -> dict:
        """Authenticate and resolve instrument metadata (instrument_id, lot_size, tick_size)."""

    @abstractmethod
    async def place_market_order(self, exchange_segment: str, symbol: str, side: str, qty: int, product: str) -> tuple[str, float]:
        """Place market order and verify fill. Returns (order_id, actual_fill_price_inr)."""

    async def place_market_order_verified(
        self, exchange_segment: str, symbol: str, side: str, qty: int, product: str
    ) -> MarketFillResult:
        """Place market order and return fill price alongside actual filled qty."""
        oid, px = await self.place_market_order(exchange_segment, symbol, side, qty, product)
        return MarketFillResult(order_id=oid, fill_price_inr=px, filled_qty=qty)

    @abstractmethod
    async def place_sl_order(
        self,
        exchange_segment: str,
        symbol: str,
        side: str,
        qty: int,
        trigger_price_inr: float,
        product: str,
        tick_size_inr: float = 0.05,
    ) -> str:
        """Place broker-side stop order (SL-LMT by default). Returns sl_order_id."""

    @abstractmethod
    async def modify_sl_order(
        self,
        sl_order_id: str,
        new_trigger_price_inr: float,
        tick_size_inr: float = 0.05,
        exit_side: str = "SHORT",
    ) -> bool:
        """Modify active broker-side stop trigger (and limit price for SL-LMT)."""

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order."""

    @abstractmethod
    async def search_instruments(self, query: str, segment: Optional[str] = None, limit: int = 25) -> list[dict]:
        """Search scrip master for UI symbol picker."""

    async def get_order_status(self, order_id: str) -> Optional[dict]:
        """Return normalized order status dict for reconciliation, or None if unavailable."""
        return None

    async def get_open_positions(self) -> list[dict]:
        """Return open broker positions (net_qty != 0)."""
        return []

    async def get_open_orders(self) -> list[dict]:
        """Return open/partially-filled broker orders."""
        return []

    async def get_historical_candles(
        self, instrument_id: int, timeframe_minutes: int, bars: int = 120
    ) -> pd.DataFrame:
        """Fetch recent closed OHLCV candles for indicator warm-up."""
        return pd.DataFrame()

    async def resolve_signal_instrument(self, symbol_or_name: str, segment: Optional[str] = None) -> dict:
        """Resolve an underlying index/equity signal instrument (id, symbol, segment)."""
        return {
            "id": self.cfg.signal_instrument_id or 999900,
            "symbol": symbol_or_name,
            "segment": segment or self.cfg.signal_exchange_segment,
            "instrument_type": "IDX",
        }

    async def resolve_option_contract(
        self,
        underlying_id: int,
        option_type: str,
        strike_offset_steps: int = 0,
        min_dte_days: int = 0,
    ) -> dict:
        """Resolve nearest eligible CE/PE option contract from option chain."""
        opt = option_type.upper()
        return {
            "instrument_id": 999999 if opt == "CE" else 999998,
            "symbol": f"NIFTY_DEMO_{opt}",
            "exchange_segment": "NFO",
            "lot_size": self.cfg.lot_size or 65,
            "tick_size_inr": self.cfg.tick_size_inr or 0.05,
            "freeze_quantity": self.cfg.freeze_quantity or 1755,
            "strike_inr": 25000.0,
            "expiry": "",
            "option_type": opt,
            "ltp_inr": float(self.cfg.qty and 150.0),
            "spread_pct": 0.001,
            "delta": 0.5 if opt == "CE" else -0.5,
            "iv": 13.5,
        }


# ---------------------------------------------------------------------------
# Paper / Simulator Broker Adapter
# ---------------------------------------------------------------------------
class PaperBrokerAdapter(BrokerAdapter):
    """Safe paper execution adapter used in SIMULATOR and PAPER modes."""

    def __init__(self, cfg: BotConfig, sahi_reader: Optional["SahiBrokerAdapter"] = None):
        self.cfg = cfg
        self.sahi_reader = sahi_reader
        self.last_ltp: dict[str, float] = {}
        self._oid = 5000
        self.open_sl_orders: dict[str, float] = {}
        self.last_spread_pct: dict[str, float] = {}

    def update_ltp(self, symbol: str, price_inr: float, spread_pct: Optional[float] = None) -> None:
        self.last_ltp[symbol] = float(price_inr)
        if spread_pct is not None and spread_pct >= 0:
            self.last_spread_pct[symbol] = float(spread_pct)

    def paper_slippage_inr(self, exchange_segment: str, symbol: str, ltp: float) -> float:
        """Adverse slippage per unit for a simulated market fill. Nothing is ever sent to the broker."""
        if exchange_segment.upper() in OPTION_SEGMENTS:
            half_spread = ltp * self.last_spread_pct.get(symbol, 0.0) / 2.0
            floor = 0.05 if self.cfg.paper_option_slippage_pct > 0 else 0.0
            return max(ltp * self.cfg.paper_option_slippage_pct, half_spread, floor)
        return ltp * self.cfg.slippage_and_cost_pct

    async def connect(self) -> dict:
        if self.sahi_reader is not None:
            return await self.sahi_reader.connect()
        return {
            "broker": "PAPER_SIMULATOR",
            "symbol": self.cfg.symbol,
            "exchange_segment": self.cfg.exchange_segment,
            "instrument_id": self.cfg.instrument_id or 999999,
            "lot_size": self.cfg.qty,
            "tick_size_inr": self.cfg.tick_size_inr,
        }

    async def place_market_order(self, exchange_segment: str, symbol: str, side: str, qty: int, product: str) -> tuple[str, float]:
        self._oid += 1
        ltp = self.last_ltp.get(symbol, 0.0)
        slip = self.paper_slippage_inr(exchange_segment, symbol, ltp) if ltp > 0 else 0.0
        fill = round(ltp + slip if side == "LONG" else max(0.05, ltp - slip), 2) if ltp > 0 else 0.0
        oid = f"PAPER-{self._oid}"
        log.info(
            "[PAPER] simulated MKT %s %s:%s x%d (%s) ltp=%.2f slip=%.2f -> fill=%.2f (oid=%s)",
            side, exchange_segment, symbol, qty, product, ltp, slip, fill, oid,
        )
        return oid, fill

    async def place_sl_order(
        self,
        exchange_segment: str,
        symbol: str,
        side: str,
        qty: int,
        trigger_price_inr: float,
        product: str,
        tick_size_inr: float = 0.05,
    ) -> str:
        if self.cfg.sl_order_type == "SL-MKT" and exchange_segment.upper() in OPTION_SEGMENTS:
            # Mirror the exchange rule so PAPER fails the same way LIVE would.
            raise RuntimeError("SL-MKT orders are blocked by the exchange for options; use SL_ORDER_TYPE=SL-LMT")
        self._oid += 1
        snapped = from_paise(to_paise(trigger_price_inr, tick_size_inr))
        oid = f"PAPER-SL-{self._oid}"
        self.open_sl_orders[oid] = snapped
        log.info("[PAPER] %s %s %s:%s x%d trigger=%.2f (oid=%s)", self.cfg.sl_order_type, side, exchange_segment, symbol, qty, snapped, oid)
        return oid

    async def modify_sl_order(
        self,
        sl_order_id: str,
        new_trigger_price_inr: float,
        tick_size_inr: float = 0.05,
        exit_side: str = "SHORT",
    ) -> bool:
        snapped = from_paise(to_paise(new_trigger_price_inr, tick_size_inr))
        self.open_sl_orders[sl_order_id] = snapped
        log.info("[PAPER] MODIFY SL %s -> trigger=%.2f", sl_order_id, snapped)
        return True

    async def cancel_order(self, order_id: str) -> bool:
        self.open_sl_orders.pop(order_id, None)
        log.info("[PAPER] CANCEL %s", order_id)
        return True

    async def search_instruments(self, query: str, segment: Optional[str] = None, limit: int = 25) -> list[dict]:
        if self.sahi_reader is not None:
            return await self.sahi_reader.search_instruments(query, segment=segment, limit=limit)
        demo = [
            {"id": 999999, "symbol": "NIFTY_DEMO_CE", "segment": "NFO", "lot_size": 65, "tick_size": "0.05"},
            {"id": 999998, "symbol": "NIFTY_DEMO_PE", "segment": "NFO", "lot_size": 65, "tick_size": "0.05"},
            {"id": 999997, "symbol": "SENSEX_DEMO_CE", "segment": "BFO", "lot_size": 20, "tick_size": "0.05"},
            {"id": 12027, "symbol": "RELIANCE", "segment": "NSE", "lot_size": 1, "tick_size": "0.05"},
        ]
        q = query.strip().upper()
        return [d for d in demo if (not q or q in d["symbol"]) and (not segment or d["segment"] == segment.upper())][:limit]

    async def get_historical_candles(
        self, instrument_id: int, timeframe_minutes: int, bars: int = 120
    ) -> pd.DataFrame:
        if self.sahi_reader is not None:
            return await self.sahi_reader.get_historical_candles(instrument_id, timeframe_minutes, bars=bars)
        return pd.DataFrame()

    async def resolve_signal_instrument(self, symbol_or_name: str, segment: Optional[str] = None) -> dict:
        if self.sahi_reader is not None:
            return await self.sahi_reader.resolve_signal_instrument(symbol_or_name, segment=segment)
        return await super().resolve_signal_instrument(symbol_or_name, segment=segment)

    async def resolve_option_contract(
        self,
        underlying_id: int,
        option_type: str,
        strike_offset_steps: int = 0,
        min_dte_days: int = 0,
    ) -> dict:
        if self.sahi_reader is not None:
            return await self.sahi_reader.resolve_option_contract(
                underlying_id, option_type, strike_offset_steps=strike_offset_steps, min_dte_days=min_dte_days
            )
        return await super().resolve_option_contract(
            underlying_id, option_type, strike_offset_steps=strike_offset_steps, min_dte_days=min_dte_days
        )


# ---------------------------------------------------------------------------
# Live Sahi Broker Adapter (Official `sahiapi` Python SDK)
# ---------------------------------------------------------------------------
class SahiBrokerAdapter(BrokerAdapter):
    """
    Production adapter for Sahi Trade API (`pip install sahiapi pyotp`).
    Strictly follows Sahi conventions:
      - Prices sent/received as integer PAISE, snapped to tick size.
      - Quantities sent as integer UNITS (multiples of lot_size for F&O).
      - Order writes require a registered static IP on your Sahi account.
      - Verifies order fill via `get_order_detail` / `get_trade_list_for_order` after `place_order`.
    """

    is_live: bool = True

    def __init__(self, cfg: BotConfig):
        self.cfg = cfg
        self.api = None
        self._auth_lock = threading.Lock()
        self._last_login = None
        self._instruments_cache: list[dict] = []
        self._instruments_cache_day: Optional[object] = None

    @staticmethod
    def _extract_order_ids(resp: dict) -> list[str]:
        order_ids = resp.get("order_ids")
        if isinstance(order_ids, list) and order_ids:
            return [str(x) for x in order_ids]
        if resp.get("order_id"):
            return [str(resp["order_id"])]
        raise RuntimeError(f"Sahi place_order response missing order_ids: {resp}")

    @staticmethod
    def _extract_order_id(resp: dict) -> str:
        order_ids = resp.get("order_ids")
        if isinstance(order_ids, list) and order_ids:
            if len(order_ids) > 1:
                log.warning("[SAHI] place_order returned %d order_ids (%s); tracking primary id %s", len(order_ids), order_ids, order_ids[0])
            return str(order_ids[0])
        if resp.get("order_id"):
            return str(resp["order_id"])
        raise RuntimeError(f"Sahi place_order response missing order_ids: {resp}")

    def _validate_order_qty(
        self,
        qty: int,
        symbol: Optional[str] = None,
        lot_size: Optional[int] = None,
        freeze_quantity: Optional[int] = None,
    ) -> None:
        sym = symbol or self.cfg.symbol
        lot = lot_size if lot_size is not None else self.cfg.lot_size
        frz = freeze_quantity if freeze_quantity is not None else self.cfg.freeze_quantity
        if qty <= 0:
            raise ValueError(f"Order qty must be positive, got {qty}")
        if lot > 1 and qty % lot != 0:
            raise ValueError(f"Order qty={qty} must be a multiple of lot_size={lot} for {sym}")
        if frz > 0 and qty > frz:
            raise ValueError(f"Order qty={qty} exceeds freeze_quantity={frz} for {sym}")

    def _resolve_fill_details(self, order_id: str, detail: Optional[dict] = None) -> tuple[int, float]:
        """Extract (filled_qty, avg_fill_price_inr) from trades list or order detail."""
        d = detail if detail is not None else self._call("get_order_detail", order_id)
        trades_resp = self._call("get_trade_list_for_order", order_id)
        trades = trades_resp.get("trades") or []
        if trades:
            total_qty = sum(int(t.get("qty", 0)) for t in trades)
            if total_qty > 0:
                weighted = sum(int(t.get("qty", 0)) * int(t.get("price", 0)) for t in trades) / total_qty
                return total_qty, from_paise(weighted)
        filled_qty = int(d.get("filled_qty") or d.get("traded_qty") or 0)
        avg_paise = d.get("average_price") or d.get("avg_price") or d.get("price") or 0
        return filled_qty, from_paise(avg_paise)

    def _authenticate_sync(self):
        from sahiapi import SahiAPI

        if not self.cfg.sahi_key_id or not self.cfg.sahi_secret:
            raise ValueError("Missing SAHI_KEY_ID or SAHI_SECRET in .env")

        kwargs = {
            "key_id": self.cfg.sahi_key_id,
            "secret": self.cfg.sahi_secret,
        }
        if self.cfg.sahi_totp_secret.strip():
            import pyotp
            kwargs["totp"] = pyotp.TOTP(self.cfg.sahi_totp_secret.strip()).now()

        self.api = SahiAPI.from_credentials(**kwargs)
        self._last_login = now_ist()
        profile = self.api.get_profile()
        log.info("Sahi authenticated successfully: %s", profile.get("name") or profile.get("user_id", "OK"))

        if self.cfg.signal_underlying_mode:
            sig_info = self._resolve_signal_instrument_sync(self.cfg.signal_symbol, self.cfg.signal_exchange_segment)
            self.cfg.signal_instrument_id = int(sig_info["id"])
            return {
                "broker": "SAHI",
                "profile": profile.get("user_id", ""),
                "symbol": sig_info["symbol"],
                "exchange_segment": sig_info["segment"],
                "instrument_id": self.cfg.signal_instrument_id,
                "lot_size": self.cfg.lot_size,
                "tick_size_inr": self.cfg.tick_size_inr,
                "freeze_quantity": self.cfg.freeze_quantity,
            }

        matches = self._call("get_instruments_by_symbol", self.cfg.symbol, self.cfg.exchange_segment)
        if not matches:
            raise ValueError(
                f"Symbol '{self.cfg.symbol}' not found in Sahi scrip master for segment '{self.cfg.exchange_segment}'."
            )
        row = matches[0]
        self.cfg.instrument_id = int(row["id"])
        tick_str = row.get("tick_size") or "0.05"
        self.cfg.tick_size_inr = float(tick_str)
        lot_size = int(row.get("lot_size") or 1)
        freeze_qty = int(row.get("freeze_quantity") or 0)
        self.cfg.lot_size = lot_size
        self.cfg.freeze_quantity = freeze_qty
        if self.cfg.qty % lot_size != 0:
            log.warning(
                "Configured qty=%d is not a multiple of lot_size=%d for %s. Adjusting to %d.",
                self.cfg.qty, lot_size, self.cfg.symbol, lot_size,
            )
            self.cfg.qty = lot_size
        if freeze_qty > 0 and self.cfg.qty > freeze_qty:
            log.warning(
                "Configured qty=%d exceeds freeze_quantity=%d for %s. Clamping to %d.",
                self.cfg.qty, freeze_qty, self.cfg.symbol, freeze_qty - (freeze_qty % lot_size),
            )
            self.cfg.qty = max(lot_size, freeze_qty - (freeze_qty % lot_size))

        return {
            "broker": "SAHI",
            "profile": profile.get("user_id", ""),
            "symbol": row["symbol"],
            "exchange_segment": row["segment"],
            "instrument_id": self.cfg.instrument_id,
            "lot_size": lot_size,
            "tick_size_inr": self.cfg.tick_size_inr,
            "freeze_quantity": freeze_qty,
        }

    async def connect(self) -> dict:
        return await asyncio.to_thread(self._authenticate_sync)

    # ------------------------------------------------------------------ token lifecycle (H12)
    def _mint_client(self):
        from sahiapi import SahiAPI

        kwargs = {"key_id": self.cfg.sahi_key_id, "secret": self.cfg.sahi_secret}
        if self.cfg.sahi_totp_secret.strip():
            import pyotp

            kwargs["totp"] = pyotp.TOTP(self.cfg.sahi_totp_secret.strip()).now()
        return SahiAPI.from_credentials(**kwargs)

    def relogin(self, stale_api=None) -> None:
        """
        Mint a fresh token and swap the client, once, under a lock. Unlike `_authenticate_sync` it does NOT
        re-resolve instruments or touch cfg (qty, lot size), so it is safe to call from any thread mid-session.
        """
        with self._auth_lock:
            if stale_api is not None and self.api is not stale_api:
                return  # another thread already refreshed it
            self.api = self._mint_client()
            self._last_login = now_ist()
            log.warning("Sahi token refreshed at %s", self._last_login.strftime("%H:%M:%S"))

    def token_is_stale(self, now=None) -> bool:
        """Sahi tokens expire at 06:00 IST daily: a token minted before today's 06:00 is stale."""
        now = now or now_ist()
        if self._last_login is None:
            return True
        expiry_today = now.replace(hour=6, minute=0, second=0, microsecond=0)
        return now >= expiry_today and self._last_login < expiry_today

    def _call(self, method: str, *args, **kwargs):
        """Call a REST method; on 401 (expired/revoked token) re-login once and retry.
        A 401 means the request was refused before processing, so retrying an order POST cannot duplicate it."""
        api = self.api
        try:
            return getattr(api, method)(*args, **kwargs)
        except Exception as exc:
            try:
                from sahiapi.sahi.exceptions import SahiAuthenticationException
            except Exception:
                raise exc
            if not isinstance(exc, SahiAuthenticationException):
                raise
            log.warning("Sahi REST %s got 401 (%s); re-authenticating once.", method, exc)
            self.relogin(stale_api=api)
            return getattr(self.api, method)(*args, **kwargs)

    _FILLED = ("COMPLETED", "COMPLETE", "TRADED", "FILLED")
    _DEAD = ("REJECTED", "CANCELLED")

    def _order_book_ids(self) -> Optional[set[str]]:
        """Snapshot of today's order ids, or None if the order book cannot be read."""
        try:
            rows = (self._call("get_order_list") or {}).get("orders") or []
            return {str(r.get("order_id")) for r in rows if r.get("order_id") is not None}
        except Exception as exc:
            log.warning("[SAHI] Order book snapshot failed: %s", exc)
            return None

    def _find_new_order(self, pre_ids: set[str], symbol: str, txn: str, qty: int) -> Optional[str]:
        """Find an order for symbol/txn/qty that appeared after `pre_ids` was taken."""
        rows = (self._call("get_order_list") or {}).get("orders") or []
        for r in reversed(rows):
            oid = str(r.get("order_id") or "")
            if not oid or oid in pre_ids:
                continue
            if str(r.get("symbol") or "").upper() != symbol.upper():
                continue
            if str(r.get("txn_type") or "").upper() not in ("", txn.upper()):
                continue
            if r.get("qty") is not None and int(r.get("qty") or 0) != int(qty):
                continue
            return oid
        return None

    def _place_and_verify_market_sync(
        self, exchange_segment: str, symbol: str, side: str, qty: int, product: str
    ) -> MarketFillResult:
        """
        Place a market order and return its verified fill.

        Contract with the engine (C2):
          - Any exception raised BEFORE the order could have reached the broker -> plain exception (safe: nothing placed).
          - After the POST, the result is either a verified fill, an OrderNotPlaced (confirmed absent from the
            order book), or an OrderStateUnknown (the order may be live/filled; caller must treat it as a possible
            open position). Transient errors while polling never turn a filled order into a "failed" one.
        """
        from sahiapi import SahiAPI

        # Skip global cfg lot/freeze rejection when trading a dynamically resolved option contract
        if symbol == self.cfg.symbol:
            self._validate_order_qty(qty)
        elif qty <= 0:
            raise ValueError(f"Order qty must be positive, got {qty}")
        txn = SahiAPI.TXN_TYPE_BUY if side == "LONG" else SahiAPI.TXN_TYPE_SELL
        pre_ids = self._order_book_ids()

        order_id: Optional[str] = None
        extra_ids: list[str] = []
        try:
            resp = self._call(
                "place_order",
                exchange_segment=exchange_segment,
                symbol=symbol,
                txn_type=txn,
                qty=int(qty),
                order_type=SahiAPI.ORDER_TYPE_MARKET,
                product=product,
                validity=SahiAPI.VALIDITY_DAY,
                price=0,
                market_protection=-1,
            )
            ids = self._extract_order_ids(resp)
            order_id, extra_ids = ids[0], ids[1:]
        except Exception as place_exc:
            if self._is_rejected_before_placement(place_exc):
                raise
            # The POST may have reached Sahi (timeout / dropped connection). Look for it in the order book.
            if pre_ids is None:
                raise OrderStateUnknown(
                    f"place_order failed ({place_exc}) and the order book could not be snapshotted; "
                    f"a {side} {symbol} x{qty} order may be live."
                ) from place_exc
            for _ in range(4):
                time.sleep(0.5)
                try:
                    order_id = self._find_new_order(pre_ids, symbol, txn, qty)
                except Exception as book_exc:
                    log.warning("[SAHI] Order book lookup failed: %s", book_exc)
                    continue
                if order_id:
                    log.warning("[SAHI] place_order raised (%s) but order %s exists; adopting it.", place_exc, order_id)
                    break
            if not order_id:
                raise OrderNotPlaced(f"place_order failed ({place_exc}); no matching order in the book.") from place_exc

        filled_qty = 0
        fill_price_inr = 0.0
        last_status = ""
        last_detail: dict = {}
        read_ok = False

        for _ in range(10):
            time.sleep(0.3)
            try:
                last_detail = self._call("get_order_detail", order_id)
            except Exception as poll_exc:
                log.warning("[SAHI] get_order_detail(%s) failed during poll: %s", order_id, poll_exc)
                continue
            read_ok = True
            last_status = str(last_detail.get("status", "")).upper()
            if last_status in self._FILLED:
                filled_qty, fill_price_inr = self._resolve_fill_details(order_id, last_detail)
                if filled_qty <= 0:
                    filled_qty = int(qty)
                break
            if last_status in self._DEAD:
                filled_qty, fill_price_inr = self._resolve_fill_details(order_id, last_detail)
                if filled_qty > 0:
                    log.warning("[SAHI] Order %s %s with partial fill=%d @ %.2f", order_id, last_status, filled_qty, fill_price_inr)
                    break
                reason = last_detail.get("rejection_reason") or "Unknown broker rejection"
                raise OrderNotPlaced(f"Sahi order {order_id} {last_status}: {reason}")

        if not read_ok:
            raise OrderStateUnknown(f"Order {order_id} placed but its status could not be read.", order_id=order_id)

        if last_status not in self._FILLED + self._DEAD:
            # Order still Open / OpenPartial / PartialFilled after polling window: cancel remainder first.
            try:
                self._call("cancel_order", order_id)
                time.sleep(0.25)
            except Exception as cancel_exc:
                log.warning("[SAHI] Cancel remainder failed for %s: %s", order_id, cancel_exc)
            try:
                last_detail = self._call("get_order_detail", order_id)
                filled_qty, fill_price_inr = self._resolve_fill_details(order_id, last_detail)
            except Exception as exc:
                raise OrderStateUnknown(f"Order {order_id} timed out and could not be re-read: {exc}", order_id=order_id) from exc
            if filled_qty <= 0:
                still_open = str(last_detail.get("status", "")).upper() not in self._DEAD
                if still_open:
                    raise OrderStateUnknown(f"Order {order_id} timed out, cancel unconfirmed, 0 filled so far.", order_id=order_id)
                raise OrderNotPlaced(f"Sahi order {order_id} timed out ({last_status}) and was cancelled with 0 filled.")

        # M2: a sliced order has several exchange ids; every one of them can fill and must be counted
        for extra in extra_ids:
            try:
                x_qty, x_px = 0, 0.0
                for _ in range(10):
                    det = self._call("get_order_detail", extra)
                    st = str(det.get("status", "")).upper()
                    if st in self._FILLED + self._DEAD:
                        x_qty, x_px = self._resolve_fill_details(extra, det)
                        break
                    time.sleep(0.3)
                else:
                    raise RuntimeError(f"slice {extra} still {st} after polling")
            except Exception as exc:
                raise OrderStateUnknown(
                    f"Order {order_id} filled x{filled_qty} but slice {extra} could not be confirmed ({exc}).",
                    order_id=order_id,
                ) from exc
            if x_qty > 0:
                if fill_price_inr > 0 and x_px > 0:
                    fill_price_inr = round((filled_qty * fill_price_inr + x_qty * x_px) / (filled_qty + x_qty), 2)
                filled_qty += x_qty

        log.info(
            "[SAHI] MARKET %s %s:%s req=%d filled=%d -> oids=%s fill=%.2f",
            side, exchange_segment, symbol, qty, filled_qty, [order_id, *extra_ids], fill_price_inr,
        )
        # fill_price_inr may be 0.0 if the broker returned no price: the engine must still protect the quantity.
        return MarketFillResult(
            order_id=order_id, fill_price_inr=fill_price_inr, filled_qty=filled_qty, order_ids=tuple([order_id, *extra_ids])
        )

    @staticmethod
    def _is_rejected_before_placement(exc: Exception) -> bool:
        """Errors that prove the order was not accepted (validation, auth, IP, bad request)."""
        try:
            from sahiapi.sahi import exceptions as sx
        except Exception:
            return isinstance(exc, ValueError)
        return isinstance(
            exc,
            (ValueError, sx.SahiBadRequestException, sx.SahiAuthenticationException, sx.SahiAuthorisationException, sx.SahiRateLimitException),
        )

    async def place_market_order(self, exchange_segment: str, symbol: str, side: str, qty: int, product: str) -> tuple[str, float]:
        res = await self.place_market_order_verified(exchange_segment, symbol, side, qty, product)
        return res.order_id, res.fill_price_inr

    async def place_market_order_verified(
        self, exchange_segment: str, symbol: str, side: str, qty: int, product: str
    ) -> MarketFillResult:
        return await asyncio.to_thread(self._place_and_verify_market_sync, exchange_segment, symbol, side, qty, product)

    def _place_sl_sync(
        self, exchange_segment: str, symbol: str, side: str, qty: int, trigger_price_inr: float, product: str, tick_size_inr: float
    ) -> str:
        from sahiapi import SahiAPI

        # Skip global cfg lot/freeze rejection when trading a dynamically resolved option contract
        if symbol == self.cfg.symbol:
            self._validate_order_qty(qty)
        elif qty <= 0:
            raise ValueError(f"Order qty must be positive, got {qty}")
        txn = SahiAPI.TXN_TYPE_BUY if side == "LONG" else SahiAPI.TXN_TYPE_SELL
        trigger_paise = to_paise(trigger_price_inr, tick_size_inr)
        use_market = self.cfg.sl_order_type == "SL-MKT" and exchange_segment.upper() not in OPTION_SEGMENTS
        if use_market:
            order_kwargs = dict(order_type=SahiAPI.ORDER_TYPE_SL_MARKET, price=0, market_protection=-1)
        else:
            limit_inr = sl_limit_price_inr(
                trigger_price_inr, side, tick_size_inr, self.cfg.sl_limit_buffer_pct, self.cfg.sl_limit_buffer_ticks
            )
            order_kwargs = dict(order_type="SL-LMT", price=to_paise(limit_inr, tick_size_inr))

        resp = self._call(
            "place_order",
            exchange_segment=exchange_segment,
            symbol=symbol,
            txn_type=txn,
            qty=int(qty),
            product=product,
            validity=SahiAPI.VALIDITY_DAY,
            trigger_price=trigger_paise,
            **order_kwargs,
        )
        sl_order_id = self._extract_order_id(resp)

        time.sleep(0.35)
        detail = self._call("get_order_detail", sl_order_id)
        if str(detail.get("status", "")).upper() == "REJECTED":
            raise RuntimeError(f"Sahi SL order rejected: {detail.get('rejection_reason')}")

        log.info(
            "[SAHI] %s %s %s:%s x%d trigger=%d paise (oid=%s)",
            order_kwargs["order_type"], side, exchange_segment, symbol, qty, trigger_paise, sl_order_id,
        )
        return sl_order_id

    async def place_sl_order(
        self,
        exchange_segment: str,
        symbol: str,
        side: str,
        qty: int,
        trigger_price_inr: float,
        product: str,
        tick_size_inr: float = 0.05,
    ) -> str:
        return await asyncio.to_thread(
            self._place_sl_sync, exchange_segment, symbol, side, qty, trigger_price_inr, product, tick_size_inr
        )

    def _modify_sl_sync(
        self, sl_order_id: str, new_trigger_price_inr: float, tick_size_inr: float, exit_side: str = "SHORT"
    ) -> bool:
        trigger_paise = to_paise(new_trigger_price_inr, tick_size_inr)
        if self.cfg.sl_order_type == "SL-MKT":
            self._call("modify_order", sl_order_id, trigger_price=trigger_paise)
        else:
            limit_inr = sl_limit_price_inr(
                new_trigger_price_inr, exit_side, tick_size_inr, self.cfg.sl_limit_buffer_pct, self.cfg.sl_limit_buffer_ticks
            )
            self._call("modify_order", sl_order_id, trigger_price=trigger_paise, price=to_paise(limit_inr, tick_size_inr))
        log.info("[SAHI] MODIFY SL %s -> %d paise (%.2f INR)", sl_order_id, trigger_paise, from_paise(trigger_paise))
        return True

    async def modify_sl_order(
        self, sl_order_id: str, new_trigger_price_inr: float, tick_size_inr: float = 0.05, exit_side: str = "SHORT"
    ) -> bool:
        return await asyncio.to_thread(self._modify_sl_sync, sl_order_id, new_trigger_price_inr, tick_size_inr, exit_side)

    async def cancel_order(self, order_id: str) -> bool:
        await asyncio.to_thread(self._call, "cancel_order", order_id)
        log.info("[SAHI] CANCEL %s", order_id)
        return True

    def _get_order_status_sync(self, order_id: str) -> dict:
        detail = self._call("get_order_detail", order_id)
        filled_qty, avg_px = self._resolve_fill_details(order_id, detail)
        return {
            "order_id": str(detail.get("order_id") or order_id),
            "status": str(detail.get("status") or "").upper(),
            "filled_qty": filled_qty,
            "avg_price_inr": avg_px,
        }

    async def get_order_status(self, order_id: str) -> Optional[dict]:
        if self.api is None:
            return None
        return await asyncio.to_thread(self._get_order_status_sync, order_id)

    def _get_open_positions_sync(self) -> list[dict]:
        resp = self._call("get_positions")
        rows = resp.get("positions") or []
        return [r for r in rows if int(r.get("net_qty") or 0) != 0]

    async def get_open_positions(self) -> list[dict]:
        if self.api is None:
            return []
        return await asyncio.to_thread(self._get_open_positions_sync)

    def _get_open_orders_sync(self) -> list[dict]:
        resp = self._call("get_order_list")
        rows = resp.get("orders") or []
        return [r for r in rows if str(r.get("status") or "").upper() in ("OPEN", "OPENPARTIAL", "PARTIALFILLED")]

    async def get_open_orders(self) -> list[dict]:
        if self.api is None:
            return []
        return await asyncio.to_thread(self._get_open_orders_sync)

    def _get_historical_candles_sync(self, instrument_id: int, timeframe_minutes: int, bars: int) -> pd.DataFrame:
        size_map = {1: "1m", 3: "3m", 5: "5m", 15: "15m", 30: "30m", 60: "1h"}
        size = size_map.get(timeframe_minutes, "5m")
        end_dt = datetime.now(IST)
        # Look back enough calendar days to cover weekends/holidays and still get >= `bars` candles
        lookback_days = max(7, (bars * timeframe_minutes) // 250 + 5)
        start_dt = end_dt - timedelta(days=lookback_days)
        candles = self._call(
            "get_candle_history",
            instrument_id=instrument_id,
            size=size,
            from_ms=int(start_dt.timestamp() * 1000),
            to_ms=int(end_dt.timestamp() * 1000),
        )
        if not candles:
            return pd.DataFrame()
        rows = []
        for c in candles[-bars:]:
            ts_ms, o_p, h_p, l_p, c_p, vol = c[:6]
            dt_ist = datetime.fromtimestamp(ts_ms / 1000.0, tz=IST).replace(tzinfo=None)
            rows.append(
                {
                    "datetime": dt_ist,
                    "open": from_paise(o_p),
                    "high": from_paise(h_p),
                    "low": from_paise(l_p),
                    "close": from_paise(c_p),
                    "volume": float(vol),
                }
            )
        return pd.DataFrame(rows).set_index("datetime").sort_index()

    async def get_historical_candles(
        self, instrument_id: int, timeframe_minutes: int, bars: int = 120
    ) -> pd.DataFrame:
        if self.api is None or instrument_id <= 0:
            return pd.DataFrame()
        return await asyncio.to_thread(self._get_historical_candles_sync, instrument_id, timeframe_minutes, bars)

    def _ensure_instruments_cache_sync(self) -> list[dict]:
        today = now_ist().date()
        if (not self._instruments_cache or self._instruments_cache_day != today) and self.api is not None:
            self._instruments_cache = self._call("get_instruments", refresh=(self._instruments_cache_day is not None))
            self._instruments_cache_day = today
        return self._instruments_cache

    def _resolve_signal_instrument_sync(self, symbol_or_name: str, segment: Optional[str] = None) -> dict:
        rows = self._ensure_instruments_cache_sync()
        q = symbol_or_name.strip().upper()
        seg = segment.strip().upper() if segment else None

        exact_idx: list[dict] = []
        exact_any: list[dict] = []
        partial: list[dict] = []
        for row in rows:
            if seg and str(row.get("segment") or "").upper() != seg:
                continue
            sym = str(row.get("symbol") or "").strip().upper()
            cname = str(row.get("company_name") or "").strip().upper()
            itype = str(row.get("instrument_type") or "").upper()
            if q == sym or q == cname:
                (exact_idx if itype == "IDX" else exact_any).append(row)
            elif q in sym or q in cname:
                partial.append(row)

        chosen = (exact_idx or exact_any or partial or [None])[0]
        if chosen is None:
            raise ValueError(f"Signal instrument '{symbol_or_name}' not found in Sahi scrip master (segment={seg}).")
        return {
            "id": int(chosen["id"]),
            "symbol": chosen.get("symbol") or chosen.get("company_name") or symbol_or_name,
            "segment": chosen["segment"],
            "instrument_type": chosen.get("instrument_type") or "",
        }

    async def resolve_signal_instrument(self, symbol_or_name: str, segment: Optional[str] = None) -> dict:
        if self.api is None:
            return await super().resolve_signal_instrument(symbol_or_name, segment=segment)
        return await asyncio.to_thread(self._resolve_signal_instrument_sync, symbol_or_name, segment)

    def _resolve_option_contract_sync(
        self,
        underlying_id: int,
        option_type: str,
        strike_offset_steps: int = 0,
        min_dte_days: int = 0,
    ) -> dict:
        opt = option_type.strip().upper()
        if opt not in ("CE", "PE"):
            raise ValueError(f"option_type must be 'CE' or 'PE', got {option_type!r}")

        expiries_resp = self._call("get_option_expiries", underlying_id)
        expiries = sorted(expiries_resp.get("expiries") or [])
        min_date = (now_ist().date() + timedelta(days=max(0, min_dte_days))).isoformat()
        eligible = [e for e in expiries if e >= min_date]
        expiry = eligible[0] if eligible else (expiries[0] if expiries else None)
        if not expiry:
            raise RuntimeError(f"No option expiries found for underlying_id={underlying_id}")

        chain = self._call("get_option_chain", underlying_id, expiry=expiry)
        strikes = chain.get("strikes") or []
        spot_paise = int(chain.get("last_price") or 0)
        if not strikes or spot_paise <= 0:
            raise RuntimeError(f"Empty option chain for underlying_id={underlying_id} expiry={expiry}")

        atm_idx = min(range(len(strikes)), key=lambda i: abs(int(strikes[i]["strike"]) - spot_paise))
        # Positive offset = OTM in both directions (higher strike for CE, lower strike for PE)
        target_idx = atm_idx + strike_offset_steps if opt == "CE" else atm_idx - strike_offset_steps
        target_idx = max(0, min(len(strikes) - 1, target_idx))

        row = strikes[target_idx]
        leg = row.get(opt.lower())
        if not leg or not leg.get("instrument_id"):
            raise RuntimeError(f"Missing {opt} leg at strike={row.get('strike')} expiry={expiry}")

        inst_id = int(leg["instrument_id"])
        meta = self._call("get_instrument_by_id", inst_id)
        ltp_inr = from_paise(leg.get("last_trade_price"))
        bid_inr = from_paise(leg.get("top_bid_price"))
        ask_inr = from_paise(leg.get("top_ask_price"))
        spread_pct = ((ask_inr - bid_inr) / ltp_inr) if (ltp_inr > 0 and bid_inr > 0 and ask_inr >= bid_inr) else None
        greeks = leg.get("greeks") or {}

        return {
            "instrument_id": inst_id,
            "symbol": meta["symbol"],
            "exchange_segment": meta["segment"],
            "lot_size": int(meta.get("lot_size") or 0),  # M4: no guessed fallback; caller refuses 0
            "tick_size_inr": float(meta.get("tick_size") or "0.05"),
            "freeze_quantity": int(meta.get("freeze_quantity") or 0),
            "strike_inr": from_paise(row["strike"]),
            "expiry": chain.get("expiry") or expiry,
            "option_type": opt,
            "ltp_inr": ltp_inr,
            "spread_pct": spread_pct,
            "delta": greeks.get("delta"),
            "iv": leg.get("implied_volatility"),
        }

    async def resolve_option_contract(
        self,
        underlying_id: int,
        option_type: str,
        strike_offset_steps: int = 0,
        min_dte_days: int = 0,
    ) -> dict:
        if self.api is None:
            return await super().resolve_option_contract(
                underlying_id, option_type, strike_offset_steps=strike_offset_steps, min_dte_days=min_dte_days
            )
        return await asyncio.to_thread(
            self._resolve_option_contract_sync, underlying_id, option_type, strike_offset_steps, min_dte_days
        )

    def _search_sync(self, query: str, segment: Optional[str], limit: int) -> list[dict]:
        rows = self._ensure_instruments_cache_sync()
        q = query.strip().upper()
        seg = segment.strip().upper() if segment else None
        out = []
        for row in rows:
            sym = str(row.get("symbol") or "").upper()
            if not sym:
                continue
            if seg and str(row.get("segment") or "").upper() != seg:
                continue
            if q and q not in sym:
                continue
            out.append(
                {
                    "id": int(row["id"]),
                    "symbol": row["symbol"],
                    "segment": row["segment"],
                    "lot_size": int(row.get("lot_size") or 1),
                    "tick_size": str(row.get("tick_size") or "0.05"),
                    "freeze_quantity": int(row.get("freeze_quantity") or 0),
                    "expiry_date": row.get("expiry_date") or "",
                }
            )
            if len(out) >= limit:
                break
        return out

    async def search_instruments(self, query: str, segment: Optional[str] = None, limit: int = 25) -> list[dict]:
        return await asyncio.to_thread(self._search_sync, query, segment, limit)


# ---------------------------------------------------------------------------
# Sahi Live WebSocket Feed Runner (Thread -> AsyncIO Bridge)
# ---------------------------------------------------------------------------
class SahiFeedRunner:
    """
    Runs official `SahiFeed(api)` in a dedicated daemon thread and safely pushes
    ticks and order-update events onto the main FastAPI asyncio loop.
    Automatically handles token expiry (close 4401) by re-authenticating.
    """

    def __init__(
        self,
        sahi_adapter: SahiBrokerAdapter,
        loop: asyncio.AbstractEventLoop,
        on_tick: Callable[[datetime, float, Optional[float]], Awaitable[None]],
        on_order_update: Callable[[dict], Awaitable[None]],
        on_status: Callable[[str], None],
        on_spread: Optional[Callable[[float], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_order_reconnect: Optional[Callable[[], Awaitable[None]]] = None,
        on_instrument_tick: Optional[
            Callable[[int, datetime, float, Optional[float], Optional[float]], Awaitable[None]]
        ] = None,
    ):
        self.sahi = sahi_adapter
        self.loop = loop
        self.on_tick = on_tick
        self.on_order_update = on_order_update
        self.on_status = on_status
        self.on_spread = on_spread
        self.on_error = on_error
        self.on_order_reconnect = on_order_reconnect
        self.on_instrument_tick = on_instrument_tick
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active_feed = None
        self._subscribed_ids: set[int] = set()
        self._sub_lock = threading.Lock()

    def _submit(self, coro, what: str) -> None:
        """Schedule a coroutine on the main loop and surface any exception it raises (H7)."""
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)

        def _done(f) -> None:
            try:
                exc = f.exception()
            except Exception as cb_exc:  # cancelled
                exc = cb_exc
            if exc is not None:
                log.error("%s handler failed: %r", what, exc, exc_info=exc)
                if self.on_error is not None:
                    try:
                        self.on_error(f"{what} handler failed: {exc!r}")
                    except Exception:
                        pass

        fut.add_done_callback(_done)

    def start(self, instrument_id: int) -> None:
        self.stop()
        with self._sub_lock:
            self._subscribed_ids = {int(instrument_id)}
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="sahi-ws-feed", daemon=True
        )
        self._thread.start()

    def subscribe_instrument(self, instrument_id: int) -> None:
        iid = int(instrument_id)
        if iid <= 0:
            return
        with self._sub_lock:
            self._subscribed_ids.add(iid)
            feed = self._active_feed
        if feed is not None:
            try:
                feed.subscribe_depth([iid])
            except Exception as exc:
                log.warning("Dynamic subscribe_depth(%d) failed: %s", iid, exc)

    def unsubscribe_instrument(self, instrument_id: int) -> None:
        iid = int(instrument_id)
        if iid <= 0:
            return
        with self._sub_lock:
            self._subscribed_ids.discard(iid)
            feed = self._active_feed
        if feed is not None:
            try:
                feed.unsubscribe([iid])
            except Exception as exc:
                log.warning("Dynamic unsubscribe(%d) failed: %s", iid, exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._active_feed is not None:
            try:
                self._active_feed.stop()
            except Exception:
                pass
            self._active_feed = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _run_loop(self) -> None:
        from sahiapi import SahiFeed, SahiFeedAuthExpiredException

        backoff = 2
        while not self._stop_event.is_set():
            try:
                self.on_status("CONNECTING")
                feed = SahiFeed(self.sahi.api)
                self._active_feed = feed

                def _handle_tick(data: dict, meta: dict):
                    t_type = meta.get("type")
                    if t_type in ("quote_tick", "ltp_tick", "depth_tick"):
                        ltp_paise = data.get("last_trade_price")
                        if ltp_paise is not None:
                            ltp_inr = from_paise(ltp_paise)
                            inst_id = int(data.get("instrument_id") or 0)
                            spread_pct: Optional[float] = None
                            buys = data.get("best_buys") or []
                            sells = data.get("best_sells") or []
                            if buys and sells and ltp_inr > 0:
                                bid = from_paise(buys[0].get("price"))
                                ask = from_paise(sells[0].get("price"))
                                if bid > 0 and ask >= bid:
                                    spread_pct = (ask - bid) / ltp_inr
                                    if self.on_spread is not None:
                                        self.on_spread(spread_pct)
                            vol_today = data.get("volume_today")
                            ltt = data.get("last_trade_time")
                            if isinstance(ltt, (int, float)) and ltt > 0:
                                sec = ltt / 1000.0 if ltt > 1e12 else float(ltt)
                                ts = datetime.fromtimestamp(sec, tz=IST).replace(tzinfo=None)
                            else:
                                ts = now_ist()
                            vol_f = float(vol_today) if vol_today is not None else None
                            if self.on_instrument_tick is not None:
                                self._submit(self.on_instrument_tick(inst_id, ts, ltp_inr, vol_f, spread_pct), "Tick")
                            else:
                                self._submit(self.on_tick(ts, ltp_inr, vol_f), "Tick")
                    elif t_type == "error":
                        msg = f"Sahi tick stream error: {data}"
                        log.error(msg)
                        if self.on_error is not None:
                            self.on_error(msg)

                def _handle_order(order: dict, meta: dict):
                    self._submit(self.on_order_update(order), "Order update")

                def _handle_order_connect():
                    self.on_status("CONNECTED")
                    log.info("Sahi order-update stream connected (reconciling open orders).")
                    if self.on_order_reconnect is not None:
                        self._submit(self.on_order_reconnect(), "Order reconcile")

                with self._sub_lock:
                    ids = sorted(self._subscribed_ids)
                if ids:
                    feed.subscribe_depth(ids, on_data_received=_handle_tick)
                feed.subscribe_order_updates(on_data_received=_handle_order, on_connect=_handle_order_connect)
                self.on_status("CONNECTED")
                backoff = 2
                feed.consume()

            except SahiFeedAuthExpiredException:
                log.warning("Sahi WebSocket token expired (4401). Re-authenticating...")
                self.on_status("REAUTH")
                try:
                    self.sahi.relogin()
                except Exception as auth_err:
                    log.error("Re-authentication failed: %s", auth_err)
                    if self.on_error is not None:
                        self.on_error(f"Sahi re-auth failed: {auth_err}")
                    time.sleep(min(backoff, 30))
                    backoff = min(backoff * 2, 30)
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                log.error("Sahi feed error (%s). Reconnecting in %ds...", exc, backoff)
                self.on_status("RECONNECTING")
                if self.on_error is not None:
                    self.on_error(f"Sahi feed error: {exc}")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)

        self.on_status("DISCONNECTED")


# ---------------------------------------------------------------------------
# Built-In Live Market Simulator (Lets user test UI & ML Bot immediately)
# ---------------------------------------------------------------------------
class SimulatorFeedRunner:
    def __init__(
        self,
        on_tick: Callable[[datetime, float, Optional[float]], Awaitable[None]],
        on_status: Callable[[str], None],
        timeframe_minutes: int = 5,
    ):
        self.on_tick = on_tick
        self.on_status = on_status
        self.timeframe_minutes = timeframe_minutes
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self.stop()
        self._task = asyncio.create_task(self._run())

    def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()

    async def _run(self) -> None:
        self.on_status("SIMULATOR_LIVE")
        rng = random.Random(42)
        price = 185.0
        vol_today = 10000.0
        regime = 1
        ticks_in_regime = 0

        sim_ts = now_ist().replace(hour=9, minute=26, second=0, microsecond=0)

        try:
            while True:
                ticks_in_regime += 1
                if ticks_in_regime > 28:
                    regime = rng.choice([-1, 0, 1, 1])
                    ticks_in_regime = 0

                drift = regime * 0.14
                noise = rng.gauss(0, 0.32)
                price = max(20.0, round(price + drift + noise, 2))
                price = round(round(price / 0.05) * 0.05, 2)
                vol_today += rng.randint(150, 950)

                await self.on_tick(sim_ts, price, vol_today)

                sim_ts += timedelta(seconds=30)
                if sim_ts.hour >= 15 and sim_ts.minute >= 20:
                    sim_ts = sim_ts.replace(hour=9, minute=26, second=0)
                    vol_today = 10000.0

                await asyncio.sleep(0.35)
        except asyncio.CancelledError:
            self.on_status("DISCONNECTED")
