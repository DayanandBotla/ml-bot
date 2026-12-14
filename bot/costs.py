"""
Itemized Indian trading-cost model shared by live PnL, paper PnL and backtests (H5).

Rates as of Dec 2026 (verify against a Sahi contract note; every rate is overridable from the environment):
  Options (NSE index options, premium basis)
    STT            0.15% of SELL premium            (Budget 2026, effective 1 Apr 2026; was 0.10%)
    Exchange txn   0.03503% of premium, both sides  (NSE)
    SEBI fee       Rs 10 per crore of turnover
    Stamp duty     0.003% of BUY value
    GST            18% on (brokerage + exchange txn + SEBI fee)
  Futures: STT 0.05% sell (Budget 2026), exchange 0.00173%, stamp 0.002% buy.
  Equity intraday: STT 0.025% sell, exchange 0.00297%, stamp 0.003% buy.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True)
class CostRates:
    name: str
    stt_sell_pct: float
    stt_buy_pct: float
    exchange_pct: float
    sebi_per_crore: float
    stamp_buy_pct: float
    gst_pct: float


OPTION_RATES = CostRates(
    name="OPTIONS",
    stt_sell_pct=_f("COST_OPT_STT_SELL_PCT", 0.0015),
    stt_buy_pct=0.0,
    exchange_pct=_f("COST_OPT_EXCHANGE_PCT", 0.0003503),
    sebi_per_crore=_f("COST_SEBI_PER_CRORE", 10.0),
    stamp_buy_pct=_f("COST_OPT_STAMP_BUY_PCT", 0.00003),
    gst_pct=_f("COST_GST_PCT", 0.18),
)
FUTURES_RATES = CostRates(
    name="FUTURES",
    stt_sell_pct=_f("COST_FUT_STT_SELL_PCT", 0.0005),
    stt_buy_pct=0.0,
    exchange_pct=_f("COST_FUT_EXCHANGE_PCT", 0.0000173),
    sebi_per_crore=_f("COST_SEBI_PER_CRORE", 10.0),
    stamp_buy_pct=_f("COST_FUT_STAMP_BUY_PCT", 0.00002),
    gst_pct=_f("COST_GST_PCT", 0.18),
)
EQUITY_INTRADAY_RATES = CostRates(
    name="EQUITY_INTRADAY",
    stt_sell_pct=_f("COST_EQ_STT_SELL_PCT", 0.00025),
    stt_buy_pct=0.0,
    exchange_pct=_f("COST_EQ_EXCHANGE_PCT", 0.0000297),
    sebi_per_crore=_f("COST_SEBI_PER_CRORE", 10.0),
    stamp_buy_pct=_f("COST_EQ_STAMP_BUY_PCT", 0.00003),
    gst_pct=_f("COST_GST_PCT", 0.18),
)


def rates_for(segment: str, symbol: str = "") -> CostRates:
    seg = (segment or "").upper()
    sym = (symbol or "").upper()
    if seg in ("NFO", "BFO"):
        if sym.endswith("FUT") or "FUT" in sym[-6:]:
            return FUTURES_RATES
        return OPTION_RATES
    return EQUITY_INTRADAY_RATES


@dataclass(frozen=True)
class CostBreakdown:
    brokerage: float
    stt: float
    exchange: float
    sebi: float
    stamp: float
    gst: float

    @property
    def total(self) -> float:
        return round(self.brokerage + self.stt + self.exchange + self.sebi + self.stamp + self.gst, 2)


def round_trip_costs(
    buy_value_inr: float,
    sell_value_inr: float,
    rates: CostRates,
    brokerage_per_order_inr: float,
    orders: int = 2,
) -> CostBreakdown:
    turnover = buy_value_inr + sell_value_inr
    brokerage = brokerage_per_order_inr * orders
    stt = sell_value_inr * rates.stt_sell_pct + buy_value_inr * rates.stt_buy_pct
    exchange = turnover * rates.exchange_pct
    sebi = turnover * rates.sebi_per_crore / 1e7
    stamp = buy_value_inr * rates.stamp_buy_pct
    gst = (brokerage + exchange + sebi) * rates.gst_pct
    return CostBreakdown(brokerage, stt, exchange, sebi, stamp, gst)


def trade_costs_inr(
    cfg,
    side: str,
    entry_price: float,
    exit_price: float,
    qty: int,
    segment: str = "",
    symbol: str = "",
) -> float:
    """Round-trip cost in INR for one closed trade, honouring cfg.cost_model (ITEMIZED | FLAT | NONE)."""
    model = str(getattr(cfg, "cost_model", "ITEMIZED")).upper()
    if model == "NONE":
        return 0.0
    if model == "FLAT":
        turnover = (entry_price + exit_price) * qty
        return round(2.0 * cfg.brokerage_per_order_inr + turnover * cfg.statutory_cost_pct, 2)
    if side == "LONG":
        buy_v, sell_v = entry_price * qty, exit_price * qty
    else:
        sell_v, buy_v = entry_price * qty, exit_price * qty
    rates = rates_for(segment or cfg.exchange_segment, symbol or cfg.symbol)
    return round_trip_costs(buy_v, sell_v, rates, cfg.brokerage_per_order_inr).total


def breakeven_stop_price(
    cfg,
    side: str,
    entry_price: float,
    qty: int,
    tick_size: float,
    segment: str = "",
    symbol: str = "",
) -> float:
    """
    M3: a stop that really is break-even after costs: entry +/- (per-unit round-trip cost + 1 tick),
    rounded away from entry to the tick grid. With cost_model NONE it is entry +/- 1 tick.
    """
    tick = tick_size if tick_size and tick_size > 0 else 0.05
    q = max(1, int(qty))
    per_unit = trade_costs_inr(cfg, side, entry_price, entry_price, q, segment=segment, symbol=symbol) / q
    offset = per_unit + tick
    raw = entry_price + offset if side == "LONG" else entry_price - offset
    steps = raw / tick
    snapped = (math.ceil(steps - 1e-9) if side == "LONG" else math.floor(steps + 1e-9)) * tick
    return round(snapped, 2)
