from __future__ import annotations

import asyncio
import csv
import functools
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from bot.config import BotConfig, now_ist
from bot.costs import breakeven_stop_price, trade_costs_inr
from bot.state_store import dump_state, load_state, rebuild_position, rebuild_stats
from bot.sahi_broker import BrokerAdapter, MarketFillResult, OrderStateUnknown, PaperBrokerAdapter, from_paise, to_paise

log = logging.getLogger("execution")


def _persisting(fn):
    """Persist engine state after every public transition (cheap no-op when nothing changed)."""

    @functools.wraps(fn)
    async def wrapper(self, *args, **kwargs):
        try:
            return await fn(self, *args, **kwargs)
        finally:
            self.persist()

    return wrapper


class BotState(str, Enum):
    PAUSED = "PAUSED"
    FLAT = "FLAT"
    IN_POSITION = "IN_POSITION"
    KILL_SWITCH = "KILL_SWITCH"


@dataclass
class Position:
    exchange_segment: str
    symbol: str
    side: str
    qty: int
    entry_price: float
    sl_price: float
    target_price: float
    entry_order_id: str
    sl_order_id: str
    entry_time: datetime
    signal_prob: float
    highest_seen: float
    lowest_seen: float
    instrument_id: int = 0
    tick_size_inr: float = 0.05
    sl_pct: float = 0.0
    target_pct: float = 0.0
    breakeven_trigger_pct: float = 0.0
    trail_step_pct: float = 0.0
    signal_direction: str = ""
    breakeven_locked: bool = False
    last_sl_modify_monotonic: float = 0.0
    sl_breach_since_monotonic: float = 0.0
    last_sl_status_check_monotonic: float = 0.0
    exit_mode: str = "PREMIUM"
    spot_entry: float = 0.0
    spot_sl: float = 0.0
    spot_target: float = 0.0
    time_stop_at: Optional[datetime] = None
    signal_ref_price: float = 0.0  # H11: traded-instrument price when the signal fired (slippage reference)


@dataclass
class DailyStats:
    trading_day: date = field(default_factory=lambda: now_ist().date())
    realized_pnl: float = 0.0
    trades_taken: int = 0
    wins: int = 0
    losses: int = 0
    consecutive_losses: int = 0
    last_loss_time: Optional[datetime] = None
    last_loss_side: Optional[str] = None
    trade_log: list[dict] = field(default_factory=list)

    @property
    def win_rate_pct(self) -> float:
        closed = self.wins + self.losses
        return round((self.wins / closed) * 100.0, 1) if closed > 0 else 0.0


class ExecutionEngine:
    """
    Strict, race-condition-free execution & risk state machine.
    - All order transitions guarded by `asyncio.Lock`.
    - Mandatory server-side Stop-Loss (SL-LMT by default) attached immediately after fill
      (emergency market exit if SL fails; client-side market fallback if the SL-LMT is skipped).
    - Breakeven profit lock + rate-limited trailing Stop-Loss.
    - Daily loss cap, max trade cap, consecutive loss circuit breaker, and post-loss cooldown.
    """

    def __init__(
        self,
        cfg: BotConfig,
        broker: BrokerAdapter,
        event_sink: Optional[Callable[[str, str], None]] = None,
        state_path: Optional[str] = None,
    ):
        self.cfg = cfg
        self.broker = broker
        self.event_sink = event_sink
        self.state_path = state_path
        self._last_persist_key: Optional[tuple] = None
        self.state = BotState.FLAT
        self.position: Optional[Position] = None
        self.stats = DailyStats()
        self.last_ltp: float = 0.0
        self._lock = asyncio.Lock()
        self.entry_block_reason: Optional[str] = None  # C5: set when the loaded model must not trade
        self.last_skip_reason: str = ""  # H11: why the most recent on_signal did not open, for the signal journal
        self.last_spot: float = 0.0  # H11: latest signal-instrument price, journalled at exit
        self._flatten_next_mono: float = 0.0
        self._flatten_backoff_sec: float = 5.0

    def _emit(self, level: str, message: str) -> None:
        if level == "ERROR":
            log.error(message)
        elif level == "WARN":
            log.warning(message)
        else:
            log.info(message)
        if self.event_sink:
            self.event_sink(level, message)

    # ------------------------------------------------------------------ persistence (H6)
    def _persist_key(self) -> tuple:
        pos = self.position
        st = self.stats
        return (
            self.state.value,
            st.trading_day.isoformat(),
            st.realized_pnl,
            st.trades_taken,
            st.consecutive_losses,
            st.last_loss_time.isoformat() if st.last_loss_time else None,
            len(st.trade_log),
            None if pos is None else (pos.entry_order_id, pos.qty, pos.sl_price, pos.sl_order_id, pos.breakeven_locked),
        )

    def persist(self, force: bool = False) -> None:
        if not self.state_path:
            return
        key = self._persist_key()
        if not force and key == self._last_persist_key:
            return
        try:
            dump_state(self.state_path, state=self.state.value, stats=self.stats, position=self.position)
            self._last_persist_key = key
        except Exception as exc:
            log.error("State persist failed: %s", exc)
            if self.event_sink:
                self.event_sink("ERROR", f"State persist failed: {exc}")

    def restore(self, now: Optional[datetime] = None) -> bool:
        """Restore today's risk state and any open position from disk. Returns True if something was restored."""
        if not self.state_path:
            return False
        data = load_state(self.state_path)
        if not data:
            return False
        today = (now or now_ist()).date()
        saved_state = str(data.get("state") or "FLAT")
        pos_d = data.get("position")
        restored = False
        try:
            stats = rebuild_stats(DailyStats, data.get("stats") or {})
            if stats.trading_day == today:
                self.stats = stats
                restored = True
            if pos_d:
                self.position = rebuild_position(Position, pos_d)
                restored = True
        except Exception as exc:
            self._emit("ERROR", f"State file unreadable ({exc}); starting in KILL_SWITCH for manual review.")
            self.state = BotState.KILL_SWITCH
            return False

        if self.position is not None:
            if self.position.entry_time.date() != today:
                self._emit("ERROR", f"Restored a position from {self.position.entry_time.date()} (overnight) -> KILL SWITCH.")
                self.state = BotState.KILL_SWITCH
            else:
                self.state = BotState.KILL_SWITCH if saved_state == "KILL_SWITCH" else BotState.IN_POSITION
            self.last_ltp = self.position.entry_price
            self._emit("WARN", f"Restored open position {self.position.symbol} x{self.position.qty} @ {self.position.entry_price:.2f} (SL {self.position.sl_price:.2f}).")
        elif restored and saved_state in ("KILL_SWITCH", "PAUSED"):
            self.state = BotState(saved_state)
        if restored:
            self._emit(
                "WARN",
                f"Restored state {self.state.value}: day PnL {self.stats.realized_pnl:+.2f}, trades {self.stats.trades_taken}, "
                f"consecutive losses {self.stats.consecutive_losses}.",
            )
        self._last_persist_key = self._persist_key()
        return restored

    def _snap(self, price_inr: float, tick_size_inr: Optional[float] = None) -> float:
        return from_paise(to_paise(price_inr, tick_size_inr or self.cfg.tick_size_inr))

    def _append_journal_csv(self, record: dict, event_ts: datetime) -> None:
        logs_dir = Path(self.cfg.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        prefix = "trades" if self.cfg.mode == "LIVE" else f"{self.cfg.mode.lower()}_trades"
        path = logs_dir / f"{prefix}_{event_ts.strftime('%Y-%m-%d')}.csv"
        file_exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(record.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)

    def _rollover_if_new_day(self, now: datetime) -> None:
        if self.state != BotState.IN_POSITION and now.date() != self.stats.trading_day:
            self.stats = DailyStats(trading_day=now.date())
            self._emit("INFO", f"New trading day {now.date().isoformat()} -> DailyStats reset.")
            self.persist()

    def _compute_fees_inr(
        self, entry_price: float, exit_price: float, qty: int, side: str = "LONG", segment: str = "", symbol: str = ""
    ) -> float:
        return trade_costs_inr(self.cfg, side, entry_price, exit_price, qty, segment=segment, symbol=symbol)

    def _breakeven_price(self, pos: Position, tick_sz: float) -> float:
        # M3: the lock must cover round-trip costs, otherwise a "breakeven" exit is a net loss
        return breakeven_stop_price(
            self.cfg, pos.side, pos.entry_price, pos.qty, tick_sz, segment=pos.exchange_segment, symbol=pos.symbol
        )

    def _can_open_trade(self, now: datetime, side: str, prob: float) -> tuple[bool, str]:
        if self.state != BotState.FLAT:
            return False, f"State is {self.state.value}"
        if self.entry_block_reason:
            return False, f"Entries blocked: {self.entry_block_reason}"
        if side == "SHORT" and not self.cfg.allow_short:
            return False, "SHORT trades disabled in config"
        thr = self.cfg.entry_threshold()
        if prob < thr:
            return False, f"Score {prob:.1%} < threshold {thr:.1%} (break-even {self.cfg.breakeven_prob():.1%})"
        if self.cfg.enforce_session_hours:
            if now.time() < self.cfg.trade_start or now.time() > self.cfg.no_new_entry_after:
                return False, f"Outside session window ({self.cfg.trade_start.strftime('%H:%M')}-{self.cfg.no_new_entry_after.strftime('%H:%M')})"
        if self.stats.trades_taken >= self.cfg.max_trades_per_day:
            return False, f"Max daily trades ({self.cfg.max_trades_per_day}) reached"
        if self.stats.realized_pnl <= -self.cfg.max_daily_loss_inr:
            self.state = BotState.KILL_SWITCH
            return False, f"Daily loss limit (-{self.cfg.max_daily_loss_inr:.0f} INR) hit -> KILL SWITCH"
        if self.stats.consecutive_losses >= self.cfg.max_consecutive_losses:
            self.state = BotState.KILL_SWITCH
            return False, f"Consecutive losses ({self.cfg.max_consecutive_losses}) hit -> KILL SWITCH"
        if self.stats.last_loss_time is not None:
            elapsed = (now - self.stats.last_loss_time).total_seconds()
            if 0 <= elapsed < self.cfg.cooldown_seconds_after_loss:
                rem = int(self.cfg.cooldown_seconds_after_loss - elapsed)
                return False, f"Post-loss cooldown active ({rem}s remaining)"
        return True, "OK"

    @_persisting
    async def arm(self) -> str:
        async with self._lock:
            if self.state == BotState.PAUSED:
                if self.entry_block_reason:
                    self._emit("WARN", f"Cannot ARM: {self.entry_block_reason}")
                    return self.state.value
                if self.stats.realized_pnl <= -self.cfg.max_daily_loss_inr:
                    self._emit(
                        "WARN",
                        f"Cannot ARM: daily loss limit ({self.stats.realized_pnl:.2f} <= -{self.cfg.max_daily_loss_inr:.0f} INR) reached.",
                    )
                    return self.state.value
                self.state = BotState.FLAT
                self._emit("INFO", "Bot ARMED -> Ready for disciplined ML signals.")
            return self.state.value

    @_persisting
    async def pause(self) -> str:
        async with self._lock:
            if self.state == BotState.FLAT:
                self.state = BotState.PAUSED
                self._emit("WARN", "Bot PAUSED -> New entries suspended.")
            return self.state.value

    @_persisting
    async def trigger_kill_switch(self, now: Optional[datetime] = None) -> str:
        ts = now or now_ist()
        async with self._lock:
            if self.position is not None:
                await self._close_position(self.last_ltp or self.position.entry_price, ts, reason="MANUAL_KILL_SWITCH")
            self.state = BotState.KILL_SWITCH
            self._emit("ERROR", "EMERGENCY KILL SWITCH ACTIVATED -> All positions closed & entries locked.")
            return self.state.value

    @_persisting
    async def retry_flatten(self, now: Optional[datetime] = None) -> bool:
        """
        H13: a KILL_SWITCH with a position still tracked (exit failed or SL cancel unconfirmed) keeps trying
        to flatten with exponential backoff instead of going blind. Returns True once flat.
        """
        if self.state != BotState.KILL_SWITCH or self.position is None:
            return self.position is None
        mono = time.monotonic()
        if mono < self._flatten_next_mono:
            return False
        ts = now or now_ist()
        async with self._lock:
            pos = self.position
            if pos is None:
                return True
            self._emit("WARN", f"KILL SWITCH flatten retry for {pos.symbol} x{pos.qty} (backoff {self._flatten_backoff_sec:.0f}s).")
            await self._close_position(self.last_ltp or pos.entry_price, ts, reason="KILL_SWITCH_FLATTEN")
            self.state = BotState.KILL_SWITCH
            if self.position is None:
                self._flatten_backoff_sec = 5.0
                self._flatten_next_mono = 0.0
                self._emit("WARN", "KILL SWITCH flatten succeeded; position closed. Entries stay locked.")
                return True
            self._flatten_next_mono = mono + self._flatten_backoff_sec
            self._flatten_backoff_sec = min(self._flatten_backoff_sec * 2.0, 60.0)
            return False

    @_persisting
    async def reset_kill_switch(self) -> str:
        async with self._lock:
            if self.state == BotState.KILL_SWITCH and self.position is None:
                self.stats.consecutive_losses = 0
                self.stats.last_loss_time = None
                self.stats.last_loss_side = None
                self.state = BotState.PAUSED
                self._emit("WARN", "Kill switch reset -> Bot placed in PAUSED state. Arm manually when ready.")
            return self.state.value

    @_persisting
    async def reconcile_broker_state(self) -> None:
        """Reconcile in-memory state against live broker positions and orders (startup / WS reconnect)."""
        async with self._lock:
            if not self.broker.is_live:
                return
            try:
                open_positions = await self.broker.get_open_positions()
            except Exception as exc:
                self._emit("WARN", f"Broker position reconciliation error: {exc}")
                return

            if self.state != BotState.IN_POSITION and open_positions:
                syms = ", ".join(f"{p.get('symbol')}:{p.get('net_qty')}" for p in open_positions)
                self.state = BotState.KILL_SWITCH
                self._emit(
                    "ERROR",
                    f"UNTRACKED BROKER POSITION DETECTED ({syms}) -> KILL SWITCH ACTIVATED. Reconcile manually!",
                )
                return

            if self.state == BotState.IN_POSITION and self.position is not None:
                try:
                    st = await self.broker.get_order_status(self.position.sl_order_id)
                except Exception as exc:
                    self._emit("WARN", f"SL order reconciliation error: {exc}")
                    return
                if st and st.get("status") in ("COMPLETED", "COMPLETE", "TRADED", "FILLED"):
                    exit_px = float(st.get("avg_price_inr") or self.position.sl_price)
                    await self._close_position(
                        exit_px, now_ist(), reason="BROKER_SL_FILLED", sl_already_triggered=True
                    )
                    return
                held = [
                    p for p in open_positions
                    if str(p.get("symbol") or "").upper() == self.position.symbol.upper() and int(p.get("net_qty") or 0) != 0
                ]
                if not held:
                    self.state = BotState.KILL_SWITCH
                    self._emit(
                        "ERROR",
                        f"Tracked position {self.position.symbol} is NOT open at the broker and its SL is not filled "
                        f"({(st or {}).get('status')}) -> KILL SWITCH. Reconcile manually.",
                    )

    @_persisting
    async def on_signal(
        self,
        side: str,
        prob: float,
        now: datetime,
        qty_override: Optional[int] = None,
        trade_symbol: Optional[str] = None,
        trade_segment: Optional[str] = None,
        trade_instrument_id: int = 0,
        trade_tick_size_inr: Optional[float] = None,
        sl_pct_override: Optional[float] = None,
        target_pct_override: Optional[float] = None,
        be_trigger_override: Optional[float] = None,
        trail_step_override: Optional[float] = None,
        signal_direction: Optional[str] = None,
        ref_price: Optional[float] = None,
        exit_mode: str = "PREMIUM",
        spot_ref: Optional[float] = None,
    ) -> bool:
        async with self._lock:
            self._rollover_if_new_day(now)
            self.last_skip_reason = "execution failure (see events)"
            allowed, reason = self._can_open_trade(now, side, prob)
            if not allowed:
                self.last_skip_reason = reason
                self._emit("INFO", f"Signal SKIPPED ({side} {prob:.1%}): {reason}")
                return False

            target_segment = (trade_segment or self.cfg.exchange_segment).upper()
            target_symbol = (trade_symbol or self.cfg.symbol).upper()
            target_tick = trade_tick_size_inr or self.cfg.tick_size_inr
            sl_pct = sl_pct_override if sl_pct_override is not None else self.cfg.sl_pct
            target_pct = target_pct_override if target_pct_override is not None else self.cfg.target_pct
            be_trigger = be_trigger_override if be_trigger_override is not None else self.cfg.breakeven_trigger_pct
            trail_step = trail_step_override if trail_step_override is not None else self.cfg.trail_step_pct
            order_qty = qty_override if qty_override and qty_override > 0 else self.cfg.qty
            try:
                fill = await self.broker.place_market_order_verified(
                    exchange_segment=target_segment,
                    symbol=target_symbol,
                    side=side,
                    qty=order_qty,
                    product=self.cfg.product,
                )
            except OrderStateUnknown as exc:
                # The order may be filled at the broker. Never assume FLAT: adopt it if the broker shows it, else halt.
                self._emit("ERROR", f"Entry order state UNKNOWN ({exc}) -> checking broker positions.")
                fill = await self._adopt_unknown_entry(target_symbol, exc, order_qty)
                if fill is None:
                    self.state = BotState.KILL_SWITCH
                    self._emit(
                        "ERROR",
                        f"Could not confirm entry for {target_symbol}; KILL SWITCH. Check the broker for an open position!",
                    )
                    return False
            except Exception as exc:
                self._emit("ERROR", f"Entry order FAILED (nothing placed): {exc}")
                return False

            entry_oid = fill.order_id
            fill_price = fill.fill_price_inr
            filled_qty = fill.filled_qty

            if filled_qty <= 0:
                self._emit("ERROR", f"Entry order {entry_oid} returned 0 filled qty. Nothing to protect.")
                return False
            if self.broker.is_live:
                # M2: protect what the broker actually holds, not what the order poll reported
                filled_qty = await self._reconcile_entry_qty(target_symbol, filled_qty)
            if fill_price <= 0:
                # Quantity IS filled: protect it with an estimated price rather than walking away unprotected.
                est = float(ref_price or 0.0) or self.last_ltp
                if est <= 0:
                    self._emit("ERROR", f"Filled x{filled_qty} on {entry_oid} with no price and no reference -> emergency exit.")
                    await self._emergency_exit(target_segment, target_symbol, "SHORT" if side == "LONG" else "LONG", filled_qty)
                    self.state = BotState.KILL_SWITCH
                    return False
                self._emit("WARN", f"Fill price missing for {entry_oid}; using reference price {est:.2f} for SL/target.")
                fill_price = est

            if side == "LONG":
                sl_price = self._snap(fill_price * (1.0 - sl_pct), target_tick)
                target_price = self._snap(fill_price * (1.0 + target_pct), target_tick)
                exit_side = "SHORT"
            else:
                sl_price = self._snap(fill_price * (1.0 + sl_pct), target_tick)
                target_price = self._snap(fill_price * (1.0 - target_pct), target_tick)
                exit_side = "LONG"

            try:
                sl_order_id = await self.broker.place_sl_order(
                    exchange_segment=target_segment,
                    symbol=target_symbol,
                    side=exit_side,
                    qty=filled_qty,
                    trigger_price_inr=sl_price,
                    product=self.cfg.product,
                    tick_size_inr=target_tick,
                )
            except Exception as exc:
                self._emit("ERROR", f"CRITICAL: Broker SL failed ({exc}). Executing EMERGENCY EXIT for x{filled_qty}!")
                await self._emergency_exit(target_segment, target_symbol, exit_side, filled_qty)
                self.state = BotState.KILL_SWITCH
                return False

            self.last_ltp = fill_price
            self.position = Position(
                exchange_segment=target_segment,
                symbol=target_symbol,
                side=side,
                qty=filled_qty,
                entry_price=fill_price,
                sl_price=sl_price,
                target_price=target_price,
                entry_order_id=entry_oid,
                sl_order_id=sl_order_id,
                entry_time=now,
                signal_prob=prob,
                highest_seen=fill_price,
                lowest_seen=fill_price,
                instrument_id=trade_instrument_id,
                tick_size_inr=target_tick,
                sl_pct=sl_pct,
                target_pct=target_pct,
                breakeven_trigger_pct=be_trigger,
                trail_step_pct=trail_step,
                signal_direction=signal_direction or side,
                signal_ref_price=float(ref_price or 0.0),
            )
            self.last_skip_reason = ""
            direction = signal_direction or side
            if exit_mode == "SPOT" and spot_ref and spot_ref > 0:
                pos = self.position
                pos.exit_mode = "SPOT"
                pos.spot_entry = float(spot_ref)
                if direction == "LONG":
                    pos.spot_sl = spot_ref * (1.0 - self.cfg.sl_pct)
                    pos.spot_target = spot_ref * (1.0 + self.cfg.target_pct)
                else:
                    pos.spot_sl = spot_ref * (1.0 + self.cfg.sl_pct)
                    pos.spot_target = spot_ref * (1.0 - self.cfg.target_pct)
            if self.cfg.enable_time_stop and self.cfg.label_horizon_bars > 0:
                self.position.time_stop_at = now + timedelta(minutes=self.cfg.label_horizon_bars * self.cfg.timeframe_minutes)
            self.state = BotState.IN_POSITION
            self.stats.trades_taken += 1
            self._emit(
                "INFO",
                f"OPENED {side} {target_segment}:{target_symbol} x{filled_qty} @ {fill_price:.2f} | SL={sl_price:.2f} | TGT={target_price:.2f} | ML={prob:.1%}",
            )
            return True

    async def _cancel_sl_confirmed(self, pos: Position) -> tuple[str, int, float]:
        """
        Cancel the broker stop and confirm it is dead before any market exit.
        Returns (outcome, sl_filled_qty, sl_avg_price) with outcome in CANCELLED | FILLED | UNCONFIRMED.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                await self.broker.cancel_order(pos.sl_order_id)
                last_exc = None
            except Exception as exc:
                last_exc = exc
                self._emit("WARN", f"Cancel SL attempt {attempt + 1} failed ({exc}) — checking broker SL order state.")
            if not self.broker.is_live:
                return "CANCELLED", 0, 0.0
            try:
                st = await self.broker.get_order_status(pos.sl_order_id)
            except Exception as st_exc:
                self._emit("WARN", f"SL status check failed ({st_exc}).")
                st = None
            status = str((st or {}).get("status") or "").upper()
            filled = int((st or {}).get("filled_qty") or 0)
            avg = float((st or {}).get("avg_price_inr") or 0.0)
            if status in ("COMPLETED", "COMPLETE", "TRADED", "FILLED"):
                return "FILLED", filled or pos.qty, avg
            if status in ("CANCELLED", "REJECTED"):
                return "CANCELLED", filled, avg
            if st is None and last_exc is None:
                # Broker accepted the cancel but cannot report status: treat as unconfirmed only if cancel raised.
                return "CANCELLED", 0, 0.0
            await asyncio.sleep(0.3 * (attempt + 1))
        return "UNCONFIRMED", 0, 0.0

    async def _emergency_exit(self, segment: str, symbol: str, exit_side: str, qty: int) -> bool:
        try:
            await self.broker.place_market_order_verified(
                exchange_segment=segment, symbol=symbol, side=exit_side, qty=qty, product=self.cfg.product
            )
            return True
        except Exception as exit_err:
            self._emit("ERROR", f"EMERGENCY EXIT FAILED ({exit_err}). CHECK BROKER APP IMMEDIATELY!")
            return False

    async def _reconcile_entry_qty(self, symbol: str, reported_qty: int) -> int:
        try:
            positions = await self.broker.get_open_positions()
        except Exception as exc:
            self._emit("WARN", f"Position check after entry failed ({exc}); protecting reported x{reported_qty}.")
            return reported_qty
        for row in positions:
            if str(row.get("symbol") or "").upper() != symbol.upper():
                continue
            net = abs(int(row.get("net_qty") or 0))
            if net > reported_qty:
                self._emit("WARN", f"Broker holds {symbol} x{net} but entry reported x{reported_qty}: protecting x{net}.")
                return net
            break
        return reported_qty

    async def _adopt_unknown_entry(self, symbol: str, exc: OrderStateUnknown, requested_qty: int) -> Optional[MarketFillResult]:
        """After an ambiguous entry, adopt the position if the broker shows it, so it gets a stop."""
        try:
            positions = await self.broker.get_open_positions()
        except Exception as pos_exc:
            self._emit("ERROR", f"Position lookup after unknown entry failed: {pos_exc}")
            return None
        for row in positions:
            if str(row.get("symbol") or "").upper() != symbol.upper():
                continue
            net = abs(int(row.get("net_qty") or 0))
            if net <= 0:
                continue
            avg_paise = row.get("buy_avg_price") or row.get("average_price") or row.get("avg_price") or 0
            self._emit("WARN", f"Adopting broker position {symbol} x{net} after unknown entry state.")
            return MarketFillResult(order_id=exc.order_id or "UNKNOWN", fill_price_inr=from_paise(avg_paise), filled_qty=net)
        return None

    @_persisting
    async def on_broker_order_update(self, order: dict) -> None:
        async with self._lock:
            pos = self.position
            if self.state != BotState.IN_POSITION or pos is None:
                return
            oid = str(order.get("order_id", ""))
            status = str(order.get("status", "")).upper()
            if oid != pos.sl_order_id:
                return
            if status in ("COMPLETED", "COMPLETE", "TRADED", "FILLED"):
                avg_paise = order.get("average_price") or order.get("avg_price") or 0
                exit_px = from_paise(avg_paise) if avg_paise else pos.sl_price
                await self._close_position(exit_px, now_ist(), reason="BROKER_SL_FILLED", sl_already_triggered=True)
            elif status in ("REJECTED", "CANCELLED"):
                self._emit("ERROR", f"CRITICAL: Broker SL order {oid} became {status}! Executing EMERGENCY EXIT!")
                await self._close_position(
                    self.last_ltp or pos.entry_price,
                    now_ist(),
                    reason=f"BROKER_SL_{status}_EXIT",
                    sl_already_triggered=False,
                    cancel_sl=False,
                )
                self.state = BotState.KILL_SWITCH
            elif status in ("OPENPARTIAL", "PARTIALFILLED"):
                self._emit("WARN", f"Broker SL order {oid} partial update: status={status} filled={order.get('filled_qty')}")

    @_persisting
    async def on_tick(self, ltp: float, now: datetime, instrument_id: Optional[int] = None) -> None:
        async with self._lock:
            self._rollover_if_new_day(now)
            pos = self.position
            if pos is not None and pos.instrument_id > 0 and instrument_id is not None and instrument_id != pos.instrument_id:
                return

            self.last_ltp = float(ltp)
            if isinstance(self.broker, PaperBrokerAdapter):
                sym = pos.symbol if pos is not None else self.cfg.symbol
                self.broker.update_ltp(sym, self.last_ltp)

            if pos is not None:
                pos.highest_seen = max(pos.highest_seen, ltp)
                pos.lowest_seen = min(pos.lowest_seen, ltp)
            if self.state != BotState.IN_POSITION or pos is None:
                return

            if self.cfg.enforce_session_hours and now.time() >= self.cfg.force_square_off:
                await self._close_position(ltp, now, reason="EOD_SQUARE_OFF")
                return

            if pos.time_stop_at is not None and now >= pos.time_stop_at:
                await self._close_position(ltp, now, reason="TIME_STOP")
                return

            # M5: the daily loss cap counts the open trade (net of estimated exit costs), not only closed ones
            if self.cfg.max_daily_loss_inr > 0:
                est_fees = self._compute_fees_inr(
                    pos.entry_price, ltp, pos.qty, side=pos.side, segment=pos.exchange_segment, symbol=pos.symbol
                )
                day_total = self.stats.realized_pnl + self.unrealized_pnl() - est_fees
                if day_total <= -self.cfg.max_daily_loss_inr:
                    self._emit(
                        "ERROR",
                        f"DAILY LOSS LIMIT reached intra-trade (realized {self.stats.realized_pnl:+.2f} + open "
                        f"{self.unrealized_pnl():+.2f} - est. costs {est_fees:.2f}) -> flattening.",
                    )
                    await self._close_position(ltp, now, reason="DAILY_LOSS_LIMIT")
                    if self.position is None and self.state != BotState.KILL_SWITCH:
                        self.state = BotState.KILL_SWITCH
                    return

            if pos.exit_mode == "SPOT":
                # Exits are driven by spot levels (on_underlying_tick); the premium side only enforces the
                # broker disaster stop.
                breached = ltp <= pos.sl_price if pos.side == "LONG" else ltp >= pos.sl_price
                if breached:
                    await self._handle_sl_breach(pos, ltp, now)
                else:
                    pos.sl_breach_since_monotonic = 0.0
                return

            now_mono = time.monotonic()
            be_trigger = pos.breakeven_trigger_pct if pos.breakeven_trigger_pct > 0 else self.cfg.breakeven_trigger_pct
            trail_step = pos.trail_step_pct if pos.trail_step_pct > 0 else self.cfg.trail_step_pct
            tick_sz = pos.tick_size_inr or self.cfg.tick_size_inr

            if pos.side == "LONG":
                if ltp >= pos.target_price:
                    await self._close_position(ltp, now, reason="TARGET_HIT")
                    return
                if ltp <= pos.sl_price:
                    await self._handle_sl_breach(pos, ltp, now)
                    return
                pos.sl_breach_since_monotonic = 0.0

                gain_pct = (pos.highest_seen - pos.entry_price) / pos.entry_price
                if not pos.breakeven_locked and gain_pct >= be_trigger:
                    new_sl = self._breakeven_price(pos, tick_sz)
                    if pos.sl_price < new_sl < ltp:
                        if await self._safe_modify_sl(pos, new_sl, now_mono, tag="BREAKEVEN_LOCK"):
                            pos.breakeven_locked = True
                elif pos.breakeven_locked:
                    trail_sl = self._snap(pos.highest_seen * (1.0 - trail_step), tick_sz)
                    if trail_sl > pos.sl_price and (now_mono - pos.last_sl_modify_monotonic) >= self.cfg.sl_modify_min_interval_sec:
                        await self._safe_modify_sl(pos, trail_sl, now_mono, tag="TRAIL_SL")

            else:
                if ltp <= pos.target_price:
                    await self._close_position(ltp, now, reason="TARGET_HIT")
                    return
                if ltp >= pos.sl_price:
                    await self._handle_sl_breach(pos, ltp, now)
                    return
                pos.sl_breach_since_monotonic = 0.0

                gain_pct = (pos.entry_price - pos.lowest_seen) / pos.entry_price
                if not pos.breakeven_locked and gain_pct >= be_trigger:
                    new_sl = self._breakeven_price(pos, tick_sz)
                    if ltp < new_sl < pos.sl_price:
                        if await self._safe_modify_sl(pos, new_sl, now_mono, tag="BREAKEVEN_LOCK"):
                            pos.breakeven_locked = True
                elif pos.breakeven_locked:
                    trail_sl = self._snap(pos.lowest_seen * (1.0 + trail_step), tick_sz)
                    if trail_sl < pos.sl_price and (now_mono - pos.last_sl_modify_monotonic) >= self.cfg.sl_modify_min_interval_sec:
                        await self._safe_modify_sl(pos, trail_sl, now_mono, tag="TRAIL_SL")

    @_persisting
    async def on_underlying_tick(self, spot: float, now: datetime) -> None:
        """H1: spot-level exits matching the triple-barrier label (target / stop / time stop on the signal instrument)."""
        self.last_spot = float(spot)
        async with self._lock:
            pos = self.position
            if pos is None or self.state != BotState.IN_POSITION or pos.exit_mode != "SPOT":
                return
            px = self.last_ltp or pos.entry_price
            if self.cfg.enforce_session_hours and now.time() >= self.cfg.force_square_off:
                await self._close_position(px, now, reason="EOD_SQUARE_OFF")
                return
            if pos.time_stop_at is not None and now >= pos.time_stop_at:
                await self._close_position(px, now, reason="TIME_STOP")
                return
            up = (pos.signal_direction or pos.side) == "LONG"
            if (up and spot >= pos.spot_target) or (not up and spot <= pos.spot_target):
                await self._close_position(px, now, reason="SPOT_TARGET")
            elif (up and spot <= pos.spot_sl) or (not up and spot >= pos.spot_sl):
                await self._close_position(px, now, reason="SPOT_STOP")

    async def _handle_sl_breach(self, pos: Position, ltp: float, now: datetime) -> None:
        """
        LTP is at/through the stop. Paper: exit at LTP. Live: the broker SL-LMT should fill; if it is still
        unfilled `sl_fallback_sec` after the breach (limit skipped in a fast move), cancel it and market-exit.
        """
        if not self.broker.is_live:
            await self._close_position(ltp, now, reason="SL_HIT", sl_already_triggered=True)
            return
        mono = time.monotonic()
        if pos.sl_breach_since_monotonic <= 0.0:
            pos.sl_breach_since_monotonic = mono
        # H8: at most one status poll per SL_STATUS_POLL_SEC while price sits beyond the stop; the
        # order-update stream reports the fill sooner anyway. Polling every tick caused 429s under the lock.
        if (
            pos.last_sl_status_check_monotonic > 0.0
            and mono - pos.last_sl_status_check_monotonic < self.cfg.sl_status_poll_sec
            and mono - pos.sl_breach_since_monotonic < self.cfg.sl_fallback_sec
        ):
            return
        pos.last_sl_status_check_monotonic = mono
        try:
            st = await self.broker.get_order_status(pos.sl_order_id)
        except Exception as exc:
            self._emit("WARN", f"SL status check failed during breach ({exc}).")
            st = None
        if st and st.get("status") in ("COMPLETED", "COMPLETE", "TRADED", "FILLED"):
            exit_px = float(st.get("avg_price_inr") or pos.sl_price)
            await self._close_position(exit_px, now, reason="BROKER_SL_FILLED", sl_already_triggered=True)
            return
        if mono - pos.sl_breach_since_monotonic >= self.cfg.sl_fallback_sec:
            self._emit(
                "WARN",
                f"Stop {pos.sl_price:.2f} breached for {mono - pos.sl_breach_since_monotonic:.1f}s and broker SL "
                f"is {st.get('status') if st else 'UNKNOWN'} -> cancelling SL and market-exiting.",
            )
            await self._close_position(ltp, now, reason="SL_LIMIT_FALLBACK")

    async def _safe_modify_sl(self, pos: Position, new_sl: float, now_mono: float, tag: str) -> bool:
        try:
            exit_side = "SHORT" if pos.side == "LONG" else "LONG"
            await self.broker.modify_sl_order(
                pos.sl_order_id, new_sl, pos.tick_size_inr or self.cfg.tick_size_inr, exit_side=exit_side
            )
            pos.sl_price = new_sl
            pos.last_sl_modify_monotonic = now_mono
            self._emit("INFO", f"{tag}: {pos.symbol} SL updated -> {new_sl:.2f}")
            return True
        except Exception as exc:
            self._emit("WARN", f"SL modify skipped/failed ({exc}); existing SL {pos.sl_price:.2f} remains active.")
            return False

    async def _close_position(
        self,
        exit_price: float,
        now: datetime,
        reason: str,
        sl_already_triggered: bool = False,
        cancel_sl: bool = True,
    ) -> None:
        pos = self.position
        if pos is None:
            return

        exit_side = "SHORT" if pos.side == "LONG" else "LONG"
        place_exit_order = not sl_already_triggered
        exit_qty = pos.qty
        sl_part_qty, sl_part_px = 0, 0.0

        if not sl_already_triggered and cancel_sl:
            outcome, sl_filled_qty, sl_avg_px = await self._cancel_sl_confirmed(pos)
            if outcome == "UNCONFIRMED":
                # C3: never sell while the stop may still be live -> that would double-exit into a short option.
                self._emit(
                    "ERROR",
                    f"Exit ({reason}) deferred: SL {pos.sl_order_id} cancel NOT confirmed. Retrying; no market exit sent.",
                )
                self.state = BotState.KILL_SWITCH
                return
            if outcome == "FILLED" or sl_filled_qty >= pos.qty:
                exit_price = sl_avg_px or pos.sl_price
                reason = "BROKER_SL_FILLED"
                place_exit_order = False
            elif sl_filled_qty > 0:
                sl_part_qty, sl_part_px = sl_filled_qty, (sl_avg_px or pos.sl_price)
                exit_qty = pos.qty - sl_filled_qty
                self._emit("WARN", f"SL {pos.sl_order_id} partially filled x{sl_filled_qty}; exiting remaining x{exit_qty}.")

        if place_exit_order:
            try:
                fill = await self.broker.place_market_order_verified(
                    exchange_segment=pos.exchange_segment,
                    symbol=pos.symbol,
                    side=exit_side,
                    qty=exit_qty,
                    product=self.cfg.product,
                )
                if fill.filled_qty <= 0 or fill.fill_price_inr <= 0:
                    raise RuntimeError(f"Exit order returned invalid fill qty={fill.filled_qty} px={fill.fill_price_inr}")
                if fill.filled_qty < exit_qty:
                    raise RuntimeError(f"Exit order only filled x{fill.filled_qty} of x{exit_qty}")
                exit_price = fill.fill_price_inr
                if sl_part_qty > 0:
                    exit_price = round((sl_part_qty * sl_part_px + exit_qty * exit_price) / pos.qty, 2)
            except Exception as exc:
                self._emit("ERROR", f"CRITICAL: Market exit order FAILED ({exc})! Position stays tracked -> KILL SWITCH.")
                if sl_part_qty > 0:
                    pos.qty = exit_qty
                self.state = BotState.KILL_SWITCH
                return

        gross_pnl = (
            (exit_price - pos.entry_price) * pos.qty
            if pos.side == "LONG"
            else (pos.entry_price - exit_price) * pos.qty
        )
        gross_pnl = round(gross_pnl, 2)
        fees_inr = self._compute_fees_inr(
            pos.entry_price, exit_price, pos.qty, side=pos.side, segment=pos.exchange_segment, symbol=pos.symbol
        )
        pnl = round(gross_pnl - fees_inr, 2)

        self.stats.realized_pnl = round(self.stats.realized_pnl + pnl, 2)
        if pnl >= 0:
            self.stats.wins += 1
            self.stats.consecutive_losses = 0
        else:
            self.stats.losses += 1
            self.stats.consecutive_losses += 1
            self.stats.last_loss_time = now
            self.stats.last_loss_side = pos.signal_direction or pos.side

        # H11: MFE/MAE per unit from the extremes seen while in the trade; slippage vs the signal-time price
        if pos.side == "LONG":
            mfe = max(0.0, pos.highest_seen - pos.entry_price)
            mae = max(0.0, pos.entry_price - pos.lowest_seen)
            entry_slip = (pos.entry_price - pos.signal_ref_price) if pos.signal_ref_price > 0 else None
        else:
            mfe = max(0.0, pos.entry_price - pos.lowest_seen)
            mae = max(0.0, pos.highest_seen - pos.entry_price)
            entry_slip = (pos.signal_ref_price - pos.entry_price) if pos.signal_ref_price > 0 else None
        record = {
            "date": pos.entry_time.strftime("%Y-%m-%d"),
            "entry_time": pos.entry_time.strftime("%H:%M:%S"),
            "exit_time": now.strftime("%H:%M:%S"),
            "symbol": pos.symbol,
            "side": pos.side,
            "signal_direction": pos.signal_direction or pos.side,
            "exit_mode": pos.exit_mode,
            "qty": pos.qty,
            "ml_prob_pct": round(pos.signal_prob * 100.0, 1),
            "signal_ref_price": round(pos.signal_ref_price, 2),
            "entry": round(pos.entry_price, 2),
            "entry_slippage_inr": "" if entry_slip is None else round(entry_slip, 2),
            "exit": round(exit_price, 2),
            "initial_sl": round(pos.entry_price * (1 - pos.sl_pct) if pos.side == "LONG" else pos.entry_price * (1 + pos.sl_pct), 2),
            # M3: outcome in R (net P&L / initial rupee risk), comparable across premiums and sizes
            "r_multiple": round(pnl / (pos.entry_price * pos.sl_pct * pos.qty), 3) if pos.sl_pct > 0 and pos.qty > 0 else "",
            "spot_entry": round(pos.spot_entry, 2),
            "spot_exit": round(self.last_spot, 2) if self.last_spot > 0 else "",
            "mfe_per_unit": round(mfe, 2),
            "mae_per_unit": round(mae, 2),
            "gross_pnl": gross_pnl,
            "fees_inr": fees_inr,
            "pnl": pnl,
            "reason": reason,
        }
        self.stats.trade_log.append(record)
        self._append_journal_csv(record, now)

        self._emit(
            "INFO",
            f"CLOSED {pos.side} {pos.symbol} ({reason}) @ {exit_price:.2f} | Gross={gross_pnl:+.2f} Fees={fees_inr:.2f} Net={pnl:+.2f} | Day PnL={self.stats.realized_pnl:+.2f}",
        )
        self.position = None
        self.state = BotState.FLAT

        if self.stats.realized_pnl <= -self.cfg.max_daily_loss_inr:
            self.state = BotState.KILL_SWITCH
            self._emit("ERROR", f"DAILY LOSS LIMIT HIT ({self.stats.realized_pnl:.2f} INR) -> KILL SWITCH ACTIVATED")
        elif self.stats.consecutive_losses >= self.cfg.max_consecutive_losses:
            self.state = BotState.KILL_SWITCH
            self._emit("ERROR", f"MAX CONSECUTIVE LOSSES ({self.stats.consecutive_losses}) HIT -> KILL SWITCH ACTIVATED")

    def unrealized_pnl(self) -> float:
        pos = self.position
        if pos is None or self.last_ltp <= 0:
            return 0.0
        diff = (self.last_ltp - pos.entry_price) if pos.side == "LONG" else (pos.entry_price - self.last_ltp)
        return round(diff * pos.qty, 2)
