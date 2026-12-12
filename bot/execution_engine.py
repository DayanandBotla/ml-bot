from __future__ import annotations

import asyncio
import csv
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from bot.config import BotConfig
from bot.sahi_broker import BrokerAdapter, PaperBrokerAdapter, from_paise, to_paise

log = logging.getLogger("execution")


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
    breakeven_locked: bool = False
    last_sl_modify_monotonic: float = 0.0


@dataclass
class DailyStats:
    realized_pnl: float = 0.0
    trades_taken: int = 0
    wins: int = 0
    losses: int = 0
    consecutive_losses: int = 0
    last_loss_time: Optional[datetime] = None
    trade_log: list[dict] = field(default_factory=list)

    @property
    def win_rate_pct(self) -> float:
        closed = self.wins + self.losses
        return round((self.wins / closed) * 100.0, 1) if closed > 0 else 0.0


class ExecutionEngine:
    """
    Strict, race-condition-free execution & risk state machine.
    - All order transitions guarded by `asyncio.Lock`.
    - Mandatory server-side Stop-Loss attached immediately after fill (emergency market exit if SL fails).
    - Breakeven profit lock + rate-limited trailing Stop-Loss.
    - Daily loss cap, max trade cap, consecutive loss circuit breaker, and post-loss cooldown.
    """

    def __init__(
        self,
        cfg: BotConfig,
        broker: BrokerAdapter,
        event_sink: Optional[Callable[[str, str], None]] = None,
    ):
        self.cfg = cfg
        self.broker = broker
        self.event_sink = event_sink
        self.state = BotState.FLAT
        self.position: Optional[Position] = None
        self.stats = DailyStats()
        self.last_ltp: float = 0.0
        self._lock = asyncio.Lock()

    def _emit(self, level: str, message: str) -> None:
        if level == "ERROR":
            log.error(message)
        elif level == "WARN":
            log.warning(message)
        else:
            log.info(message)
        if self.event_sink:
            self.event_sink(level, message)

    def _snap(self, price_inr: float) -> float:
        return from_paise(to_paise(price_inr, self.cfg.tick_size_inr))

    def _append_journal_csv(self, record: dict) -> None:
        logs_dir = Path(self.cfg.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        path = logs_dir / f"trades_{datetime.now().strftime('%Y-%m-%d')}.csv"
        file_exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(record.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)

    def _can_open_trade(self, now: datetime, side: str, prob: float) -> tuple[bool, str]:
        if self.state != BotState.FLAT:
            return False, f"State is {self.state.value}"
        if side == "SHORT" and not self.cfg.allow_short:
            return False, "SHORT trades disabled in config"
        if prob < self.cfg.min_signal_prob:
            return False, f"Score {prob:.1%} < threshold {self.cfg.min_signal_prob:.1%}"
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

    async def arm(self) -> str:
        async with self._lock:
            if self.state == BotState.PAUSED:
                self.state = BotState.FLAT
                self._emit("INFO", "Bot ARMED -> Ready for disciplined ML signals.")
            return self.state.value

    async def pause(self) -> str:
        async with self._lock:
            if self.state == BotState.FLAT:
                self.state = BotState.PAUSED
                self._emit("WARN", "Bot PAUSED -> New entries suspended.")
            return self.state.value

    async def trigger_kill_switch(self, now: Optional[datetime] = None) -> str:
        ts = now or datetime.now()
        async with self._lock:
            if self.position is not None:
                await self._close_position(self.last_ltp or self.position.entry_price, ts, reason="MANUAL_KILL_SWITCH")
            self.state = BotState.KILL_SWITCH
            self._emit("ERROR", "EMERGENCY KILL SWITCH ACTIVATED -> All positions closed & entries locked.")
            return self.state.value

    async def reset_kill_switch(self) -> str:
        async with self._lock:
            if self.state == BotState.KILL_SWITCH and self.position is None:
                self.stats.consecutive_losses = 0
                self.stats.last_loss_time = None
                self.state = BotState.PAUSED
                self._emit("WARN", "Kill switch reset -> Bot placed in PAUSED state. Arm manually when ready.")
            return self.state.value

    async def on_signal(self, side: str, prob: float, now: datetime) -> bool:
        async with self._lock:
            allowed, reason = self._can_open_trade(now, side, prob)
            if not allowed:
                self._emit("INFO", f"Signal SKIPPED ({side} {prob:.1%}): {reason}")
                return False

            try:
                entry_oid, fill_price = await self.broker.place_market_order(
                    exchange_segment=self.cfg.exchange_segment,
                    symbol=self.cfg.symbol,
                    side=side,
                    qty=self.cfg.qty,
                    product=self.cfg.product,
                )
            except Exception as exc:
                self._emit("ERROR", f"Entry order FAILED: {exc}")
                return False

            if fill_price <= 0:
                self._emit("ERROR", f"Invalid fill price ({fill_price}) for order {entry_oid}. Aborting.")
                return False

            if side == "LONG":
                sl_price = self._snap(fill_price * (1.0 - self.cfg.sl_pct))
                target_price = self._snap(fill_price * (1.0 + self.cfg.target_pct))
                exit_side = "SHORT"
            else:
                sl_price = self._snap(fill_price * (1.0 + self.cfg.sl_pct))
                target_price = self._snap(fill_price * (1.0 - self.cfg.target_pct))
                exit_side = "LONG"

            try:
                sl_order_id = await self.broker.place_sl_order(
                    exchange_segment=self.cfg.exchange_segment,
                    symbol=self.cfg.symbol,
                    side=exit_side,
                    qty=self.cfg.qty,
                    trigger_price_inr=sl_price,
                    product=self.cfg.product,
                    tick_size_inr=self.cfg.tick_size_inr,
                )
            except Exception as exc:
                self._emit("ERROR", f"CRITICAL: Broker SL failed ({exc}). Executing EMERGENCY EXIT!")
                try:
                    await self.broker.place_market_order(
                        exchange_segment=self.cfg.exchange_segment,
                        symbol=self.cfg.symbol,
                        side=exit_side,
                        qty=self.cfg.qty,
                        product=self.cfg.product,
                    )
                except Exception as exit_err:
                    self._emit("ERROR", f"EMERGENCY EXIT ALSO FAILED ({exit_err}). CHECK BROKER APP IMMEDIATELY!")
                self.state = BotState.KILL_SWITCH
                return False

            self.position = Position(
                exchange_segment=self.cfg.exchange_segment,
                symbol=self.cfg.symbol,
                side=side,
                qty=self.cfg.qty,
                entry_price=fill_price,
                sl_price=sl_price,
                target_price=target_price,
                entry_order_id=entry_oid,
                sl_order_id=sl_order_id,
                entry_time=now,
                signal_prob=prob,
                highest_seen=fill_price,
                lowest_seen=fill_price,
            )
            self.state = BotState.IN_POSITION
            self.stats.trades_taken += 1
            self._emit(
                "INFO",
                f"OPENED {side} {self.cfg.symbol} x{self.cfg.qty} @ {fill_price:.2f} | SL={sl_price:.2f} | TGT={target_price:.2f} | ML={prob:.1%}",
            )
            return True

    async def on_broker_order_update(self, order: dict) -> None:
        async with self._lock:
            pos = self.position
            if self.state != BotState.IN_POSITION or pos is None:
                return
            oid = str(order.get("order_id", ""))
            status = str(order.get("status", "")).upper()
            if oid == pos.sl_order_id and status in ("COMPLETED", "COMPLETE", "TRADED", "FILLED"):
                avg_paise = order.get("average_price") or order.get("avg_price") or 0
                exit_px = from_paise(avg_paise) if avg_paise else pos.sl_price
                await self._close_position(exit_px, datetime.now(), reason="BROKER_SL_FILLED", sl_already_triggered=True)

    async def on_tick(self, ltp: float, now: datetime) -> None:
        self.last_ltp = float(ltp)
        if isinstance(self.broker, PaperBrokerAdapter):
            self.broker.update_ltp(self.cfg.symbol, self.last_ltp)

        async with self._lock:
            pos = self.position
            if self.state != BotState.IN_POSITION or pos is None:
                return

            pos.highest_seen = max(pos.highest_seen, ltp)
            pos.lowest_seen = min(pos.lowest_seen, ltp)

            if self.cfg.enforce_session_hours and now.time() >= self.cfg.force_square_off:
                await self._close_position(ltp, now, reason="EOD_SQUARE_OFF")
                return

            now_mono = time.monotonic()

            if pos.side == "LONG":
                if ltp >= pos.target_price:
                    await self._close_position(ltp, now, reason="TARGET_HIT")
                    return
                if ltp <= pos.sl_price:
                    await self._close_position(ltp, now, reason="SL_HIT", sl_already_triggered=True)
                    return

                gain_pct = (pos.highest_seen - pos.entry_price) / pos.entry_price
                if not pos.breakeven_locked and gain_pct >= self.cfg.breakeven_trigger_pct:
                    new_sl = self._snap(pos.entry_price * (1.0 + self.cfg.slippage_and_cost_pct))
                    if new_sl > pos.sl_price:
                        await self._safe_modify_sl(pos, new_sl, now_mono, tag="BREAKEVEN_LOCK")
                        pos.breakeven_locked = True
                elif pos.breakeven_locked:
                    trail_sl = self._snap(pos.highest_seen * (1.0 - self.cfg.trail_step_pct))
                    if trail_sl > pos.sl_price and (now_mono - pos.last_sl_modify_monotonic) >= self.cfg.sl_modify_min_interval_sec:
                        await self._safe_modify_sl(pos, trail_sl, now_mono, tag="TRAIL_SL")

            else:
                if ltp <= pos.target_price:
                    await self._close_position(ltp, now, reason="TARGET_HIT")
                    return
                if ltp >= pos.sl_price:
                    await self._close_position(ltp, now, reason="SL_HIT", sl_already_triggered=True)
                    return

                gain_pct = (pos.entry_price - pos.lowest_seen) / pos.entry_price
                if not pos.breakeven_locked and gain_pct >= self.cfg.breakeven_trigger_pct:
                    new_sl = self._snap(pos.entry_price * (1.0 - self.cfg.slippage_and_cost_pct))
                    if new_sl < pos.sl_price:
                        await self._safe_modify_sl(pos, new_sl, now_mono, tag="BREAKEVEN_LOCK")
                        pos.breakeven_locked = True
                elif pos.breakeven_locked:
                    trail_sl = self._snap(pos.lowest_seen * (1.0 + self.cfg.trail_step_pct))
                    if trail_sl < pos.sl_price and (now_mono - pos.last_sl_modify_monotonic) >= self.cfg.sl_modify_min_interval_sec:
                        await self._safe_modify_sl(pos, trail_sl, now_mono, tag="TRAIL_SL")

    async def _safe_modify_sl(self, pos: Position, new_sl: float, now_mono: float, tag: str) -> None:
        try:
            await self.broker.modify_sl_order(pos.sl_order_id, new_sl, self.cfg.tick_size_inr)
            pos.sl_price = new_sl
            pos.last_sl_modify_monotonic = now_mono
            self._emit("INFO", f"{tag}: {pos.symbol} SL updated -> {new_sl:.2f}")
        except Exception as exc:
            self._emit("WARN", f"SL modify skipped/failed ({exc}); existing SL {pos.sl_price:.2f} remains active.")

    async def _close_position(
        self, exit_price: float, now: datetime, reason: str, sl_already_triggered: bool = False
    ) -> None:
        pos = self.position
        if pos is None:
            return

        exit_side = "SHORT" if pos.side == "LONG" else "LONG"
        if not sl_already_triggered:
            try:
                await self.broker.cancel_order(pos.sl_order_id)
            except Exception as exc:
                self._emit("WARN", f"Cancel SL warning ({exc}) — proceeding with market exit.")
            try:
                _, actual_exit = await self.broker.place_market_order(
                    exchange_segment=pos.exchange_segment,
                    symbol=pos.symbol,
                    side=exit_side,
                    qty=pos.qty,
                    product=self.cfg.product,
                )
                if actual_exit > 0:
                    exit_price = actual_exit
            except Exception as exc:
                self._emit("ERROR", f"Market exit order error ({exc})!")

        pnl = (
            (exit_price - pos.entry_price) * pos.qty
            if pos.side == "LONG"
            else (pos.entry_price - exit_price) * pos.qty
        )
        pnl = round(pnl, 2)

        self.stats.realized_pnl = round(self.stats.realized_pnl + pnl, 2)
        if pnl >= 0:
            self.stats.wins += 1
            self.stats.consecutive_losses = 0
        else:
            self.stats.losses += 1
            self.stats.consecutive_losses += 1
            self.stats.last_loss_time = now

        record = {
            "entry_time": pos.entry_time.strftime("%H:%M:%S"),
            "exit_time": now.strftime("%H:%M:%S"),
            "symbol": pos.symbol,
            "side": pos.side,
            "qty": pos.qty,
            "ml_prob_pct": round(pos.signal_prob * 100.0, 1),
            "entry": round(pos.entry_price, 2),
            "exit": round(exit_price, 2),
            "pnl": pnl,
            "reason": reason,
        }
        self.stats.trade_log.append(record)
        self._append_journal_csv(record)

        self._emit(
            "INFO",
            f"CLOSED {pos.side} {pos.symbol} ({reason}) @ {exit_price:.2f} | Trade PnL={pnl:+.2f} | Day PnL={self.stats.realized_pnl:+.2f}",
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
