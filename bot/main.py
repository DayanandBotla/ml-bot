from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from bot.auth import AuthMiddleware
from bot.candle_aggregator import LiveCandleAggregator
from bot.config import PROJECT_ROOT, BotConfig, now_ist
from bot.execution_engine import BotState, ExecutionEngine
from bot.filter_context import build_filter_context, evaluate_context_filters, recrossed_ema9_since
from bot.features import FEATURE_COLS, build_features, has_real_volume
from bot.model_guard import validate_bundle
from bot.notifier import Notifier
from bot.signal_filter import compute_position_qty, evaluate_signal_filters, option_qty_for_risk
from bot.signal_journal import SignalJournal, features_json, new_record
from bot.sahi_broker import (
    PaperBrokerAdapter,
    SahiBrokerAdapter,
    SahiFeedRunner,
    SimulatorFeedRunner,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("main")


# NSE cash/F&O continuous session; bars outside it are not built or scored in PAPER/LIVE
MARKET_OPEN = dt_time(9, 15)
MARKET_CLOSE = dt_time(15, 30)


class UpdateConfigRequest(BaseModel):
    # M9: sl_pct / target_pct are the triple-barrier label parameters the model was trained on (and the SPOT
    # exit levels). They are locked to .env and the model bundle; unknown fields are rejected, not ignored.
    model_config = ConfigDict(extra="forbid")

    min_signal_prob: Optional[float] = Field(None, ge=0.25, le=0.98)
    option_sl_pct: Optional[float] = Field(None, ge=0.02, le=0.60)
    option_target_pct: Optional[float] = Field(None, ge=0.02, le=2.0)
    option_breakeven_trigger_pct: Optional[float] = Field(None, ge=0.01, le=1.0)
    option_trail_step_pct: Optional[float] = Field(None, ge=0.01, le=1.0)
    max_trades_per_day: Optional[int] = Field(None, ge=1, le=20)
    max_daily_loss_inr: Optional[float] = Field(None, ge=100.0, le=500000.0)
    max_consecutive_losses: Optional[int] = Field(None, ge=1, le=10)
    allow_short: Optional[bool] = None
    enforce_session_hours: Optional[bool] = None


class SelectInstrumentRequest(BaseModel):
    exchange_segment: str
    symbol: str
    qty: int = Field(ge=1)
    instrument_id: Optional[int] = None
    tick_size_inr: Optional[float] = None
    lot_size: Optional[int] = Field(None, ge=1)
    freeze_quantity: Optional[int] = Field(None, ge=0)


class BotRuntime:
    def __init__(self):
        self.cfg = BotConfig()
        self.events: deque[dict] = deque(maxlen=120)
        self.feed_status: str = "INIT"
        self.broker_info: dict = {}
        self.long_model = None
        self.short_model = None
        self.last_long_prob: float = 0.0
        self.last_short_prob: float = 0.0
        self.last_bar_time: str = "-"
        self.score_history: deque[dict] = deque(maxlen=60)
        self.validation_report: dict = {}
        self.feature_cols: list[str] = list(FEATURE_COLS)
        self.model_block_reason: Optional[str] = None
        self.ws_clients: set[WebSocket] = set()

        self.aggregator = LiveCandleAggregator(
            timeframe_minutes=self.cfg.timeframe_minutes, flush_grace_sec=self.cfg.bar_flush_grace_sec
        )
        self.sahi_adapter: Optional[SahiBrokerAdapter] = None
        self.feed_runner = None
        self.engine: Optional[ExecutionEngine] = None
        self.last_spread_pct: Optional[float] = None
        self._last_tick_mono: float = 0.0
        self._last_signal_tick_mono: float = 0.0  # M6: staleness of the signal feed, not of any instrument
        self._stale_warned: bool = False
        self._last_broadcast_mono: float = 0.0
        self._watchdog_task: Optional[asyncio.Task] = None
        self._active_option_id: int = 0
        self._next_relogin_mono: float = 0.0
        self._last_spot: float = 0.0
        self.notifier = Notifier(prefix=f"ML-BOT {self.cfg.mode}")
        self.signal_journal = SignalJournal(self.cfg.logs_dir, self.cfg.mode)

    def push_event(self, level: str, message: str) -> None:
        self.events.appendleft(
            {"time": now_ist().strftime("%H:%M:%S"), "level": level, "msg": message}
        )
        if level == "ERROR":
            self.notifier.send(message)

    def load_models(self) -> None:
        self.model_block_reason = None
        long_bundle = None
        if Path(self.cfg.long_model_path).exists():
            long_bundle = joblib.load(self.cfg.long_model_path)
            self.long_model = long_bundle["model"]
            self.feature_cols = list(long_bundle.get("feature_cols") or FEATURE_COLS)
            self.push_event("INFO", f"Loaded calibrated LONG model ({Path(self.cfg.long_model_path).name}).")
        else:
            self.push_event(
                "WARN",
                "LONG model missing. Fetch real data (scripts/fetch_sahi_history.py) and run `python -m bot.train_model --csv <file>`.",
            )

        short_bundle = None
        if Path(self.cfg.short_model_path).exists():
            short_bundle = joblib.load(self.cfg.short_model_path)
            self.short_model = short_bundle["model"]
            self.push_event("INFO", f"Loaded calibrated SHORT model ({Path(self.cfg.short_model_path).name}).")

        # C5: refuse to trade a model whose provenance does not match this bot
        blocking, warnings = validate_bundle(long_bundle, self.cfg)
        if short_bundle is not None and self.cfg.allow_short:
            b2, w2 = validate_bundle(short_bundle, self.cfg)
            blocking += [f"SHORT: {m}" for m in b2 if m not in blocking]
            warnings += [f"SHORT: {m}" for m in w2 if m not in warnings]
        for w in warnings:
            self.push_event("WARN", f"Model check: {w}")
        if blocking:
            self.model_block_reason = "; ".join(blocking)
            self.push_event("ERROR", f"Model check FAILED -> entries blocked: {self.model_block_reason}")

        if Path(self.cfg.validation_report_path).exists():
            self.validation_report = json.loads(Path(self.cfg.validation_report_path).read_text(encoding="utf-8"))

    async def preload_warmup(self, broker) -> None:
        sample_csv = PROJECT_ROOT / "data" / "sample_5m.csv"
        nifty_csv = PROJECT_ROOT / "data" / "nifty50_spot_5m.csv"
        warmup_id = self.cfg.signal_instrument_id if self.cfg.signal_underlying_mode else self.cfg.instrument_id

        if self.cfg.mode == "SIMULATOR":
            csv_src = nifty_csv if (self.cfg.signal_underlying_mode and nifty_csv.exists()) else sample_csv
            if csv_src.exists():
                df = pd.read_csv(csv_src, parse_dates=["datetime"]).set_index("datetime").sort_index()
                loaded = self.aggregator.preload_history(df.tail(80))
                self.push_event("INFO", f"Preloaded {loaded} warm-up bars from {csv_src.name}.")
        elif self.cfg.mode in ("LIVE", "PAPER") and warmup_id > 0:
            try:
                hist = await broker.get_historical_candles(
                    warmup_id, self.cfg.timeframe_minutes, bars=120
                )
                if not hist.empty:
                    cur_bucket = self.aggregator._bucket(now_ist())
                    closed = hist[hist.index < cur_bucket]
                    loaded = self.aggregator.preload_history(closed)
                    self.push_event("INFO", f"Preloaded {loaded} closed Sahi candles (ID={warmup_id}) for instant warm-up.")
            except Exception as exc:
                self.push_event("WARN", f"Historical warm-up fetch skipped ({exc}); collecting live bars.")

    async def startup(self) -> None:
        if self.cfg.mode == "LIVE" and not self.cfg.live_confirmed:
            self.push_event(
                "ERROR",
                "BOT_MODE=LIVE but BOT_CONFIRM_LIVE is not set to I_UNDERSTAND_REAL_ORDERS -> running in PAPER mode.",
            )
            self.cfg.mode = "PAPER"
        if self.cfg.mode not in ("LIVE", "PAPER", "SIMULATOR"):
            self.push_event("ERROR", f"Unknown BOT_MODE={self.cfg.mode!r} -> running in PAPER mode.")
            self.cfg.mode = "PAPER"
        self._live_limits = {
            "min_signal_prob": self.cfg.min_signal_prob,
            "max_trades_per_day": self.cfg.max_trades_per_day,
            "max_daily_loss_inr": self.cfg.max_daily_loss_inr,
            "max_consecutive_losses": self.cfg.max_consecutive_losses,
            "option_sl_pct": self.cfg.option_sl_pct,
        }
        self.load_models()

        if self.cfg.mode == "LIVE":
            self.sahi_adapter = SahiBrokerAdapter(self.cfg)
            broker = self.sahi_adapter
        elif self.cfg.mode == "PAPER":
            self.sahi_adapter = SahiBrokerAdapter(self.cfg)
            broker = PaperBrokerAdapter(self.cfg, sahi_reader=self.sahi_adapter)
        else:
            self.cfg.mode = "SIMULATOR"
            broker = PaperBrokerAdapter(self.cfg, sahi_reader=None)

        if self.cfg.mode in ("LIVE", "PAPER"):
            self.aggregator.session = (MARKET_OPEN, MARKET_CLOSE)
        state_path = str(Path(self.cfg.logs_dir) / f"engine_state_{self.cfg.mode.lower()}.json")
        self.engine = ExecutionEngine(self.cfg, broker, event_sink=self.push_event, state_path=state_path)
        self.signal_journal = SignalJournal(self.cfg.logs_dir, self.cfg.mode)
        self.engine.restore()
        self.engine.entry_block_reason = self.model_block_reason
        if self.model_block_reason and self.engine.state == BotState.FLAT:
            self.engine.state = BotState.PAUSED

        try:
            self.broker_info = await broker.connect()
            if self.cfg.signal_underlying_mode:
                if self.cfg.signal_instrument_id <= 0:
                    sig_info = await broker.resolve_signal_instrument(
                        self.cfg.signal_symbol, self.cfg.signal_exchange_segment
                    )
                    self.cfg.signal_instrument_id = int(sig_info["id"])
                self.push_event(
                    "INFO",
                    f"Connected [{self.cfg.mode}] Spot->Option mode | Signal={self.cfg.signal_exchange_segment}:{self.cfg.signal_symbol} (ID={self.cfg.signal_instrument_id})",
                )
            else:
                self.push_event(
                    "INFO",
                    f"Connected [{self.cfg.mode}] -> {self.cfg.exchange_segment}:{self.cfg.symbol} (ID={self.cfg.instrument_id})",
                )
            await self.engine.reconcile_broker_state()
        except Exception as exc:
            if self.engine.position is None:
                self.push_event("ERROR", f"Broker connection error: {exc}. Falling back to PAUSED state.")
                self.engine.state = BotState.PAUSED
            else:
                self.push_event("ERROR", f"Broker connection error with a restored open position: {exc}. KILL SWITCH.")
                self.engine.state = BotState.KILL_SWITCH

        await self.preload_warmup(broker)

        loop = asyncio.get_running_loop()
        if self.cfg.mode in ("LIVE", "PAPER") and self.sahi_adapter and self.sahi_adapter.api is not None:
            feed_id = self.cfg.signal_instrument_id if self.cfg.signal_underlying_mode else self.cfg.instrument_id
            self.feed_runner = SahiFeedRunner(
                sahi_adapter=self.sahi_adapter,
                loop=loop,
                on_tick=self.on_tick,
                on_order_update=self.engine.on_broker_order_update,
                on_status=self._set_feed_status,
                on_spread=self._set_spread,
                on_error=lambda msg: self.push_event("ERROR", msg),
                on_order_reconnect=self.engine.reconcile_broker_state,
                on_instrument_tick=self.on_instrument_tick,
            )
            self.feed_runner.start(feed_id)
            pos = self.engine.position
            if pos is not None and pos.instrument_id > 0 and pos.instrument_id != feed_id:
                self._active_option_id = pos.instrument_id
                self.feed_runner.subscribe_instrument(pos.instrument_id)
        elif self.cfg.mode in ("LIVE", "PAPER"):
            # Never feed simulated prices into a PAPER/LIVE session: that would look like real paper trading.
            self.feed_runner = None
            self.feed_status = "NO_BROKER_CONNECTION"
            self.push_event(
                "ERROR",
                f"{self.cfg.mode}: Sahi login failed or credentials missing -> no market data, bot stays PAUSED. "
                "Fix SAHI_KEY_ID / SAHI_SECRET / SAHI_TOTP_SECRET in .env and restart.",
            )
            if self.engine.state == BotState.FLAT:
                self.engine.state = BotState.PAUSED
        else:
            self.feed_runner = SimulatorFeedRunner(
                on_tick=self.on_tick,
                on_status=self._set_feed_status,
                timeframe_minutes=self.cfg.timeframe_minutes,
            )
            self.feed_runner.start()

        self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def shutdown(self) -> None:
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
        if self.feed_runner is not None:
            self.feed_runner.stop()

    def _set_feed_status(self, status: str) -> None:
        self.feed_status = status

    def _set_spread(self, spread_pct: float) -> None:
        self.last_spread_pct = spread_pct

    async def _watchdog_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(1.0)
                if self.engine is None:
                    continue
                ist_now = now_ist()

                # Close quiet forming candles on schedule even when no tick arrives in the new bar
                flushed_df = self.aggregator.flush_if_due(ist_now)
                if flushed_df is not None and len(flushed_df) >= self.cfg.min_history_bars:
                    # scored in its own task: the REST refresh (H10) must not delay EOD/kill-switch handling below
                    asyncio.create_task(self._score_and_broadcast(flushed_df, ist_now))

                # H12: Sahi tokens expire at 06:00 IST; refresh before the session instead of failing on the first order
                if (
                    self.sahi_adapter is not None
                    and self.sahi_adapter.api is not None
                    and dt_time(8, 45) <= ist_now.time() <= dt_time(15, 30)
                    and self.sahi_adapter.token_is_stale(ist_now)
                    and time.monotonic() >= self._next_relogin_mono
                ):
                    self._next_relogin_mono = time.monotonic() + 60.0
                    try:
                        await asyncio.to_thread(self.sahi_adapter.relogin)
                        self.push_event("INFO", "Pre-market Sahi token refresh OK.")
                    except Exception as exc:
                        self.push_event("ERROR", f"Pre-market Sahi token refresh failed: {exc}")

                # H13: a KILL_SWITCH that still holds a position keeps trying to flatten
                if self.engine.state == BotState.KILL_SWITCH and self.engine.position is not None:
                    await self.engine.retry_flatten(ist_now)
                    await self.broadcast_state(force=True)

                # Enforce EOD square-off even if the tick feed stalls
                if (
                    self.engine.state == BotState.IN_POSITION
                    and self.cfg.enforce_session_hours
                    and ist_now.time() >= self.cfg.force_square_off
                    and self.engine.last_ltp > 0
                ):
                    await self.engine.on_tick(self.engine.last_ltp, ist_now)
                    await self.broadcast_state(force=True)

                # Stale-feed watchdog during live market hours
                if (
                    self.cfg.mode in ("LIVE", "PAPER")
                    and self._last_signal_tick_mono > 0
                    and dt_time(9, 15) <= ist_now.time() <= dt_time(15, 25)
                ):
                    age = time.monotonic() - self._last_signal_tick_mono
                    if age > self.cfg.max_tick_staleness_sec and not self._stale_warned:
                        self._stale_warned = True
                        self.feed_status = "STALE_FEED"
                        self.push_event("WARN", f"Tick feed stale for {age:.0f}s during market hours.")
                        await self.broadcast_state(force=True)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log.exception("Watchdog crashed")
            self.push_event("ERROR", f"Watchdog crashed: {exc!r} -> restarting watchdog.")
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def _score_and_broadcast(self, closed_df: pd.DataFrame, ts: datetime) -> None:
        try:
            await self._score_closed_candle(closed_df, ts)
        except Exception as exc:
            log.exception("Scoring failed")
            self.push_event("ERROR", f"Signal scoring failed for bar {closed_df.index[-1]}: {exc!r}")
        await self.broadcast_state(force=True)

    async def on_instrument_tick(
        self,
        instrument_id: int,
        ts: datetime,
        ltp: float,
        volume_today: Optional[float],
        spread_pct: Optional[float] = None,
    ) -> None:
        if self.engine is None:
            return

        self._last_tick_mono = time.monotonic()
        if spread_pct is not None:
            self.last_spread_pct = spread_pct

        is_signal_tick = (
            not self.cfg.signal_underlying_mode
            or instrument_id <= 0
            or instrument_id == self.cfg.signal_instrument_id
        )

        pos = self.engine.position
        if (
            spread_pct is not None
            and pos is not None
            and instrument_id > 0
            and instrument_id == pos.instrument_id
            and isinstance(self.engine.broker, PaperBrokerAdapter)
        ):
            # PAPER: simulated exits pay at least half the live quoted spread
            self.engine.broker.update_ltp(pos.symbol, ltp, spread_pct)
        await self.engine.on_tick(ltp, ts, instrument_id=instrument_id if instrument_id > 0 else None)

        # Unsubscribe option stream once position is closed
        if self._active_option_id > 0 and self.engine.position is None:
            if isinstance(self.feed_runner, SahiFeedRunner) and self._active_option_id != self.cfg.signal_instrument_id:
                self.feed_runner.unsubscribe_instrument(self._active_option_id)
            self._active_option_id = 0

        if self.cfg.signal_underlying_mode and is_signal_tick and instrument_id > 0:
            self._last_spot = ltp
            await self.engine.on_underlying_tick(ltp, ts)

        closed_now = False
        if is_signal_tick:
            self._last_signal_tick_mono = time.monotonic()
            if self._stale_warned:
                self._stale_warned = False
                self.feed_status = "CONNECTED"
            vol_delta = self.aggregator.compute_volume_delta(ts, volume_today, fallback_delta=0.0)
            closed_df = self.aggregator.add_tick(ts, ltp, vol_delta)
            closed_now = closed_df is not None and len(closed_df) >= self.cfg.min_history_bars
            if closed_now:
                try:
                    await self._score_closed_candle(closed_df, ts)
                except Exception as exc:
                    log.exception("Scoring failed")
                    self.push_event("ERROR", f"Signal scoring failed for bar {closed_df.index[-1]}: {exc!r}")

        await self.broadcast_state(force=closed_now)

    async def on_tick(self, ts: datetime, ltp: float, volume_today: Optional[float]) -> None:
        await self.on_instrument_tick(0, ts, ltp, volume_today, None)

    async def _refresh_closed_bars(self, closed_df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
        """
        H10: the model was trained on broker REST candles, so score on them too. Pull the last few closed
        candles from REST and let them override tick-built bars (also repairs gaps (M6) and late ticks (M7)).
        Returns (bars, last_bar_confirmed_by_rest).
        """
        if self.cfg.mode not in ("LIVE", "PAPER") or not self.cfg.rest_bar_refresh or self.engine is None:
            return closed_df, False
        sig_id = self.cfg.signal_instrument_id if self.cfg.signal_underlying_mode else self.cfg.instrument_id
        if sig_id <= 0:
            return closed_df, False
        last_ts = closed_df.index[-1]
        deadline = time.monotonic() + max(0.0, self.cfg.rest_bar_wait_sec)
        while True:
            try:
                rest = await self.engine.broker.get_historical_candles(sig_id, self.cfg.timeframe_minutes, bars=30)
            except Exception as exc:
                self.push_event("WARN", f"REST candle refresh failed ({exc!r}); scoring tick-built bar.")
                return closed_df, False
            if rest is not None and not rest.empty and last_ts in rest.index:
                cutoff = last_ts + pd.Timedelta(minutes=self.cfg.timeframe_minutes)
                changed = self.aggregator.merge_history(rest[rest.index <= last_ts], before=cutoff)
                if changed:
                    log.info("REST refresh replaced %d tick-built bars up to %s", changed, last_ts)
                return self.aggregator.history_df(), True
            if time.monotonic() >= deadline:
                return closed_df, False
            await asyncio.sleep(1.0)

    async def _score_closed_candle(self, closed_df: pd.DataFrame, ts: datetime) -> None:
        """Score one closed bar and journal the outcome (H11), whatever path it takes."""
        bar_ts = closed_df.index[-1]
        bar_dt = bar_ts.to_pydatetime() if hasattr(bar_ts, "to_pydatetime") else bar_ts
        jr = new_record(self.cfg.mode, bar_dt, now_ist())
        try:
            await self._score_bar(closed_df, ts, jr)
        except Exception as exc:
            jr["decision"], jr["reason"] = "ERROR", repr(exc)
            raise
        finally:
            self.signal_journal.write(jr)

    @staticmethod
    def _jr_set(jr: dict, decision: str, reason: str = "") -> None:
        jr["decision"] = decision
        jr["reason"] = reason

    async def _score_bar(self, closed_df: pd.DataFrame, ts: datetime, jr: dict) -> None:
        was_partial = self.aggregator.last_closed_is_partial()
        closed_df, confirmed = await self._refresh_closed_bars(closed_df)
        jr["bar_source"] = "REST" if confirmed else "TICKS"
        jr["spot_close"] = round(float(closed_df["close"].iloc[-1]), 2)
        if was_partial and not confirmed:
            # M10: first bar after a restart missed its opening ticks; its OHLC is wrong
            self._jr_set(jr, "SKIPPED", "partial first bar after start")
            self.push_event("INFO", f"Bar {closed_df.index[-1]} skipped: partial first bar after start, no REST copy.")
            return
        feat_df = build_features(closed_df)
        latest = feat_df[self.feature_cols].iloc[[-1]]
        full_row = feat_df[FEATURE_COLS].iloc[-1]
        ctx_df = build_filter_context(closed_df)
        ctx_row = ctx_df.iloc[-1].to_dict()
        # journal model features AND filter context on every bar, so F-filters can be measured on paper data
        jr["features"] = features_json({**full_row.to_dict(), **{f"ctx_{k}": v for k, v in ctx_row.items()}})
        if latest.isna().any().any():
            nan_cols = [c for c in self.feature_cols if pd.isna(latest[c].iloc[0])]
            self._jr_set(jr, "SKIPPED", f"NaN features {nan_cols}")
            self.push_event("WARN", f"Bar {closed_df.index[-1]} skipped: NaN features {nan_cols}")
            return

        self.last_bar_time = closed_df.index[-1].strftime("%H:%M")

        if self.long_model is not None:
            self.last_long_prob = float(self.long_model.predict_proba(latest)[0, 1])
        if self.short_model is not None:
            self.last_short_prob = float(self.short_model.predict_proba(latest)[0, 1])

        jr["long_prob"] = round(self.last_long_prob, 4) if self.long_model is not None else ""
        jr["short_prob"] = round(self.last_short_prob, 4) if self.short_model is not None else ""
        jr["entry_threshold"] = round(self.cfg.entry_threshold(), 4)

        self.score_history.append(
            {
                "t": self.last_bar_time,
                "long": round(self.last_long_prob * 100.0, 1),
                "short": round(self.last_short_prob * 100.0, 1),
            }
        )

        sig_side: Optional[str] = None
        sig_prob = 0.0
        thr = self.cfg.entry_threshold()
        long_hit = self.long_model is not None and self.last_long_prob >= thr
        short_hit = self.cfg.allow_short and self.short_model is not None and self.last_short_prob >= thr
        if long_hit and short_hit:
            # M11: both models firing means the bar is ambiguous, not that LONG wins by default
            self._jr_set(jr, "SKIPPED", "conflicting LONG and SHORT signals")
            self.push_event(
                "INFO",
                f"Signal SKIPPED: conflicting LONG {self.last_long_prob:.1%} and SHORT {self.last_short_prob:.1%}",
            )
            return
        if self.long_model is not None and self.last_long_prob >= self.cfg.entry_threshold():
            sig_side = "LONG"
            sig_prob = self.last_long_prob
        elif (
            self.cfg.allow_short
            and self.short_model is not None
            and self.last_short_prob >= self.cfg.entry_threshold()
        ):
            sig_side = "SHORT"
            sig_prob = self.last_short_prob

        if sig_side is None:
            return
        jr["side"] = sig_side

        bars_since_loss: Optional[int] = None
        if self.engine.stats.last_loss_time is not None:
            bars_since_loss = max(
                0, int((ts - self.engine.stats.last_loss_time).total_seconds() // (self.cfg.timeframe_minutes * 60))
            )
        tick_age = (time.monotonic() - self._last_signal_tick_mono) if self._last_signal_tick_mono > 0 else None
        # M6: never enter on a stale signal feed, whether or not the spread filter is enabled
        if self.cfg.mode in ("LIVE", "PAPER") and tick_age is not None and tick_age > self.cfg.max_tick_staleness_sec:
            self._jr_set(jr, "SKIPPED", f"signal feed stale {tick_age:.0f}s")
            self.push_event("WARN", f"Signal SKIPPED ({sig_side}): signal feed stale for {tick_age:.0f}s")
            return

        decision = evaluate_signal_filters(
            sig_side,
            sig_prob,
            full_row,
            self.cfg,
            bars_since_last_loss=bars_since_loss,
            last_loss_side=self.engine.stats.last_loss_side,
            spread_pct=None if self.cfg.signal_underlying_mode else self.last_spread_pct,
            tick_age_sec=tick_age,
            volume_valid=has_real_volume(closed_df.tail(20)),
        )
        if not decision.allowed:
            self._jr_set(jr, "FILTERED", decision.reason)
            self.push_event("INFO", f"Signal FILTERED ({sig_side}): {decision.reason} [{decision.details}]")
            return

        # Phase 2 context filters (F2/F4/F5/F7/F8), each behind its own flag, default OFF
        bar_dt = closed_df.index[-1].to_pydatetime()
        recrossed = None
        if self.engine.stats.last_loss_side == sig_side:
            recrossed = recrossed_ema9_since(ctx_df, self.engine.stats.last_loss_time, sig_side)
        ok, why = evaluate_context_filters(sig_side, ctx_row, self.cfg, bar_dt, recrossed_ema9=recrossed)
        if not ok:
            self._jr_set(jr, "FILTERED", why)
            self.push_event("INFO", f"Signal FILTERED ({sig_side}): {why}")
            return

        if not self.cfg.signal_underlying_mode:
            qty_override = compute_position_qty(float(closed_df["close"].iloc[-1]), self.cfg)
            jr["qty"] = qty_override
            if qty_override <= 0:
                self._jr_set(jr, "SKIPPED", "sizing: one lot exceeds MAX_RISK_PER_TRADE_INR")
                self.push_event("WARN", f"Signal SKIPPED ({sig_side}): one lot exceeds MAX_RISK_PER_TRADE_INR")
                return
            self.push_event("INFO", f"Signal PASSED ({sig_side}): {decision.details} qty={qty_override}")
            opened = await self.engine.on_signal(
                sig_side, sig_prob, ts, qty_override=qty_override, ref_price=float(closed_df["close"].iloc[-1])
            )
            self._jr_set(jr, "OPENED" if opened else "NOT_OPENED", "" if opened else (self.engine.last_skip_reason or "not opened"))
            return

        spot_exits = self.cfg.exit_mode == "SPOT"
        opt_type = "CE" if sig_side == "LONG" else "PE"
        try:
            opt = await self.engine.broker.resolve_option_contract(
                self.cfg.signal_instrument_id,
                opt_type,
                strike_offset_steps=self.cfg.option_strike_offset_steps,
                min_dte_days=self.cfg.effective_min_dte_days(),
            )
        except Exception as exc:
            self._jr_set(jr, "SKIPPED", f"option chain resolve failed: {exc}")
            self.push_event("ERROR", f"Option chain resolve failed for {opt_type}: {exc}")
            return

        opt_spread = opt.get("spread_pct")
        jr["option_symbol"] = opt.get("symbol", "")
        jr["option_strike"] = opt.get("strike_inr", "")
        jr["option_expiry"] = opt.get("expiry", "")
        jr["option_ltp"] = opt.get("ltp_inr", "")
        jr["option_spread_pct"] = "" if opt_spread is None else round(float(opt_spread), 5)
        ok, why = evaluate_context_filters(
            sig_side, None, self.cfg, closed_df.index[-1].to_pydatetime(),
            option_ltp=float(opt.get("ltp_inr") or 0.0), option_spread_pct=opt_spread,
        )
        if not ok:  # F6
            self._jr_set(jr, "FILTERED", why)
            self.push_event("INFO", f"Signal FILTERED ({sig_side}->{opt.get('symbol')}): {why}")
            return
        if self.cfg.enable_spread_filter and opt_spread is not None and opt_spread > self.cfg.max_spread_pct:
            self._jr_set(jr, "FILTERED", f"option spread {opt_spread:.2%}")
            self.push_event(
                "INFO",
                f"Signal FILTERED ({sig_side}->{opt['symbol']}): Wide option spread {opt_spread:.2%} > {self.cfg.max_spread_pct:.2%}",
            )
            return

        lot = int(opt.get("lot_size") or 0)
        frz = int(opt.get("freeze_quantity") or 0)
        opt_ltp = float(opt.get("ltp_inr") or 0.0)
        spot_now = self._last_spot if self._last_spot > 0 else float(closed_df["close"].iloc[-1])
        qty_override, risk_inr, size_reason = option_qty_for_risk(
            self.cfg, opt_ltp, lot, frz, spot_now, float(opt.get("delta") or 0.5)
        )
        jr["qty"] = qty_override
        if qty_override <= 0:
            # M4: never guess a lot size or force a lot that breaks the risk cap
            self._jr_set(jr, "SKIPPED", f"sizing: {size_reason}")
            self.push_event("WARN", f"Signal SKIPPED ({sig_side}->{opt.get('symbol')}): {size_reason}")
            return

        if isinstance(self.engine.broker, PaperBrokerAdapter) and opt_ltp > 0:
            self.engine.broker.update_ltp(opt["symbol"], opt_ltp, opt_spread)

        self.push_event(
            "INFO",
            f"Signal PASSED ({sig_side} -> {opt['symbol']} @ {opt_ltp:.2f}): {decision.details} qty={qty_override} risk~Rs{risk_inr:.0f}",
        )
        opened = await self.engine.on_signal(
            side="LONG",
            prob=sig_prob,
            now=ts,
            qty_override=qty_override,
            trade_symbol=opt["symbol"],
            trade_segment=opt["exchange_segment"],
            trade_instrument_id=int(opt["instrument_id"]),
            trade_tick_size_inr=float(opt["tick_size_inr"]),
            sl_pct_override=self.cfg.option_disaster_sl_pct if spot_exits else self.cfg.option_sl_pct,
            target_pct_override=self.cfg.option_target_pct,
            be_trigger_override=self.cfg.option_breakeven_trigger_pct,
            trail_step_override=self.cfg.option_trail_step_pct,
            signal_direction=sig_side,
            ref_price=opt_ltp if opt_ltp > 0 else None,
            exit_mode="SPOT" if spot_exits else "PREMIUM",
            spot_ref=self._last_spot if self._last_spot > 0 else float(closed_df["close"].iloc[-1]),
        )
        self._jr_set(jr, "OPENED" if opened else "NOT_OPENED", "" if opened else (self.engine.last_skip_reason or "not opened"))
        if opened and int(opt["instrument_id"]) > 0:
            self._active_option_id = int(opt["instrument_id"])
            if isinstance(self.feed_runner, SahiFeedRunner):
                self.feed_runner.subscribe_instrument(self._active_option_id)

    def snapshot(self) -> dict:
        eng = self.engine
        pos = eng.position if eng else None
        open_pos = None
        if pos is not None:
            open_pos = {
                "symbol": pos.symbol,
                "side": pos.side,
                "qty": pos.qty,
                "entry": round(pos.entry_price, 2),
                "sl": round(pos.sl_price, 2),
                "target": round(pos.target_price, 2),
                "breakeven_locked": pos.breakeven_locked,
                "signal_prob_pct": round(pos.signal_prob * 100.0, 1),
                "entry_time": pos.entry_time.strftime("%H:%M:%S"),
                "unrealized_pnl": eng.unrealized_pnl(),
            }

        return {
            "server_time": now_ist().strftime("%H:%M:%S"),
            "mode": self.cfg.mode,
            "feed_status": self.feed_status,
            "bot_state": eng.state.value if eng else "INIT",
            "ltp": round(eng.last_ltp, 2) if eng else 0.0,
            "bars_loaded": len(self.aggregator.history),
            "bars_required": self.cfg.min_history_bars,
            "last_bar_time": self.last_bar_time,
            "ml_scores": {
                "long_pct": round(self.last_long_prob * 100.0, 2),
                "short_pct": round(self.last_short_prob * 100.0, 2),
                "threshold_pct": round(self.cfg.entry_threshold() * 100.0, 1),
                "long_loaded": self.long_model is not None,
                "short_loaded": self.short_model is not None,
            },
            "stats": {
                "realized_pnl": eng.stats.realized_pnl if eng else 0.0,
                "unrealized_pnl": eng.unrealized_pnl() if eng else 0.0,
                "net_pnl": round((eng.stats.realized_pnl + eng.unrealized_pnl()), 2) if eng else 0.0,
                "trades_taken": eng.stats.trades_taken if eng else 0,
                "wins": eng.stats.wins if eng else 0,
                "losses": eng.stats.losses if eng else 0,
                "win_rate_pct": eng.stats.win_rate_pct if eng else 0.0,
                "consecutive_losses": eng.stats.consecutive_losses if eng else 0,
            },
            "open_position": open_pos,
            "config": self.cfg.to_public_dict(),
            "candles": self.aggregator.get_recent_candles(limit=36),
            "score_history": list(self.score_history)[-30:],
            "trade_log": list(reversed(eng.stats.trade_log[-30:])) if eng else [],
            "events": list(self.events)[:40],
            "validation_report": self.validation_report,
        }

    async def broadcast_state(self, force: bool = False) -> None:
        if not self.ws_clients:
            return
        now_m = time.monotonic()
        if not force and (now_m - self._last_broadcast_mono) < 0.15:
            return
        self._last_broadcast_mono = now_m
        payload = json.dumps(self.snapshot())
        dead = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)


runtime = BotRuntime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await runtime.startup()
    yield
    await runtime.shutdown()


app = FastAPI(title="Sahi ML Intraday Bot", lifespan=lifespan)
app.add_middleware(
    AuthMiddleware,
    username=runtime.cfg.ui_username,
    password=runtime.cfg.ui_password,
    allow_no_auth=runtime.cfg.allow_no_auth,
)


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    html_path = PROJECT_ROOT / "web" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/state")
async def get_state():
    return runtime.snapshot()


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    await websocket.accept()
    runtime.ws_clients.add(websocket)
    try:
        await websocket.send_text(json.dumps(runtime.snapshot()))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        runtime.ws_clients.discard(websocket)
    except Exception:
        runtime.ws_clients.discard(websocket)


@app.post("/api/bot/arm")
async def arm_bot():
    state = await runtime.engine.arm()
    await runtime.broadcast_state()
    return {"bot_state": state}


@app.post("/api/bot/pause")
async def pause_bot():
    state = await runtime.engine.pause()
    await runtime.broadcast_state()
    return {"bot_state": state}


@app.post("/api/bot/kill-switch")
async def kill_switch():
    state = await runtime.engine.trigger_kill_switch()
    await runtime.broadcast_state()
    return {"bot_state": state}


@app.post("/api/bot/reset-kill-switch")
async def reset_kill_switch():
    state = await runtime.engine.reset_kill_switch()
    await runtime.broadcast_state()
    return {"bot_state": state}


@app.post("/api/config")
async def update_config(req: UpdateConfigRequest):
    if runtime.engine.state == BotState.IN_POSITION:
        raise HTTPException(status_code=409, detail="Cannot edit risk parameters while in an open position.")
    updates = req.model_dump(exclude_none=True)
    if runtime.cfg.mode == "LIVE":
        # In LIVE the dashboard may only tighten risk relative to the values the process started with.
        lim = getattr(runtime, "_live_limits", {})
        violations = []
        if "min_signal_prob" in updates and updates["min_signal_prob"] < lim.get("min_signal_prob", 0.0):
            violations.append("min_signal_prob below startup value")
        if "max_trades_per_day" in updates and updates["max_trades_per_day"] > lim.get("max_trades_per_day", 0):
            violations.append("max_trades_per_day above startup value")
        if "max_daily_loss_inr" in updates and updates["max_daily_loss_inr"] > lim.get("max_daily_loss_inr", 0.0):
            violations.append("max_daily_loss_inr above startup value")
        if "max_consecutive_losses" in updates and updates["max_consecutive_losses"] > lim.get("max_consecutive_losses", 0):
            violations.append("max_consecutive_losses above startup value")
        if "option_sl_pct" in updates and updates["option_sl_pct"] > lim.get("option_sl_pct", 0.0):
            violations.append("option_sl_pct above startup value")
        if updates.get("enforce_session_hours") is False:
            violations.append("session hours cannot be disabled in LIVE")
        if violations:
            raise HTTPException(status_code=422, detail="LIVE mode only allows tightening risk: " + "; ".join(violations))
    for k, v in updates.items():
        setattr(runtime.cfg, k, v)
    runtime.push_event("INFO", f"Updated discipline config: {updates}")
    await runtime.broadcast_state()
    return {"config": runtime.cfg.to_public_dict()}


@app.get("/api/sahi/instruments")
async def search_instruments(q: str = "", segment: Optional[str] = None):
    results = await runtime.engine.broker.search_instruments(query=q, segment=segment, limit=25)
    return {"instruments": results}


@app.post("/api/sahi/select-instrument")
async def select_instrument(req: SelectInstrumentRequest):
    if runtime.engine.state == BotState.IN_POSITION:
        raise HTTPException(status_code=409, detail="Close open position before switching instrument.")
    lot_size = req.lot_size or 1
    if req.qty % lot_size != 0:
        raise HTTPException(status_code=422, detail=f"qty={req.qty} must be a multiple of lot_size={lot_size}.")
    if req.freeze_quantity and req.freeze_quantity > 0 and req.qty > req.freeze_quantity:
        raise HTTPException(
            status_code=422,
            detail=f"qty={req.qty} exceeds freeze_quantity={req.freeze_quantity}.",
        )
    runtime.cfg.exchange_segment = req.exchange_segment.upper()
    runtime.cfg.symbol = req.symbol.upper()
    runtime.cfg.qty = req.qty
    runtime.cfg.lot_size = lot_size
    if req.freeze_quantity is not None:
        runtime.cfg.freeze_quantity = req.freeze_quantity
    if req.instrument_id:
        runtime.cfg.instrument_id = req.instrument_id
    if req.tick_size_inr:
        runtime.cfg.tick_size_inr = req.tick_size_inr

    runtime.aggregator = LiveCandleAggregator(
        timeframe_minutes=runtime.cfg.timeframe_minutes, flush_grace_sec=runtime.cfg.bar_flush_grace_sec
    )
    if runtime.cfg.mode in ("LIVE", "PAPER"):
        runtime.aggregator.session = (MARKET_OPEN, MARKET_CLOSE)
    await runtime.preload_warmup(runtime.engine.broker)
    if isinstance(runtime.feed_runner, SahiFeedRunner) and runtime.cfg.instrument_id > 0:
        runtime.feed_runner.start(runtime.cfg.instrument_id)

    runtime.push_event("INFO", f"Switched active instrument -> {runtime.cfg.exchange_segment}:{runtime.cfg.symbol} x{runtime.cfg.qty}")
    await runtime.broadcast_state()
    return {"config": runtime.cfg.to_public_dict()}
