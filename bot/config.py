from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def now_ist() -> datetime:
    """Return current wall-clock time in IST as a naive datetime matching market hours."""
    return datetime.now(IST).replace(tzinfo=None)

if os.getenv("MLBOT_SKIP_DOTENV") != "1":  # tests set this so a deployed .env never leaks into them
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_time(name: str, default: str) -> time:
    hh, mm = os.getenv(name, default).strip().split(":")[:2]
    return time(int(hh), int(mm))


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class BotConfig:
    # Execution Mode: "SIMULATOR", "PAPER", or "LIVE"
    mode: str = field(default_factory=lambda: os.getenv("BOT_MODE", "PAPER").upper())

    # Sahi Credentials
    sahi_key_id: str = field(default_factory=lambda: os.getenv("SAHI_KEY_ID", ""))
    sahi_secret: str = field(default_factory=lambda: os.getenv("SAHI_SECRET", ""))
    sahi_totp_secret: str = field(default_factory=lambda: os.getenv("SAHI_TOTP_SECRET", ""))

    # Active Instrument (Order API uses exchange_segment + symbol; Market Data uses instrument_id)
    exchange_segment: str = field(default_factory=lambda: os.getenv("SAHI_EXCHANGE_SEGMENT", "NFO").upper())
    symbol: str = field(default_factory=lambda: os.getenv("SAHI_SYMBOL", "NIFTY_DEMO_CE").upper())
    qty: int = field(default_factory=lambda: int(os.getenv("SAHI_QTY", "65")))
    product: str = field(default_factory=lambda: os.getenv("SAHI_PRODUCT", "I").upper())  # I = Intraday, M = Margin, C = CNC
    tick_size_inr: float = field(default_factory=lambda: float(os.getenv("SAHI_TICK_SIZE_INR", "0.05")))
    instrument_id: int = 0  # Resolved from Sahi Scrip Master on startup
    lot_size: int = 1
    freeze_quantity: int = 0  # 0 = unbounded / unknown

    # Underlying Spot Signal -> ATM CE/PE Option Execution Mode
    signal_underlying_mode: bool = field(default_factory=lambda: _env_bool("SIGNAL_UNDERLYING_MODE", False))
    signal_exchange_segment: str = field(default_factory=lambda: os.getenv("SAHI_SIGNAL_SEGMENT", "NSE").upper())
    signal_symbol: str = field(default_factory=lambda: os.getenv("SAHI_SIGNAL_SYMBOL", "NIFTY 50"))
    signal_instrument_id: int = field(default_factory=lambda: int(os.getenv("SAHI_SIGNAL_INSTRUMENT_ID", "0")))
    option_strike_offset_steps: int = field(default_factory=lambda: int(os.getenv("OPTION_STRIKE_OFFSET_STEPS", "0")))
    option_min_dte_days: int = field(default_factory=lambda: int(os.getenv("OPTION_MIN_DTE_DAYS", "0")))
    # M8: what to do on expiry day. NEXT_EXPIRY (default) never buys a 0-DTE contract; ALLOW keeps 0-DTE.
    expiry_day_policy: str = field(default_factory=lambda: os.getenv("EXPIRY_DAY_POLICY", "NEXT_EXPIRY").strip().upper())
    option_sl_pct: float = field(default_factory=lambda: float(os.getenv("OPTION_SL_PCT", "0.15")))
    option_target_pct: float = field(default_factory=lambda: float(os.getenv("OPTION_TARGET_PCT", "0.25")))
    option_breakeven_trigger_pct: float = field(default_factory=lambda: float(os.getenv("OPTION_BREAKEVEN_TRIGGER_PCT", "0.12")))
    option_trail_step_pct: float = field(default_factory=lambda: float(os.getenv("OPTION_TRAIL_STEP_PCT", "0.08")))

    # H1: exits must match what the model was trained to predict. EXIT_MODE=SPOT (default in spot->option mode)
    # exits the option when NIFTY spot hits the label's +target_pct / -sl_pct levels or after LABEL_HORIZON_BARS
    # bars (time stop). The broker-side option stop becomes a wider disaster stop (OPTION_DISASTER_SL_PCT).
    # EXIT_MODE=PREMIUM keeps the old premium-based target/breakeven/trail exits.
    exit_mode: str = field(default_factory=lambda: os.getenv("EXIT_MODE", "SPOT").upper())
    option_disaster_sl_pct: float = field(default_factory=lambda: float(os.getenv("OPTION_DISASTER_SL_PCT", "0.35")))
    label_horizon_bars: int = field(default_factory=lambda: int(os.getenv("LABEL_HORIZON_BARS", "12")))
    enable_time_stop: bool = field(default_factory=lambda: _env_bool("ENABLE_TIME_STOP", True))

    # C5: LIVE refuses models trained on fewer trading days than this (PAPER only warns)
    min_training_days: int = field(default_factory=lambda: int(os.getenv("MIN_TRAINING_DAYS", "120")))

    # Candle & Model Parameters
    timeframe_minutes: int = field(default_factory=lambda: int(os.getenv("TIMEFRAME_MINUTES", "5")))
    min_history_bars: int = 60
    min_signal_prob: float = field(default_factory=lambda: float(os.getenv("MIN_SIGNAL_PROB", "0.35")))
    allow_short: bool = field(default_factory=lambda: _env_bool("ALLOW_SHORT", True))
    # H2: never take a trade whose calibrated win probability is below break-even after costs.
    # p_min = (SL + cost) / (TARGET + SL) + EV_MARGIN, using the label's spot SL/TARGET and EV_COST_PCT, the
    # round-trip cost expressed as a fraction of the signal instrument's price.
    enable_ev_gate: bool = field(default_factory=lambda: _env_bool("ENABLE_EV_GATE", True))
    ev_cost_pct: float = field(default_factory=lambda: float(os.getenv("EV_COST_PCT", "0.0002")))
    ev_margin: float = field(default_factory=lambda: float(os.getenv("EV_MARGIN", "0.02")))

    # Strict Risk & Trade Geometry (fractional decimals: 0.0040 == 0.40%)
    sl_pct: float = field(default_factory=lambda: float(os.getenv("SL_PCT", "0.0020")))
    target_pct: float = field(default_factory=lambda: float(os.getenv("TARGET_PCT", "0.0030")))
    breakeven_trigger_pct: float = field(default_factory=lambda: float(os.getenv("BREAKEVEN_TRIGGER_PCT", "0.0025")))
    trail_step_pct: float = field(default_factory=lambda: float(os.getenv("TRAIL_STEP_PCT", "0.0015")))
    slippage_and_cost_pct: float = field(default_factory=lambda: float(os.getenv("SLIPPAGE_AND_COST_PCT", "0.0005")))
    # PAPER fills on options: adverse slippage = max(PAPER_OPTION_SLIPPAGE_PCT x LTP, half the quoted spread, 1 tick).
    # Same 0.4% the option overlay backtest assumes; costs are added separately by COST_MODEL.
    paper_option_slippage_pct: float = field(default_factory=lambda: float(os.getenv("PAPER_OPTION_SLIPPAGE_PCT", "0.004")))
    brokerage_per_order_inr: float = field(default_factory=lambda: float(os.getenv("BROKERAGE_PER_ORDER_INR", "20.0")))
    statutory_cost_pct: float = field(default_factory=lambda: float(os.getenv("STATUTORY_COST_PCT", "0.0003")))
    # H5: ITEMIZED = STT/exchange/SEBI/stamp/GST per bot.costs (default); FLAT = legacy statutory_cost_pct; NONE = zero
    cost_model: str = field(default_factory=lambda: os.getenv("COST_MODEL", "ITEMIZED").upper())
    sl_modify_min_interval_sec: float = 2.0  # Rate-limit protection on Sahi modify_order

    # Broker-side stop order type. NSE/BSE block SL-MKT on index options (since Sep 2021),
    # so the stop is an SL-LMT with a limit buffer beyond the trigger, plus a client-side
    # fallback that market-exits if the trigger is crossed and the SL-LMT has not filled.
    sl_order_type: str = field(default_factory=lambda: os.getenv("SL_ORDER_TYPE", "SL-LMT").upper())
    sl_limit_buffer_pct: float = field(default_factory=lambda: float(os.getenv("SL_LIMIT_BUFFER_PCT", "0.02")))
    sl_limit_buffer_ticks: int = field(default_factory=lambda: int(os.getenv("SL_LIMIT_BUFFER_TICKS", "3")))
    sl_fallback_sec: float = field(default_factory=lambda: float(os.getenv("SL_FALLBACK_SEC", "3.0")))
    sl_status_poll_sec: float = field(default_factory=lambda: float(os.getenv("SL_STATUS_POLL_SEC", "1.0")))

    # Daily Discipline Guardrails
    max_trades_per_day: int = field(default_factory=lambda: int(os.getenv("MAX_TRADES_PER_DAY", "4")))
    max_daily_loss_inr: float = field(default_factory=lambda: float(os.getenv("MAX_DAILY_LOSS_INR", "3000.0")))
    max_consecutive_losses: int = field(default_factory=lambda: int(os.getenv("MAX_CONSECUTIVE_LOSSES", "2")))
    cooldown_seconds_after_loss: int = field(default_factory=lambda: int(os.getenv("COOLDOWN_SECONDS_AFTER_LOSS", "600")))

    # Session Window (IST)
    trade_start: time = time(9, 25)
    no_new_entry_after: time = time(14, 45)
    force_square_off: time = time(15, 15)
    enforce_session_hours: bool = True

    # Phase 2 Signal Quality & Anti-FOMO Filters (toggled via flags for A/B testing)
    # Phase 2 context filters F2/F4-F8 (bot/filter_context.py). ALL default OFF and UNMEASURED: enable one at a
    # time only after a walk-forward test on real data shows better expectancy after costs.
    enable_extension_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_EXTENSION_FILTER", False))  # F2
    max_ret5_atr: float = field(default_factory=lambda: float(os.getenv("MAX_RET5_ATR", "1.5")))
    enable_ema9_recross_guard: bool = field(default_factory=lambda: _env_bool("ENABLE_EMA9_RECROSS_GUARD", False))  # F4
    enable_chop_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_CHOP_FILTER", False))  # F5
    min_efficiency_ratio: float = field(default_factory=lambda: float(os.getenv("MIN_EFFICIENCY_RATIO", "0.30")))
    min_atr_pctile: float = field(default_factory=lambda: float(os.getenv("MIN_ATR_PCTILE", "0.20")))
    enable_option_quality_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_OPTION_QUALITY_FILTER", False))  # F6
    max_option_spread_pct: float = field(default_factory=lambda: float(os.getenv("MAX_OPTION_SPREAD_PCT", "0.005")))
    min_option_premium: float = field(default_factory=lambda: float(os.getenv("MIN_OPTION_PREMIUM", "60")))
    enable_time_window_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_TIME_WINDOW_FILTER", False))  # F7
    filter_window_start: time = field(default_factory=lambda: _env_time("FILTER_WINDOW_START", "09:45"))
    filter_window_end: time = field(default_factory=lambda: _env_time("FILTER_WINDOW_END", "14:15"))
    enable_gap_expiry_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_GAP_EXPIRY_FILTER", False))  # F8
    gap_skip_pct: float = field(default_factory=lambda: float(os.getenv("GAP_SKIP_PCT", "0.006")))
    gap_skip_until: time = field(default_factory=lambda: _env_time("GAP_SKIP_UNTIL", "10:15"))
    expiry_weekday: int = field(default_factory=lambda: int(os.getenv("EXPIRY_WEEKDAY", "1")))  # Mon=0; NIFTY weekly = Tue
    expiry_day_cutoff: time = field(default_factory=lambda: _env_time("EXPIRY_DAY_CUTOFF", "13:00"))
    enable_volume_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_VOLUME_FILTER", False))
    min_vol_zscore: float = field(default_factory=lambda: float(os.getenv("MIN_VOL_ZSCORE", "-0.5")))

    enable_trend_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_TREND_FILTER", False))
    min_ema_spread_atr: float = field(default_factory=lambda: float(os.getenv("MIN_EMA_SPREAD_ATR", "0.0")))

    enable_anti_fomo_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_ANTI_FOMO_FILTER", False))
    max_dist_ema21_atr: float = field(default_factory=lambda: float(os.getenv("MAX_DIST_EMA21_ATR", "2.5")))
    max_signal_candle_atr: float = field(default_factory=lambda: float(os.getenv("MAX_SIGNAL_CANDLE_ATR", "2.2")))
    min_confirm_body_ratio: float = field(default_factory=lambda: float(os.getenv("MIN_CONFIRM_BODY_RATIO", "0.15")))

    enable_reentry_guard: bool = field(default_factory=lambda: _env_bool("ENABLE_REENTRY_GUARD", False))
    min_bars_after_sl: int = field(default_factory=lambda: int(os.getenv("MIN_BARS_AFTER_SL", "3")))

    enable_spread_filter: bool = field(default_factory=lambda: _env_bool("ENABLE_SPREAD_FILTER", False))
    max_spread_pct: float = field(default_factory=lambda: float(os.getenv("MAX_SPREAD_PCT", "0.0020")))
    max_tick_staleness_sec: float = field(default_factory=lambda: float(os.getenv("MAX_TICK_STALENESS_SEC", "15.0")))

    # H10/M7/M10: bar construction in PAPER/LIVE
    rest_bar_refresh: bool = field(default_factory=lambda: _env_bool("REST_BAR_REFRESH", True))
    rest_bar_wait_sec: float = field(default_factory=lambda: float(os.getenv("REST_BAR_WAIT_SEC", "4.0")))
    bar_flush_grace_sec: float = field(default_factory=lambda: float(os.getenv("BAR_FLUSH_GRACE_SEC", "2.0")))

    enable_dynamic_sizing: bool = field(default_factory=lambda: _env_bool("ENABLE_DYNAMIC_SIZING", False))
    max_risk_per_trade_inr: float = field(default_factory=lambda: float(os.getenv("MAX_RISK_PER_TRADE_INR", "1000.0")))

    # Paths
    long_model_path: str = str(PROJECT_ROOT / "artifacts" / "lgbm_long.joblib")
    short_model_path: str = str(PROJECT_ROOT / "artifacts" / "lgbm_short.joblib")
    validation_report_path: str = str(PROJECT_ROOT / "artifacts" / "validation_report.json")
    logs_dir: str = field(default_factory=lambda: os.getenv("BOT_LOGS_DIR", str(PROJECT_ROOT / "logs")))

    # Server
    ui_host: str = field(default_factory=lambda: os.getenv("UI_HOST", "127.0.0.1"))
    ui_port: int = field(default_factory=lambda: int(os.getenv("UI_PORT", "8000")))

    # Dashboard / control API authentication (C4). No password -> dashboard refuses every request
    # unless BOT_ALLOW_NO_AUTH=true is set explicitly (local development only).
    ui_username: str = field(default_factory=lambda: os.getenv("BOT_UI_USER", "admin"))
    ui_password: str = field(default_factory=lambda: os.getenv("BOT_UI_PASSWORD", ""))
    allow_no_auth: bool = field(default_factory=lambda: _env_bool("BOT_ALLOW_NO_AUTH", False))
    # LIVE needs an explicit second switch so a typo in BOT_MODE can never place real orders.
    live_confirmed: bool = field(default_factory=lambda: os.getenv("BOT_CONFIRM_LIVE", "") == "I_UNDERSTAND_REAL_ORDERS")

    def breakeven_prob(self) -> float:
        """Calibrated win probability at which expected value after costs is zero (label payoff)."""
        denom = self.target_pct + self.sl_pct
        if denom <= 0:
            return 1.0
        return (self.sl_pct + self.ev_cost_pct) / denom

    def effective_min_dte_days(self) -> int:
        """M8: minimum days-to-expiry for the option bought, after the expiry-day policy."""
        if self.expiry_day_policy == "ALLOW":
            return max(0, self.option_min_dte_days)
        return max(1, self.option_min_dte_days)

    def entry_threshold(self) -> float:
        """Probability a signal must reach: the configured threshold, raised to break-even + margin (H2)."""
        if not self.enable_ev_gate:
            return self.min_signal_prob
        return max(self.min_signal_prob, min(0.99, self.breakeven_prob() + self.ev_margin))

    def to_public_dict(self) -> dict:
        return {
            "mode": self.mode,
            "exchange_segment": self.exchange_segment,
            "symbol": self.symbol,
            "instrument_id": self.instrument_id,
            "qty": self.qty,
            "product": self.product,
            "tick_size_inr": self.tick_size_inr,
            "timeframe_minutes": self.timeframe_minutes,
            "min_signal_prob": round(self.min_signal_prob, 4),
            "entry_threshold": round(self.entry_threshold(), 4),
            "expiry_day_policy": self.expiry_day_policy,
            "context_filters": {
                "F2_extension": self.enable_extension_filter,
                "F4_ema9_recross": self.enable_ema9_recross_guard,
                "F5_chop": self.enable_chop_filter,
                "F6_option_quality": self.enable_option_quality_filter,
                "F7_time_window": self.enable_time_window_filter,
                "F8_gap_expiry": self.enable_gap_expiry_filter,
            },
            "breakeven_prob": round(self.breakeven_prob(), 4),
            "enable_ev_gate": self.enable_ev_gate,
            "allow_short": self.allow_short,
            "sl_pct": round(self.sl_pct, 5),
            "target_pct": round(self.target_pct, 5),
            "breakeven_trigger_pct": round(self.breakeven_trigger_pct, 5),
            "trail_step_pct": round(self.trail_step_pct, 5),
            "slippage_and_cost_pct": round(self.slippage_and_cost_pct, 5),
            "brokerage_per_order_inr": round(self.brokerage_per_order_inr, 2),
            "cost_model": self.cost_model,
            "max_trades_per_day": self.max_trades_per_day,
            "max_daily_loss_inr": round(self.max_daily_loss_inr, 2),
            "max_consecutive_losses": self.max_consecutive_losses,
            "cooldown_seconds_after_loss": self.cooldown_seconds_after_loss,
            "trade_start": self.trade_start.strftime("%H:%M"),
            "no_new_entry_after": self.no_new_entry_after.strftime("%H:%M"),
            "force_square_off": self.force_square_off.strftime("%H:%M"),
            "enforce_session_hours": self.enforce_session_hours,
            "enable_volume_filter": self.enable_volume_filter,
            "enable_trend_filter": self.enable_trend_filter,
            "enable_anti_fomo_filter": self.enable_anti_fomo_filter,
            "enable_reentry_guard": self.enable_reentry_guard,
            "enable_spread_filter": self.enable_spread_filter,
            "enable_dynamic_sizing": self.enable_dynamic_sizing,
            "signal_underlying_mode": self.signal_underlying_mode,
            "signal_symbol": self.signal_symbol,
            "signal_instrument_id": self.signal_instrument_id,
            "option_sl_pct": round(self.option_sl_pct, 4),
            "option_target_pct": round(self.option_target_pct, 4),
            "option_breakeven_trigger_pct": round(self.option_breakeven_trigger_pct, 4),
            "option_trail_step_pct": round(self.option_trail_step_pct, 4),
            "exit_mode": self.exit_mode,
            "option_disaster_sl_pct": round(self.option_disaster_sl_pct, 4),
            "label_horizon_bars": self.label_horizon_bars,
            "enable_time_stop": self.enable_time_stop,
        }
