from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from bot.config import BotConfig
from bot.costs import OPTION_RATES, breakeven_stop_price, round_trip_costs, trade_costs_inr
from bot.features import FEATURE_COLS, build_features, select_feature_cols
from bot.filter_context import build_filter_context, evaluate_context_filters
from bot.sahi_broker import from_paise, to_paise
from bot.signal_filter import compute_position_qty, evaluate_signal_filters
from bot.train_model import create_triple_barrier_labels, fit_calibrated_lgbm, purged_three_way


@dataclass
class BacktestPosition:
    side: str
    qty: int
    entry_price: float
    sl_price: float
    target_price: float
    entry_time: datetime
    entry_date: date
    signal_prob: float
    highest_seen: float
    lowest_seen: float
    breakeven_locked: bool = False
    entry_idx: int = 0


@dataclass
class DailyGuardState:
    day: date
    realized_pnl: float = 0.0
    trades_taken: int = 0
    consecutive_losses: int = 0
    last_loss_time: Optional[datetime] = None
    last_loss_side: Optional[str] = None
    last_loss_bar_idx: Optional[int] = None
    halted: bool = False


@dataclass
class BacktestReport:
    mode: str
    source_csv: str
    start_time: str
    end_time: str
    total_bars: int
    evaluated_bars: int
    trading_days: int
    threshold_pct: float
    allow_short: bool
    qty: int
    sl_pct: float
    target_pct: float
    slippage_and_cost_pct: float
    brokerage_per_order_inr: float
    cost_model: str
    max_long_prob_pct: float
    max_short_prob_pct: float
    total_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    gross_pnl_inr: float
    total_fees_inr: float
    net_pnl_inr: float
    avg_pnl_inr: float
    avg_win_inr: float
    avg_loss_inr: float
    expectancy_after_costs_inr: float
    profit_factor: Optional[float]
    max_drawdown_inr: float
    longest_losing_streak: int
    daily_sharpe: Optional[float]
    exit_reasons: dict[str, int] = field(default_factory=dict)
    skipped_signals: dict[str, int] = field(default_factory=dict)
    trades: list[dict] = field(default_factory=list)
    daily_summary: list[dict] = field(default_factory=list)


def _snap(price_inr: float, tick_size_inr: float) -> float:
    return from_paise(to_paise(price_inr, tick_size_inr))


def _apply_slippage(price: float, txn_side: str, slippage_pct: float) -> float:
    """Apply market-order slippage: BUY pays higher, SELL receives lower."""
    if txn_side == "LONG":
        return price * (1.0 + slippage_pct)
    return max(0.05, price * (1.0 - slippage_pct))


def _can_open_trade(
    guard: DailyGuardState,
    cfg: BotConfig,
    entry_ts: datetime,
    side: str,
    prob: float,
) -> tuple[bool, str]:
    if guard.halted:
        return False, "Daily kill switch active"
    if side == "SHORT" and not cfg.allow_short:
        return False, "SHORT disabled"
    if prob < cfg.entry_threshold():
        return False, "Below EV/probability threshold"
    if cfg.enforce_session_hours:
        t = entry_ts.time()
        if t < cfg.trade_start or t > cfg.no_new_entry_after:
            return False, "Outside session window"
    if guard.trades_taken >= cfg.max_trades_per_day:
        return False, "Max daily trades reached"
    if guard.realized_pnl <= -cfg.max_daily_loss_inr:
        guard.halted = True
        return False, "Max daily loss reached"
    if guard.consecutive_losses >= cfg.max_consecutive_losses:
        guard.halted = True
        return False, "Max consecutive losses reached"
    if guard.last_loss_time is not None:
        elapsed = (entry_ts - guard.last_loss_time).total_seconds()
        if 0 <= elapsed < cfg.cooldown_seconds_after_loss:
            return False, "Post-loss cooldown active"
    return True, "OK"


def _compute_metrics(
    *,
    mode: str,
    source_csv: str,
    df: pd.DataFrame,
    evaluated_bars: int,
    cfg: BotConfig,
    max_long_prob: float,
    max_short_prob: float,
    trades: list[dict],
    skipped: dict[str, int],
) -> BacktestReport:
    total_trades = len(trades)
    win_pnls = [t["pnl"] for t in trades if t["pnl"] >= 0]
    loss_pnls = [t["pnl"] for t in trades if t["pnl"] < 0]
    wins = len(win_pnls)
    losses = len(loss_pnls)
    win_rate_pct = round((wins / total_trades) * 100.0, 2) if total_trades > 0 else 0.0
    gross_pnl = round(sum(t.get("gross_pnl", t["pnl"]) for t in trades), 2)
    total_fees = round(sum(t.get("fees_inr", 0.0) for t in trades), 2)
    net_pnl = round(sum(t["pnl"] for t in trades), 2)
    avg_pnl = round(net_pnl / total_trades, 2) if total_trades > 0 else 0.0
    avg_win = round(float(np.mean(win_pnls)), 2) if win_pnls else 0.0
    avg_loss = round(float(np.mean(loss_pnls)), 2) if loss_pnls else 0.0

    gross_win = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = abs(sum(t["pnl"] for t in trades if t["pnl"] < 0))
    profit_factor = round(gross_win / gross_loss, 3) if gross_loss > 0 else (None if gross_win == 0 else 999.0)

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    cur_streak = 0
    longest_losing_streak = 0
    exit_reasons: dict[str, int] = {}
    daily_map: dict[str, dict] = {}

    for t in trades:
        equity += t["pnl"]
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        if t["pnl"] < 0:
            cur_streak += 1
            longest_losing_streak = max(longest_losing_streak, cur_streak)
        else:
            cur_streak = 0
        r = t["reason"]
        exit_reasons[r] = exit_reasons.get(r, 0) + 1

        d_key = t["entry_time"][:10]
        if d_key not in daily_map:
            daily_map[d_key] = {"date": d_key, "trades": 0, "wins": 0, "losses": 0, "pnl": 0.0}
        daily_map[d_key]["trades"] += 1
        if t["pnl"] >= 0:
            daily_map[d_key]["wins"] += 1
        else:
            daily_map[d_key]["losses"] += 1
        daily_map[d_key]["pnl"] = round(daily_map[d_key]["pnl"] + t["pnl"], 2)

    all_days = sorted({ts.date() for ts in df.index})
    daily_pnls = [daily_map.get(d.isoformat(), {"pnl": 0.0})["pnl"] for d in all_days]
    daily_sharpe: Optional[float] = None
    if len(daily_pnls) > 1:
        std = float(np.std(daily_pnls, ddof=1))
        if std > 1e-9:
            daily_sharpe = round((float(np.mean(daily_pnls)) / std) * math.sqrt(252.0), 3)

    return BacktestReport(
        mode=mode,
        source_csv=source_csv,
        start_time=df.index[0].strftime("%Y-%m-%d %H:%M:%S"),
        end_time=df.index[-1].strftime("%Y-%m-%d %H:%M:%S"),
        total_bars=int(len(df)),
        evaluated_bars=int(evaluated_bars),
        trading_days=len(all_days),
        threshold_pct=round(cfg.entry_threshold() * 100.0, 2),
        allow_short=cfg.allow_short,
        qty=cfg.qty,
        sl_pct=round(cfg.sl_pct * 100.0, 3),
        target_pct=round(cfg.target_pct * 100.0, 3),
        slippage_and_cost_pct=round(cfg.slippage_and_cost_pct * 100.0, 4),
        brokerage_per_order_inr=round(cfg.brokerage_per_order_inr, 2),
        cost_model=cfg.cost_model,
        max_long_prob_pct=round(max_long_prob * 100.0, 2),
        max_short_prob_pct=round(max_short_prob * 100.0, 2),
        total_trades=total_trades,
        wins=wins,
        losses=losses,
        win_rate_pct=win_rate_pct,
        gross_pnl_inr=gross_pnl,
        total_fees_inr=total_fees,
        net_pnl_inr=net_pnl,
        avg_pnl_inr=avg_pnl,
        avg_win_inr=avg_win,
        avg_loss_inr=avg_loss,
        expectancy_after_costs_inr=avg_pnl,
        profit_factor=profit_factor,
        max_drawdown_inr=round(max_dd, 2),
        longest_losing_streak=longest_losing_streak,
        daily_sharpe=daily_sharpe,
        exit_reasons=exit_reasons,
        skipped_signals=skipped,
        trades=trades,
        daily_summary=list(daily_map.values()),
    )


def simulate_on_scored_bars(
    df: pd.DataFrame,
    long_probs: pd.Series,
    short_probs: pd.Series,
    cfg: BotConfig,
    *,
    eval_mask: Optional[pd.Series] = None,
    mode: str = "model",
    source_csv: str = "",
) -> BacktestReport:
    """
    Bar-by-bar zero-lookahead historical backtest using exact ExecutionEngine discipline:
      - Signal at bar `i` close -> market entry at bar `i+1` open (+ slippage).
      - Conservative intra-bar tie-breaking: SL checked before Target.
      - Breakeven profit lock & trailing SL updated at end of bar using bar high/low.
      - Daily limits reset at each calendar day boundary.
    """
    if df.empty:
        raise ValueError("Cannot backtest on an empty DataFrame.")

    feat_df = build_features(df)
    ctx_df = build_filter_context(df)
    ctx_dist_ema9 = ctx_df["dist_ema9"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    timestamps = list(df.index.to_pydatetime())
    dates = [ts.date() for ts in timestamps]

    p_long = long_probs.reindex(df.index).to_numpy(dtype=float)
    p_short = short_probs.reindex(df.index).to_numpy(dtype=float)

    if eval_mask is None:
        eval_arr = np.ones(len(df), dtype=bool)
    else:
        eval_arr = eval_mask.reindex(df.index, fill_value=False).to_numpy(dtype=bool)

    pos: Optional[BacktestPosition] = None
    spot_exits = cfg.signal_underlying_mode and cfg.exit_mode == "SPOT"
    sim_cols = select_feature_cols(df)
    guard = DailyGuardState(day=dates[0])
    trades: list[dict] = []
    skipped: dict[str, int] = {}

    cost_seg = "NFO" if cfg.signal_underlying_mode else cfg.exchange_segment
    cost_sym = "NIFTYFUT" if cfg.signal_underlying_mode else cfg.symbol

    def _close_pos(exit_price: float, exit_ts: datetime, bar_idx: int, reason: str, apply_exit_slip: bool) -> None:
        nonlocal pos, guard
        assert pos is not None
        exit_side = "SHORT" if pos.side == "LONG" else "LONG"
        fill_exit = _apply_slippage(exit_price, exit_side, cfg.slippage_and_cost_pct) if apply_exit_slip else exit_price
        fill_exit = round(fill_exit, 2)

        gross_pnl = (
            (fill_exit - pos.entry_price) * pos.qty
            if pos.side == "LONG"
            else (pos.entry_price - fill_exit) * pos.qty
        )
        gross_pnl = round(gross_pnl, 2)
        # Spot index cannot be traded: in spot->option mode the spot leg is costed as index futures (closest
        # tradable proxy); the option overlay applies option costs separately.
        fees_inr = trade_costs_inr(cfg, pos.side, pos.entry_price, fill_exit, pos.qty, segment=cost_seg, symbol=cost_sym)
        pnl = round(gross_pnl - fees_inr, 2)

        if pos.entry_date == guard.day:
            guard.realized_pnl = round(guard.realized_pnl + pnl, 2)
            if pnl >= 0:
                guard.consecutive_losses = 0
            else:
                guard.consecutive_losses += 1
                guard.last_loss_time = exit_ts
                guard.last_loss_side = pos.side
                guard.last_loss_bar_idx = bar_idx
            if guard.realized_pnl <= -cfg.max_daily_loss_inr or guard.consecutive_losses >= cfg.max_consecutive_losses:
                guard.halted = True

        trades.append(
            {
                "entry_time": pos.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
                "exit_time": exit_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "side": pos.side,
                "qty": pos.qty,
                "ml_prob_pct": round(pos.signal_prob * 100.0, 2),
                "entry": round(pos.entry_price, 2),
                "exit": fill_exit,
                "final_sl": round(pos.sl_price, 2),
                "target": round(pos.target_price, 2),
                "breakeven_locked": pos.breakeven_locked,
                "gross_pnl": gross_pnl,
                "fees_inr": fees_inr,
                "pnl": pnl,
                "reason": reason,
            }
        )
        pos = None

    n = len(df)
    for j in range(n):
        cur_day = dates[j]
        cur_ts = timestamps[j]

        # Force close overnight carryover on previous bar close before resetting daily state
        if pos is not None and cur_day != pos.entry_date:
            _close_pos(closes[j - 1], timestamps[j - 1], j - 1, "EOD_SQUARE_OFF", apply_exit_slip=True)

        if cur_day != guard.day:
            guard = DailyGuardState(day=cur_day)

        # Manage open position during bar `j`
        if pos is not None:
            # If this bar falls outside evaluated fold (walk-forward gap), exit cleanly at open
            if not eval_arr[j]:
                _close_pos(opens[j], cur_ts, j, "FOLD_BOUNDARY_EXIT", apply_exit_slip=True)
            elif cfg.enforce_session_hours and cur_ts.time() >= cfg.force_square_off:
                _close_pos(opens[j], cur_ts, j, "EOD_SQUARE_OFF", apply_exit_slip=True)
            elif cfg.enable_time_stop and cfg.label_horizon_bars > 0 and j >= pos.entry_idx + cfg.label_horizon_bars:
                # H1: same horizon as the triple-barrier label -> exit at the open after the last label bar
                _close_pos(opens[j], cur_ts, j, "TIME_STOP", apply_exit_slip=True)
            else:
                if pos.side == "LONG":
                    if lows[j] <= pos.sl_price:
                        sl_fill = min(pos.sl_price, opens[j])
                        _close_pos(sl_fill, cur_ts, j, "SL_HIT", apply_exit_slip=True)
                    elif highs[j] >= pos.target_price:
                        tp_fill = max(pos.target_price, opens[j])
                        _close_pos(tp_fill, cur_ts, j, "TARGET_HIT", apply_exit_slip=True)
                    else:
                        pos.highest_seen = max(pos.highest_seen, highs[j])
                        pos.lowest_seen = min(pos.lowest_seen, lows[j])
                        gain_pct = (pos.highest_seen - pos.entry_price) / pos.entry_price
                        if spot_exits:
                            pass  # label has no breakeven/trail: SPOT exit mode does not use them live either
                        elif not pos.breakeven_locked and gain_pct >= cfg.breakeven_trigger_pct:
                            new_sl = breakeven_stop_price(cfg, "LONG", pos.entry_price, pos.qty, cfg.tick_size_inr, cost_seg, cost_sym)
                            if new_sl > pos.sl_price:
                                pos.sl_price = new_sl
                                pos.breakeven_locked = True
                        elif pos.breakeven_locked:
                            trail_sl = _snap(pos.highest_seen * (1.0 - cfg.trail_step_pct), cfg.tick_size_inr)
                            if trail_sl > pos.sl_price:
                                pos.sl_price = trail_sl
                else:
                    if highs[j] >= pos.sl_price:
                        sl_fill = max(pos.sl_price, opens[j])
                        _close_pos(sl_fill, cur_ts, j, "SL_HIT", apply_exit_slip=True)
                    elif lows[j] <= pos.target_price:
                        tp_fill = min(pos.target_price, opens[j])
                        _close_pos(tp_fill, cur_ts, j, "TARGET_HIT", apply_exit_slip=True)
                    else:
                        pos.highest_seen = max(pos.highest_seen, highs[j])
                        pos.lowest_seen = min(pos.lowest_seen, lows[j])
                        gain_pct = (pos.entry_price - pos.lowest_seen) / pos.entry_price
                        if spot_exits:
                            pass
                        elif not pos.breakeven_locked and gain_pct >= cfg.breakeven_trigger_pct:
                            new_sl = breakeven_stop_price(cfg, "SHORT", pos.entry_price, pos.qty, cfg.tick_size_inr, cost_seg, cost_sym)
                            if new_sl < pos.sl_price:
                                pos.sl_price = new_sl
                                pos.breakeven_locked = True
                        elif pos.breakeven_locked:
                            trail_sl = _snap(pos.lowest_seen * (1.0 + cfg.trail_step_pct), cfg.tick_size_inr)
                            if trail_sl < pos.sl_price:
                                pos.sl_price = trail_sl

        # Evaluate signal at bar `j` close -> enters at bar `j+1` open
        if pos is not None or j + 1 >= n:
            continue
        if not (eval_arr[j] and eval_arr[j + 1]):
            continue
        if j + 1 < cfg.min_history_bars:
            continue
        if dates[j + 1] != cur_day:
            continue

        lp = p_long[j]
        sp = p_short[j]
        sig_side: Optional[str] = None
        sig_prob = 0.0

        long_hit = not np.isnan(lp) and lp >= cfg.entry_threshold()
        short_hit = cfg.allow_short and not np.isnan(sp) and sp >= cfg.entry_threshold()
        if long_hit and short_hit:
            # M11: same rule as live -> an ambiguous bar is no trade
            skipped["Conflicting LONG/SHORT signals"] = skipped.get("Conflicting LONG/SHORT signals", 0) + 1
            continue
        if long_hit:
            sig_side = "LONG"
            sig_prob = float(lp)
        elif cfg.allow_short and not np.isnan(sp) and sp >= cfg.entry_threshold():
            sig_side = "SHORT"
            sig_prob = float(sp)

        if sig_side is None:
            continue

        entry_ts = timestamps[j + 1]
        allowed, reason = _can_open_trade(guard, cfg, entry_ts, sig_side, sig_prob)
        if not allowed:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue

        feat_row = feat_df.iloc[j]
        if not feat_row[sim_cols].isna().any():
            bars_since_loss = (j - guard.last_loss_bar_idx) if guard.last_loss_bar_idx is not None else None
            decision = evaluate_signal_filters(
                sig_side,
                sig_prob,
                feat_row,
                cfg,
                bars_since_last_loss=bars_since_loss,
                last_loss_side=guard.last_loss_side,
                volume_valid="vol_zscore_20" in sim_cols,
            )
            if not decision.allowed:
                skipped[decision.reason] = skipped.get(decision.reason, 0) + 1
                continue

        # Phase 2 context filters (same function as live), evaluated on bar j close
        recrossed = None
        if guard.last_loss_side == sig_side and guard.last_loss_bar_idx is not None:
            since = ctx_dist_ema9[guard.last_loss_bar_idx + 1 : j + 1]
            recrossed = bool((since < 0).any()) if sig_side == "LONG" else bool((since > 0).any())
        ok, why = evaluate_context_filters(
            sig_side, ctx_df.iloc[j].to_dict(), cfg, timestamps[j], recrossed_ema9=recrossed
        )
        if not ok:
            key = why.split(" ")[0] + " filter"
            skipped[key] = skipped.get(key, 0) + 1
            continue

        entry_fill = round(_apply_slippage(opens[j + 1], sig_side, cfg.slippage_and_cost_pct), 2)
        trade_qty = compute_position_qty(entry_fill, cfg)
        if trade_qty <= 0:
            skipped["One lot exceeds risk cap"] = skipped.get("One lot exceeds risk cap", 0) + 1
            continue
        if sig_side == "LONG":
            sl_px = _snap(entry_fill * (1.0 - cfg.sl_pct), cfg.tick_size_inr)
            tgt_px = _snap(entry_fill * (1.0 + cfg.target_pct), cfg.tick_size_inr)
        else:
            sl_px = _snap(entry_fill * (1.0 + cfg.sl_pct), cfg.tick_size_inr)
            tgt_px = _snap(entry_fill * (1.0 - cfg.target_pct), cfg.tick_size_inr)

        guard.trades_taken += 1
        pos = BacktestPosition(
            side=sig_side,
            qty=trade_qty,
            entry_price=entry_fill,
            sl_price=sl_px,
            target_price=tgt_px,
            entry_time=entry_ts,
            entry_date=dates[j + 1],
            signal_prob=sig_prob,
            highest_seen=entry_fill,
            lowest_seen=entry_fill,
            entry_idx=j + 1,
        )

    if pos is not None:
        _close_pos(closes[-1], timestamps[-1], n - 1, "END_OF_DATA", apply_exit_slip=True)

    valid_long = p_long[eval_arr & ~np.isnan(p_long)]
    valid_short = p_short[eval_arr & ~np.isnan(p_short)]
    max_long = float(valid_long.max()) if len(valid_long) > 0 else 0.0
    max_short = float(valid_short.max()) if len(valid_short) > 0 else 0.0

    return _compute_metrics(
        mode=mode,
        source_csv=source_csv,
        df=df,
        evaluated_bars=int(eval_arr.sum()),
        cfg=cfg,
        max_long_prob=max_long,
        max_short_prob=max_short,
        trades=trades,
        skipped=skipped,
    )


def run_saved_model_backtest(
    df: pd.DataFrame,
    cfg: BotConfig,
    *,
    oos_tail: Optional[float] = None,
    source_csv: str = "",
    allow_in_sample: bool = False,
) -> BacktestReport:
    """Score historical OHLCV with saved artifacts, on the model's untouched holdout only (unless allow_in_sample)."""
    feat_df = build_features(df)
    cols = select_feature_cols(df)
    if Path(cfg.long_model_path).exists():
        cols = list(joblib.load(cfg.long_model_path).get("feature_cols") or cols)
    valid_mask = ~feat_df[cols].isna().any(axis=1)
    valid_X = feat_df.loc[valid_mask, cols]

    long_probs = pd.Series(np.nan, index=df.index, dtype=float)
    short_probs = pd.Series(np.nan, index=df.index, dtype=float)

    holdout_start = None
    if Path(cfg.long_model_path).exists() and not valid_X.empty:
        long_bundle = joblib.load(cfg.long_model_path)
        long_model = long_bundle["model"]
        holdout_start = long_bundle.get("holdout_start")
        long_probs.loc[valid_X.index] = long_model.predict_proba(valid_X)[:, 1]

    if cfg.allow_short and Path(cfg.short_model_path).exists() and not valid_X.empty:
        short_model = joblib.load(cfg.short_model_path)["model"]
        short_probs.loc[valid_X.index] = short_model.predict_proba(valid_X)[:, 1]

    eval_mask = valid_mask.copy()
    if not allow_in_sample:
        # H3: a saved model may only be judged on data it never saw (its untouched holdout).
        if not holdout_start:
            raise ValueError(
                "Saved model has no holdout_start (trained by an older version): retrain, or pass --allow-in-sample "
                "and treat the result as IN-SAMPLE."
            )
        eval_mask = eval_mask & pd.Series(df.index >= pd.Timestamp(holdout_start), index=df.index)
    if oos_tail is not None and 0.0 < oos_tail < 1.0:
        cutoff = int(len(df) * (1.0 - oos_tail))
        tail_mask = pd.Series(False, index=df.index)
        tail_mask.iloc[cutoff:] = True
        eval_mask = eval_mask & tail_mask

    return simulate_on_scored_bars(
        df,
        long_probs,
        short_probs,
        cfg,
        eval_mask=eval_mask,
        mode=("IN_SAMPLE_saved_model" if allow_in_sample else "saved_model_holdout") + (f"_tail{int(oos_tail * 100)}pct" if oos_tail else ""),
        source_csv=source_csv,
    )


def run_walk_forward_backtest(
    df: pd.DataFrame,
    cfg: BotConfig,
    *,
    horizon_bars: int = 12,
    n_splits: int = 5,
    gap: int = 25,
    source_csv: str = "",
) -> BacktestReport:
    """
    Purged walk-forward out-of-sample backtest:
    Trains fresh calibrated LightGBM models per expanding fold and evaluates
    trades strictly on the out-of-sample validation bars.
    """
    feat_df = build_features(df)
    long_target = create_triple_barrier_labels(
        feat_df, cfg.sl_pct, cfg.target_pct, cfg.slippage_and_cost_pct, horizon_bars=horizon_bars, side="LONG"
    )
    short_target = (
        create_triple_barrier_labels(
            feat_df, cfg.sl_pct, cfg.target_pct, cfg.slippage_and_cost_pct, horizon_bars=horizon_bars, side="SHORT"
        )
        if cfg.allow_short
        else pd.Series(0.0, index=df.index)
    )

    cols = select_feature_cols(df)
    valid_idx = feat_df.dropna(subset=cols).index.intersection(long_target.dropna().index)
    if cfg.allow_short:
        valid_idx = valid_idx.intersection(short_target.dropna().index)

    if len(valid_idx) < 400:
        raise ValueError(f"Not enough valid bars ({len(valid_idx)}) for walk-forward backtest (need 400+).")

    X = feat_df.loc[valid_idx, cols]
    y_long = long_target.loc[valid_idx].astype(int)
    y_short = short_target.loc[valid_idx].astype(int)

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    oos_long = pd.Series(np.nan, index=df.index, dtype=float)
    oos_short = pd.Series(np.nan, index=df.index, dtype=float)
    eval_mask = pd.Series(False, index=df.index)

    for train_i, val_i in tscv.split(X):
        tr_i, es_i, cal_i = purged_three_way(train_i, purge=horizon_bars)

        m_long = fit_calibrated_lgbm(
            X.iloc[tr_i], y_long.iloc[tr_i], X.iloc[es_i], y_long.iloc[es_i], X.iloc[cal_i], y_long.iloc[cal_i]
        )
        val_dates = X.index[val_i]
        oos_long.loc[val_dates] = m_long.predict_proba(X.iloc[val_i])[:, 1]

        if cfg.allow_short:
            m_short = fit_calibrated_lgbm(
                X.iloc[tr_i], y_short.iloc[tr_i], X.iloc[es_i], y_short.iloc[es_i], X.iloc[cal_i], y_short.iloc[cal_i]
            )
            oos_short.loc[val_dates] = m_short.predict_proba(X.iloc[val_i])[:, 1]

        eval_mask.loc[val_dates] = True

    return simulate_on_scored_bars(
        df,
        oos_long,
        oos_short,
        cfg,
        eval_mask=eval_mask,
        mode="walk_forward_oos",
        source_csv=source_csv,
    )


def run_chronological_split_backtest(
    df: pd.DataFrame,
    cfg: BotConfig,
    *,
    train_until: str,
    test_from: str,
    horizon_bars: int = 12,
    source_csv: str = "",
) -> BacktestReport:
    """
    Chronological train/test split backtest:
    Trains calibrated LightGBM models strictly on `df <= train_until`
    (with purged calibration split) and evaluates strictly out-of-sample
    on `df >= test_from`.
    """
    feat_df = build_features(df)
    long_target = create_triple_barrier_labels(
        feat_df, cfg.sl_pct, cfg.target_pct, cfg.slippage_and_cost_pct, horizon_bars=horizon_bars, side="LONG"
    )
    short_target = (
        create_triple_barrier_labels(
            feat_df, cfg.sl_pct, cfg.target_pct, cfg.slippage_and_cost_pct, horizon_bars=horizon_bars, side="SHORT"
        )
        if cfg.allow_short
        else pd.Series(0.0, index=df.index)
    )

    train_cut = pd.Timestamp(train_until)
    test_start = pd.Timestamp(test_from)
    if test_start <= train_cut:
        raise ValueError(f"test_from ({test_from}) must be strictly after train_until ({train_until})")

    train_idx = feat_df.index[feat_df.index <= train_cut]
    cols = select_feature_cols(df)
    train_valid = train_idx.intersection(feat_df.dropna(subset=cols).index).intersection(long_target.dropna().index)
    if cfg.allow_short:
        train_valid = train_valid.intersection(short_target.dropna().index)

    if len(train_valid) < 400:
        raise ValueError(f"Not enough training bars ({len(train_valid)}) up to {train_until}.")

    X_tr_all = feat_df.loc[train_valid, cols]
    y_l_all = long_target.loc[train_valid].astype(int)
    y_s_all = short_target.loc[train_valid].astype(int)

    tr_i, es_i, cal_i = purged_three_way(np.arange(len(X_tr_all)), purge=horizon_bars)

    def _fit(y_all):
        return fit_calibrated_lgbm(
            X_tr_all.iloc[tr_i], y_all.iloc[tr_i], X_tr_all.iloc[es_i], y_all.iloc[es_i], X_tr_all.iloc[cal_i], y_all.iloc[cal_i]
        )

    m_long = _fit(y_l_all)
    m_short = _fit(y_s_all) if cfg.allow_short else None

    valid_mask = ~feat_df[cols].isna().any(axis=1)
    oos_mask = valid_mask & (df.index >= test_start)
    valid_X = feat_df.loc[valid_mask, cols]

    long_probs = pd.Series(np.nan, index=df.index, dtype=float)
    short_probs = pd.Series(np.nan, index=df.index, dtype=float)
    long_probs.loc[valid_X.index] = m_long.predict_proba(valid_X)[:, 1]
    if m_short is not None:
        short_probs.loc[valid_X.index] = m_short.predict_proba(valid_X)[:, 1]

    return simulate_on_scored_bars(
        df,
        long_probs,
        short_probs,
        cfg,
        eval_mask=oos_mask,
        mode=f"chronological_oos_{test_from}",
        source_csv=source_csv,
    )


def simulate_spot_to_option_overlay(
    spot_report: BacktestReport,
    cfg: BotConfig,
    *,
    spot_df: Optional[pd.DataFrame] = None,
    iv: float = 0.13,
    dte_days: float = 3.0,
    delta: float = 0.50,
    option_qty: int = 65,
    option_slippage_pct: float = 0.0040,
    stop_extra_slippage_pct: float = 0.01,
    option_brokerage_per_order_inr: float = 20.0,
    base_premium_inr: Optional[float] = None,
    gamma: Optional[float] = None,
    theta_per_hour_inr: Optional[float] = None,
) -> dict:
    """
    ILLUSTRATIVE ATM option PnL modelled from spot trades (H4). This is NOT a measurement: it assumes an ATM
    premium, delta, gamma and theta from a Black-Scholes approximation and ignores IV changes and the actual
    strike/expiry. Use real historical option candles before trusting any option number.

    Improvements over the previous fixed-Rs150 model:
      - premium, gamma and theta scale with the spot level, IV and days to expiry;
      - refuses (valid=False) when the "spot" series is not index-like (e.g. the Rs180 synthetic sample);
      - when `spot_df` is given, the premium path is walked bar by bar so the option disaster stop can trigger
        before the spot exit (path dependence), with extra slippage on stop fills;
      - costs use the itemized option cost model.
    """
    trades_in = spot_report.trades
    spot_levels = [float(t["entry"]) for t in trades_in]
    median_spot = float(np.median(spot_levels)) if spot_levels else 0.0
    valid = median_spot >= 1000.0
    warning = None if valid else (
        f"Spot level {median_spot:.2f} is not index-like: the option model assumes NIFTY-scale prices. Result is meaningless."
    )

    T = max(dte_days, 0.25) / 365.0
    def _premium(spot: float) -> float:
        return 0.4 * spot * iv * math.sqrt(T)

    mapped_trades = []
    equity = peak = max_dd = 0.0
    cur_streak = longest_streak = 0
    stop_pct = cfg.option_disaster_sl_pct if (cfg.signal_underlying_mode and cfg.exit_mode == "SPOT") else cfg.option_sl_pct
    tgt_pct = None if (cfg.signal_underlying_mode and cfg.exit_mode == "SPOT") else cfg.option_target_pct

    for t in trades_in:
        opt_type = "CE" if t["side"] == "LONG" else "PE"
        sign = 1.0 if t["side"] == "LONG" else -1.0
        spot_entry = float(t["entry"])
        spot_exit = float(t["exit"])
        dt_in = datetime.strptime(t["entry_time"], "%Y-%m-%d %H:%M:%S")
        dt_out = datetime.strptime(t["exit_time"], "%Y-%m-%d %H:%M:%S")

        prem0 = base_premium_inr or _premium(spot_entry)
        g = gamma if gamma is not None else 0.4 / max(1e-9, spot_entry * iv * math.sqrt(T))
        th_hr = theta_per_hour_inr if theta_per_hour_inr is not None else prem0 / (2.0 * max(dte_days, 0.25)) / 6.25

        def _prem_at(spot: float, hours: float) -> float:
            d = sign * (spot - spot_entry)
            return max(0.05, prem0 + delta * d + 0.5 * g * d * d - th_hr * hours)

        entry_prem = round(prem0 * (1.0 + option_slippage_pct), 2)
        stop_prem = entry_prem * (1.0 - stop_pct)
        tgt_prem = entry_prem * (1.0 + tgt_pct) if tgt_pct else None
        reason = t["reason"]
        exit_raw = None

        if spot_df is not None:
            path = spot_df[(spot_df.index > dt_in) & (spot_df.index <= dt_out)]
            for ts, bar in path.iterrows():
                hrs = (ts.to_pydatetime() - dt_in).total_seconds() / 3600.0
                adverse = bar["low"] if sign > 0 else bar["high"]
                favourable = bar["high"] if sign > 0 else bar["low"]
                if _prem_at(adverse, hrs) <= stop_prem:
                    exit_raw = stop_prem * (1.0 - stop_extra_slippage_pct)
                    reason = "OPTION_DISASTER_STOP" if tgt_pct is None else "OPTION_SL"
                    break
                if tgt_prem is not None and _prem_at(favourable, hrs) >= tgt_prem:
                    exit_raw = tgt_prem
                    reason = "OPTION_TARGET"
                    break
        if exit_raw is None:
            hold_hours = max(0.083, (dt_out - dt_in).total_seconds() / 3600.0)
            exit_raw = _prem_at(spot_exit, hold_hours)
            if exit_raw <= stop_prem:
                exit_raw = stop_prem * (1.0 - stop_extra_slippage_pct)
            elif tgt_prem is not None and exit_raw >= tgt_prem:
                exit_raw = tgt_prem

        exit_prem = round(max(0.05, exit_raw * (1.0 - option_slippage_pct)), 2)
        gross_pnl = round((exit_prem - entry_prem) * option_qty, 2)
        brok = cfg.brokerage_per_order_inr if cfg.brokerage_per_order_inr > 0 else option_brokerage_per_order_inr
        if cfg.cost_model == "NONE":
            fees = 0.0
        else:
            fees = round_trip_costs(entry_prem * option_qty, exit_prem * option_qty, OPTION_RATES, brok).total
        net_pnl = round(gross_pnl - fees, 2)

        equity += net_pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        if net_pnl < 0:
            cur_streak += 1
            longest_streak = max(longest_streak, cur_streak)
        else:
            cur_streak = 0

        mapped_trades.append(
            {
                "entry_time": t["entry_time"],
                "exit_time": t["exit_time"],
                "option_type": opt_type,
                "spot_signal": t["side"],
                "spot_entry": spot_entry,
                "spot_exit": spot_exit,
                "qty": option_qty,
                "ml_prob_pct": t["ml_prob_pct"],
                "est_opt_entry": entry_prem,
                "est_opt_exit": exit_prem,
                "gross_pnl": gross_pnl,
                "fees_inr": fees,
                "pnl": net_pnl,
                "reason": reason,
            }
        )

    n = len(mapped_trades)
    wins = [x["pnl"] for x in mapped_trades if x["pnl"] >= 0]
    losses = [x["pnl"] for x in mapped_trades if x["pnl"] < 0]
    gross_win = sum(x for x in wins if x > 0)
    gross_loss = abs(sum(losses))
    pf = round(gross_win / gross_loss, 3) if gross_loss > 0 else (None if gross_win == 0 else 999.0)
    net_total = round(sum(x["pnl"] for x in mapped_trades), 2)
    return {
        "ILLUSTRATIVE": "Modelled option PnL (BS approximation), not measured on option prices.",
        "valid": valid,
        "warning": warning,
        "model": f"ATM iv={iv:.0%} dte={dte_days}d delta={delta} qty={option_qty} opt_slip={option_slippage_pct:.2%} "
        f"stop={stop_pct:.0%} path={'bars' if spot_df is not None else 'endpoints'}",
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round((len(wins) / n) * 100.0, 2) if n else 0.0,
        "gross_pnl_inr": round(sum(x["gross_pnl"] for x in mapped_trades), 2),
        "total_fees_inr": round(sum(x["fees_inr"] for x in mapped_trades), 2),
        "net_pnl_inr": net_total,
        "expectancy_after_costs_inr": round(net_total / n, 2) if n else 0.0,
        "avg_win_inr": round(float(np.mean(wins)), 2) if wins else 0.0,
        "avg_loss_inr": round(float(np.mean(losses)), 2) if losses else 0.0,
        "profit_factor": pf,
        "max_drawdown_inr": round(max_dd, 2),
        "longest_losing_streak": longest_streak,
        "mapped_trades": mapped_trades,
    }


def print_backtest_report(rep: BacktestReport) -> None:
    print(f"\n=== Historical Backtest Report [{rep.mode}] ===")
    print(f"Source CSV     : {rep.source_csv}")
    print(f"Period         : {rep.start_time} -> {rep.end_time} ({rep.trading_days} days)")
    print(f"Bars           : {rep.evaluated_bars} evaluated / {rep.total_bars} total")
    print(
        f"Config         : Threshold={rep.threshold_pct:.1f}% | Qty={rep.qty} | "
        f"SL={rep.sl_pct:.2f}% | TGT={rep.target_pct:.2f}% | Slip={rep.slippage_and_cost_pct:.3f}% | "
        f"Brok={rep.brokerage_per_order_inr:.1f}/ord | Costs={rep.cost_model} | AllowShort={rep.allow_short}"
    )
    print(f"Max ML Probs   : LONG={rep.max_long_prob_pct:.2f}% | SHORT={rep.max_short_prob_pct:.2f}%")
    print(f"Trades         : {rep.total_trades} (Wins={rep.wins}, Losses={rep.losses}, WinRate={rep.win_rate_pct:.2f}%)")
    print(
        f"PnL (INR)      : Gross={rep.gross_pnl_inr:+.2f} | Fees={rep.total_fees_inr:.2f} | "
        f"Net={rep.net_pnl_inr:+.2f} | Expectancy/Trade={rep.expectancy_after_costs_inr:+.2f}"
    )
    print(
        f"Win/Loss (INR) : AvgWin={rep.avg_win_inr:+.2f} | AvgLoss={rep.avg_loss_inr:+.2f} | "
        f"Profit Factor={rep.profit_factor if rep.profit_factor is not None else 'N/A'}"
    )
    print(
        f"Risk           : Max Drawdown={rep.max_drawdown_inr:.2f} INR | "
        f"Longest Losing Streak={rep.longest_losing_streak} | Daily Sharpe={rep.daily_sharpe if rep.daily_sharpe is not None else 'N/A'}"
    )
    if rep.exit_reasons:
        print(f"Exit Reasons   : {rep.exit_reasons}")
    if rep.skipped_signals:
        print(f"Skipped Signals: {rep.skipped_signals}")
    if rep.total_trades == 0:
        print(
            "Note: 0 trades triggered. Calibrated probabilities stayed below "
            f"{rep.threshold_pct:.1f}% (max LONG={rep.max_long_prob_pct:.2f}%, SHORT={rep.max_short_prob_pct:.2f}%)."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run historical backtest using exact BotConfig & ExecutionEngine discipline.")
    parser.add_argument("--csv", required=True, help="Historical OHLCV CSV (datetime,open,high,low,close,volume)")
    parser.add_argument("--mode", choices=["model", "walk-forward", "chronological-split"], default="model", help="Evaluation mode")
    parser.add_argument("--train-until", default=None, help="Training cutoff timestamp/date for chronological-split")
    parser.add_argument("--test-from", default=None, help="Out-of-sample test start timestamp/date for chronological-split")
    parser.add_argument("--spot-to-option", action="store_true", help="Also output ATM CE/PE option PnL simulation")
    parser.add_argument("--oos-tail", type=float, default=None, help="Evaluate only the final fraction of bars (e.g. 0.15)")
    parser.add_argument("--allow-in-sample", action="store_true", help="Score a saved model on data it was fitted on (IN-SAMPLE, misleading)")
    parser.add_argument("--threshold", type=float, default=None, help="Override MIN_SIGNAL_PROB (e.g. 0.70)")
    parser.add_argument("--allow-short", action="store_true", help="Enable SHORT signals during backtest")
    parser.add_argument("--qty", type=int, default=None, help="Override trade quantity")
    parser.add_argument("--sl-pct", type=float, default=None, help="Override SL_PCT (decimal, e.g. 0.004)")
    parser.add_argument("--target-pct", type=float, default=None, help="Override TARGET_PCT (decimal, e.g. 0.005)")
    parser.add_argument("--slippage", type=float, default=None, help="Override SLIPPAGE_AND_COST_PCT (decimal, e.g. 0.0001)")
    parser.add_argument("--horizon", type=int, default=None, help="Triple-barrier horizon and time stop in bars (default: LABEL_HORIZON_BARS)")
    parser.add_argument("--enable-volume-filter", action="store_true", help="Enable low-volume chop filter")
    parser.add_argument("--enable-trend-filter", action="store_true", help="Enable EMA spread trend-alignment filter")
    parser.add_argument("--enable-anti-fomo", action="store_true", help="Enable anti-FOMO extension and candle confirmation filter")
    parser.add_argument("--enable-reentry-guard", action="store_true", help="Enable same-direction post-loss bar cooldown")
    parser.add_argument("--enable-all-filters", action="store_true", help="Enable all Phase 2 CSV signal filters")
    parser.add_argument("--enable-dynamic-sizing", action="store_true", help="Enable stop-distance risk sizing")
    parser.add_argument("--no-fees", action="store_true", help="Zero brokerage and statutory fees (keeps slippage)")
    parser.add_argument("--out-json", default="artifacts/backtest_report.json", help="Path to write JSON report")
    args = parser.parse_args()

    cfg = BotConfig()
    if args.threshold is not None:
        cfg.min_signal_prob = args.threshold
    if args.allow_short:
        cfg.allow_short = True
    if args.qty is not None:
        cfg.qty = args.qty
    if args.sl_pct is not None:
        cfg.sl_pct = args.sl_pct
    if args.target_pct is not None:
        cfg.target_pct = args.target_pct
    if args.slippage is not None:
        cfg.slippage_and_cost_pct = args.slippage
    if args.enable_volume_filter or args.enable_all_filters:
        cfg.enable_volume_filter = True
    if args.enable_trend_filter or args.enable_all_filters:
        cfg.enable_trend_filter = True
    if args.enable_anti_fomo or args.enable_all_filters:
        cfg.enable_anti_fomo_filter = True
    if args.enable_reentry_guard or args.enable_all_filters:
        cfg.enable_reentry_guard = True
    if args.enable_dynamic_sizing:
        cfg.enable_dynamic_sizing = True
    if args.no_fees:
        cfg.brokerage_per_order_inr = 0.0
        cfg.cost_model = "NONE"

    if args.horizon is not None:
        cfg.label_horizon_bars = args.horizon
    args.horizon = cfg.label_horizon_bars

    df = pd.read_csv(args.csv, parse_dates=["datetime"]).set_index("datetime").sort_index()
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    if args.mode == "walk-forward":
        report = run_walk_forward_backtest(df, cfg, horizon_bars=args.horizon, source_csv=str(args.csv))
    elif args.mode == "chronological-split":
        if not args.train_until or not args.test_from:
            raise ValueError("--train-until and --test-from are required for chronological-split mode.")
        report = run_chronological_split_backtest(
            df,
            cfg,
            train_until=args.train_until,
            test_from=args.test_from,
            horizon_bars=args.horizon,
            source_csv=str(args.csv),
        )
    else:
        report = run_saved_model_backtest(
            df, cfg, oos_tail=args.oos_tail, source_csv=str(args.csv), allow_in_sample=args.allow_in_sample
        )

    print_backtest_report(report)

    payload = asdict(report)
    if args.spot_to_option:
        opt_summary = simulate_spot_to_option_overlay(
            report, cfg, spot_df=df, option_qty=max(65, cfg.qty if cfg.qty >= 65 else 65)
        )
        payload["option_simulation"] = opt_summary
        print("\n=== ILLUSTRATIVE ATM CE/PE Option Overlay (modelled, NOT measured on option prices) ===")
        if not opt_summary["valid"]:
            print(f"WARNING: {opt_summary['warning']}")
        print(
            f"Trades={opt_summary['trades']} (W={opt_summary['wins']}/L={opt_summary['losses']}, WR={opt_summary['win_rate_pct']:.2f}%) | "
            f"Gross={opt_summary['gross_pnl_inr']:+.2f} | Fees={opt_summary['total_fees_inr']:.2f} | "
            f"Net={opt_summary['net_pnl_inr']:+.2f} INR | Exp={opt_summary['expectancy_after_costs_inr']:+.2f} | "
            f"PF={opt_summary['profit_factor']} | DD={opt_summary['max_drawdown_inr']:.2f} | Streak={opt_summary['longest_losing_streak']}"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved backtest report -> {out_path}")


if __name__ == "__main__":
    main()
