from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from bot.config import BotConfig


@dataclass(frozen=True)
class FilterDecision:
    allowed: bool
    reason: str
    details: str


def evaluate_signal_filters(
    side: str,
    prob: float,
    feat_row: Mapping[str, float],
    cfg: BotConfig,
    *,
    bars_since_last_loss: Optional[int] = None,
    last_loss_side: Optional[str] = None,
    spread_pct: Optional[float] = None,
    tick_age_sec: Optional[float] = None,
    volume_valid: bool = True,
) -> FilterDecision:
    """
    Shared Phase 2 signal-quality, anti-FOMO, and no-trade filter gate.
    Every filter is gated behind an explicit `cfg.enable_*` flag for A/B testing.
    """
    vol_z = float(feat_row["vol_zscore_20"])
    ema_spread = float(feat_row["ema_spread_atr"])
    dist_ema21 = float(feat_row["dist_ema21_atr"])
    range_atr = float(feat_row["range_atr_ratio"])
    body_ratio = float(feat_row["body_ratio"])

    details = (
        f"prob={prob:.1%} vol_z={vol_z:+.2f} ema_sp={ema_spread:+.2f} "
        f"dist21={dist_ema21:+.2f} rng_atr={range_atr:.2f} body={body_ratio:+.2f}"
    )

    if cfg.enable_spread_filter:
        if tick_age_sec is not None and tick_age_sec > cfg.max_tick_staleness_sec:
            return FilterDecision(False, "Stale tick feed", f"{details} tick_age={tick_age_sec:.1f}s")
        if spread_pct is not None and spread_pct > cfg.max_spread_pct:
            return FilterDecision(False, "Wide bid-ask spread", f"{details} spread={spread_pct:.3%}")

    if cfg.enable_reentry_guard and last_loss_side == side and bars_since_last_loss is not None:
        if bars_since_last_loss < cfg.min_bars_after_sl:
            return FilterDecision(
                False,
                "Same-direction re-entry cooldown",
                f"{details} bars_since_loss={bars_since_last_loss}/{cfg.min_bars_after_sl}",
            )

    # H9: on an index there is no traded volume; the z-score is constant, so the filter would be noise.
    if cfg.enable_volume_filter and volume_valid and vol_z < cfg.min_vol_zscore:
        return FilterDecision(False, "Low-volume chop", details)

    if cfg.enable_trend_filter:
        if side == "LONG" and ema_spread < cfg.min_ema_spread_atr:
            return FilterDecision(False, "Counter-trend LONG", details)
        if side == "SHORT" and ema_spread > -cfg.min_ema_spread_atr:
            return FilterDecision(False, "Counter-trend SHORT", details)

    if cfg.enable_anti_fomo_filter:
        if (side == "LONG" and dist_ema21 > cfg.max_dist_ema21_atr) or (
            side == "SHORT" and dist_ema21 < -cfg.max_dist_ema21_atr
        ):
            return FilterDecision(False, "Extended move from EMA21", details)
        if range_atr > cfg.max_signal_candle_atr:
            return FilterDecision(False, "Exhaustion candle spike", details)
        if side == "LONG" and body_ratio < cfg.min_confirm_body_ratio:
            return FilterDecision(False, "Weak LONG candle close", details)
        if side == "SHORT" and body_ratio > -cfg.min_confirm_body_ratio:
            return FilterDecision(False, "Weak SHORT candle close", details)

    return FilterDecision(True, "PASSED", details)


def compute_position_qty(entry_price: float, cfg: BotConfig) -> int:
    """Compute stop-distance-aware lot-rounded quantity when dynamic sizing is enabled."""
    if not cfg.enable_dynamic_sizing or entry_price <= 0 or cfg.sl_pct <= 0:
        return cfg.qty
    lot = max(1, cfg.lot_size)
    stop_dist_inr = max(cfg.tick_size_inr, entry_price * cfg.sl_pct)
    raw_lots = int(cfg.max_risk_per_trade_inr // (stop_dist_inr * lot))
    qty = max(lot, raw_lots * lot)
    if cfg.freeze_quantity > 0 and qty > cfg.freeze_quantity:
        qty = max(lot, (cfg.freeze_quantity // lot) * lot)
    return qty
