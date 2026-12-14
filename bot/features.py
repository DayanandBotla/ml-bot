from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS: list[str] = [
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "range_atr_ratio",
    "ret_1",
    "ret_3",
    "ret_5",
    "dist_ema9_atr",
    "dist_ema21_atr",
    "ema9_slope_atr",
    "ema_spread_atr",
    "dist_vwap_atr",
    "rsi_14",
    "atr_pct",
    "vol_zscore_20",
    "breakout_high_10",
    "breakout_low_10",
    "minute_of_day",
]


# H9: an index (NIFTY 50 spot) has no traded volume, so these are constant/meaningless on index data.
VOLUME_FEATURES: list[str] = ["dist_vwap_atr", "vol_zscore_20"]


def has_real_volume(df: pd.DataFrame, min_nonzero_frac: float = 0.5) -> bool:
    """True when at least `min_nonzero_frac` of bars carry non-zero volume."""
    if df is None or df.empty or "volume" not in df.columns:
        return False
    return float((df["volume"].fillna(0.0) > 0).mean()) >= min_nonzero_frac


def select_feature_cols(df: pd.DataFrame) -> list[str]:
    """Feature set for a dataset: drops volume-derived features when the data has no real volume (index)."""
    if has_real_volume(df):
        return list(FEATURE_COLS)
    return [c for c in FEATURE_COLS if c not in VOLUME_FEATURES]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Single shared feature engine used identically in offline training and live inference.

    Requirements:
      - `df` must have a chronological DatetimeIndex.
      - Columns required: ['open', 'high', 'low', 'close', 'volume'].
      - Strictly CLOSED candles only. Zero future-bar leakage.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    eps = 1e-9

    # 1. Volatility (Wilder ATR-14)
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().clip(lower=eps)
    out["atr_pct"] = atr / out["close"].clip(lower=eps)

    # 2. Price Action Candle Geometry
    candle_range = (out["high"] - out["low"]).clip(lower=eps)
    body = out["close"] - out["open"]
    out["body_ratio"] = body / candle_range
    out["upper_wick_ratio"] = (out["high"] - out[["open", "close"]].max(axis=1)) / candle_range
    out["lower_wick_ratio"] = (out[["open", "close"]].min(axis=1) - out["low"]) / candle_range
    out["range_atr_ratio"] = candle_range / atr

    # 3. Short-Term Momentum Returns
    out["ret_1"] = out["close"].pct_change(1)
    out["ret_3"] = out["close"].pct_change(3)
    out["ret_5"] = out["close"].pct_change(5)

    # 4. Trend Structure (Normalized by ATR -> scale-invariant)
    ema9 = out["close"].ewm(span=9, adjust=False).mean()
    ema21 = out["close"].ewm(span=21, adjust=False).mean()
    out["dist_ema9_atr"] = (out["close"] - ema9) / atr
    out["dist_ema21_atr"] = (out["close"] - ema21) / atr
    out["ema9_slope_atr"] = (ema9 - ema9.shift(3)) / atr
    out["ema_spread_atr"] = (ema9 - ema21) / atr

    # 5. Intraday VWAP (Resets daily at midnight/session change; guards zero-volume opening bars)
    typical_price = (out["high"] + out["low"] + out["close"]) / 3.0
    tp_vol = typical_price * out["volume"]
    day_key = out.index.date
    cum_tp_vol = tp_vol.groupby(day_key).cumsum()
    cum_vol = out["volume"].groupby(day_key).cumsum()
    vwap = np.where(cum_vol > 0.0, cum_tp_vol / cum_vol.clip(lower=eps), typical_price)
    out["dist_vwap_atr"] = (out["close"] - vwap) / atr

    # 6. Wilder RSI-14
    delta = out["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean().clip(lower=eps)
    rs = gain / loss
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    # 7. Volume Anomaly & Structure Breakouts (strictly shifted prior highs/lows)
    vol_mean = out["volume"].rolling(20, min_periods=20).mean()
    vol_std = out["volume"].rolling(20, min_periods=20).std().clip(lower=eps)
    out["vol_zscore_20"] = ((out["volume"] - vol_mean) / vol_std).clip(-5.0, 5.0)

    prior_high_10 = out["high"].shift(1).rolling(10, min_periods=10).max()
    prior_low_10 = out["low"].shift(1).rolling(10, min_periods=10).min()
    out["breakout_high_10"] = (out["close"] - prior_high_10) / atr
    out["breakout_low_10"] = (out["close"] - prior_low_10) / atr

    # 8. Intraday Session Clock
    out["minute_of_day"] = out.index.hour * 60 + out.index.minute

    return out
