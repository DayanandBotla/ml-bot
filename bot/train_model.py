from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from bot.config import BotConfig
from bot.model_guard import read_sidecar_meta
from bot.features import FEATURE_COLS, VOLUME_FEATURES, build_features, select_feature_cols


def create_triple_barrier_labels(
    df: pd.DataFrame,
    sl_pct: float,
    target_pct: float,
    cost_pct: float,
    horizon_bars: int = 12,
    side: str = "LONG",
) -> pd.Series:
    """
    Realistic Triple-Barrier Labeling:
      - Signal at bar `i` close -> enters at bar `i+1` OPEN (plus slippage/cost).
      - Never crosses overnight session boundaries.
      - Conservative tie-breaker: if both SL and Target hit inside the same bar -> LOSS (0).
    """
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    dates = df.index.date
    n = len(df)
    labels = np.full(n, np.nan)

    for i in range(n - horizon_bars - 1):
        entry_idx = i + 1
        if dates[entry_idx] != dates[i]:
            continue

        entry_price = opens[entry_idx]
        if side == "LONG":
            eff_entry = entry_price * (1.0 + cost_pct)
            tp_price = eff_entry * (1.0 + target_pct)
            sl_price = eff_entry * (1.0 - sl_pct)
        else:
            eff_entry = entry_price * (1.0 - cost_pct)
            tp_price = eff_entry * (1.0 - target_pct)
            sl_price = eff_entry * (1.0 + sl_pct)

        outcome = 0
        for j in range(entry_idx, min(entry_idx + horizon_bars, n)):
            if dates[j] != dates[entry_idx]:
                break
            if side == "LONG":
                hit_sl = lows[j] <= sl_price
                hit_tp = highs[j] >= tp_price
            else:
                hit_sl = highs[j] >= sl_price
                hit_tp = lows[j] <= tp_price

            if hit_sl:
                outcome = 0
                break
            if hit_tp:
                outcome = 1
                break

        labels[i] = outcome

    return pd.Series(labels, index=df.index, name="target")


def fit_calibrated_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_es: pd.DataFrame,
    y_es: pd.Series,
    X_cal: Optional[pd.DataFrame] = None,
    y_cal: Optional[pd.Series] = None,
):
    """
    Train regularized LightGBM, early-stopped on (X_es, y_es), then Platt-calibrate on a SEPARATE slice
    (X_cal, y_cal) (H3: early stopping and calibration used to share one slice, which overfits the calibration).
    For backwards compatibility, omitting X_cal splits the early-stopping slice in half chronologically.
    """
    import lightgbm as lgb

    if X_cal is None or y_cal is None:
        half = len(X_es) // 2
        X_es, X_cal = X_es.iloc[:half], X_es.iloc[half:]
        y_es, y_cal = y_es.iloc[:half], y_es.iloc[half:]

    base_params = dict(
        objective="binary",
        n_estimators=400,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=12,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    raw_model = lgb.LGBMClassifier(**base_params)
    raw_model.fit(
        X_train,
        y_train,
        eval_set=[(X_es, y_es)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(raw_model), method="sigmoid")
    except ImportError:
        calibrated = CalibratedClassifierCV(raw_model, method="sigmoid", cv="prefit")
    calibrated.fit(X_cal, y_cal)
    return calibrated


def purged_three_way(idx: np.ndarray, purge: int, es_frac: float = 0.15, cal_frac: float = 0.15):
    """Chronological train / early-stop / calibration split with `purge` bars dropped between slices."""
    n = len(idx)
    cal_start = int(n * (1.0 - cal_frac))
    es_start = int(n * (1.0 - cal_frac - es_frac))
    tr = idx[: max(1, es_start - purge)]
    es = idx[es_start : max(es_start + 1, cal_start - purge)]
    cal = idx[cal_start:]
    return tr, es, cal


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(centre - half, 4), round(centre + half, 4)


def _ev_per_trade_pct(wins: int, trades: int, cfg: BotConfig) -> Optional[float]:
    """Expected value per trade (label payoff, % of entry) after EV_COST_PCT."""
    if trades <= 0:
        return None
    p = wins / trades
    return round((p * cfg.target_pct - (1 - p) * cfg.sl_pct - cfg.ev_cost_pct) * 100.0, 4)


def _score_slice(name: str, probs: np.ndarray, y_val: pd.Series, thr: float, cfg: BotConfig) -> dict:
    preds = (probs >= thr).astype(int)
    trades = int(preds.sum())
    wins = int(((preds == 1) & (y_val.to_numpy() == 1)).sum())
    auc = float(roc_auc_score(y_val, probs)) if y_val.nunique() > 1 else None
    lo, hi = wilson_interval(wins, trades)
    return {
        "slice": name,
        "val_bars": int(len(y_val)),
        "auc": round(auc, 4) if auc is not None else None,
        "trades_at_threshold": trades,
        "win_rate_at_threshold_pct": round(wins / trades * 100.0, 2) if trades else None,
        "win_rate_ci95_pct": [round(lo * 100, 1), round(hi * 100, 1)] if lo is not None else None,
        "ev_per_trade_pct": _ev_per_trade_pct(wins, trades, cfg),
    }


def train_single_side(
    raw: pd.DataFrame,
    cfg: BotConfig,
    side: str,
    out_model_path: str,
    horizon_bars: int = 12,
    meta: Optional[dict] = None,
) -> dict:
    feat_df = build_features(raw)
    feat_df["target"] = create_triple_barrier_labels(
        feat_df,
        sl_pct=cfg.sl_pct,
        target_pct=cfg.target_pct,
        cost_pct=cfg.slippage_and_cost_pct,
        horizon_bars=horizon_bars,
        side=side,
    )

    feature_cols = select_feature_cols(raw)
    if len(feature_cols) < len(FEATURE_COLS):
        print(f"[{side}] Data has no real volume (index?) -> excluding volume features {VOLUME_FEATURES}.")
    dataset = feat_df.dropna(subset=feature_cols + ["target"]).copy()
    X = dataset[feature_cols]
    y = dataset["target"].astype(int)

    if len(dataset) < 400:
        raise ValueError(f"Not enough historical rows ({len(dataset)}). Provide at least 400+ closed bars.")

    # H3: the final HOLDOUT_FRAC of the data (by date) is never used for fitting, early stopping or calibration.
    holdout_frac = float(os.getenv("HOLDOUT_FRAC", "0.20"))
    holdout_start_pos = int(len(X) * (1.0 - holdout_frac))
    holdout_start_ts = X.index[holdout_start_pos]
    X_dev, y_dev = X.iloc[: max(1, holdout_start_pos - horizon_bars)], y.iloc[: max(1, holdout_start_pos - horizon_bars)]
    X_hold, y_hold = X.iloc[holdout_start_pos:], y.iloc[holdout_start_pos:]
    thr = cfg.entry_threshold()

    tscv = TimeSeriesSplit(n_splits=5, gap=max(25, horizon_bars + 1))
    folds_report = []

    print(
        f"\n=== Purged Walk-Forward Audit [{side}] | Dev samples: {len(X_dev)} | Holdout: {len(X_hold)} "
        f"from {holdout_start_ts} | Base WinRate: {y.mean():.2%} | Threshold {thr:.1%} (break-even {cfg.breakeven_prob():.1%}) ==="
    )
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_dev), start=1):
        tr_i, es_i, cal_i = purged_three_way(train_idx, purge=horizon_bars)
        calibrated = fit_calibrated_lgbm(
            X_dev.iloc[tr_i], y_dev.iloc[tr_i], X_dev.iloc[es_i], y_dev.iloc[es_i], X_dev.iloc[cal_i], y_dev.iloc[cal_i]
        )
        probs = calibrated.predict_proba(X_dev.iloc[val_idx])[:, 1]
        y_val = y_dev.iloc[val_idx]
        folds_report.append(_score_slice(f"fold_{fold}", probs, y_val, thr, cfg))
        r = folds_report[-1]
        print(
            f"  Fold {fold} | ValBars={len(val_idx):4d} | AUC={r['auc'] or 0:.3f} | Trades={r['trades_at_threshold']:3d} | "
            f"WinRate={r['win_rate_at_threshold_pct']} CI95={r['win_rate_ci95_pct']} | EV/trade={r['ev_per_trade_pct']}%"
        )

    tr_i, es_i, cal_i = purged_three_way(np.arange(len(X_dev)), purge=horizon_bars)
    final_model = fit_calibrated_lgbm(
        X_dev.iloc[tr_i], y_dev.iloc[tr_i], X_dev.iloc[es_i], y_dev.iloc[es_i], X_dev.iloc[cal_i], y_dev.iloc[cal_i]
    )
    holdout = _score_slice("holdout", final_model.predict_proba(X_hold)[:, 1], y_hold, thr, cfg) if len(X_hold) else {}
    if holdout:
        print(
            f"  HOLDOUT (untouched) | Bars={len(X_hold)} | AUC={holdout['auc']} | Trades={holdout['trades_at_threshold']} | "
            f"WinRate={holdout['win_rate_at_threshold_pct']} CI95={holdout['win_rate_ci95_pct']} | EV/trade={holdout['ev_per_trade_pct']}%"
        )
        if holdout["trades_at_threshold"] < 100:
            print("  WARNING: fewer than 100 holdout trades -> the sample is too small to conclude anything.")

    Path(out_model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "feature_cols": feature_cols,
            "side": side,
            "trained_at": datetime.now().isoformat(),
            "sl_pct": cfg.sl_pct,
            "target_pct": cfg.target_pct,
            "threshold": cfg.min_signal_prob,
            "horizon_bars": horizon_bars,
            "holdout_start": str(holdout_start_ts),
            "meta": meta or {},
        },
        out_model_path,
    )
    print(f"Saved calibrated {side} model -> {out_model_path}")

    return {
        "side": side,
        "rows": int(len(dataset)),
        "base_win_rate_pct": round(float(y.mean()) * 100.0, 2),
        "threshold_pct": round(cfg.entry_threshold() * 100.0, 1),
        "breakeven_prob_pct": round(cfg.breakeven_prob() * 100.0, 1),
        "sl_pct": round(cfg.sl_pct * 100.0, 3),
        "target_pct": round(cfg.target_pct * 100.0, 3),
        "feature_cols": feature_cols,
        "folds": folds_report,
        "holdout": holdout,
        "holdout_start": str(holdout_start_ts),
    }


def build_training_meta(csv_path: str, raw: pd.DataFrame, instrument: Optional[str], synthetic: Optional[bool]) -> dict:
    """Provenance stored in the model bundle and checked before PAPER/LIVE trading (C5)."""
    side_meta = read_sidecar_meta(csv_path)
    is_synth = bool(synthetic) if synthetic is not None else bool(side_meta.get("synthetic")) or Path(csv_path).name == "sample_5m.csv"
    days = sorted({ts.date() for ts in raw.index})
    return {
        "source_csv": str(csv_path),
        "data_source": side_meta.get("source", "USER_CSV"),
        "instrument": instrument or side_meta.get("instrument") or "UNKNOWN",
        "segment": side_meta.get("segment", ""),
        "synthetic": is_synth,
        "start": str(raw.index[0]),
        "end": str(raw.index[-1]),
        "trading_days": len(days),
        "bars": int(len(raw)),
    }


def train_all(
    csv_path: str,
    horizon_bars: int = 12,
    include_short: bool = True,
    instrument: Optional[str] = None,
    synthetic: Optional[bool] = None,
) -> dict:
    cfg = BotConfig()
    cfg.label_horizon_bars = horizon_bars
    raw = pd.read_csv(csv_path, parse_dates=["datetime"]).set_index("datetime").sort_index()
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")
    meta = build_training_meta(csv_path, raw, instrument, synthetic)
    print(
        f"Training on {meta['instrument']} ({meta['data_source']}{', SYNTHETIC' if meta['synthetic'] else ''}): "
        f"{meta['trading_days']} trading days {meta['start']} -> {meta['end']}"
    )
    if meta["trading_days"] < cfg.min_training_days:
        print(
            f"WARNING: {meta['trading_days']} trading days < MIN_TRAINING_DAYS={cfg.min_training_days}. "
            "LIVE will refuse this model; PAPER will run but results are not statistically meaningful."
        )

    report = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_csv": str(csv_path),
        "horizon_bars": horizon_bars,
        "meta": meta,
        "models": {},
    }
    report["models"]["LONG"] = train_single_side(raw, cfg, "LONG", cfg.long_model_path, horizon_bars=horizon_bars, meta=meta)
    if include_short:
        report["models"]["SHORT"] = train_single_side(
            raw, cfg, "SHORT", cfg.short_model_path, horizon_bars=horizon_bars, meta=meta
        )

    rep_path = Path(cfg.validation_report_path)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved walk-forward audit report -> {rep_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train calibrated walk-forward LightGBM intraday models.")
    parser.add_argument("--csv", required=True, help="Path to historical OHLCV CSV (columns: datetime,open,high,low,close,volume)")
    parser.add_argument("--horizon", type=int, default=None, help="Max bars to reach target before timeout (default: LABEL_HORIZON_BARS)")
    parser.add_argument("--long-only", action="store_true", help="Train only the LONG model")
    parser.add_argument("--instrument", default=None, help="Instrument the CSV holds, e.g. 'NIFTY 50' (default: from <csv>.meta.json)")
    parser.add_argument("--synthetic", action="store_true", default=None, help="Mark the data as synthetic (blocks PAPER/LIVE)")
    args = parser.parse_args()
    horizon = args.horizon if args.horizon is not None else BotConfig().label_horizon_bars
    train_all(
        args.csv, horizon_bars=horizon, include_short=not args.long_only, instrument=args.instrument, synthetic=args.synthetic
    )


if __name__ == "__main__":
    main()
