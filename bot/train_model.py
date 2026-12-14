from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from bot.config import BotConfig
from bot.features import FEATURE_COLS, build_features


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
    X_cal: pd.DataFrame,
    y_cal: pd.Series,
):
    """Train regularized LightGBM and apply Platt (sigmoid) probability calibration."""
    import lightgbm as lgb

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
        eval_set=[(X_cal, y_cal)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(raw_model), method="sigmoid")
    except ImportError:
        calibrated = CalibratedClassifierCV(raw_model, method="sigmoid", cv="prefit")
    calibrated.fit(X_cal, y_cal)
    return calibrated


def train_single_side(
    raw: pd.DataFrame,
    cfg: BotConfig,
    side: str,
    out_model_path: str,
    horizon_bars: int = 12,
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

    dataset = feat_df.dropna(subset=FEATURE_COLS + ["target"]).copy()
    X = dataset[FEATURE_COLS]
    y = dataset["target"].astype(int)

    if len(dataset) < 400:
        raise ValueError(f"Not enough historical rows ({len(dataset)}). Provide at least 400+ closed bars.")

    tscv = TimeSeriesSplit(n_splits=5, gap=25)
    folds_report = []

    print(f"\n=== Purged Walk-Forward Audit [{side}] | Samples: {len(dataset)} | Base WinRate: {y.mean():.2%} ===")
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        cal_split = int(len(train_idx) * 0.8)
        tr_end = max(1, cal_split - horizon_bars)
        tr_i, cal_i = train_idx[:tr_end], train_idx[cal_split:]

        calibrated = fit_calibrated_lgbm(X.iloc[tr_i], y.iloc[tr_i], X.iloc[cal_i], y.iloc[cal_i])

        probs = calibrated.predict_proba(X.iloc[val_idx])[:, 1]
        y_val = y.iloc[val_idx]
        preds = (probs >= cfg.entry_threshold()).astype(int)
        trades = int(preds.sum())
        win_rate = float(precision_score(y_val, preds, zero_division=0)) if trades > 0 else None
        auc = float(roc_auc_score(y_val, probs)) if y_val.nunique() > 1 else None

        preds_70 = (probs >= 0.70).astype(int)
        trades_70 = int(preds_70.sum())
        wr_70 = float(precision_score(y_val, preds_70, zero_division=0)) if trades_70 > 0 else None

        folds_report.append(
            {
                "fold": fold,
                "val_bars": int(len(val_idx)),
                "auc": round(auc, 4) if auc is not None else None,
                "trades_at_threshold": trades,
                "win_rate_at_threshold_pct": round(win_rate * 100.0, 2) if win_rate is not None else None,
                "trades_at_70": trades_70,
                "win_rate_at_70_pct": round(wr_70 * 100.0, 2) if wr_70 is not None else None,
            }
        )
        wr_str = f"{win_rate:.2%}" if win_rate is not None else "N/A (0 trades)"
        print(
            f"  Fold {fold} | ValBars={len(val_idx):4d} | AUC={auc or 0:.3f} | "
            f"Trades(>={cfg.entry_threshold():.0%})={trades:3d} | OOS WinRate={wr_str}"
        )

    split_pt = int(len(X) * 0.85)
    final_tr_end = max(1, split_pt - horizon_bars)
    final_model = fit_calibrated_lgbm(X.iloc[:final_tr_end], y.iloc[:final_tr_end], X.iloc[split_pt:], y.iloc[split_pt:])

    Path(out_model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "feature_cols": FEATURE_COLS,
            "side": side,
            "trained_at": datetime.now().isoformat(),
            "sl_pct": cfg.sl_pct,
            "target_pct": cfg.target_pct,
            "threshold": cfg.min_signal_prob,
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
        "folds": folds_report,
    }


def train_all(csv_path: str, horizon_bars: int = 12, include_short: bool = True) -> dict:
    cfg = BotConfig()
    raw = pd.read_csv(csv_path, parse_dates=["datetime"]).set_index("datetime").sort_index()
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    report = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_csv": str(csv_path),
        "horizon_bars": horizon_bars,
        "models": {},
    }
    report["models"]["LONG"] = train_single_side(raw, cfg, "LONG", cfg.long_model_path, horizon_bars=horizon_bars)
    if include_short:
        report["models"]["SHORT"] = train_single_side(raw, cfg, "SHORT", cfg.short_model_path, horizon_bars=horizon_bars)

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
    args = parser.parse_args()
    horizon = args.horizon if args.horizon is not None else BotConfig().label_horizon_bars
    train_all(args.csv, horizon_bars=horizon, include_short=not args.long_only)


if __name__ == "__main__":
    main()
