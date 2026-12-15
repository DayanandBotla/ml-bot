"""Walk-forward helpers: expanding window, retrain each calendar year, purge between train and test."""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/ml-bot")
from bot.features import build_features, select_feature_cols  # noqa: E402
from bot.train_model import fit_calibrated_lgbm, purged_three_way, create_triple_barrier_labels  # noqa: E402

warnings.filterwarnings("ignore")
TEST_YEARS = list(range(2019, 2027))
DEV_YEARS = list(range(2019, 2025))   # walk-forward design/validation years
HOLD_YEARS = [2025, 2026]             # final holdout, looked at once


def base_features(b: pd.DataFrame):
    f = build_features(b)
    cols = select_feature_cols(b)
    return f, cols


def context_features(b: pd.DataFrame, f: pd.DataFrame, P: dict) -> list[str]:
    """Extra daily/session context (all causal: computed from bars up to and including the signal bar)."""
    day = b.index.normalize()
    atr = (f["atr_pct"] * f["close"]).clip(lower=1e-6)
    g = b.groupby(day)
    day_open = g["open"].transform("first")
    day_high = g["high"].cummax()
    day_low = g["low"].cummin()
    dclose = b["close"].groupby(day).last()
    prev_close = dclose.shift(1).reindex(day).to_numpy()
    dvol = np.log(dclose).diff().rolling(20, min_periods=15).std().shift(1).reindex(day).to_numpy()
    f["gap_sd"] = (day_open - prev_close) / prev_close / dvol
    f["from_open_atr"] = (b["close"] - day_open) / atr
    f["from_dhigh_atr"] = (b["close"] - day_high) / atr
    f["from_dlow_atr"] = (b["close"] - day_low) / atr
    f["day_range_pos"] = (b["close"] - day_low) / (day_high - day_low).clip(lower=1e-6)
    f["day_ret_sd"] = (b["close"] - prev_close) / prev_close / dvol
    prev_ret = np.log(dclose).diff().reindex(day).shift(0)
    pr = np.log(dclose).diff().shift(1)  # yesterday's return known today
    f["prev_day_ret_sd"] = (pr / np.log(dclose).diff().rolling(20, min_periods=15).std().shift(1)).reindex(day).to_numpy()
    f["rv20_daily"] = dvol * np.sqrt(252)
    r5 = np.log(b["close"]).diff()
    same = pd.Series(day, index=b.index).eq(pd.Series(day, index=b.index).shift(1))
    r5 = r5.where(same, 0.0)
    f["rv_intraday_ratio"] = (r5.rolling(12).std() * np.sqrt(75)) / pd.Series(dvol, index=b.index)
    ch = (b["close"] - b["close"].shift(12)).abs()
    path = b["close"].diff().abs().rolling(12).sum()
    f["eff_ratio_12"] = ch / path.clip(lower=1e-6)
    f["ret_12_atr"] = (b["close"] - b["close"].shift(12)) / atr
    f["ret_24_atr"] = (b["close"] - b["close"].shift(24)) / atr
    f["dow"] = b.index.dayofweek
    f["t_years"] = P["t"]
    del prev_ret
    return ["gap_sd", "from_open_atr", "from_dhigh_atr", "from_dlow_atr", "day_range_pos", "day_ret_sd",
            "prev_day_ret_sd", "rv20_daily", "rv_intraday_ratio", "eff_ratio_12", "ret_12_atr", "ret_24_atr",
            "dow", "t_years"]


def wf_classifier(X: pd.DataFrame, y: pd.Series, years=TEST_YEARS, purge=30) -> pd.Series:
    """OOS calibrated probabilities. Train on all rows before Jan 1 of the test year."""
    out = pd.Series(np.nan, index=X.index)
    ok = y.notna() & X.notna().all(axis=1)
    for Y in years:
        tr = ok & (X.index < pd.Timestamp(f"{Y}-01-01"))
        te = (X.index.year == Y) & X.notna().all(axis=1)
        idx = np.where(tr.to_numpy())[0]
        idx = idx[: len(idx) - purge]
        a, e, c = purged_three_way(np.arange(len(idx)), purge=purge)
        Xt, yt = X.iloc[idx], y.iloc[idx].astype(int)
        m = fit_calibrated_lgbm(Xt.iloc[a], yt.iloc[a], Xt.iloc[e], yt.iloc[e], Xt.iloc[c], yt.iloc[c])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out


def wf_regressor(X: pd.DataFrame, y: pd.Series, years=TEST_YEARS, purge=30, params=None) -> pd.Series:
    import lightgbm as lgb
    out = pd.Series(np.nan, index=X.index)
    ok = y.notna() & X.notna().all(axis=1)
    p = dict(objective="huber", alpha=1.0, n_estimators=400, learning_rate=0.03, max_depth=4, num_leaves=12,
             min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=1.0,
             reg_lambda=5.0, random_state=42, n_jobs=4, verbose=-1)
    if params:
        p.update(params)
    for Y in years:
        tr = ok & (X.index < pd.Timestamp(f"{Y}-01-01"))
        te = (X.index.year == Y) & X.notna().all(axis=1)
        idx = np.where(tr.to_numpy())[0]
        idx = idx[: len(idx) - purge]
        a, e, _ = purged_three_way(np.arange(len(idx)), purge=purge, es_frac=0.2, cal_frac=0.0)
        Xt, yt = X.iloc[idx], y.iloc[idx]
        m = lgb.LGBMRegressor(**p)
        m.fit(Xt.iloc[a], yt.iloc[a], eval_set=[(Xt.iloc[e], yt.iloc[e])],
              callbacks=[lgb.early_stopping(40, verbose=False)])
        out[te] = m.predict(X[te])
    return out
