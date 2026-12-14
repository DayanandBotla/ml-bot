from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.config import BotConfig
from bot.train_model import purged_three_way, train_single_side, wilson_interval


def _synthetic(n_days: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2026-01-05") + pd.Timedelta(days=d)
        px = 25000.0
        for b in range(75):
            ts = day + pd.Timedelta(hours=9, minutes=15 + 5 * b)
            r = rng.normal(0, 0.0012)
            o, c = px, px * (1 + r)
            rows.append((ts, o, max(o, c) * 1.0006, min(o, c) * 0.9994, c, 0.0))
            px = c
    return pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"]).set_index("datetime")


def test_purged_three_way_slices_are_disjoint_and_ordered():
    idx = np.arange(1000)
    tr, es, cal = purged_three_way(idx, purge=12)
    assert tr[-1] < es[0] - 11 and es[-1] < cal[0] - 11
    assert len(set(tr) & set(es)) == 0 and len(set(es) & set(cal)) == 0


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(45, 100)
    assert 0.35 < lo < 0.45 < hi < 0.55
    assert wilson_interval(0, 0) == (None, None)


def test_training_keeps_untouched_holdout(tmp_path):
    cfg = BotConfig(sl_pct=0.002, target_pct=0.003, min_signal_prob=0.3)
    rep = train_single_side(_synthetic(), cfg, "LONG", str(tmp_path / "m.joblib"), horizon_bars=12)
    import joblib

    bundle = joblib.load(tmp_path / "m.joblib")
    assert bundle["holdout_start"] == rep["holdout_start"]
    assert pd.Timestamp(bundle["holdout_start"]) > pd.Timestamp("2026-01-25")
    assert "holdout" in rep and rep["holdout"]["val_bars"] > 0
