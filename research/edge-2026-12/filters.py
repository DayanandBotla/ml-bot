import numpy as np, pandas as pd
def filter_masks(b, f, P):
    """Returns dict name -> (allow_long, allow_short) boolean arrays (signal-bar based, causal)."""
    a = f['atr_pct']; tclose = P['mod'] + 5
    M = {}
    M['F1_anti_fomo'] = (((f.breakout_high_10 <= 1.0) & (f.dist_ema21_atr <= 2.0)).to_numpy(),
                         ((f.breakout_low_10 >= -1.0) & (f.dist_ema21_atr >= -2.0)).to_numpy())
    r5 = f.ret_5 / a
    M['F2_move_run'] = ((r5 <= 1.5).to_numpy(), (r5 >= -1.5).to_numpy())
    M['F3_candle'] = (((f.body_ratio >= 0.3) & (f.range_atr_ratio <= 2)).to_numpy(), ((f.body_ratio <= -0.3) & (f.range_atr_ratio <= 2)).to_numpy())
    atr_q20 = a.shift(1).rolling(20*75, min_periods=500).quantile(0.2)
    ok5 = ((f.eff_ratio_12 >= 0.3) & (a >= atr_q20)).to_numpy()
    M['F5_chop'] = (ok5, ok5)
    ok7 = (tclose >= 585) & (tclose <= 855)
    M['F7_time'] = (ok7, ok7)
    day = b.index.normalize()
    dopen = b.open.groupby(day).transform('first'); pclose = b.close.groupby(day).last().shift(1).reindex(day).to_numpy()
    gap = (dopen / pclose - 1).abs().to_numpy()
    dow = b.index.dayofweek.to_numpy(); exp_dow = np.where(b.index < pd.Timestamp('2025-09-01'), 3, 1)
    ok8 = ~((gap > 0.006) & (tclose < 615)) & ~((dow == exp_dow) & (tclose > 780))
    M['F8_gap_expiry'] = (ok8, ok8)
    return M
