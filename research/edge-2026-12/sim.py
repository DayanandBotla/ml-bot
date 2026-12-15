"""
Research simulator: NIFTY spot 5m signals -> long ATM weekly option (CE for LONG, PE for SHORT),
option premium modelled with Black-Scholes (no historical option candles available).

Assumptions (all reported in the write-up):
- Entry at next bar open. Strike = nearest 50. Expiry = next weekly expiry with DTE >= 1 (NEXT_EXPIRY policy).
  Weekly expiry Thursday up to 2025-08-28, Tuesday from 2025-09-02; shifted to the previous trading day on holidays.
- IV proxy = IV_MULT x 20-day close-to-close realized vol (annualized), floored at 10%. IV held constant within a trade.
- Time to expiry measured in TRADING minutes (375/day, 252 days/yr): intraday theta is charged in full.
- Within a bar the adverse extreme is checked first (ties -> stop). Gaps through a level fill at the bar open.
- Option fill slippage SLIP per side (default 0.5% of premium; PAPER uses 0.4%), plus itemized statutory costs
  from bot/costs.py (STT 0.15% sell, exchange, SEBI, stamp, GST) and Rs 20 brokerage per order.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, "/home/user/ml-bot")
from bot.costs import OPTION_RATES  # noqa: E402

QTY = 65
BROKERAGE = 20.0
MIN_PER_DAY = 375.0
TRADING_MIN_YEAR = 375.0 * 252.0


def load_bars(path="/home/user/research/nifty_5m.pkl"):
    b = pd.read_pickle(path)
    b = b[b.n1m >= 3].copy()
    return b


def expiry_calendar(trading_days: pd.DatetimeIndex) -> dict:
    """date -> (expiry_date, trading days strictly between today and expiry) using NEXT_EXPIRY (DTE>=1)."""
    tds = pd.DatetimeIndex(sorted(set(trading_days.normalize())))
    td_set = set(tds)
    last = tds[-1]
    # extend with weekdays so late-December days have an expiry
    ext = pd.bdate_range(last + pd.Timedelta(days=1), periods=15)
    all_days = tds.append(ext)
    all_set = set(all_days)
    switch = pd.Timestamp("2025-09-01")

    def nominal_expiries():
        d = pd.Timestamp("2017-03-30")
        out = []
        cur = d
        while cur <= all_days[-1] + pd.Timedelta(days=7):
            out.append(cur)
            cur = cur + pd.Timedelta(days=1)
        return [x for x in out if (x < switch and x.weekday() == 3) or (x >= switch and x.weekday() == 1)]

    exps = []
    for e in nominal_expiries():
        ee = e
        while ee not in all_set and ee > e - pd.Timedelta(days=4):
            ee = ee - pd.Timedelta(days=1)
        exps.append(ee if ee in all_set else e)
    exps = np.array(sorted(set(exps)), dtype="datetime64[ns]")
    pos = {d: i for i, d in enumerate(all_days)}
    res = {}
    for d in tds:
        k = np.searchsorted(exps, np.datetime64(d), side="right")  # strictly after today -> DTE >= 1
        e = pd.Timestamp(exps[k])
        if e in pos:
            between = pos[e] - pos[d] - 1
        else:
            between = len(pd.bdate_range(d, e)) - 2
        res[d] = (e, max(0, between))
    return res


def prepare(b: pd.DataFrame, iv_mult=1.15, iv_floor=0.10) -> dict:
    idx = b.index
    day = idx.normalize()
    mod = (idx.hour * 60 + idx.minute).to_numpy().astype(np.int64)
    cal = expiry_calendar(idx)
    between = np.array([cal[d][1] for d in day], dtype=np.float64)
    # trading minutes left at the START of each bar: rest of today (to 15:30) + full days between + expiry day
    left_today = (930 - mod).astype(np.float64)
    t_start = (left_today + MIN_PER_DAY * between + MIN_PER_DAY) / TRADING_MIN_YEAR
    dclose = b.close.groupby(day).last()
    rv = np.log(dclose).diff().rolling(20, min_periods=15).std() * math.sqrt(252.0)
    rv = rv.shift(1)  # only prior days
    iv_day = (rv * iv_mult).clip(lower=iv_floor)
    iv = iv_day.reindex(day).to_numpy()
    day_codes = pd.factorize(day)[0].astype(np.int64)
    return dict(
        o=b.open.to_numpy(np.float64), h=b.high.to_numpy(np.float64), l=b.low.to_numpy(np.float64),
        c=b.close.to_numpy(np.float64), mod=mod, day=day_codes, t=t_start, iv=iv.astype(np.float64), index=idx,
    )


@njit(cache=True)
def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@njit(cache=True)
def bs(S, K, T, sig, call):
    if T <= 1e-9:
        return max(S - K, 0.0) if call else max(K - S, 0.0)
    v = sig * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * v * v) / v
    d2 = d1 - v
    if call:
        return S * _ncdf(d1) - K * _ncdf(d2)
    return K * _ncdf(-d2) - S * _ncdf(-d1)


@njit(cache=True)
def costs(buy, sell, stt, exch, sebi, stamp, gst, brk):
    turnover = buy + sell
    b = brk * 2.0
    ex = turnover * exch
    se = turnover * sebi / 1e7
    return b + sell * stt + ex + se + buy * stamp + (b + ex + se) * gst


@njit(cache=True)
def sim_one(i, side, o, h, l, c, mod, day, t, iv, mode, tp, sl, horizon, disaster, slip, qty,
            stt, exch, sebi, stamp, gst, brk, eod_mod, koff):
    """Trade from signal at close of bar i. side +1 long(CE) / -1 short(PE).
    mode 0 = SPOT exits (tp/sl as fraction of spot), 1 = PREMIUM exits (tp/sl as fraction of premium).
    Returns (pnl_inr, exit_bar, reason, entry_fill, exit_fill). reason 1 tp, 2 sl, 3 time, 4 eod, 5 disaster, -1 invalid."""
    n = len(o)
    e = i + 1
    if e >= n or day[e] != day[i] or mod[e] >= eod_mod or np.isnan(iv[i]):
        return 0.0, -1, -1, 0.0, 0.0
    S0 = o[e]
    K = round(S0 / 50.0) * 50.0 - side * koff
    call = side > 0
    sig = iv[i]
    p0 = bs(S0, K, t[e], sig, call)
    if p0 < 1.0:
        return 0.0, -1, -1, 0.0, 0.0
    entry = p0 * (1.0 + slip)
    up_lvl = S0 * (1.0 + tp) if side > 0 else S0 * (1.0 - tp)
    dn_lvl = S0 * (1.0 - sl) if side > 0 else S0 * (1.0 + sl)
    ptp = p0 * (1.0 + tp)
    psl = p0 * (1.0 - sl)
    pdis = p0 * (1.0 - disaster)
    exit_px = -1.0
    reason = 0
    j = e
    last = e + horizon - 1
    while True:
        if j >= n or day[j] != day[e]:
            j -= 1
            exit_px = bs(c[j], K, t[j] - 5.0 / TRADING_MIN_YEAR, sig, call)
            reason = 4
            break
        if mod[j] >= eod_mod:
            exit_px = bs(o[j], K, t[j], sig, call)
            reason = 4
            break
        tend = max(t[j] - 5.0 / TRADING_MIN_YEAR, 1e-9)
        if side > 0:
            adv_s, fav_s = l[j], h[j]
        else:
            adv_s, fav_s = h[j], l[j]
        if mode == 0:
            # gap through stop at open
            if (side > 0 and o[j] <= dn_lvl) or (side < 0 and o[j] >= dn_lvl):
                exit_px = bs(o[j], K, t[j], sig, call); reason = 2; break
            if (side > 0 and adv_s <= dn_lvl) or (side < 0 and adv_s >= dn_lvl):
                exit_px = bs(dn_lvl, K, tend, sig, call); reason = 2; break
            padv = bs(adv_s, K, tend, sig, call)
            if padv <= pdis:
                exit_px = pdis; reason = 5; break
            if (side > 0 and o[j] >= up_lvl) or (side < 0 and o[j] <= up_lvl):
                exit_px = bs(o[j], K, t[j], sig, call); reason = 1; break
            if (side > 0 and fav_s >= up_lvl) or (side < 0 and fav_s <= up_lvl):
                exit_px = bs(up_lvl, K, tend, sig, call); reason = 1; break
        else:
            popen = bs(o[j], K, t[j], sig, call)
            if popen <= psl:
                exit_px = popen; reason = 2; break
            padv = bs(adv_s, K, tend, sig, call)
            if padv <= psl:
                exit_px = psl; reason = 2; break
            if popen >= ptp:
                exit_px = popen; reason = 1; break
            pfav = bs(fav_s, K, tend, sig, call)
            if pfav >= ptp:
                exit_px = ptp; reason = 1; break
        if j >= last:
            exit_px = bs(c[j], K, tend, sig, call); reason = 3; break
        j += 1
    xfill = max(exit_px * (1.0 - slip), 0.05)
    pnl = (xfill - entry) * qty - costs(entry * qty, xfill * qty, stt, exch, sebi, stamp, gst, brk)
    return pnl, j, reason, entry, xfill


@njit(cache=True)
def sim_all(side, o, h, l, c, mod, day, t, iv, mode, tp, sl, horizon, disaster, slip, qty,
            stt, exch, sebi, stamp, gst, brk, eod_mod, koff):
    n = len(o)
    pnl = np.full(n, np.nan)
    xb = np.full(n, -1, np.int64)
    rs = np.full(n, -1, np.int64)
    ent = np.full(n, np.nan)
    for i in range(n):
        p, x, r, en, _ = sim_one(i, side, o, h, l, c, mod, day, t, iv, mode, tp, sl, horizon, disaster, slip, qty,
                                 stt, exch, sebi, stamp, gst, brk, eod_mod, koff)
        if r >= 0:
            pnl[i] = p; xb[i] = x; rs[i] = r; ent[i] = en
    return pnl, xb, rs, ent


def outcomes(P, side, mode=0, tp=0.003, sl=0.002, horizon=12, disaster=0.35, slip=0.005, qty=QTY, eod_mod=915, koff=0.0):
    R = OPTION_RATES
    pnl, xb, rs, ent = sim_all(side, P["o"], P["h"], P["l"], P["c"], P["mod"], P["day"], P["t"], P["iv"],
                               mode, tp, sl, horizon, disaster, slip, qty,
                               R.stt_sell_pct, R.exchange_pct, R.sebi_per_crore, R.stamp_buy_pct, R.gst_pct, BROKERAGE,
                               eod_mod, float(koff))
    return pd.DataFrame({"pnl": pnl, "xb": xb, "reason": rs, "entry": ent}, index=P["index"])


def run_book(P, sig_long, sig_short, out_long, out_short, entry_from=565, entry_to=885,
             max_trades=4, max_consec=2, cooldown_bars=2, score_long=None, score_short=None, ema9_dist=None):
    """Sequential one-position book with the live risk rules. sig_* boolean arrays aligned to bars
    (signal at bar close). entry_from/to: allowed signal-bar CLOSE minute-of-day window (09:25..14:45).
    Conflicting long+short signal on one bar -> no trade (M11), unless scores given (then higher score wins)."""
    mod = P["mod"]; day = P["day"]; n = len(mod)
    close_mod = mod + 5
    trades = []
    i = 0
    cur_day = -1; nt = 0; consec = 0; cool_until = -1; blockL = blockS = False
    pl, xl = out_long["pnl"].to_numpy(), out_long["xb"].to_numpy()
    ps, xs = out_short["pnl"].to_numpy(), out_short["xb"].to_numpy()
    rl, rsn = out_long["reason"].to_numpy(), out_short["reason"].to_numpy()
    while i < n:
        if day[i] != cur_day:
            cur_day = day[i]; nt = 0; consec = 0; cool_until = -1; blockL = blockS = False
        if close_mod[i] < entry_from or close_mod[i] > entry_to or nt >= max_trades or consec >= max_consec or i < cool_until:
            i += 1; continue
        L = bool(sig_long[i]); S = bool(sig_short[i])
        if L and S:
            if score_long is None:
                i += 1; continue
            L = score_long[i] >= score_short[i]; S = not L
        if ema9_dist is not None:  # F4: no same-direction re-entry after a loss until price re-crosses EMA9
            if L and blockL:
                if ema9_dist[i] < 0: blockL = False
                L = False
            if S and blockS:
                if ema9_dist[i] > 0: blockS = False
                S = False
        if not (L or S):
            i += 1; continue
        pnl, xb, rr = (pl[i], xl[i], rl[i]) if L else (ps[i], xs[i], rsn[i])
        if xb < 0 or np.isnan(pnl):
            i += 1; continue
        trades.append((P["index"][i], "LONG" if L else "SHORT", pnl, rr, xb - i))
        nt += 1
        if pnl < 0:
            consec += 1; cool_until = xb + 1 + cooldown_bars
            if L: blockL = True
            else: blockS = True
        else:
            consec = 0
        i = xb + 1
    return pd.DataFrame(trades, columns=["signal_time", "side", "pnl", "reason", "bars_held"])


def metrics(tr: pd.DataFrame, label="") -> dict:
    n = len(tr)
    if n == 0:
        return dict(label=label, trades=0)
    p = tr.pnl.to_numpy()
    w = p[p > 0]; ls = p[p <= 0]
    eq = np.cumsum(p)
    dd = float((np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq).max())
    streak = mx = 0
    for x in p:
        streak = streak + 1 if x <= 0 else 0
        mx = max(mx, streak)
    se = p.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    return dict(label=label, trades=n, win_pct=round(100 * len(w) / n, 1),
                pf=round(w.sum() / -ls.sum(), 2) if ls.sum() < 0 else float("inf"),
                avg_win=round(w.mean(), 0) if len(w) else 0.0, avg_loss=round(ls.mean(), 0) if len(ls) else 0.0,
                exp=round(p.mean(), 1), exp_t=round(p.mean() / se, 2) if se and se > 0 else float("nan"),
                total=round(p.sum(), 0), max_dd=round(dd, 0), max_lstreak=mx)
