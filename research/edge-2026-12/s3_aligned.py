import numpy as np, pandas as pd, time, pickle, itertools
from sim import *; from wf import *
b = load_bars(); P = prepare(b); f = pd.read_pickle('feat.pkl'); cols, ctx = pickle.load(open('cols.pkl','rb'))
dev = np.isin(b.index.year, DEV_YEARS)
mod = P['mod']+5; win = (mod>=565)&(mod<=885)
configs = []
for tp, sl, H in itertools.product([0.003,0.005,0.008],[0.002,0.003],[6,12,24]): configs.append(('SPOT',0,tp,sl,H))
for H in [6,12,24,60]: configs.append(('TIME',0,1.0,1.0,H))
for tp, sl in [(0.25,0.15),(0.40,0.20),(0.60,0.30)]:
    for H in [12,24]: configs.append(('PREM',1,tp,sl,H))
rows=[]; store={}
for nm, mode, tp, sl, H in configs:
    t0=time.time()
    oL = outcomes(P,1,mode=mode,tp=tp,sl=sl,horizon=H); oS = outcomes(P,-1,mode=mode,tp=tp,sl=sl,horizon=H)
    uncond = np.nanmean(np.r_[oL.pnl[win&dev], oS.pnl[win&dev]])
    preds={}
    for side,o in [('L',oL),('S',oS)]:
        y = (o.pnl/(o.entry*QTY)).where(pd.Series(win,index=o.index))
        preds[side] = wf_regressor(f[cols+ctx], y)
    store[(nm,tp,sl,H)] = (preds, oL, oS)
    for m in [0.0, 0.02, 0.05]:
        sL = (preds['L']>m).to_numpy()&dev; sS=(preds['S']>m).to_numpy()&dev
        tr = run_book(P, sL, sS, oL, oS, score_long=preds['L'].to_numpy(), score_short=preds['S'].to_numpy())
        r = metrics(tr, f'{nm} tp={tp} sl={sl} H={H} m={m}'); r['uncond']=round(uncond,0)
        if len(tr): r['yrs_pos'] = int((tr.groupby(tr.signal_time.dt.year).pnl.sum()>0).sum())
        rows.append(r)
    print(rows[-3]['label'], 'secs', round(time.time()-t0), 'uncond', round(uncond), flush=True)
pickle.dump(store, open('aligned_store.pkl','wb'))
R = pd.DataFrame(rows); pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
R.to_csv('s3_results.csv', index=False)
print(R[['label','uncond','trades','win_pct','pf','avg_win','avg_loss','exp','exp_t','max_dd','max_lstreak','yrs_pos']].to_string())
