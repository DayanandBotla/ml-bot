import numpy as np, pandas as pd, time, pickle
from sklearn.metrics import roc_auc_score
from sim import *; from wf import *
b = load_bars(); P = prepare(b)
f, cols = base_features(b)
ctx = context_features(b, f, P)
f.to_pickle('feat.pkl'); pickle.dump((cols, ctx), open('cols.pkl','wb'))
oL = outcomes(P, 1); oS = outcomes(P, -1)
t0=time.time()
res = {}
for side, nm in [(1,'LONG'),(-1,'SHORT')]:
    y = create_triple_barrier_labels(b, sl_pct=0.002, target_pct=0.003, cost_pct=0.0002, horizon_bars=12, side=nm)
    p = wf_classifier(f[cols], y)
    res[nm] = (p, y)
    for Y in TEST_YEARS:
        m = (p.index.year==Y) & y.notna() & p.notna()
        if Y in DEV_YEARS: print(nm, Y, 'AUC', round(roc_auc_score(y[m], p[m]),3), 'base', round(y[m].mean(),3), 'p>=.46:', int((p[m]>=0.46).sum()), 'max p', round(p[m].max(),3))
print('train secs', round(time.time()-t0))
pickle.dump(res, open('base_probs.pkl','wb'))
dev = np.isin(b.index.year, DEV_YEARS)
for thr in [0.30, 0.35, 0.40, 0.46]:
    sl = (res['LONG'][0] >= thr).to_numpy() & dev; ss = (res['SHORT'][0] >= thr).to_numpy() & dev
    tr = run_book(P, sl, ss, oL, oS)
    print(metrics(tr, f'baseline thr={thr}'))
    if thr==0.35: print(tr.groupby(tr.signal_time.dt.year).pnl.agg(['count','mean','sum']).round(0))
