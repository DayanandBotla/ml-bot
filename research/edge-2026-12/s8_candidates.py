import numpy as np, pandas as pd, pickle
from sim import *; from wf import *; from filters import filter_masks
b = load_bars(); P = prepare(b); f = pd.read_pickle('feat.pkl')
store = pickle.load(open('aligned_store.pkl','rb'))
dev = np.isin(b.index.year, DEV_YEARS); mod=P['mod']+5; win=(mod>=565)&(mod<=885)
M = filter_masks(b,f,P); f5 = M['F5_chop'][0]
def causal_q(pred, q, bars=60*75):
    s = pred.where(pd.Series(win,index=pred.index))
    return s.shift(1).rolling(bars, min_periods=20*75).quantile(q)
rows=[]; yr_tables={}
for key in [('SPOT',0.003,0.002,12),('SPOT',0.008,0.002,12),('SPOT',0.008,0.003,6),('TIME',1.0,1.0,6)]:
    preds,oL,oS = store[key]
    for q in [0.98,0.99,0.995]:
        thL, thS = causal_q(preds['L'],q), causal_q(preds['S'],q)
        sL=((preds['L']>=thL)&(preds['L']>-0.05)).to_numpy()&dev; sS=((preds['S']>=thS)&(preds['S']>-0.05)).to_numpy()&dev
        for useF5 in [False, True]:
            a = f5 if useF5 else np.ones_like(f5)
            tr = run_book(P,sL&a,sS&a,oL,oS,score_long=preds['L'].to_numpy(),score_short=preds['S'].to_numpy())
            r = metrics(tr, f'{key} q={q} F5={useF5}')
            y = tr.groupby(tr.signal_time.dt.year).pnl.mean().round(0)
            r['yrs_pos']=int((y>0).sum()); r['yearly']=y.to_dict(); rows.append(r)
pd.set_option('display.width',300); pd.set_option('display.max_colwidth',200)
R=pd.DataFrame(rows).drop(columns=['total']); print(R.to_string())
