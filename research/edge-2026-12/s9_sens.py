import numpy as np, pandas as pd, pickle
from sim import *; from wf import *
b = load_bars(); f = pd.read_pickle('feat.pkl')
store = pickle.load(open('aligned_store.pkl','rb'))
dev = np.isin(b.index.year, DEV_YEARS)
P0 = prepare(b); mod=P0['mod']+5; win=(mod>=565)&(mod<=885)
def causal_q(pred, q, bars=60*75):
    return pred.where(pd.Series(win,index=pred.index)).shift(1).rolling(bars, min_periods=20*75).quantile(q)
cands = {'C1 TIME H6': (('TIME',1.0,1.0,6), dict(mode=0,tp=1.0,sl=1.0,horizon=6)),
         'C2 SPOT .8/.3 H6': (('SPOT',0.008,0.003,6), dict(mode=0,tp=0.008,sl=0.003,horizon=6))}
for nm,(key,kw) in cands.items():
    preds,_,_ = store[key]
    for q in [0.99,0.995]:
        sL=((preds['L']>=causal_q(preds['L'],q))&(preds['L']>-0.05)).to_numpy()&dev; sS=((preds['S']>=causal_q(preds['S'],q))&(preds['S']>-0.05)).to_numpy()&dev
        for lab, ivm, slip, koff in [('base',1.15,0.005,0),('IVx1.0',1.0,0.005,0),('IVx1.3',1.3,0.005,0),('slip0.3%',1.15,0.003,0),('slip0.8%',1.15,0.008,0),('ITM 100pt',1.15,0.005,100)]:
            P = prepare(b, iv_mult=ivm)
            oL=outcomes(P,1,slip=slip,koff=koff,**kw); oS=outcomes(P,-1,slip=slip,koff=koff,**kw)
            tr=run_book(P,sL,sS,oL,oS,score_long=preds['L'].to_numpy(),score_short=preds['S'].to_numpy())
            r=metrics(tr,f'{nm} q={q} {lab}'); print({k:r[k] for k in ['label','trades','win_pct','pf','exp','exp_t','max_dd']})
