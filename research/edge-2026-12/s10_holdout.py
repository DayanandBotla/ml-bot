import numpy as np, pandas as pd, pickle
from sim import *; from wf import *; from filters import filter_masks
b = load_bars(); P = prepare(b); f = pd.read_pickle('feat.pkl')
store = pickle.load(open('aligned_store.pkl','rb')); base = pickle.load(open('base_probs.pkl','rb'))
mod=P['mod']+5; win=(mod>=565)&(mod<=885)
hold = np.isin(b.index.year, HOLD_YEARS)
def causal_q(pred, q, bars=60*75):
    return pred.where(pd.Series(win,index=pred.index)).shift(1).rolling(bars, min_periods=20*75).quantile(q)
rows=[]
oL=outcomes(P,1); oS=outcomes(P,-1)
for thr in [0.35,0.46]:
    tr=run_book(P,(base['LONG'][0]>=thr).to_numpy()&hold,(base['SHORT'][0]>=thr).to_numpy()&hold,oL,oS)
    r=metrics(tr,f'baseline thr={thr}'); r['yearly']=tr.groupby(tr.signal_time.dt.year).pnl.agg(['count','mean']).round(0).to_dict('index'); rows.append(r)
for nm,key,kw in [('C1 TIME H6 q=0.995',('TIME',1.0,1.0,6),dict(tp=1.0,sl=1.0,horizon=6)),('C2 SPOT .8/.3 H6 q=0.995',('SPOT',0.008,0.003,6),dict(tp=0.008,sl=0.003,horizon=6))]:
    preds,_,_=store[key]; a=outcomes(P,1,**kw); s=outcomes(P,-1,**kw)
    sL=((preds['L']>=causal_q(preds['L'],0.995))&(preds['L']>-0.05)).to_numpy()&hold; sS=((preds['S']>=causal_q(preds['S'],0.995))&(preds['S']>-0.05)).to_numpy()&hold
    tr=run_book(P,sL,sS,a,s,score_long=preds['L'].to_numpy(),score_short=preds['S'].to_numpy())
    r=metrics(tr,nm); r['yearly']=tr.groupby(tr.signal_time.dt.year).pnl.agg(['count','mean']).round(0).to_dict('index'); rows.append(r)
    tr.to_csv(f'holdout_trades_{nm.split()[0]}.csv',index=False)
pd.set_option('display.width',300); pd.set_option('display.max_colwidth',200)
print('HOLDOUT 2025-01-01 .. 2026-12-15'); print(pd.DataFrame(rows).to_string())
