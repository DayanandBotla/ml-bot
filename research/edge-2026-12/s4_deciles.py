import numpy as np, pandas as pd, pickle
from sim import *; from wf import *
b = load_bars(); P = prepare(b)
store = pickle.load(open('aligned_store.pkl','rb'))
dev = np.isin(b.index.year, DEV_YEARS); mod=P['mod']+5; win=(mod>=565)&(mod<=885)
for key in [('SPOT',0.003,0.002,12), ('SPOT',0.008,0.002,12), ('SPOT',0.008,0.003,6), ('TIME',1.0,1.0,6), ('PREM',0.6,0.3,12)]:
    preds,oL,oS = store[key]
    rows=[]
    for s,o in [('L',oL),('S',oS)]:
        d = pd.DataFrame({'pred':preds[s],'pnl':o.pnl,'yr':b.index.year})[dev&win].dropna()
        rows.append(d)
    d = pd.concat(rows)
    d['dec'] = d.groupby('yr').pred.transform(lambda x: pd.qcut(x.rank(method='first'),10,labels=False))
    t = d.groupby('dec').pnl.mean().round(0)
    top = d[d.dec>=9].groupby('yr').pnl.mean().round(0)
    top1 = d[d.pred>=d.groupby('yr').pred.transform(lambda x: x.quantile(0.99))].groupby('yr').pnl.mean().round(0)
    print(key, 'decile mean pnl:', t.to_dict()); print('   top10% by yr', top.to_dict()); print('   top1% by yr', top1.to_dict())
    print('   spearman pred vs pnl', round(d[['pred','pnl']].corr('spearman').iloc[0,1],3))
