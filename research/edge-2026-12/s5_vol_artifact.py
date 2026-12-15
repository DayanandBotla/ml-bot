import numpy as np, pandas as pd, pickle
from sim import *; from wf import *
b = load_bars(); P = prepare(b)
store = pickle.load(open('aligned_store.pkl','rb'))
dev = np.isin(b.index.year, DEV_YEARS); mod=P['mod']+5; win=(mod>=565)&(mod<=885)
for key in [('TIME',1.0,1.0,6), ('SPOT',0.008,0.003,6)]:
    preds,oL,oS = store[key]
    for s,o,other in [('L',oL,oS),('S',oS,oL)]:
        d = pd.DataFrame({'pred':preds[s],'pnl':o.pnl,'opp':other.pnl,'yr':b.index.year,'mod':P['mod']})[dev&win].dropna()
        q = d.groupby('yr').pred.transform(lambda x: x.quantile(0.99))
        t = d[d.pred>=q]
        print(key, s, 'top1% n', len(t), 'chosen side', round(t.pnl.mean()), 'OPPOSITE side', round(t.opp.mean()), 'straddle', round((t.pnl+t.opp).mean()),
              '| minute-of-day top:', t['mod'].value_counts().head(4).to_dict())
