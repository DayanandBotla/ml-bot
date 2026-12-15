import numpy as np, pandas as pd, time
from sim import *
b = load_bars(); P = prepare(b)
t0=time.time(); oL = outcomes(P, 1); oS = outcomes(P, -1); print('sim secs', round(time.time()-t0,1))
yr = b.index.year
print('median entry premium by year:', oL.entry.groupby(yr).median().round(0).to_dict())
print('median IV by year:', pd.Series(P['iv'],index=b.index).groupby(yr).median().round(3).to_dict())
mod = P['mod']+5; win = (mod>=565)&(mod<=885)
for nm,o in [('LONG',oL),('SHORT',oS)]:
    x = o[win & o.pnl.notna()]
    print(nm, 'all-bar mean pnl', round(x.pnl.mean(),1), 'win%', round((x.pnl>0).mean()*100,1),
          'reasons', x.reason.value_counts(normalize=True).round(3).to_dict())
    print('  by year mean pnl', x.pnl.groupby(x.index.year).mean().round(0).to_dict())
# zero-cost, zero-slip: isolates theta + label geometry
oL0 = outcomes(P,1,slip=0.0); 
x=oL0[win&oL0.pnl.notna()]; print('LONG no-slip mean', round(x.pnl.mean(),1))
