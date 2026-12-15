import numpy as np, pandas as pd, pickle
from sim import *; from wf import *
b = load_bars(); P = prepare(b)
preds,oL,oS = pickle.load(open('aligned_store.pkl','rb'))[('TIME',1.0,1.0,6)]
dev = np.isin(b.index.year, DEV_YEARS)
d = pd.DataFrame({'L':oL.pnl,'S':oS.pnl,'yr':b.index.year,'t':(P['mod']+5)})[dev]
g = d.groupby('t')[['L','S']].mean().round(0)
pos = d.groupby(['t','yr'])[['L','S']].mean().gt(0).groupby('t').sum()
print(pd.concat([g,pos.add_suffix('_yrs_pos')],axis=1).loc[560:890].to_string())
