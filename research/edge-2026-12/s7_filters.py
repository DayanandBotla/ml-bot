import numpy as np, pandas as pd, pickle
from sim import *; from wf import *; from filters import filter_masks
b = load_bars(); P = prepare(b); f = pd.read_pickle('feat.pkl')
res = pickle.load(open('base_probs.pkl','rb'))
dev = np.isin(b.index.year, DEV_YEARS)
oL = outcomes(P,1); oS = outcomes(P,-1)
M = filter_masks(b, f, P); e9 = f.dist_ema9_atr.to_numpy()
pd.set_option('display.width',250)
for thr in [0.35, 0.46]:
    sL0 = (res['LONG'][0]>=thr).to_numpy()&dev; sS0=(res['SHORT'][0]>=thr).to_numpy()&dev
    rows=[metrics(run_book(P,sL0,sS0,oL,oS),'baseline')]
    for k,(aL,aS) in M.items(): rows.append(metrics(run_book(P,sL0&aL,sS0&aS,oL,oS),k))
    rows.append(metrics(run_book(P,sL0,sS0,oL,oS,cooldown_bars=3,ema9_dist=e9),'F4_cooldown_reentry'))
    aL=np.logical_and.reduce([m[0] for m in M.values()]); aS=np.logical_and.reduce([m[1] for m in M.values()])
    rows.append(metrics(run_book(P,sL0&aL,sS0&aS,oL,oS,cooldown_bars=3,ema9_dist=e9),'ALL F1-F5,F7,F8'))
    print(f'--- thr {thr} (dev 2019-2024, SPOT 0.30/0.20/12 exits)'); print(pd.DataFrame(rows).drop(columns=['total']).to_string())
