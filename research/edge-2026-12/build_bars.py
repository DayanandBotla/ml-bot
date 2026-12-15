import glob, pandas as pd, numpy as np
files = sorted(glob.glob('/home/user/ext/nifty50-historical-data/1min/*/*.csv'))
df = pd.concat([pd.read_csv(f, usecols=['Timestamp','Open','High','Low','Close']) for f in files])
df['dt'] = pd.to_datetime(df['Timestamp']); df = df.drop(columns='Timestamp').drop_duplicates('dt').set_index('dt').sort_index()
df.columns = ['open','high','low','close']
t = df.index.time
df = df[(df.index.hour*60+df.index.minute >= 555) & (df.index.hour*60+df.index.minute <= 929)]
print('1m rows', len(df), df.index.min(), df.index.max())
bad = (df.high < df[['open','close']].max(axis=1)) | (df.low > df[['open','close']].min(axis=1))
print('bad OHLC rows', bad.sum())
r = df.close.pct_change().abs(); print('1m |ret|>1%:', (r>0.01).sum())
b = df.resample('5min', label='left', closed='left').agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
cnt = df.close.resample('5min', label='left', closed='left').count(); b['n1m'] = cnt.reindex(b.index)
b['volume'] = 0.0
days = b.groupby(b.index.date).size()
print('days', len(days), 'bars/day median', days.median(), 'days<70 bars', (days<70).sum())
print('incomplete 5m bars (<5 1m):', (b.n1m<5).sum())
b.to_pickle('nifty_5m.pkl'); print(b.tail(3))
d = b.close.groupby(b.index.date).last(); print('yearly close', d.groupby(pd.to_datetime(d.index).year).last().to_dict())
