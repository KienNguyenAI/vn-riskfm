"""Reconstruct 22-session realized return inputs from the official stock files."""
from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parents[2]
repo=root/'data'/'rg_resmoe'
out=root/'data'/'panel_runs'
out.mkdir(exist_ok=True)
target='target_fwd_vol_5'
cols=['Date','ticker','log_ret',target,'vol_20']
d=pd.read_parquet(repo/'data/processed/panel_systemic.parquet',columns=cols)
assert not d.duplicated(['Date','ticker']).any()
vix=pd.read_csv(root/'data/raw/vix.csv',parse_dates=['date'],index_col='date').adj_close.dropna()
dates=np.sort(d.Date.unique())
assert vix.index.is_unique and vix.index.is_monotonic_increasing
vix=vix.reindex(pd.DatetimeIndex(dates).union(vix.index)).ffill()
print('windows',len(dates[504::63])-1,'first',dates[504],'last',dates[504::63][-1],flush=True)
x=np.empty((len(d),22,3),dtype=np.float32)
ends=np.empty(len(d),dtype='datetime64[ns]')
for k,(ticker,g) in enumerate(d.groupby('ticker',sort=False)):
    raw=pd.read_csv(repo/'data/raw'/f'{ticker}.csv',usecols=['Date','Adj Close','Volume'],index_col='Date',parse_dates=True).sort_index()
    r=np.log(raw['Adj Close'].where(raw.Volume!=0)).diff()
    idx=raw.index.get_indexer(g.Date)
    assert idx.min()>=22 and idx.max()+5<len(raw)
    seq=idx[:,None]+np.arange(-21,1)
    ret=r.values[seq]
    vs=vix.reindex(raw.index,method='ffill').values[seq]
    np.testing.assert_allclose(ret[:,-1],g.log_ret,atol=1e-12)
    np.testing.assert_allclose(r.values[idx[:,None]+np.arange(1,6)].std(1,ddof=1)*np.sqrt(252),g[target],atol=2e-6)
    x[g.index]=np.stack([ret,abs(ret),vs],2)
    ends[g.index]=raw.index.values[idx+5]
    if k%250==0:print(k,ticker,flush=True)
assert np.isfinite(x).all()
d['label_end']=ends
assert (d.label_end>d.Date).all()
d.to_parquet(out/'keys.parquet',index=False)
np.save(out/'x.npy',x)
print('verified',x.shape,flush=True)
