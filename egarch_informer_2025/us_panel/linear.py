"""Classical comparisons fitted to the exact same 30 complete test blocks."""
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
root=Path(__file__).resolve().parents[2]
out=root/'data'/'panel_runs'
target='target_fwd_vol_5'
features=['vol_5','vol_20','vol_60','ret_5','ret_20','rsi_14']+[f'ret_lag_{i}' for i in range(1,11)]
states=['market_vol_20','idio_vol_20']
d=pd.read_parquet(root/'data/rg_resmoe/data/processed/panel_systemic.parquet',columns=['Date','ticker',target]+features+states)
dates=np.sort(d.Date.unique())
cuts=dates[504::63]
assert len(cuts)==31
for j,(cut,end) in enumerate(zip(cuts,cuts[1:])):
    start=dates[j*63]
    train=d[(d.Date>=start)&(d.Date<cut)]
    test=d[(d.Date>=cut)&(d.Date<end)]
    p=test[['Date','ticker',target]].copy()
    p['Persistence']=test.vol_20
    for name,cols in [('HAR',features[:3]),('Ridge',features),('Ridge_state',features+states)]:
        x=train[cols].to_numpy()
        z=test[cols].to_numpy()
        if name!='HAR':
            scaler=StandardScaler().fit(x)
            x,z=scaler.transform(x),scaler.transform(z)
        vals=Ridge(alpha=1.).fit(x,train[target].values).predict(z)
        p[name]=vals.clip(min=0) if name=='HAR' else vals
    p['after_boundary']=p.Date>=dates[j*63+504+5]
    p.to_parquet(out/f'linear_{j:02}.parquet',index=False)
    print('baseline',j,len(p),flush=True)
