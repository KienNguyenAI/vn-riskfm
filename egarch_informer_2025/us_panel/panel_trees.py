"""Tree benchmark and lagged stacking features for panel Gate3/Gate4."""
from pathlib import Path
import numpy as np,pandas as pd,time
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
out=Path(__file__).resolve().parents[2]/'data/panel_runs'
cache=out/'screen'
Y='target_fwd_vol_5'
d=pd.read_parquet(out/'keys.parquet')
dates=np.sort(d.Date.unique())
x=np.load(out/'x.npy',mmap_mode='r')
iv=pd.Series((x[:,-1,2]/100.)**2)
# Current and trailing observed variance proxies for stock-specific VIX scaling.
q=d.log_ret**2*252
def smooth(s,n):
    return s.groupby(d.ticker).transform(lambda v:v.rolling(n,min_periods=1).mean())
d['Implied']=np.sqrt(iv*smooth(q,252)/smooth(iv,252)).clip(lower=.0001)
d['stress']=np.log(iv/smooth(iv,126))
d['EWMA']=np.sqrt(q.groupby(d.ticker).transform(lambda v:v.ewm(alpha=.06,adjust=False).mean())).clip(lower=.0001)
def features(i):
    r=x[i,:,0]
    a=[r[:,-1],x[i,-1,2],x[i,-1,2]-x[i,-2,2],abs(r[:,-1])]
    for k in [2,5,10,22]:
        z=r[:,-k:]
        a.extend([z.sum(1),z.std(1),(np.minimum(z,0)**2).mean(1),abs(z).max(1)])
    return np.stack(a,axis=1)
for j in range(30):
    t=time.time()
    p=cache/f'trees_{j:02}.parquet'
    if p.exists():continue
    a,b,c,e=dates[63*j+np.array([0,428,504,567])]
    ids=np.flatnonzero(d.Date.between(a,b,inclusive='left'))
    tr=np.random.default_rng(29).choice(ids,32768,replace=False)
    te=np.flatnonzero(d.Date.between(c,e,inclusive='left'))
    z=d.iloc[te][['Date','ticker',Y,'label_end','Implied','stress','EWMA']].copy()
    r=x[te,:,0]
    avg=(r*r).mean(1)+1e-10
    z['fast']=np.log(((r[:,-5:]**2).mean(1)+1e-10)/avg)
    z['down']=np.arcsinh(np.maximum(-r[:,-1],0)/np.sqrt(avg))
    xt,xv=features(tr),features(te)
    y=d[Y].values[tr]
    kw=dict(n_estimators=32,min_samples_leaf=32,max_features=.7,random_state=29,n_jobs=3)
    with threadpool_limits(limits=1):
        for k,m in [('ExtraTrees',ExtraTreesRegressor(**kw)),('RF',RandomForestRegressor(**kw)),
                    ('HistGB',HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,learning_rate=.04,
                      min_samples_leaf=40,l2_regularization=10,early_stopping=False,random_state=29))]:
            z[k]=np.maximum(1e-5,m.fit(xt,y).predict(xv))
    z.to_parquet(p.with_suffix('.tmp'),index=False)
    p.with_suffix('.tmp').replace(p)
    print(j,round(time.time()-t,2),flush=True)
