from pathlib import Path
import pandas as pd,numpy as np
from arch import arch_model
root=Path(__file__).resolve().parents[2]
out=root/'data/panel_runs'
d=pd.read_parquet(out/'keys.parquet')
cut=np.sort(d.Date.unique())[428]
params={}
raw={}
for ticker,g in d.groupby('ticker'):
    r=pd.read_csv(root/'data/rg_resmoe/data/raw'/f'{ticker}.csv',parse_dates=['Date'],index_col='Date').sort_index()
    r=100*np.log(r['Adj Close'].where(r.Volume!=0)).diff()
    raw[ticker]=r
    fit=r.loc[r.index<cut].dropna()
    if len(fit)<180:continue
    try:
        m=arch_model(fit,mean='Zero',vol='EGARCH',p=1,o=1,q=1,rescale=False).fit(disp='off',show_warning=False)
        w,a,gamma,b=m.params.values
        if m.convergence_flag==0 and 0<=b<.999 and a>=0 and abs(w/(1-b))<6:
            params[ticker]=m.params.values
    except (ValueError,ArithmeticError):pass
fallback=np.median(list(params.values()),axis=0)
print(len(params),cut,fallback,flush=True)
x=np.empty((len(d),22),np.float32)
pred=np.empty(len(d))
for ticker,g in d.groupby('ticker'):
    r=raw[ticker]
    w,a,gamma,b=params.get(ticker,fallback)
    idx=r.index.get_indexer(g.Date)
    h=w/(1-b)
    v=[]
    for z in r.values:
        if np.isfinite(z):
            u=z*np.exp(-.5*h)
            h=min(6.,max(-5.,w+b*h+a*(abs(u)-np.sqrt(2/np.pi))+gamma*u))
        v.append(h)
    v=np.array(v)
    x[g.index]=np.exp(v[idx[:,None]+np.arange(-21,1)])
    # plug-in mean log variance path, not an exact multistep conditional expectation
    path=v[idx]
    total=np.exp(path)
    for k in range(4):
        path=w+b*path
        total=total+np.exp(path)
    pred[g.index]=np.sqrt(total/5*252)/100
assert np.isfinite(x).all() and np.isfinite(pred).all()
pd.DataFrame.from_dict(params,orient='index',columns=['omega','alpha','gamma','beta']).to_csv(out/'eg_params.csv')
np.save(out/'eg5.npy',pred)
np.save(out/'eg1.npy',x)
