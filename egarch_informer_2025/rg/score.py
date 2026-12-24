"""Audit date alignment and recompute unscaled errors and paired HAC tests."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import norm
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
f=pd.read_csv(ROOT.parent/'benchmark/results/sp500/inputs.csv',index_col='date',parse_dates=True)
r=np.log(f.close).diff()
scores=[];tests=[]
for task in ('h1','h5','rv5'):
    day=pd.read_csv(OUT/(task+'_daily.csv'),index_col='date',parse_dates=['date','origin'])
    raw=pd.read_csv(OUT/(task+'_seeds.csv'),index_col='date',parse_dates=True)
    log=pd.read_csv(OUT/(task+'_log.csv'))
    assert (log.train_last<=log.val_origin).all() and (log.val_last<=log.test_origin).all()
    assert len(log)==(36 if task=='rv5' else 3)
    assert day.index.equals(f.loc['2024':].index) and len(day)==745
    h=1 if task=='h1' else 5
    assert (f.index.get_indexer(day.index)-f.index.get_indexer(day.origin)==h).all()
    y=r.rolling(5).std()*252**.5 if task=='rv5' else (100*r)**2
    np.testing.assert_allclose(y.loc[day.index],day.actual,atol=1e-10)
    for j in (11,29,47):assert raw[raw.seed==j].index.equals(day.index)
    # Restore torch float32 outputs before averaging, matching the original arithmetic.
    for col in raw.columns.difference(['seed','MoE']):
        raw[col]=raw[col].astype('float32')
    avg=raw.drop(columns='seed').groupby(level=0).mean()
    np.testing.assert_allclose(avg.clip(lower=0),day[avg.columns],atol=1e-9)
    for period,g in [('2024',day.loc['2024']),('2025-26',day.loc['2025':]),('all',day)]:
        err=g.drop(columns=['origin','actual']).sub(g.actual,axis=0)
        loss=err**2
        fields=dict(task=task,period=period,n=len(g),first=g.index[0],last=g.index[-1])
        for name in err:
            mse=loss[name].mean()
            scores.append(dict(**fields,model=name,MSE=mse,RMSE=np.sqrt(mse),MAE=err[name].abs().mean()))
            if name=='RG':continue
            delta=(loss.RG-loss[name]).values
            u=delta-delta.mean()
            se=np.sqrt(u@u+2*sum((1-k/11)*(u[k:]@u[:-k]) for k in range(1,11)))/len(u)
            tests.append(dict(**fields,ref=name,rg_gain_pct=100*(1-np.sqrt(loss.RG.mean()/mse)),
                mse_delta=delta.mean(),p=2*norm.sf(abs(delta.mean())/se) if se else np.nan))
s=pd.DataFrame(scores)
t=pd.DataFrame(tests)
s.to_csv(OUT/'scores.csv',index=False)
t.to_csv(OUT/'paired.csv',index=False)
print(s.pivot(index=['task','period'],columns='model',values='RMSE').round(6).to_string())
print(t[t.ref.isin(['MoE','Base','EGARCH','vol20']) & (t.period=='all')][['task','ref','rg_gain_pct','p']].round(5).to_string(index=False))
