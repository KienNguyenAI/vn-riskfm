"""Check every date, seed and split. Score pooled daily errors, not averages of RMSEs."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'vn30'
f=pd.read_csv(ROOT.parent/'benchmark/results/vn30/inputs.csv',index_col='date',parse_dates=True)
assert (pd.to_datetime(f.vix_date)<f.index).all()
r=np.log(f.close).diff()
s=[];tests=[];calendar=[]

def read(folder,stem):
    d=pd.read_csv(folder/(stem+'.csv'),index_col='date',parse_dates=['date','origin'])
    tag=stem.replace('_daily','')
    raw=pd.read_csv(folder/(tag+'_seeds.csv'),index_col='date',parse_dates=True)
    log=pd.read_csv(folder/(tag+'_log.csv'))
    assert d.index.is_monotonic_increasing and d.index.is_unique
    assert (log.train_last<=log.val_origin).all() and (log.val_last<=log.test_origin).all()
    assert set(log.seed)=={11,29,47} and len(log)==3*log.test_first.nunique()
    for seed in (11,29,47):
        assert raw[raw.seed==seed].index.equals(d.index)
        windows=log[log.seed==seed]
        targets=pd.DatetimeIndex(np.concatenate([d.loc[z.test_first:z.test_last].index.values for z in windows.itertuples()]))
        assert targets.equals(d.index)
        for z in windows.itertuples():
            assert d.loc[z.test_first,'origin']==pd.Timestamp(z.test_origin)
    avg=raw.drop(columns='seed').groupby(level=0).mean()
    np.testing.assert_allclose(avg.clip(lower=0),d[avg.columns],rtol=4e-7,atol=1e-8)
    return d,log[log.seed==11].drop(columns=['training','seed'])

for task in ['rv5','rolling','h1','h5']:
    folder=OUT/task
    rv=task in ['rolling','rv5']
    h=1 if task=='h1' else 5
    start=2018 if task=='rolling' else 2017
    blocks=[]
    for stem in (['rv5_daily'] if task=='rolling' else [str(y) for y in range(start,2027)]):
        d,log=read(folder,stem)
        calendar.append(log.assign(task=task))
        blocks.append(d)
    d=pd.concat(blocks)
    assert d.index.equals(f.loc[str(start):].index)
    assert (f.index.get_indexer(d.index)-f.index.get_indexer(d.origin)==h).all()
    expected=r.rolling(5).std()*np.sqrt(252) if rv else r.pow(2)*1e4
    np.testing.assert_allclose(d.actual,expected.loc[d.index],atol=1e-9)
    if rv:
        for k in (5,20):np.testing.assert_allclose(d['vol'+str(k)],r.rolling(k).std().loc[d.origin]*np.sqrt(252),atol=1e-8)
    else:np.testing.assert_allclose(d.EGARCH,f['EGARCH'+str(h)].loc[d.origin])
    assert np.isfinite(d.drop(columns='origin')).all().all()
    d.to_csv(OUT/(task+'_daily.csv'),index_label='date')
    # Every contiguous calendar range can be scored from the same walk-forward predictions.
    for y0 in range(start,2027):
        for y1 in range(y0,2027):
            g=d.loc[str(y0):str(y1)]
            err=g.drop(columns=['actual','origin']).sub(g.actual,axis=0)
            losses=err**2
            mse=losses.mean()
            mae=err.abs().mean()
            fields=dict(task=task,start=y0,end=y1,n=len(g),first=g.index[0],last=g.index[-1])
            for name in mse.index:
                s.append(dict(**fields,model=name,MSE=mse[name],RMSE=np.sqrt(mse[name]),MAE=mae[name]))
            delta=(losses.MoE-losses.RG).values
            u=delta-delta.mean()
            se=np.sqrt(u@u+2*sum((1-k/11)*(u[k:]@u[:-k]) for k in range(1,11)))/len(u)
            tests.append(dict(**fields,gain_pct=100*(1-np.sqrt(mse.MoE/mse.RG)),p=2*norm.sf(abs(delta.mean())/se)))
s=pd.DataFrame(s)
t=pd.DataFrame(tests)
s.to_csv(OUT/'scores.csv',index=False)
pd.concat(calendar).to_csv(OUT/'splits.csv',index=False)
t.to_csv(OUT/'paired.csv',index=False)
s[s.start==s.end].to_csv(OUT/'annual.csv',index=False)
for task in ['rv5','rolling','h1','h5']:
    a=s[(s.task==task)&((s.start==s.end)|((s.start.isin([2021,2025]))&(s.end==2026)))]
    p=a.pivot(index=['start','end','n'],columns='model',values='RMSE')
    print(task,p[['MoE','RG','Base','vol20' if 'vol20' in p else 'EGARCH']].assign(best=p.idxmin(axis=1)).round(6).to_string())
print(t[(t.end==2026)&t.start.isin([2021,2025])].round(6).to_string(index=False))
