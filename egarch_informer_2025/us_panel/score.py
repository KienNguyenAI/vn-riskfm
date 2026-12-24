"""Matched stock-days. Author metrics per seed, and sensitivity after each cutoff."""
from pathlib import Path
import pandas as pd,numpy as np,sys
from scipy.stats import norm
from sklearn.metrics import r2_score
root=Path(__file__).resolve().parents[2]
out=root/'data'/'panel_runs'
dest=Path(__file__).parent/'results'
dest.mkdir(exist_ok=True)
Y='target_fwd_vol_5'
def score(seed):
    keys=pd.read_parquet(out/'keys.parquet',columns=['Date','ticker','label_end'])
    dates=np.sort(keys.Date.unique())
    audit=[];daily=[]
    for j in range(30):
        start,cut,end=dates[63*j],dates[504+63*j],dates[567+63*j]
        dev=keys[(keys.Date>=start)&(keys.Date<cut)]
        last=dev.label_end.max()
        d=pd.read_parquet(out/f'linear_{j:02}.parquet')
        assert not d.duplicated(['Date','ticker']).any()
        assert d.Date.min()==cut and d.Date.max()<end and d.Date.nunique()==63
        a=pd.read_parquet(out/f'rg_{seed}_{j:02}.parquet')
        b=pd.read_parquet(out/f'moe_{seed}_{j:02}.parquet')
        for x in [a,b]:
            assert x.Date.equals(d.Date) and x.ticker.equals(d.ticker)
            np.testing.assert_array_equal(x[Y],d[Y])
        d['RG-ResMoE']=a.residual_pred
        d['MLP-S']=a.MLP_S
        d['MoE 2/5/22']=b.MoE_2522
        names=['Persistence','HAR','Ridge','Ridge_state','MLP-S','RG-ResMoE','MoE 2/5/22']
        assert np.isfinite(d[names]).all().all()
        audit.append(dict(seed=seed,block=j,train_from=start,cut=cut,end=d.Date.max(),last_dev_label=last,
            overlapping_dev_labels=int((dev.label_end>=cut).sum()),rows=len(d),stocks=d.ticker.nunique(),
            moe_epoch=int(b.epoch.iloc[0]),**{k:b[k].iloc[0] for k in b if k.startswith('weight_')}))
        y=d[Y]
        ranks=d.groupby('Date')[[Y]+names].rank()
        centered=ranks-ranks.groupby(d.Date).transform('mean')
        ss=centered.pow(2).groupby(d.Date).sum()
        xy=centered[names].mul(centered[Y],axis=0).groupby(d.Date).sum()
        ic=xy/(ss[names].mul(ss[Y],axis=0)**.5)
        for name in names:
            v=d[name]
            e=v-y
            ratio=(y.clip(lower=1e-4)/v.clip(lower=1e-4))**2
            t=pd.DataFrame(dict(n=1,sy=y,sy2=y*y,sse=e**2,sae=e.abs(),sq=ratio-np.log(ratio)-1,low=(v<1e-4).astype(int))).groupby(d.Date).sum()
            t['IC']=ic[name].where(t.n>=20)
            t['seed']=seed;t['model']=name;t['block']=j
            t['safe']=(t.index>last)&(t.index>=dates[509+63*j])
            daily.append(t.reset_index())
    z=pd.concat(daily,ignore_index=True)
    assert z.Date.nunique()==1890
    z.to_csv(dest/f'daily_{seed}.csv',index=False)
    pd.DataFrame(audit).to_csv(dest/f'audit_{seed}.csv',index=False)
    return z

def summary(z):
    rows=[];tests=[]
    for mode,df in [('paper',z),('boundary_check',z[z.safe])]:
        for (seed,name),g in df.groupby(['seed','model']):
            n=g.n.sum()
            rows.append(dict(scope=mode,seed=seed,model=name,n=n,days=len(g),IC=g.IC.mean(),
              ICIR=g.IC.mean()/g.IC.std(ddof=0),RMSE=(g.sse.sum()/n)**.5,MAE=g.sae.sum()/n,
              R2=1-g.sse.sum()/(g.sy2.sum()-g.sy.sum()**2/n),QLIKE=g.sq.sum()/n,clipped=g.low.sum()))
        for metric,v in [('IC',df.IC),('RMSE',(df.sse/df.n)**.5),('QLIKE',df.sq/df.n)]:
            m=df.assign(value=v).pivot_table(index='Date',columns='model',values='value')
            diff=(m['MoE 2/5/22']-m['RG-ResMoE']).dropna().values
            u=diff-diff.mean()
            se=np.sqrt(u@u+2*sum((1-k/5)*(u[k:]@u[:-k]) for k in range(1,5)))/len(u)
            tests.append(dict(scope=mode,metric=metric,days=len(u),daily_delta=diff.mean(),p=2*norm.sf(abs(diff.mean())/se)))
    p=pd.DataFrame(rows)
    p=p[(p.seed==p.seed.min())|p.model.isin(['MLP-S','RG-ResMoE','MoE 2/5/22'])]
    p.to_csv(dest/'per_seed.csv',index=False)
    m=p.groupby(['scope','model'])[['n','days','IC','RMSE','R2','ICIR','QLIKE','MAE','clipped']].mean()
    m['seeds']=p.groupby(['scope','model']).size()
    m.to_csv(dest/'scores.csv')
    pd.DataFrame(tests).to_csv(dest/'paired.csv',index=False)
    print(m.round(6).to_string())
    print(pd.DataFrame(tests).round(5).to_string(index=False))
if __name__=='__main__':
    z=[]
    for k in sys.argv[1:] or ['0']:
        path=dest/f'daily_{k}.csv'
        z.append(pd.read_csv(path,parse_dates=['Date']) if path.exists() else score(int(k)))
    summary(pd.concat(z,ignore_index=True))
