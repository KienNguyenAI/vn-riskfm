"""Paired comparisons of forecasts for exactly matched dates."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
OUT=Path(__file__).resolve().parent/'results'
OLD='sp500_history'
MARKETS=['sp500','vn30','nasdaq','dow',OLD]
REF=['EGARCH','EGARCH_Informer','MLP22','Static']

def dm(d):
    x=np.asarray(d)
    n=len(x)
    z=x-x.mean()
    v=z@z + 2*sum((1-lag/11)*(z[lag:]@z[:-lag]) for lag in range(1,11))
    se=np.sqrt(v)/n
    assert se>0
    return dict(diff=x.mean(),lo=x.mean()-1.96*se,hi=x.mean()+1.96*se,
                statistic=x.mean()/se,p=2*norm.sf(abs(x.mean())/se))

def run():
    rows=[]; pairs=[]; masks=[]
    for m in MARKETS:
        for h in [1,5]:
            dest=OUT/m
            day=pd.read_csv(dest/f'h{h}_daily.csv',index_col='date',parse_dates=['date','origin'])
            seed=pd.read_csv(dest/f'h{h}_seeds.csv',index_col='date',parse_dates=True)
            assert day.index.is_unique and day.index.equals(seed.index)
            models=[c for c in day if c not in ['origin','actual']]
            assert day[models].gt(0).all().all() and np.isfinite(day[models]).all().all()
            periods=[('2006-08',day)] if m==OLD else [('2024',day.loc['2024']),('2025-26',day.loc['2025':])]
            for period,d in periods:
                fields=dict(market=m,h=h,period=period,n=len(d),first=d.index[0],last=d.index[-1])
                e=d[models].sub(d.actual,axis=0)
                loss=e**2
                rmse=loss.mean()**.5
                for name in models:
                    rows.append(dict(**fields,model=name,RMSE=rmse[name],MSE=loss[name].mean(),MAE=e[name].abs().mean(),
                                     rmse_decimal=rmse[name]*1e-4,mse_decimal=loss[name].mean()*1e-8,mae_decimal=e[name].abs().mean()*1e-4))
                    if name=='Adaptive':continue
                    pairs.append(dict(**fields,ref=name,main=m==OLD and name in REF,
                        gain_pct=100*(1-rmse.Adaptive/rmse[name]),**dm(loss.Adaptive-loss[name])))
                for name in ('Static','Adaptive'):
                    w=pd.DataFrame({k:seed.loc[d.index,[f'{name}_{j}_{k}' for j in (11,29,47)]].mean(axis=1)
                                    for k in ('recent','middle','old')})
                    np.testing.assert_allclose(w.sum(axis=1),1,atol=2e-7)
                    assert (w.recent.std()<1e-6)==(name=='Static')
                    masks.append(dict(**fields,model=name,**w.mean().to_dict(),recent_p05=w.recent.quantile(.05),
                                    recent_p95=w.recent.quantile(.95),recent_std=w.recent.std()))
    s=pd.DataFrame(rows).sort_values(['market','period','h','RMSE'])
    s['rank']=s.groupby(['market','period','h']).cumcount()+1
    q=pd.DataFrame(pairs)
    p=q[q.main].sort_values('p')
    assert len(p)==8 and p.p.notna().all()
    q.loc[p.index,'holm_p']=np.minimum(1,np.maximum.accumulate(p.p.to_numpy()*np.arange(8,0,-1)))
    s.to_csv(OUT/'scores.csv',index=False)
    q.to_csv(OUT/'dm.csv',index=False)
    pd.DataFrame(masks).to_csv(OUT/'masks.csv',index=False)
    print(s.pivot(index=['market','period','h'],columns='model',values='RMSE')[REF+['Adaptive']].round(5).to_string())
    print(q[q.main][['h','ref','gain_pct','p','holm_p']].round(6).to_string(index=False))
    b=q[~q.market.eq(OLD)].copy()
    print(b.assign(win=b.gain_pct>0,gt2=b.gain_pct>=2).groupby('ref')[['win','gt2']].sum().to_string())
if __name__=='__main__':run()
