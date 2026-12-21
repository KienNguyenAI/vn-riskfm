"""Evaluate paired forecasts. Decimal returns for reports, percentage points internally."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm,chi2
from scipy.special import xlogy

MODELS=['previous','mean22','AR1','GARCH','EGARCH','HAR','GRU','LSTM',
        'EGARCH_Informer','HAR_X','half','adaptive']

def nw(d,lag=10):
    v=np.asarray(d)
    n=len(v)
    u=v-v.mean()
    longvar=(u@u+2*sum((1-j/(lag+1))*(u[j:]@u[:-j]) for j in range(1,lag+1)))/n
    se=np.sqrt(max(longvar,0.)/n)
    return dict(delta=v.mean(),lo95=v.mean()-1.96*se,hi95=v.mean()+1.96*se,
                p=2*norm.sf(abs(v.mean()/se)) if se else np.nan)

def tail(loss,var,alpha):
    # Positive loss = -return, so the exceedance target is 1-alpha.
    sd=np.sqrt(var)
    z=norm.ppf(alpha)
    levels=sd*z
    es=sd*norm.pdf(z)/(1-alpha)
    hit=loss>levels
    k=hit.sum()
    n=len(hit)
    q=k/n
    ll=xlogy(k,q/(1-alpha))+xlogy(n-k,(1-q)/alpha)
    return dict(confidence=alpha,hits=k,hit_rate=q,expected_rate=1-alpha,
           kupiec_p=chi2.sf(max(0,2*ll),1),mean_var=levels.mean(),mean_es=es.mean(),
           es_error_on_hits=(es[hit]-loss[hit]).mean() if k else np.nan)

def evaluate(dest):
    scores,comparisons,risk=[],[],[]
    inputs=pd.read_csv(dest/'inputs.csv',index_col='date',parse_dates=True)
    log=pd.read_csv(dest/'training.csv')
    assert len(log)==18
    for h in [1,5]:
        q=pd.read_csv(dest/f'h{h}.csv',parse_dates=['date','origin','vix_date'],index_col='date')
        assert q.index.equals(inputs.loc['2024':].index)
        assert (inputs.index.get_indexer(q.index)-inputs.index.get_indexer(q.origin)==h).all()
        assert (q.vix_date<=q.origin).all() and (q.origin<q.index).all()
        if dest.name=='vn30': assert (q.vix_date<q.origin).all()
        assert np.isfinite(q[MODELS].values).all() and (q[MODELS]>=0).all().all()
        np.testing.assert_allclose(q.actual,inputs.r.loc[q.index]**2)
        np.testing.assert_allclose(q.actual,q.return_pct**2)
        np.testing.assert_allclose(q.adaptive,q.w_EGARCH*q.EGARCH+(1-q.w_EGARCH)*q.HAR_X)
        for m in ('EGARCH_Informer','GRU','LSTM'):
            np.testing.assert_allclose(q[m],q[[m+'_'+str(j) for j in (11,29,47)]].mean(axis=1))
        for period,p in [('2024',q.loc['2024']),('2025-26',q.loc['2025':])]:
            stats=dict(market=dest.name,h=h,period=period,n=len(p),start=p.index[0].date(),end=p.index[-1].date())
            errors=p[MODELS].sub(p.actual,axis=0)/1e4
            sq=errors**2
            for m in MODELS:
                mse=sq[m].mean()
                scores.append(dict(**stats,model=m,rmse=np.sqrt(mse),mae=errors[m].abs().mean(),
                                   mse=mse,rmse_x10000=np.sqrt(mse)*1e4,mae_x10000=errors[m].abs().mean()*1e4))
                if m in ('GARCH','EGARCH','EGARCH_Informer','adaptive','half','HAR_X'):
                    for alpha in [.95,.99]:
                        risk.append(dict(**stats,model=m,**tail(-p.return_pct/100,p[m]/1e4,alpha)))
            for m in ['adaptive','EGARCH_Informer']:
                for ref in MODELS:
                    if m==ref: continue
                    for metric,loss in [('mse',sq),('mae',errors.abs())]:
                        comparisons.append(dict(**stats,model=m,ref=ref,metric=metric,
                            gain_pct=100*(1-loss[m].mean()/loss[ref].mean()),**nw(loss[m]-loss[ref])))
    table=pd.DataFrame(scores)
    table.sort_values(['period','h','rmse']).to_csv(dest/'scores.csv',index=False)
    pd.DataFrame(comparisons).to_csv(dest/'paired.csv',index=False)
    pd.DataFrame(risk).to_csv(dest/'risk.csv',index=False)
    print(table.pivot(index='model',columns=['period','h'],values='rmse_x10000').round(5),flush=True)

if __name__=='__main__':
    evaluate(Path(__file__).resolve().parent/'results'/sys.argv[1])
