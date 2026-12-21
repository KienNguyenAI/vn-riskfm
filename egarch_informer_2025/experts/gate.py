"""Four heterogeneous experts with out-of-sample rolling gating weights."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OLD=HERE.parent/'benchmark'/'results'
MARKETS=['sp500','vn30','nasdaq','dow']
EXPERTS=['EWMA','ExtraTrees','GRU','Implied']
OTHER=['EGARCH','EGARCH_Informer','MoE','mean22']
COMBOS=['Equal','Intercept','Gate3','Gate4']
MODELS=EXPERTS+OTHER+COMBOS
STATES=['fast','down','stress','spread']

def inputs(market,h):
    base=(OLD if market in MARKETS[:2] else OUT)/market
    d=pd.read_csv(base/f'h{h}_base.csv',index_col='date',parse_dates=['date','origin'])
    f=pd.read_csv(base/'inputs.csv',index_col='date',parse_dates=['date','vix_date'])
    assert f.index.is_unique and f.index.is_monotonic_increasing
    assert d.index.equals(f.loc['2023':].index)
    assert (f.index.get_indexer(d.index)-f.index.get_indexer(d.origin)==h).all()
    assert (f.vix_date<=f.index).all()
    if market=='vn30':assert (f.vix_date<f.index).all()
    np.testing.assert_allclose(d.actual, f.r.loc[d.index].pow(2))
    assert d[EXPERTS[:-1]+OTHER].gt(0).all().all()
    return f,d

def assemble(f,d,h):
    q=f.r.pow(2)
    iv=f.vix.pow(2)/252
    # Denominator aligns each realized return with the implied variance known h sessions earlier.
    calibrated=iv*q.rolling(252).sum()/iv.shift(h).rolling(252).sum()
    out=d[['origin','actual']+OTHER+EXPERTS[:-1]].copy()
    out['Implied']=calibrated.loc[d.origin].values
    assert np.isfinite(out.Implied).all() and out.Implied.min()>0
    medium=q.rolling(22).mean().clip(lower=1e-8)
    s=pd.DataFrame(dict(fast=np.log((q.rolling(5).mean()+1e-8)/medium),
           down=np.arcsinh((-f.r).clip(lower=0)/np.sqrt(medium)),
           stress=np.log(iv/iv.rolling(126).mean())))
    out[['fast','down','stress']]=s.loc[d.origin].values
    return out

def fit_gate(x,forecasts,actual,loss_name='qlike'):
    # Normalize MSE by a fixed training-window scale, keeping the penalty dimensionless.
    assert loss_name in ('qlike','mse')
    scale2=max(actual.mean()**2,1e-12)
    def objective(theta):
        beta=theta.reshape(x.shape[1],forecasts.shape[1])
        w=softmax(x@beta,axis=1)
        pred=(w*forecasts).sum(1)
        if loss_name=='qlike':
            loss=(np.log(pred)+actual/pred).mean()
            grad_logits=w*(forecasts/pred[:,None]-1)*(1-actual/pred)[:,None]
        else:
            loss=((pred-actual)**2).mean()/scale2
            grad_logits=w*(forecasts-pred[:,None])*(2*(pred-actual)/scale2)[:,None]
        loss+=.01*(theta@theta)
        return loss,(x.T@grad_logits/len(pred)).ravel()+.02*theta
    ans=minimize(objective,np.zeros(x.shape[1]*forecasts.shape[1]),jac=True,
                 method='L-BFGS-B',options={'maxiter':300,'ftol':1e-11})
    assert ans.success,ans.message
    return ans.x.reshape(x.shape[1],forecasts.shape[1])

def predict(p,loss_name='qlike'):
    first=p.index.searchsorted('2024-01-01')
    out=p.iloc[first:][['origin','actual']+OTHER+EXPERTS].copy()
    out['Equal']=out[EXPERTS].mean(axis=1)
    logs=[]
    for model,names in [('Gate4',EXPERTS),('Gate3',EXPERTS[:3]),('Intercept',EXPERTS)]:
        v=p[names].values
        # Do not use the fourth expert in the dispersion feature in the three-expert run.
        z=np.column_stack([p[STATES[:3]].values,np.log(v).std(axis=1)])
        weights=np.empty_like(v[first:])
        for t in range(first,len(p),21):
            end=p.index.searchsorted(p.origin.iloc[t],side='right')
            left=max(0,end-504)
            assert 200<=end-left<=504 and p.index[end-1]<=p.origin.iloc[t]<p.index[end]
            stop=min(t+21,len(p))
            ztrain=z[left:end]
            mean=ztrain.mean(axis=0)
            scale=np.maximum(ztrain.std(axis=0),1e-6)
            def design(a):
                intercept=np.ones((len(a),1))
                if model=='Intercept':return intercept
                return np.column_stack([intercept,np.clip((a-mean)/scale,-3,3)])
            beta=fit_gate(design(ztrain),v[left:end],p.actual.iloc[left:end].values,loss_name)
            weights[t-first:stop-first]=softmax(design(z[t:stop])@beta,axis=1)
            logs.append(dict(model=model,start=p.index[t],origin=p.origin.iloc[t],
                 last_label=p.index[end-1],end=p.index[stop-1],n=end-left))
        np.testing.assert_allclose(weights.sum(axis=1),1.)
        out[model]=(v[first:]*weights).sum(axis=1)
        if model=='Gate4':
            for j,name in enumerate(names):out['w_'+name]=weights[:,j]
    assert np.isfinite(out[MODELS]).all().all() and (out[MODELS]>0).all().all()
    return out,pd.DataFrame(logs)

def run(market):
    for h in (1,5):
        f,d=inputs(market,h)
        p=assemble(f,d,h)
        table,log=predict(p)
        path=OUT/market
        path.mkdir(exist_ok=True,parents=True)
        table.to_csv(path/f'h{h}_daily.csv',index_label='date')
        log.to_csv(path/f'h{h}_gate_fit.csv',index=False)
        print(market,h,len(table),'forecasts',flush=True)
if __name__=='__main__':
    for market in MARKETS:run(market)
