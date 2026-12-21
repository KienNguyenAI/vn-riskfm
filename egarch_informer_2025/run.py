"""Run one market at a time. All internal returns in percentage points."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
import sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from arch import arch_model
from networks import fit,L,SEEDS,torch
from scipy.stats import norm

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'data'/'raw'
OUT=HERE/'results'
torch.set_num_threads(2)

def load(market):
    def read(name):
        v=pd.read_csv(DATA/(name+'.csv'),parse_dates=['date'],index_col='date').loc['2015':'2026-11-13']
        assert v.index.is_unique and v.index.is_monotonic_increasing
        return v
    price=read('sp500' if market=='sp500' else 'vn30_index')
    close=price.adj_close if market=='sp500' else price.close
    assert close.gt(0).all()
    f=pd.DataFrame(dict(close=close,r=100*np.log(close).diff())).iloc[1:].copy()
    v=read('vix').adj_close.dropna()
    j=v.index.searchsorted(f.index,side='right' if market=='sp500' else 'left')-1
    assert j.min()>=0
    f['vix']=v.values[j]
    f['vix_date']=v.index[j]
    assert (f.vix_date<=f.index).all() and (market=='sp500' or (f.vix_date<f.index).all())
    return f

def variance_paths(f, retry_log=None):
    # At t update v_{t+1} from r_t. Fit on past training histories only.
    r=f.r.to_numpy()
    q=np.zeros((len(f),4))
    fits=[]
    reset=np.zeros(len(r),dtype=int)
    for left in range(0,len(r),63):
        g=np.array([.04,.08,.88])
        e=np.array([0.,.1,-.08,.95])
        vg=ve=1.
        if left>=126:
            hist=r[max(0,left-1008):left]
            for label in ('GARCH','EGARCH'):
                model=arch_model(hist,mean='Zero',vol=label,p=1,o=int(label=='EGARCH'),q=1,
                                 dist='normal',rescale=False)
                res=model.fit(disp='off',options={'maxiter':1000},show_warning=False)
                if retry_log is not None and label=='EGARCH' and (res.convergence_flag or
                        not np.isfinite(res.params).all() or np.abs(res.params).max()>10):
                    # Some fits report success with explosive coefficients. Refit on identical past data.
                    bad=res.params.to_numpy().copy()
                    candidates=[]
                    for beta0 in (.90,.95,.98):
                        start=np.array([(1-beta0)*np.log(hist.var()),.12,-.08,beta0])
                        fit=model.fit(disp='off',starting_values=start,options={'maxiter':1000},show_warning=False)
                        if fit.convergence_flag==0 and np.abs(fit.params).max()<=10 and np.isfinite(fit.loglikelihood):
                            candidates.append(fit)
                    assert candidates,(left,'no stable EGARCH fit')
                    res=max(candidates,key=lambda z:z.loglikelihood)
                    retry_log.append([f.index[left],f.index[left-1],*bad,*res.params.to_numpy()])
                assert res.convergence_flag==0,(label,left,res.convergence_flag)
                var=float(res.forecast(horizon=1,reindex=False).variance.iloc[-1,0])
                if label=='GARCH':
                    g=res.params.to_numpy()
                    vg=var
                else:
                    e=res.params.to_numpy()
                    ve=var
        fits.append([f.index[left],f.index[left-1] if left>=126 else None,*g,*e])
        w,alpha,gamma,beta=e
        # Gaussian EGARCH moment for horizons 2 through 5, given the one-step variance.
        powers=beta**np.arange(4)
        up=powers*(alpha+gamma)
        down=powers*(alpha-gamma)
        mgf=np.exp(-powers*alpha*np.sqrt(2/np.pi))*(np.exp(up**2/2)*ndtr(up)+np.exp(down**2/2)*ndtr(down))
        for t in range(left,min(left+63,len(r))):
            vg=g[0]+g[1]*r[t]**2+g[2]*vg
            z=r[t]/np.sqrt(ve)
            log_next=w+alpha*(abs(z)-np.sqrt(2/np.pi))+gamma*z+beta*np.log(ve)
            if not np.isfinite(log_next) or abs(log_next)>np.log(1e6):
                # A pathological short-history EGARCH fit may collapse numerically.
                # Reinitialize using realized returns only through this origin.
                ve=max(1e-6,np.mean(r[max(0,t-21):t+1]**2))
                reset[t]=1
            else:
                ve=np.exp(log_next)
            vg5=vg
            for _ in range(4):
                vg5=g[0]+(g[1]+g[2])*vg5
            ve5=np.exp(w*powers.sum()+beta**4*np.log(ve))*mgf.prod()
            q[t]=[vg,ve,vg5,ve5]
    assert np.isfinite(q).all() and q.min()>0
    z=f.copy()
    z['egarch_reset']=reset
    z[['GARCH1','EGARCH1','GARCH5','EGARCH5']]=q
    return z,pd.DataFrame(fits,columns=['block_start','fit_end','g_omega','g_alpha','g_beta',
                                    'e_omega','e_alpha','e_gamma','e_beta'])

def split(f,h):
    pos=np.arange(L-1,len(f)-h)
    origin=f.index[pos]
    ix=f.index[pos+h]
    cut=ix.searchsorted('2022-01-01')
    stop=ix.searchsorted('2024-01-01')
    a=ix.searchsorted(origin[cut],side='right')
    b=ix.searchsorted(origin[stop],side='right')
    assert ix[a-1]<=origin[cut] and ix[b-1]<=origin[stop] and (origin<ix).all()
    assert cut-a==stop-b==h-1
    x=f[['r','EGARCH1','vix']]
    train=x.loc[:origin[a-1]]
    z=(x-train.mean())/train.std(ddof=0)
    seq=np.lib.stride_tricks.sliding_window_view(z.values,L,axis=0)[:len(ix)].transpose(0,2,1)
    np.testing.assert_allclose(seq[:,-1],z.loc[origin])
    return ix,origin,f.r.loc[ix].values**2,torch.tensor(seq.copy(),dtype=torch.float32),a,cut,b,stop

def linear(x,y,a,penalty=0.):
    z=(x-x[:a].mean(0))/x[:a].std(0)
    X=np.column_stack([np.ones(len(x)),z])
    mat=X[:a].T@X[:a]
    reg=np.eye(len(mat))*penalty*a
    reg[0,0]=0
    coef=np.linalg.solve(mat+reg,X[:a].T@y[:a])
    return np.maximum(.000001,X@coef)

def combine(ix,origin,y,eg,har,cut,stop):
    grid=np.linspace(0,1,101)
    mix=eg[:,None]*grid+har[:,None]*(1-grid)
    q=np.log(mix)+y[:,None]/mix
    w=[]
    for t in range(stop,len(y)):
        end=ix.searchsorted(origin[t],side='right')
        begin=max(cut,end-252)
        assert ix[end-1]<=origin[t]<ix[end] and end-begin==252
        age=np.arange(end-begin-1,-1,-1)
        loss=np.average(q[begin:end],axis=0,weights=.5**(age/63))
        w.append(grid[np.argmin(loss+.01*(grid-.5)**2)])
    return np.array(w)

def classical(f,h):
    ix,origin,y,x,a,cut,b,stop=split(f,h)
    r=f.r
    s=r**2
    base=pd.DataFrame({str(k):s.rolling(k).mean() for k in (1,5,22)})
    extra=base.copy()
    extra['neg']=r.clip(upper=0)**2
    extra['down5']=extra.neg.rolling(5).mean()
    extra['VIX']=f.vix**2/252
    extra['VIXchange']=extra.VIX.diff()
    eg=f['EGARCH'+str(h)].loc[origin].to_numpy()
    har=linear(extra.loc[origin].values,y,a,.006)
    w=combine(ix,origin,y,eg,har,cut,stop)
    # AR(1) = ARIMA(1,0,0) on squared returns, iterated to h periods.
    past=s.loc[:ix[a-1]].values
    phi,mu=np.polyfit(past[:-1],past[1:],1)
    ar=s.loc[origin].values
    for _ in range(h):ar=mu+phi*ar
    p=pd.DataFrame(dict(actual=y,previous=base['1'].loc[origin].values,mean22=base['22'].loc[origin].values,
         AR1=np.maximum(ar,.000001),GARCH=f['GARCH'+str(h)].loc[origin].values,EGARCH=eg,
         HAR=linear(base.loc[origin].values,y,a),HAR_X=har,half=(eg+har)/2),index=ix).iloc[stop:].copy()
    p['adaptive']=w*p.EGARCH+(1-w)*p.HAR_X
    meta=pd.DataFrame({'origin':origin[stop:],'vix_date':f.vix_date.loc[origin[stop:]].values,
                 'return_pct':f.r.loc[p.index].values,'w_EGARCH':w},index=p.index)
    return p,meta,(x,y,a,cut,b,stop,ix)

def run(market):
    assert market in ('sp500','vn30')
    dest=OUT/market
    dest.mkdir(exist_ok=True,parents=True)
    f,params=variance_paths(load(market))
    params.to_csv(dest/'filters.csv',index=False)
    f.to_csv(dest/'inputs.csv',index_label='date')
    print(market,len(f),'features ready',flush=True)
    logs=[]
    for h in [1,5]:
        p,meta,(x,y,a,cut,b,stop,ix)=classical(f,h)
        out=meta.join(p)
        print(market,h,'training',a,'validation',b-cut,'test',sum(p.index.year==2024),flush=True)
        for kind in ('Informer','GRU','LSTM'):
            name='EGARCH_Informer' if kind=='Informer' else kind
            cols=[]
            for seed in SEEDS:
                pred,epoch,val=fit(kind,x,y,a,cut,b,seed)
                col=name+'_'+str(seed)
                out[col]=pred[stop-b:]
                cols.append(col)
                logs.append([h,kind,seed,a,b-cut,ix[a-1],ix[cut],ix[b-1],ix[stop],epoch,val])
                print(market,h,kind,seed,epoch,flush=True)
            out[name]=out[cols].mean(axis=1)
            out.to_csv(dest/f'h{h}.csv',index_label='date')
            pd.DataFrame(logs,columns=['h','model','seed','train_n','val_n','train_end','val_first','val_end',
                           'test_first','epoch','val_mse_pct']).to_csv(dest/'training.csv',index=False)
    from evaluate import evaluate
    evaluate(dest)

if __name__=='__main__':
    run(sys.argv[1])
