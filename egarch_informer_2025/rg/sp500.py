"""Single-index transfer of Ye & Borde's RG-ResMoE. CPU, no panel IC."""
import sys,os,contextlib,io
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
sys.path[:0]=[str(ROOT/'reference'/'src'),str(ROOT.parent/'benchmark')]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
for k in ['BASE_LR','EXPERT_LR','ALPHA','LB_WEIGHT','HARD_ROUTING','ZERO_INIT','N_EXPERTS','EXPERT_HIDDEN','BASE_HIDDEN']:
    os.environ.pop(k,None)
import train_rg_resmoe as rg
from learn import torch,learn,SEEDS,RES,pd,np
from sklearn.preprocessing import StandardScaler
rg.DEVICE=torch.device('cpu')
torch.set_num_threads(1)
SRC=RES/'sp500'

def inputs(src=SRC):
    f=pd.read_csv(src/'inputs.csv',index_col='date',parse_dates=['date','vix_date'])
    assert f.index.is_unique and f.index.is_monotonic_increasing and (f.vix_date<=f.index).all()
    r=f.r/100
    np.testing.assert_allclose(r.iloc[1:],np.log(f.close).diff().iloc[1:],atol=1e-11)
    x=pd.DataFrame(index=f.index)
    for k in (5,20,60):x[f'vol_{k}']=r.rolling(k).std()*np.sqrt(252)
    for k in (5,20):x[f'ret_{k}']=r.rolling(k).sum()
    d=f.close.diff()
    up=d.clip(lower=0).rolling(14).mean()
    down=(-d.clip(upper=0)).rolling(14).mean()
    x['rsi_14']=100*up/(up+down)
    for k in range(10):x[f'ret_lag_{k+1}']=r.shift(k)
    assert list(x)==rg.FEATURES
    x['market']=x.vol_20
    x['vix']=f.vix/100
    assert np.isfinite(x.iloc[59:]).all().all()
    return f,x

def fit(task,f,x,first_year=2024,out=OUT):
    rolling=task=='rv5'
    h=5 if rolling else int(task[-1])
    y=(f.r.rolling(5).std()*np.sqrt(252)/100 if rolling else f.r**2)
    dates=f.index
    first=dates.searchsorted(f'{first_year}-01-01')
    day=pd.DataFrame({'origin':dates[first-h:-h],'actual':y.iloc[first:]},index=dates[first:])
    if rolling:
        for k in [5,20]:day['vol'+str(k)]=x['vol_'+str(k)].loc[day.origin].values
    else:
        saved=pd.read_csv(SRC/f'h{h}_base.csv',index_col='date',parse_dates=['date','origin']).loc['2024':]
        assert saved.origin.equals(day.origin)
        np.testing.assert_allclose(day.actual,saved.actual)
        day=day.join(saved[['EGARCH','EGARCH_Informer','MoE','mean22']])
    log=[]
    details=[]
    for i in range(first,len(f),63 if rolling else len(f)):
        end=min(i+63,len(f)) if rolling else len(f)
        # Integer indices here refer to target dates. Features end h sessions earlier.
        if rolling:
            b=i-h+1
            start=b-504
            cut=start+int(504*.85)
        else:
            start=59+h
            cut=dates.searchsorted('2022-01-01')
            b=dates.searchsorted('2023-01-01')-h+1
        a=cut-h+1
        assert a-1<=cut-h and b-1<=i-h and start-h>=59
        train,val,test=np.arange(start,a),np.arange(cut,b),np.arange(i,end)
        it=np.concatenate([train,val,test])
        z=x.iloc[it-h]
        scale=StandardScaler().fit(z.iloc[:len(train)])
        features=scale.transform(z)
        tr,va,te=np.split(features,[len(train),len(train)+len(val)])
        yt,yv=y.iloc[train].values,y.iloc[val].values
        X,V,T=[v[:,:16] for v in (tr,va,te)]
        if rolling:
            raw=f.assign(mag=f.r.abs())[['r','mag','vix']]
            past=raw.iloc[start-h-21:a-h]
            norm=(raw-past.mean())/past.std(ddof=0)
            seq=np.lib.stride_tricks.sliding_window_view(norm.values,22,axis=0).transpose(0,2,1)[it-h-21]
            np.testing.assert_allclose(seq[:,-1],norm.iloc[it-h])
            xt=torch.tensor(seq.copy(),dtype=torch.float32)
            labels=np.concatenate([yt,yv,np.full(len(test),np.nan)])
            p=len(train);q=p+len(val)
        for seed in SEEDS:
            meta=dict(seed=seed,train_start=dates[start],train_last=dates[a-1],val_origin=dates[cut-h],
                val_last=dates[b-1],test_origin=dates[i-h],test_first=dates[i],test_last=dates[end-1])
            pred={}
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf):
                base=rg.train_global(X,yt,V,yv,16,seed,16,.03)
                base.eval()
                for par in base.parameters():par.requires_grad_(False)
                with torch.no_grad():pred['Base']=base(torch.tensor(T,dtype=torch.float32)).numpy()
                for name in (['RG'] if rolling else ['RG','NoState','Hard']):
                    rg.HARD_ROUTING=name=='Hard'
                    g1,g2,g3=(X,V,T) if name=='NoState' else (tr,va,te)
                    experts,gate,loss,_=rg.train_residual_datadriven(base,X,yt,g1,V,yv,g2,dates[val],
                        16,4,1.,seed,.01,16)
                    vals,_,w=rg.predict_residual_datadriven(base,experts,gate,T,g3)
                    np.testing.assert_allclose(w.sum(1),1,atol=1e-6)
                    pred[name]=vals
            if rolling:
                pred['MoE'],epoch,_=learn('MoE',seed,xt,labels,(p,p,q,q,q,q))
                meta['moe_epoch']=epoch
            block=pd.DataFrame(pred,index=dates[test])
            assert np.isfinite(block).all().all()
            block['seed']=seed
            details.append(block)
            log.append(dict(**meta,training=buf.getvalue().strip().replace('\n',' | ')))
        print(task,dates[i].date(),dates[end-1].date(),flush=True)
    raw=pd.concat(details)
    assert (raw.groupby(level=0).size()==len(SEEDS)).all()
    avg=raw.drop(columns='seed').groupby(level=0).mean()
    assert avg.index.equals(day.index)
    # Preserve unbounded outputs for auditing and constrain the ensemble to valid values.
    day=day.join(avg.clip(lower=0))
    assert day.notna().all().all()
    raw.to_csv(out/(task+'_seeds.csv'),index_label='date')
    day.to_csv(out/(task+'_daily.csv'),index_label='date')
    pd.DataFrame(log).to_csv(out/(task+'_log.csv'),index=False)
    print('negative averages',avg.lt(0).sum().to_dict(),flush=True)

if __name__=='__main__':
    f,x=inputs()
    for task in sys.argv[1:] or ['h1','h5','rv5']:fit(task,f,x)
