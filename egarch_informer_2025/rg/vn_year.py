"""Expanding annual evaluation on the same VN30 dates for every model."""
from sp500 import inputs,RES,ROOT,rg,SEEDS,torch,learn,StandardScaler,np,pd,io,contextlib,sys
from sklearn.ensemble import ExtraTreesRegressor
sys.path.insert(0,str(ROOT.parent/'adaptive'))
from train import Lookback
OUT=ROOT/'vn30'
OUT.mkdir(exist_ok=True)
def run(task,year,f,x):
    rv=task=='rv5'
    h=1 if task=='h1' else 5
    ix=f.index
    y=f.r.rolling(5).std()*np.sqrt(252)/100 if rv else f.r**2
    cut,i,end=[ix.searchsorted(f'{n}-01-01') for n in (year-1,year,year+1)]
    tr=np.arange(59+h,cut-h+1)
    va=np.arange(cut,i-h+1)
    te=np.arange(i,end)
    assert ix[tr[-1]]<=ix[va[0]-h] and ix[va[-1]]<=ix[te[0]-h]
    allidx=np.r_[tr,va,te]
    z=x.iloc[allidx-h]
    p,q=len(tr),len(tr)+len(va)
    a,b,c=np.split(StandardScaler().fit(z.iloc[:p]).transform(z),[p,q])
    X,V,T=[j[:,:16] for j in (a,b,c)]
    yt,yv=y.iloc[tr].values,y.iloc[va].values
    labels=np.r_[yt,yv,np.full(len(te),np.nan)]
    def window(data):
        history=data.iloc[tr[0]-h-21:tr[-1]-h+1]
        norm=(data-history.mean())/history.std(ddof=0)
        seq=np.lib.stride_tricks.sliding_window_view(norm.values,22,axis=0).transpose(0,2,1)[allidx-h-21]
        np.testing.assert_allclose(seq[:,-1],norm.iloc[allidx-h])
        return torch.tensor(seq.copy(),dtype=torch.float32)
    xt=window(f.assign(mag=f.r.abs())[['r','mag','vix']])
    xe=window(f[['r','EGARCH1','vix']])
    d=pd.DataFrame(dict(origin=ix[te-h],actual=y.iloc[te].values),index=ix[te])
    if rv:
        for k in [5,20]:d['vol'+str(k)]=x['vol_'+str(k)].iloc[te-h].values
    else:
        for name in ['EGARCH','GARCH']:d[name]=f[name+str(h)].iloc[te-h].values
        d['mean22']=f.r.pow(2).rolling(22).mean().iloc[te-h].values
    har=pd.DataFrame({k:(f.r.rolling(k).std()*np.sqrt(252)/100 if rv else f.r.pow(2).rolling(k).mean()) for k in ([5,20,60] if rv else [1,5,22])})
    H=np.c_[np.ones(len(allidx)),har.iloc[allidx-h].values]
    d['HAR']=np.maximum(0,H[q:]@np.linalg.lstsq(H[:p],yt,rcond=None)[0])
    d['ExtraTrees']=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=20,random_state=29,n_jobs=1).fit(a,yt).predict(c)
    blocks=[];logs=[]
    for seed in SEEDS:
        meta=dict(seed=seed,year=year,train_first=ix[tr[0]],train_last=ix[tr[-1]],val_origin=ix[va[0]-h],
             val_last=ix[va[-1]],test_origin=ix[te[0]-h],test_first=ix[te[0]],test_last=ix[te[-1]],n_train=p,n_val=q-p)
        pred={}
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            base=rg.train_global(X,yt,V,yv,16,seed,16,.03)
            base.eval().requires_grad_(False)
            with torch.no_grad():pred['Base']=base(torch.tensor(T,dtype=torch.float32)).numpy()
            for name in ['RG','NoState','Hard']:
                rg.HARD_ROUTING=name=='Hard'
                g1,g2,g3=(X,V,T) if name=='NoState' else (a,b,c)
                ex,gate,_,_=rg.train_residual_datadriven(base,X,yt,g1,V,yv,g2,ix[va],16,4,1.,seed,.01,16)
                pred[name],_,w=rg.predict_residual_datadriven(base,ex,gate,T,g3)
                np.testing.assert_allclose(w.sum(1),1,atol=1e-6)
        meta['training']=buf.getvalue().strip().replace('\n',' | ')
        for name in ['MoE','MLP2','MLP5','MLP22','Adaptive','EGARCH_Informer']:
            kind=name if name in ['MoE','EGARCH_Informer'] else lambda:Lookback(name)
            pred[name],meta[name],_=learn(kind,seed,xe if name=='EGARCH_Informer' else xt,labels,(p,p,q,q,q,q))
        block=pd.DataFrame(pred,index=d.index)
        block['seed']=seed
        blocks.append(block)
        logs.append(meta)
    raw=pd.concat(blocks)
    avg=raw.drop(columns='seed').astype(float).groupby(level=0).mean()
    d=d.join(avg.clip(lower=0))
    assert np.isfinite(d.drop(columns='origin')).all().all()
    dest=OUT/task
    dest.mkdir(exist_ok=True)
    raw.to_csv(dest/f'{year}_seeds.csv',index_label='date')
    pd.DataFrame(logs).to_csv(dest/f'{year}_log.csv',index=False)
    d.to_csv(dest/f'{year}.csv',index_label='date')
    print(task,year,len(d),flush=True)

if __name__=='__main__':
    f,x=inputs(RES/'vn30')
    assert (f.vix_date<f.index).all()
    for job in sys.argv[1:]:
        task,lo,hi=job.split('/')
        assert task in ['rv5','h1','h5']
        for y in range(int(lo),int(hi)+1):run(task,y,f,x)
