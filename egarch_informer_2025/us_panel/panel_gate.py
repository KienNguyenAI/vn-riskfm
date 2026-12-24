"""Gate variants using previous out-of-sample predictions with known labels."""
from screen_score import root,cache,folder,compute,summary,pd,np,time,Y,sys
sys.path.insert(0,str(root/'egarch_informer_2025/experts'))
from gate import fit_gate,softmax,EXPERTS
seed=int(sys.argv[1]) if len(sys.argv)>1 else 0
tag=f'_{seed}' if seed else ''
weights_log=[]
history=[]
for j in range(30):
    files=[cache/f'{name}_{j:02}.parquet' for name in ('trees','GRU'+tag)]
    while not all(p.exists() for p in files):time.sleep(3)
    z,g=[pd.read_parquet(p) for p in files]
    keys=['Date','ticker',Y]
    assert z[keys].equals(g[keys])
    z['GRU']=g.GRU
    z['Equal']=np.sqrt((z[EXPERTS]**2).mean(axis=1))
    if history:
        past=pd.concat(history[-8:],ignore_index=True)
        past=past[past.label_end<z.Date.min()]
        assert past.label_end.max()<z.Date.min()
        past=past.sample(n=min(32768,len(past)),random_state=0)
    for name,cols in [('Gate3',EXPERTS[:3]),('Gate4',EXPERTS),('Intercept',EXPERTS)]:
        def state(d):
            f=d[cols].values**2
            return np.column_stack([d[['fast','down','stress']].values,np.log(f).std(1)]),f
        xv,fv=state(z)
        if j==0:
            z[name]=np.sqrt(fv.mean(axis=1))
            if name=='Gate4':weights_log.append([j,None,*([.25]*4)])
            continue
        xt,ft=state(past)
        mu=xt.mean(0)
        sd=xt.std(0).clip(min=1e-6)
        def design(x):
            ones=np.ones((len(x),1))
            return ones if name=='Intercept' else np.column_stack([ones,((x-mu)/sd).clip(-3,3)])
        beta=fit_gate(design(xt),ft,past[Y].values**2)
        weights=softmax(design(xv)@beta,axis=1)
        np.testing.assert_allclose(weights.sum(1),1.)
        if name=='Gate4':weights_log.append([j,past.label_end.max(),*weights.mean(0)])
        z[name]=np.sqrt((weights*fv).sum(1))
    history.append(z)
    if len(history)>8:history.pop(0)
    d=z[keys+['RF','ExtraTrees','HistGB','EWMA','Implied','Equal','Gate3','Gate4','Intercept']]
    assert np.isfinite(d.iloc[:,3:]).all().all()
    scored=compute(d,j)
    scored.to_csv(cache/f'gate{tag}_{j:02}.csv',index=False)
    d.to_parquet(cache/f'pred_gate{tag}_{j:02}.parquet',index=False)
    print(j,flush=True)
pd.DataFrame(weights_log,columns=['block','last_label']+EXPERTS).to_csv(folder/f'weights_{seed}.csv',index=False)
