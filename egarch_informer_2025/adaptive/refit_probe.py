"""Exploratory annual refit of the same network using expanding past samples."""
from train import OUT,MARKETS,OLD,load,samples,SEEDS,torch,pd,np,Lookback,learn,L
from diagnose import DEST,gain

def run(m,h):
    f=load(m)
    ix,origin,y,parts,_,_=samples(f,h,False)
    day=pd.read_csv(OUT/m/f'h{h}_daily.csv',index_col='date',parse_dates=['date','origin'])
    assert day.index.equals(ix[parts[-1]:])
    raw=f.assign(mag=f.r.abs())[['r','mag','vix']]
    log=[]
    for year in [2024,2025,2026]:
        cut,rank,end=[ix.searchsorted(f'{k}-01-01') for k in (year-1,year,year+1)]
        a,b=[ix.searchsorted(origin[i],side='right') for i in [cut,rank]]
        assert ix[b-1]<=origin[rank]<ix[b] and ix[a-1]<=origin[cut]<ix[a]
        hist=raw.loc[:origin[a-1]]
        z=(raw.loc[:origin[end-1]]-hist.mean())/hist.std(ddof=0)
        seq=np.lib.stride_tricks.sliding_window_view(z.to_numpy(),L,axis=0).transpose(0,2,1)
        np.testing.assert_allclose(seq[:,-1],z.loc[origin[:end]])
        x=torch.tensor(seq.copy(),dtype=torch.float32)
        dates=ix[rank:end]
        # Hold back all labels of this forecast year from the training function.
        target=y[:end].copy()
        target[b:]=np.nan
        for seed in SEEDS:
            models=[]
            def factory():
                net=Lookback('Adaptive')
                models.append(net)
                return net
            p,epoch,v=learn(factory,seed,x,target,(a,cut,b,rank,b,rank))
            net=models[0]
            with torch.no_grad():
                w=net.weights(x[:a]).mean(0)
                factor=22*w/net.lengths
                fix=net.head((x[rank:]*factor[net.bins,None]).flatten(1)).flatten().numpy()*target[:a].mean()
            log.append(dict(market=m,h=h,seed=seed,year=year,train_end=ix[a-1],val_end=ix[b-1],
                    first_origin=origin[rank],epoch=epoch,val_mse=v))
            day.loc[dates,f'New_{seed}']=p
            day.loc[dates,f'Locked_{seed}']=fix
    for key in ['New','Locked']:
        vals=day[[f'{key}_{seed}' for seed in SEEDS]]
        assert np.isfinite(vals).all().all() and vals.gt(0).all().all()
        day[key]=vals.mean(axis=1)
    rows=[]
    for period,d in [('2024',day.loc['2024']),('2025-26',day.loc['2025':])]:
        loss=d[['New','Locked','Adaptive','EGARCH','EGARCH_Informer']].sub(d.actual,axis=0)**2
        rows.append(dict(market=m,h=h,period=period,n=len(d),RMSE=loss.New.mean()**.5,
             vs_original=gain(loss.New,loss.Adaptive),vs_egarch=gain(loss.New,loss.EGARCH),
             vs_paper=gain(loss.New,loss.EGARCH_Informer),vs_frozen=gain(loss.New,loss.Locked)))
    day['market']=m
    day['h']=h
    print(m,h,'ready',flush=True)
    return rows,log,day

if __name__=='__main__':
    r=[];l=[];p=[]
    for m in MARKETS:
        if m==OLD:continue
        for h in [1,5]:
            rows,log,day=run(m,h)
            r.extend(rows);l.extend(log);p.append(day)
    s=pd.DataFrame(r)
    s.to_csv(DEST/'refit.csv',index=False)
    pd.DataFrame(l).to_csv(DEST/'refit_log.csv',index=False)
    pd.concat(p).to_csv(DEST/'refit_days.csv',index_label='date')
    print(s.round(3).to_string(index=False))
    print(s.filter(regex='^vs_').gt(0).sum())
    print(s.filter(regex='^vs_').median())
