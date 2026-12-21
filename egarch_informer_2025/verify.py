"""Replay data and splits and test invariance to a change in future returns."""
from run import load,variance_paths,classical,OUT,DATA,np,pd,hashlib,torch
from evaluate import MODELS
import platform,scipy,arch

def verify(market):
    dest=OUT/market
    raw=load(market)
    f,logs=variance_paths(raw)
    saved=pd.read_csv(dest/'inputs.csv',parse_dates=['date','vix_date'],index_col='date')
    assert f.index.equals(saved.index)
    assert (f.vix_date==saved.vix_date).all()
    assert (logs.fit_end.dropna()<logs.block_start.loc[logs.fit_end.notna()]).all()
    for k in f.columns:
        if k!='vix_date':
            if k not in saved:
                assert k=='egarch_reset' and not f[k].any()
            else:
                np.testing.assert_allclose(saved[k],f[k],rtol=1e-10,atol=1e-12)
    if 'egarch_reset' not in saved:
        f.to_csv(dest/'inputs.csv',index_label='date')
    pert=raw.copy()
    split=raw.index.searchsorted('2024-07-01')
    pert.iloc[split:,pert.columns.get_loc('r')]*=1.2
    pert.iloc[split:,pert.columns.get_loc('vix')]*=.75
    alt,_=variance_paths(pert)
    scores=pd.read_csv(dest/'scores.csv')
    for h in (1,5):
        p,meta,(x,y,a,cut,b,stop,ix)=classical(f,h)
        p2,_,(x2,y2,*_)=classical(alt,h)
        stable=meta.origin<raw.index[split]
        m=stable.sum()
        assert (p.actual!=p2.actual).any()
        np.testing.assert_allclose(p.drop(columns='actual').iloc[:m],p2.drop(columns='actual').iloc[:m])
        assert torch.equal(x[:stop+m],x2[:stop+m])
        assert np.array_equal(y[:b],y2[:b])
        q=pd.read_csv(dest/f'h{h}.csv',parse_dates=['date','origin'],index_col='date')
        assert p.index.equals(q.index)
        np.testing.assert_allclose(p,q[p.columns],atol=1e-10)
        np.testing.assert_allclose(meta.w_EGARCH,q.w_EGARCH)
        np.testing.assert_allclose(np.log(f.close/f.close.shift()).loc[p.index]**2,p.actual/10000,atol=1e-13)
        for row in scores.loc[scores.h==h].itertuples():
            block=q.loc[row.start:row.end]
            assert len(block)==row.n
            e=(block[row.model]-block.actual).values/1e4
            np.testing.assert_allclose([np.mean(e*e),np.sqrt(np.mean(e*e)),np.mean(abs(e))],
                                       [row.mse,row.rmse,row.mae],rtol=1e-9,atol=1e-15)
    assert len(scores)==4*len(MODELS)
    print(market,'passed',len(scores),'scores. EGARCH resets',list(f.index[f.egarch_reset==1].strftime('%Y-%m-%d')),flush=True)

if __name__=='__main__':
    for market in ('sp500','vn30'):
        verify(market)
    with (OUT/'inputs.sha256').open('w',encoding='utf-8') as w:
        for item in ['sp500.csv','vn30_index.csv','vix.csv']:
            print(hashlib.sha256((DATA/item).read_bytes()).hexdigest(),item,file=w)
    print('Python',platform.python_version(), 'torch',torch.__version__,'numpy',np.__version__,'pandas',pd.__version__,'scipy',scipy.__version__,'arch',arch.__version__)
