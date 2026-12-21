"""Recompute scores and verify date alignment, prefix invariance and weights."""
import json
from learn import pd,np,RES,design,feed,torch,sequences,SEEDS,NAMES
from compare import basic,ensemble,MIX

def check(market):
    picks=json.loads((RES/'shortlist.json').read_text())
    p=RES/market
    f=feed(market)
    assert f.index.is_unique and f.index.is_monotonic_increasing
    assert f.index[-1]==pd.Timestamp('2026-12-18')
    saved=pd.read_csv(p/'inputs.csv',index_col='date',parse_dates=True)
    assert f.index.equals(saved.index)
    np.testing.assert_allclose(f.select_dtypes('number'),saved.select_dtypes('number'),atol=1e-10)
    v=pd.read_csv(p/'validation.csv')
    scores=pd.read_csv(p/'scores.csv')
    assert len(scores)==138 and len(v)==40
    for h in [1,5]:
        models=picks[str(h)]
        if market=='sp500':assert v[v.h==h].sort_values('rank').model.to_list()[:4]==models
        ix,o,y,(a,cut,b,rank,c,stop)=design(f,h)
        base=pd.read_csv(p/f'h{h}_base.csv',index_col='date',parse_dates=['date','origin'])
        daily=pd.read_csv(p/f'h{h}_daily.csv',index_col='date',parse_dates=['date','origin','last_label'])
        assert base.index.equals(ix[rank:]) and daily.index.equals(ix[stop:])
        assert (daily.last_label<=daily.origin).all()
        assert (f.index.get_indexer(base.index)-f.index.get_indexer(base.origin)==h).all()
        true=np.square(100*np.log(f.close/f.close.shift())).loc[base.index]
        np.testing.assert_allclose(base.actual,true,atol=1e-10)
        net=pd.read_csv(p/f'h{h}_nets.csv',index_col='date',parse_dates=True)
        log=pd.read_csv(p/f'h{h}_epochs.csv')
        assert len(log)==30 and log.val_end.max()<=str(o[rank].date())
        for k in NAMES:
            avg=net[[k+'_'+str(s) for s in SEEDS]].mean(axis=1)
            np.testing.assert_allclose(base[k],avg)
        np.testing.assert_allclose(base.loc[daily.index,models],daily[models])
        weights=daily[['w_'+name for name in models]].to_numpy()
        np.testing.assert_allclose(weights.sum(1),1)
        np.testing.assert_allclose((daily[models].to_numpy()*weights).sum(1),daily.State4)
        np.testing.assert_allclose(daily[models].mean(1),daily.Equal4)
        for table,source in [(v,base.iloc[:c-rank]),(scores,daily)]:
            for row in table[table.h==h].itertuples():
                z=source.loc[row.first:row.last] if hasattr(row,'first') else source
                assert len(z)==row.n
                e=z[row.model]-true.loc[z.index]
                np.testing.assert_allclose([row.rmse,row.mse,row.mae],[np.sqrt((e**2).mean()),(e**2).mean(),abs(e).mean()])
        # Withhold all new market observations. All forecasts already issued
        # on 13 November or earlier must be invariant to later inputs/labels.
        t=pd.Timestamp('2026-11-13')
        # Trees were fitted to the round-tripped CSV in build(). Reuse the
        # same input representation here, including ties at split boundaries.
        g=saved.copy()
        g.loc[g.index>t,['r','vix','EGARCH1','EGARCH5','GARCH1','GARCH5']]*=1.25
        n=int((o<=t).sum())
        for left,right in zip(sequences(f,h),sequences(g,h)):
            assert torch.equal(left[:n],right[:n])
        d2,p2,_,start=basic(g,h)
        k=n-rank
        np.testing.assert_allclose(p2.iloc[:k],base[p2.columns].iloc[:k],atol=1e-8)
        copy=base.copy()
        copy.loc[copy.origin>t,models]*=2
        copy['actual']=d2.actual
        changed=ensemble(copy,copy,start,models)
        np.testing.assert_allclose(changed[MIX].iloc[:n-stop],daily[MIX].iloc[:n-stop])
        # Check when every prediction used to adapt the weights became observable.
        end=base.index.searchsorted(daily.origin,side='right')
        assert (base.index[end-1]==daily.last_label).all()
        print(market,h,'OK:',len(daily),'dates,',sum(daily.index>t),'new targets,',
              sum((daily.origin>t)&(daily.index>t)),'origins after cutoff')
if __name__=='__main__':
    for m in ['sp500','vn30']:check(m)
