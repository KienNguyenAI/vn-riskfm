"""Replay every learned mask and check forecast origins, targets and scores."""
from train import MARKETS,OLD,OUT,SEEDS,MASKS,Lookback,load,samples,torch,pd,np

def run():
    s=pd.read_csv(OUT/'scores.csv')
    count=0
    for m in MARKETS:
        f=load(m)
        assert f.index.is_unique and f.index.is_monotonic_increasing
        assert (f.vix_date<=f.index).all()
        if m=='vn30':assert (f.vix_date<f.index).all()
        dest=OUT/m
        for h in (1,5):
            ix,o,y,(a,cut,b,rank,c,stop),xe,x=samples(f,h,m==OLD)
            day=pd.read_csv(dest/f'h{h}_daily.csv',index_col='date',parse_dates=['date','origin'])
            sd=pd.read_csv(dest/f'h{h}_seeds.csv',index_col='date',parse_dates=True)
            assert day.index.equals(ix[stop:]) and day.origin.tolist()==list(o[stop:])
            assert (f.index.get_indexer(day.index)-f.index.get_indexer(day.origin)==h).all()
            np.testing.assert_allclose(day.actual,np.log(f.close/f.close.shift()).pow(2).loc[day.index]*1e4,atol=1e-10)
            split=o[stop+len(day)//2]
            g=f.copy()
            g.loc[g.index>split,['r','vix']]*=1.75
            x2=samples(g,h,m==OLD)[-1]
            torch.testing.assert_close(x2[o<=split],x[o<=split],rtol=0,atol=0)
            for model in MASKS:
                cols=[]
                for j in SEEDS:
                    col=f'{model}_{j}'
                    cols.append(col)
                    nn=Lookback(model)
                    nn.load_state_dict(torch.load(dest/f'h{h}_{col}.pt',map_location='cpu',weights_only=True))
                    nn.eval()
                    with torch.no_grad():
                        p=nn(x[stop:]).numpy()*y[:a].mean()
                        w=nn.weights(x[stop:]).numpy()
                    np.testing.assert_allclose(sd[col],p,atol=1e-5,rtol=2e-6)
                    np.testing.assert_allclose(sd[[col+'_'+k for k in ['recent','middle','old']]],w,atol=1e-6)
                    count+=1
                np.testing.assert_allclose(day[model],sd[cols].mean(axis=1),rtol=2e-7)
            for r in s[(s.market==m)&(s.h==h)].itertuples():
                d=day.loc[r.first:r.last]
                err=d.actual-d[r.model]
                assert len(err)==r.n
                np.testing.assert_allclose([r.MSE,r.RMSE,r.MAE],[(err**2).mean(),np.sqrt((err**2).mean()),err.abs().mean()])
    assert len(s)==16*11+2*9 and count==60
    print('OK:',len(s),'scores,',count,'mask models, 10 origin and causality checks')
if __name__=='__main__':run()
