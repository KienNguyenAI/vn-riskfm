"""Fit classical models, lock a list on US validation, then score any market."""
from learn import np,pd,RES,NAMES,SEEDS,design
from run import linear
from evaluate import nw
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,HistGradientBoostingRegressor
import json,sys
from threadpoolctl import threadpool_limits
LOCK=RES/'shortlist.json'
MIX=['Equal4','Recent4','State4']

def basic(f,h):
    ix,o,y,(a,cut,b,rank,c,stop)=design(f,h)
    r=f.r
    v=r*r
    vol=pd.DataFrame({str(k):v.rolling(k).mean() for k in (1,5,22)})
    p=pd.DataFrame(index=ix)
    p['previous']=v.loc[o].values
    p['mean22']=vol['22'].loc[o].values
    p['EWMA']=v.ewm(alpha=.06,adjust=False).mean().loc[o].values
    for name in ['GARCH','EGARCH']:
        p[name]=f[name+str(h)].loc[o].values
    p['HAR']=linear(vol.loc[o].values,y,a)
    # Separate tabular family, without GARCH/HAR forecasts. Use only observations <= t.
    x=pd.DataFrame(dict(ret=r,vix=f.vix,vixchange=f.vix.diff(),absret=r.abs()))
    for k in [2,5,10,22]:
        x['move'+str(k)]=r.rolling(k).sum()
        x['sigma'+str(k)]=r.rolling(k).std(ddof=0)
        x['down'+str(k)]=r.clip(upper=0).pow(2).rolling(k).mean()
        x['max'+str(k)]=r.abs().rolling(k).max()
    x=x.loc[o].values
    assert np.isfinite(x).all()
    p['Ridge']=linear(x,y,a,.05)
    for name,m in [
        ('RF',RandomForestRegressor(n_estimators=150,min_samples_leaf=32,max_features=.7,random_state=29,n_jobs=2)),
        ('ExtraTrees',ExtraTreesRegressor(n_estimators=150,min_samples_leaf=32,max_features=.7,random_state=29,n_jobs=2)),
        ('HistGB',HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,learning_rate=.04,
                                      min_samples_leaf=40,l2_regularization=10,early_stopping=False,random_state=29))]:
        with threadpool_limits(limits=1):
            m.fit(x[:a],y[:a])
            p[name]=np.maximum(m.predict(x),1e-6)
    state=vol['22'].rolling(252,min_periods=1).rank(pct=True)
    meta=pd.DataFrame({'origin':o,'actual':y,'state':state.loc[o].values},index=ix)
    return meta.iloc[rank:],p.iloc[rank:],c-rank,stop-rank

def build(market,h):
    out=RES/market
    f=pd.read_csv(out/'inputs.csv',index_col='date',parse_dates=True)
    d,p,end,start=basic(f,h)
    net=pd.read_csv(out/f'h{h}_nets.csv',index_col='date',parse_dates=True)
    assert p.index.equals(net.index)
    for name in NAMES:
        p[name]=net[[name+'_'+str(s) for s in SEEDS]].mean(axis=1)
    assert len(p.columns)==20 and (p>=0).all().all() and np.isfinite(p.values).all()
    assert d.index[end-1]<=d.origin.iloc[start] and d.index[end]>d.origin.iloc[start]
    d.join(p).to_csv(out/f'h{h}_base.csv',index_label='date')
    return d,p,end,start

def metrics(d,p):
    err=p.sub(d.actual,axis=0)
    m=(err**2).mean()
    v=pd.DataFrame({'rmse':np.sqrt(m),'mae':err.abs().mean(),'mse':m})
    v['rmse_decimal']=v.rmse/1e4
    v['mae_decimal']=v.mae/1e4
    v['mse_decimal']=v.mse/1e8
    v.index.name='model'
    return v.sort_values(['rmse','mae'])

def selection(market):
    val=[]
    picks={}
    for h in (1,5):
        d,p,end,start=build(market,h)
        t=metrics(d.iloc[:end],p.iloc[:end])
        t['rank']=range(1,len(t)+1)
        t['h']=h
        t['n']=end
        t['last']=d.index[end-1]
        val.append(t)
        picks[str(h)]=list(t.index[:4])
    pd.concat(val).to_csv(RES/market/'validation.csv')
    if market=='sp500':
        if LOCK.exists():
            assert picks==json.loads(LOCK.read_text()),'New ranking differs. Use a separate run directory.'
        else:
            LOCK.write_text(json.dumps(picks,indent=2))
        print('Locked on US validation',picks)
    else:
        print('VN30: keeping US shortlist',json.loads(LOCK.read_text()))

def ensemble(d,p,start,names):
    hist=p[names].values
    obs=d.actual.values
    loss=(hist-obs[:,None])**2
    z=d.state.values
    result=[]
    for j in range(start,len(p)):
        end=d.index.searchsorted(d.origin.iloc[j],side='right')
        left=max(0,end-252)
        assert left<end<=j and d.index[end-1]<=d.origin.iloc[j]<d.index[end]
        age=.5**(np.arange(end-left-1,-1,-1)/63)
        row={'Equal4':hist[j].mean(),'last_label':d.index[end-1]}
        for tag,w in [('Recent4',age),('State4',age*np.exp(-4*np.abs(z[left:end]-z[j])))]:
            score=np.average(loss[left:end],axis=0,weights=w)
            weight=1/np.maximum(score,1e-10)
            weight=.75*weight/weight.sum()+.25/4
            row[tag]=weight@hist[j]
            if tag=='State4':row.update({'w_'+n:v for n,v in zip(names,weight)})
        result.append(row)
    return pd.DataFrame(result,index=p.index[start:])

def evaluate(market):
    out=RES/market
    picks=json.loads(LOCK.read_text())
    scores,tests=[],[]
    for h in (1,5):
        q=pd.read_csv(out/f'h{h}_base.csv',index_col='date',parse_dates=['date','origin'])
        d=q[['origin','actual','state']]
        p=q.drop(columns=d.columns)
        start=d.index.searchsorted('2024-01-01')
        mix=ensemble(d,p,start,picks[str(h)])
        ds=d.iloc[start:]
        ds.join(p).join(mix).to_csv(out/f'h{h}_daily.csv',index_label='date')
        allp=p.iloc[start:].join(mix[MIX])
        for label,first,last in [('2024','2024-01-01','2024-12-31'),
                  ('extension','2025-01-01','2026-11-13'),('new','2026-11-16','2026-12-18')]:
            v=ds.loc[first:last]
            z=allp.loc[v.index]
            assert len(z)>0 and z.notna().all().all()
            table=metrics(v,z)
            table['rank']=range(1,len(table)+1)
            table['n']=len(v)
            table['h']=h
            table['period']=label
            table['first']=v.index[0]
            table['last']=v.index[-1]
            table['selected']=table.index.isin(picks[str(h)])
            scores.append(table)
            print(market,h,label,'best',table.index[0],round(table.rmse.iloc[0],4),
                  'State4',round(table.loc['State4','rmse'],4),'paper',round(table.loc['EGARCH_Informer','rmse'],4))
            loss=z.sub(v.actual,axis=0)**2
            for key in ['State4',picks[str(h)][0]]:
                for ref in z.columns:
                    if key==ref:continue
                    stat=nw(loss[key]-loss[ref]) if len(v)>=100 else {}
                    tests.append(dict(period=label,h=h,model=key,ref=ref,n=len(v),
                        rmse_gain_pct=100*(1-table.loc[key,'rmse']/table.loc[ref,'rmse']),**stat))
    pd.concat(scores).to_csv(out/'scores.csv')
    pd.DataFrame(tests).to_csv(out/'tests.csv',index=False)

if __name__=='__main__':
    cmd,market=sys.argv[1:]
    assert market in ('sp500','vn30') and cmd in ('select','score')
    if cmd=='select':selection(market)
    else:evaluate(market)
