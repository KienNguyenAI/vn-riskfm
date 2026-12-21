"""Run the locked experiment. No fitting on evaluation labels."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'benchmark'))
from learn import SEEDS,learn,L,Mixture,nn,torch,pd,np,variance_paths,design,sequences,RES
EX=HERE.parent/'experts'/'results'
OUT=HERE/'results'
OLD='sp500_history'
MARKETS=['sp500','vn30','nasdaq','dow',OLD]
MASKS=['Adaptive','Static']
FIXED=['MLP2','MLP5','MLP22']
BASE=['mean22','EWMA','EGARCH','EGARCH_Informer']

class Lookback(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        # Reuse the original initialization of each MLP branch (including RNG order).
        k=int(mode[3:]) if mode in FIXED else L
        self.k=k
        self.head=Mixture().experts[[2,5,22].index(k)]
        if mode in MASKS:
            self.encoder=nn.Sequential(nn.Linear(9,8),nn.Tanh(),nn.Linear(8,3))
            nn.init.zeros_(self.encoder[-1].weight)
            nn.init.zeros_(self.encoder[-1].bias)
            self.register_buffer('lengths',torch.tensor([2.,3.,17.]))
            self.register_buffer('bins',torch.tensor([2]*17+[1]*3+[0]*2))

    def weights(self,x):
        state=torch.cat([x[:,-1],x[:,-5:].mean(1),x.mean(1)],dim=1)
        if self.mode=='Static':state=torch.zeros_like(state)
        return (self.encoder(state)+self.lengths.log()).softmax(1)

    def forward(self,x):
        if self.mode in MASKS:
            factor=L*self.weights(x)/self.lengths
            x=x*factor[:,self.bins,None]
        return self.head(x[:,-self.k:].flatten(1)).flatten()

def backfill():
    import requests
    dest=OUT/OLD
    dest.mkdir(exist_ok=True,parents=True)
    def get(sym):
        path=dest/(sym+'.csv')
        if not path.exists():
            resp=requests.get('https://query1.finance.yahoo.com/v8/finance/chart/%5E'+sym,
                params={'range':'30y','interval':'1d'},headers={'User-Agent':'Mozilla/5.0'},timeout=30)
            resp.raise_for_status()
            obj=resp.json()['chart']['result'][0]
            assert obj['meta']['symbol']==('^'+sym)
            ix=pd.to_datetime(obj['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None)
            z=pd.Series(obj['indicators']['adjclose'][0]['adjclose'],index=ix,dtype=float).loc['1997':'2008']
            if sym=='VIX':z=z.dropna()  # holiday placeholders, verify all trading dates below
            assert z.index.is_unique and z.index.is_monotonic_increasing and z.gt(0).all()
            assert z.index.min()==pd.Timestamp('1997-01-02') and z.index.max()==pd.Timestamp('2008-12-31')
            z.to_csv(path,index_label='date',header=['adj_close'])
        return pd.read_csv(path,index_col='date',parse_dates=True).adj_close
    s=get('GSPC')
    v=get('VIX')
    j=v.index.searchsorted(s.index,side='right')-1
    assert j.min()>=0
    f=pd.DataFrame(dict(close=s,r=np.log(s).diff()*100,vix=v.values[j],vix_date=v.index[j])).iloc[1:]
    assert (f.index==f.vix_date).all()
    retries=[]
    f,log=variance_paths(f,retry_log=retries)
    pd.DataFrame(retries,columns=['start','fit_end','bad_w','bad_a','bad_g','bad_b',
                                  'w','a','g','b']).to_csv(dest/'retries.csv',index=False)
    f.to_csv(dest/'inputs.csv',index_label='date')
    log.to_csv(dest/'filters.csv',index=False)
    print('Historical inputs',len(f),'resets',f.egarch_reset.sum(),flush=True)

def load(m):
    path=(RES if m in MARKETS[:2] else EX if m!=OLD else OUT)/m
    return pd.read_csv(path/'inputs.csv',parse_dates=['date','vix_date'],index_col='date')

def samples(f,h,early):
    ix=f.index[L-1+h:]
    origin=f.index[L-1:-h]
    start=2004 if early else 2022
    cut,rank,stop=[ix.searchsorted(str(z)+'-01-01') for z in range(start,start+3)]
    a,b,c=[ix.searchsorted(origin[j],side='right') for j in (cut,rank,stop)]
    assert (cut-a,rank-b,stop-c)==(h-1,)*3 and ix[a-1]<=origin[cut] and ix[b-1]<=origin[rank]
    parts=(a,cut,b,rank,c,stop)
    y=f.r.loc[ix].values**2
    def norm(d):
        hist=d.loc[:origin[a-1]]
        z=(d-hist.mean())/hist.std(ddof=0)
        window=np.lib.stride_tricks.sliding_window_view(z.to_numpy(),L,axis=0)[:len(ix)].transpose(0,2,1)
        np.testing.assert_allclose(window[:,-1,:],z.loc[origin])
        return torch.tensor(window.copy(),dtype=torch.float32)
    xe=norm(f[['r','EGARCH1','vix']])
    x=norm(f.assign(mag=f.r.abs())[['r','mag','vix']])
    if not early:
        assert design(f,h)[-1]==parts
        for first,second in zip(sequences(f,h),(xe,x)):torch.testing.assert_close(first,second)
    return ix,origin,y,parts,xe,x

def train(m):
    early=m==OLD
    dest=OUT/m
    dest.mkdir(exist_ok=True,parents=True)
    if early and not (dest/'inputs.csv').exists():backfill()
    f=load(m)
    logs=[]
    for h in [1,5]:
        ix,origin,y,parts,xe,x=samples(f,h,early)
        a,cut,b,rank,c,stop=parts
        day=pd.DataFrame(dict(origin=origin[stop:],actual=y[stop:]),index=ix[stop:])
        day['mean22']=f.r.pow(2).rolling(22).mean().loc[day.origin].values
        day['EWMA']=f.r.pow(2).ewm(alpha=.06,adjust=False).mean().loc[day.origin].values
        day['EGARCH']=f['EGARCH'+str(h)].loc[day.origin].values
        if not early:
            src=RES if m in MARKETS[:2] else EX
            base=pd.read_csv(src/m/f'h{h}_base.csv',index_col='date',parse_dates=['date','origin']).loc['2024':]
            ctrl=pd.read_csv(EX/m/f'h{h}_ablation.csv',index_col='date',parse_dates=['date','origin'])
            assert day.origin.equals(base.origin) and day.origin.equals(ctrl.origin)
            for name in ['actual','EGARCH','mean22','EWMA']:
                np.testing.assert_allclose(day[name],base[name])
            for name in ['EGARCH_Informer','MoE','Gate4']+FIXED:day[name]=ctrl[name]
            for name in ['actual','EGARCH','EGARCH_Informer','MoE']:
                np.testing.assert_allclose(day[name],base[name])
        raw=pd.DataFrame(index=day.index)
        for name in MASKS+(FIXED+['EGARCH_Informer'] if early else []):
            columns=[]
            for seed in SEEDS:
                saved=[]
                def build():
                    net=Lookback(name)
                    saved.append(net)
                    return net
                paper=name=='EGARCH_Informer'
                pred,epoch,v=learn(name if paper else build,seed,xe if paper else x,y,parts)
                col=f'{name}_{seed}'
                columns.append(col)
                raw[col]=pred[stop-rank:]
                logs.append([h,name,seed,ix[a-1],ix[cut],ix[b-1],ix[stop],epoch,v])
                if name in MASKS:
                    model=saved[0]
                    torch.save(model.state_dict(),dest/f'h{h}_{col}.pt')
                    with torch.no_grad():
                        weights=model.weights(x[stop:]).numpy()
                    for idx,label in enumerate(['recent','middle','old']):
                        raw[f'{col}_{label}']=weights[:,idx]
            day[name]=raw[columns].mean(axis=1)
            print(m,h,name,'ready',flush=True)
        raw.to_csv(dest/f'h{h}_seeds.csv',index_label='date')
        day.to_csv(dest/f'h{h}_daily.csv',index_label='date')
    pd.DataFrame(logs,columns=['h','model','seed','train_end','val_start','val_end','test_start','epoch','val_mse']).to_csv(dest/'epochs.csv',index=False)

if __name__=='__main__':
    for m in sys.argv[1:] or MARKETS:
        assert m in MARKETS
        train(m)
