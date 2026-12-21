"""Prepare the two additional markets. Local snapshots are pinned for replay."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'benchmark'))
from learn import np,pd,SEEDS,learn,design,sequences,variance_paths,RES
from compare import basic
import requests,hashlib
OUT=HERE/'results'
SYMBOLS={'nasdaq':('IXIC','VXN'),'dow':('DJI','VXD')}

def download(symbol):
    cache=HERE/'sources'
    cache.mkdir(exist_ok=True)
    path=cache/(symbol+'.csv')
    if not path.exists():
        resp=requests.get('https://query1.finance.yahoo.com/v8/finance/chart/%5E'+symbol,
          params={'range':'15y','interval':'1d'},headers={'User-Agent':'Mozilla/5.0'},timeout=30)
        resp.raise_for_status()
        result=resp.json()['chart']['result'][0]
        meta=result['meta']
        assert meta['symbol']=='^'+symbol
        ix=pd.to_datetime(result['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None)
        z=pd.Series(result['indicators']['adjclose'][0]['adjclose'],index=ix,dtype=float)
        z=z.loc['2015-01-01':'2026-12-18']
        assert z.index.is_unique and z.index.is_monotonic_increasing and z.gt(0).all()
        z.to_csv(path,index_label='date',header=['adj_close'])
    return pd.read_csv(path,index_col='date',parse_dates=True).adj_close

def prepare(market):
    out=OUT/market
    out.mkdir(exist_ok=True,parents=True)
    close,index=map(download,SYMBOLS[market])
    assert close.index.difference(index.index).empty
    f=pd.DataFrame({'close':close,'r':100*np.log(close).diff(),'vix':index.reindex(close.index),
                    'vix_date':close.index}).iloc[1:]
    assert f.index[-1]==pd.Timestamp('2026-12-18') and len(f.loc['2024'])==252
    f,params=variance_paths(f)
    f.to_csv(out/'inputs.csv',index_label='date')
    params.to_csv(out/'filters.csv',index=False)
    print(market,len(f),int(f.egarch_reset.sum()),'resets',flush=True)
    logs=[]
    for h in (1,5):
        ix,origin,y,parts=design(f,h)
        a,cut,b,rank,c,stop=parts
        xe,x=sequences(f,h)
        d,p,end,start=basic(f,h)
        assert d.index.equals(ix[rank:])
        pred=pd.DataFrame(index=d.index)
        for name in ('EGARCH_Informer','GRU','MoE'):
            cols=[]
            for seed in SEEDS:
                forecasts,epoch,loss=learn(name,seed,xe if name=='EGARCH_Informer' else x,y,parts)
                key=name+'_'+str(seed)
                pred[key]=forecasts
                cols.append(key)
                logs.append([h,name,seed,ix[a-1],ix[b-1],epoch,loss])
            p[name]=pred[cols].mean(axis=1)
            print(market,h,name,'ready',flush=True)
        d.join(p).to_csv(out/f'h{h}_base.csv',index_label='date')
        pred.to_csv(out/f'h{h}_seeds.csv',index_label='date')
    pd.DataFrame(logs,columns=['h','model','seed','train_end','selection_end','epoch','val_mse']).to_csv(out/'epochs.csv',index=False)

if __name__=='__main__':
    prepare(sys.argv[1])
