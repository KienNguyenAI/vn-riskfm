"""Append recent observations to separate benchmark files. Do not replace project data."""
from pathlib import Path
import requests
import pandas as pd
import numpy as np
from datetime import datetime,timezone
BASE=Path(__file__).resolve().parent
OUT=BASE/'data_cache'
OUT.mkdir(exist_ok=True)
START='2026-11-13'
END='2026-12-18'
def stamp(d):
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp())
def fetch(name):
    url='https://query1.finance.yahoo.com/v8/finance/chart/'
    headers={'User-Agent':'Mozilla/5.0'}
    if name=='vn30':
        js=requests.get('https://iboard-api.ssi.com.vn/statistics/charts/history',
          params={'resolution':'1D','symbol':'VN30','from':stamp('2026-01-01'),'to':stamp('2026-12-31T23:59:59')},
          headers=headers,timeout=15)
        js.raise_for_status()
        obj=js.json()['data']
        ts=obj['t']
        val=obj['c']
        zone='Asia/Ho_Chi_Minh'
    else:
        js=requests.get(url+('%5EGSPC' if name=='sp500' else '%5EVIX'),
                     params={'range':'3mo','interval':'1d'},headers=headers,timeout=15)
        js.raise_for_status()
        obj=js.json()['chart']['result'][0]
        ts=obj['timestamp']
        zone=obj['meta']['exchangeTimezoneName']
        val=obj['indicators']['adjclose'][0]['adjclose']
    ix=pd.to_datetime(np.asarray(ts,dtype='int64'),unit='s',utc=True).tz_convert(zone).normalize().tz_localize(None)
    s=pd.Series(val,index=ix,dtype=float).sort_index().loc[:END]
    assert s.index.is_unique and s.gt(0).all()
    return s
def main(name):
    path=OUT/(name+'.csv')
    if path.exists():
        print(name,'cached');return
    oldfile='vn30_index' if name=='vn30' else name
    old=pd.read_csv(BASE.parents[1]/'data'/'raw'/(oldfile+'.csv'),index_col='date',parse_dates=True)
    old=old['close' if name=='vn30' else 'adj_close'].loc[:START]
    try:
        s=fetch(name)
        common=s.index.intersection(old.index)[-15:]
        assert len(common)>=10 and common[-1]==pd.Timestamp(START)
        np.testing.assert_allclose(s.loc[common],old.loc[common],rtol=2e-5)
        extra=s.loc[s.index>START]
        assert len(extra)>0
        extra.to_csv(path,header=['value'],index_label='date')
        print(name,len(extra),extra.index.min(),extra.index.max())
    except Exception as e:
        print(name,'extension unavailable:',type(e).__name__,str(e)[:200])
if __name__=='__main__':
    for name in ['sp500','vix','vn30']:main(name)
