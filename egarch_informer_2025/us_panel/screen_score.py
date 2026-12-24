"""Score common blocks only. Recheck previous seed 0 against existing metrics."""
from pathlib import Path
import numpy as np,pandas as pd,sys,time
from scipy.stats import spearmanr
root=Path(__file__).resolve().parents[2]
out=root/'data/panel_runs'
cache=out/'screen'
dest=Path(__file__).parent/'results'
folder=dest/'screen'
folder.mkdir(exist_ok=True)
Y='target_fwd_vol_5'
nets='EGARCH_Informer GRU_EG LSTM_EG GRU TCN MultiTCN_GRU Haar_TCN Patch Inverted MoE Adaptive Static MLP2 MLP5 MLP22'.split()
keys=pd.read_parquet(out/'keys.parquet')
keys['EGARCH']=np.load(out/'eg5.npy')
x=np.load(out/'x.npy',mmap_mode='r')
w=.94**np.arange(21,-1,-1)
keys['EWMA22']=np.sqrt((x[:,:,0]**2)@(w/w.sum())*252)
audit=pd.read_csv(dest/'audit_0.csv',parse_dates=['cut','end','last_dev_label'])
def block(j):
    a=audit.iloc[j]
    d=keys.loc[keys.Date.between(a.cut,a.end),['Date','ticker',Y,'EGARCH','EWMA22']].copy().reset_index(drop=True)
    base=['Date','ticker',Y]
    def read(path):
        f=pd.read_parquet(path)
        assert f[base].equals(d[base]),path
        return f
    assert not d.duplicated(base[:2]).any() and len(d)==a.rows
    lin=read(out/f'linear_{j:02}.parquet')
    for k in ['Persistence','HAR','Ridge','Ridge_state']:d[k]=lin[k]
    rg=read(out/f'rg_0_{j:02}.parquet')
    d['RG-ResMoE']=rg.residual_pred
    d['MLP-S']=rg.MLP_S
    d['MoE_original']=read(out/f'moe_0_{j:02}.parquet').MoE_2522
    for k in nets:
        f=read(cache/f'{k}_{j:02}.parquet')
        d[k]=f[k]
    return compute(d,j)

def compute(d,j):
    a=audit.iloc[j]
    names=d.columns[3:].tolist()
    assert np.isfinite(d[names]).all().all()
    t=d.Date
    y=d[Y]
    r=d[[Y]+names].groupby(t).rank()
    c=r-r.groupby(t).transform('mean')
    ss=c.pow(2).groupby(t).sum()
    xy=c[names].mul(c[Y],axis=0).groupby(t).sum()
    ic=xy/(ss[names].mul(ss[Y],axis=0)**.5)
    if j in (0,14,29):
        sample=d[d.Date==a.cut]
        for k in names:
            np.testing.assert_allclose(spearmanr(sample[Y],sample[k]).statistic,ic.loc[a.cut,k],atol=1e-9)
    assert np.isfinite(ic).all().all()
    frames=[]
    for k in names:
        v=d[k]
        ratio=(y.clip(lower=1e-4)/v.clip(lower=1e-4))**2
        b=pd.DataFrame(dict(n=1,sy=y,sy2=y*y,sse=(y-v)**2,sq=ratio-np.log(ratio)-1)).groupby(t).sum()
        b['IC']=ic[k]
        b['model']=k
        b['block']=j
        b['safe']=(b.index>a.last_dev_label)&(np.arange(len(b))>=5)
        frames.append(b.reset_index())
    return pd.concat(frames,ignore_index=True)

def summary(df):
    rows=[]
    for k,g in df.groupby('model'):
        n=g.n.sum()
        rows.append(dict(model=k,n=n,days=len(g),IC=g.IC.mean(),RMSE=np.sqrt(g.sse.sum()/n),
            R2=1-g.sse.sum()/(g.sy2.sum()-g.sy.sum()**2/n),ICIR=g.IC.mean()/g.IC.std(ddof=0),QLIKE=g.sq.sum()/n))
    return pd.DataFrame(rows).set_index('model').sort_values('RMSE')

if __name__=='__main__':
    frames=[]
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 30
    for j in range(limit):
        while not all((cache/f'{k}_{j:02}.parquet').exists() for k in nets):
            time.sleep(3)
        z=block(j)
        frames.append(z)
        z.to_csv(cache/f'daily_{j:02}.csv',index=False)
        s=summary(pd.concat(frames,ignore_index=True))
        s.to_csv(cache/'interim.csv')
        print(j, s.index[0],round(s.RMSE.min(),5),flush=True)
    if limit==30:
        z=pd.concat(frames,ignore_index=True)
        assert len(s)==24 and s.days.eq(1890).all() and s.n.eq(1926926).all()
        ref=pd.read_csv(dest/'per_seed.csv').query("scope=='paper' and seed==0").set_index('model').rename(index={'MoE 2/5/22':'MoE_original'})
        for col in ['IC','ICIR','RMSE','R2','QLIKE']:
            np.testing.assert_allclose(s.loc[ref.index,col],ref[col],rtol=1e-7)
        s.to_csv(folder/'all.csv')
        summary(z[z.safe]).to_csv(folder/'boundary.csv')
        pd.concat({yr:summary(g) for yr,g in z.groupby(z.Date.dt.year)},names=['year']).to_csv(folder/'yearly.csv')
        pd.concat({j:summary(g) for j,g in z.groupby('block')},names=['block']).to_csv(folder/'blocks.csv')
        print(s.round(5))
