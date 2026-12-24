"""Two further initializations of the GRU component only, same sampled rows."""
from screen import *
d=pd.read_parquet(out/'keys.parquet')
dates=np.sort(d.Date.unique())
dateid=np.searchsorted(dates,d.Date.values)
x=np.load(out/'x.npy',mmap_mode='r')
for j in range(30):
    rel=dateid-63*j
    ids=np.where((rel>=0)&(rel<567))[0]
    xx=torch.tensor(x[ids],device='cuda')
    yy=torch.tensor(d[TARGET].values[ids],device='cuda',dtype=torch.float32)
    tr,va,te=[torch.tensor(np.where((rel[ids]>=a)&(rel[ids]<b))[0],device='cuda') for a,b in [(0,428),(428,504),(504,567)]]
    for seed in [1,2]:
        path=cache/f'GRU_{seed}_{j:02}.parquet'
        if path.exists():continue
        p,step=fit('GRU',xx,yy,tr,va,te,seed)
        f=d.iloc[ids[te.cpu().numpy()]][['Date','ticker',TARGET]].copy()
        f['GRU']=p
        f['step']=step
        f.to_parquet(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
    del xx,yy
    print(j,flush=True)
