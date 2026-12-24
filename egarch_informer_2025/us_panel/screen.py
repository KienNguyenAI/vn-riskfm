"""Common-budget panel screening, one seed, all full test blocks."""
from run_rg import root,out,torch,pd,np,sys,time,TARGET,windows
import copy
sys.path.insert(0,str(root/'egarch_informer_2025/adaptive'))
from train import Lookback,MASKS,FIXED
from learn import model,NAMES
torch.backends.cuda.matmul.allow_tf32=True
torch.set_num_threads(1)
cache=out/'screen'
cache.mkdir(exist_ok=True)
def fit(name,x,y,tr,va,te,seed=0):
    torch.manual_seed(seed)
    net=(Lookback(name) if name in MASKS+FIXED else model(name)).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.004,fused=True)
    mu=x[tr,-1].mean(0)
    sd=x[tr,-1].std(0,unbiased=False).clamp_min(1e-8)
    scale=y[tr].mean()
    # Same training rows for all models. No replacement within a block.
    ids=tr[torch.randperm(len(tr),device='cuda',generator=torch.Generator(device='cuda').manual_seed(0))[:131072]]
    vx=(x[va]-mu)/sd
    vy=y[va]/scale
    best=float('inf')
    for i,batch in enumerate(ids.split(1024),1):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss=(net((x[batch]-mu)/sd)-y[batch]/scale).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if i%32==0:
            net.eval()
            with torch.no_grad():
                p=torch.cat([net(z) for z in vx.split(4096)])
                err=(p-vy).square().mean().item()
                if err<best:
                    best,step,state=err,i,copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    with torch.no_grad():
        pred=torch.cat([net(z) for z in ((x[te]-mu)/sd).split(4096)]).cpu().numpy()*scale.item()
    assert np.isfinite(pred).all() and pred.min()>0
    return pred,step

if __name__=='__main__':
    d=pd.read_parquet(out/'keys.parquet')
    dates=np.sort(d.Date.unique())
    x=torch.tensor(np.load(out/'x.npy'),device='cuda')
    xe=x.clone()
    xe[:,:,1]=torch.tensor(np.load(out/'eg1.npy'),device='cuda')
    y=torch.tensor(d[TARGET].values,device='cuda',dtype=torch.float32)
    dateid=torch.tensor(np.searchsorted(dates,d.Date.values),device='cuda')
    names=sys.argv[1:] or NAMES+MASKS+FIXED
    for j,start,cut,end in windows(d):
        t=time.time()
        rel=dateid-63*j
        tr,va,te=[torch.where((rel>=a)&(rel<b))[0] for a,b in [(0,428),(428,504),(504,567)]]
        assert len(tr)>=131072
        for k in names:
            path=cache/f'{k}_{j:02}.parquet'
            if path.exists():continue
            p,step=fit(k,xe if k in NAMES[:3] else x,y,tr,va,te)
            f=d.iloc[te.cpu().numpy()][['Date','ticker',TARGET]].copy()
            f[k]=p
            f['step']=step
            f.to_parquet(path.with_suffix('.tmp'),index=False)
            path.with_suffix('.tmp').replace(path)
            if j==0:print(k,step,round(time.time()-t,2),flush=True)
        print('block',j,round(time.time()-t,2),flush=True)
