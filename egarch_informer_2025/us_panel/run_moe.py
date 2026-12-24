"""Train the project's Mixture on the official windows, pooling stocks."""
from run_rg import out,pd,np,torch,windows,TARGET,root,sys,time
import copy
sys.path.insert(0,str(root/'egarch_informer_2025'/'benchmark'))
from learn import Mixture
from torch.nn.functional import mse_loss
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
def fit(x,y,train,val,test,seed):
    torch.manual_seed(seed)
    net=Mixture().to(DEVICE)
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    tx=torch.as_tensor(x[train],device=DEVICE)
    vx=torch.as_tensor(x[val],device=DEVICE)
    mu=tx[:,-1].mean(0)
    sd=tx[:,-1].std(0,unbiased=False).clamp_min(1e-8)
    tx.sub_(mu).div_(sd)
    vx.sub_(mu).div_(sd)
    scale=y[train].mean()
    ty=torch.as_tensor(y[train]/scale,device=DEVICE,dtype=torch.float32)
    vy=torch.as_tensor(y[val]/scale,device=DEVICE,dtype=torch.float32)
    best=np.inf
    for e in range(1,2001):
        opt.zero_grad(set_to_none=True)
        loss=mse_loss(net(tx),ty)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if e%5==0:
            with torch.no_grad():v=mse_loss(net(vx),vy).item()
            if v<best:best,weights,epoch=v,copy.deepcopy(net.state_dict()),e
            if e-epoch>=50:break
    net.load_state_dict(weights)
    with torch.no_grad():
        z=(torch.as_tensor(x[test],device=DEVICE)-mu)/sd
        pred=net(z).cpu().numpy()*scale
        w=net.gate(torch.cat([z[:,-1],z.mean(1)],1)).softmax(-1).mean(0).cpu().numpy()
    assert np.isfinite(pred).all() and pred.min()>0
    return pred,epoch,w

def run(seed):
    d=pd.read_parquet(out/'keys.parquet')
    x=np.load(out/'x.npy',mmap_mode='r')
    assert len(x)==len(d)
    dates=np.sort(d.Date.unique())
    y=d[TARGET].to_numpy()
    for j,start,cut,end in windows(d):
        path=out/f'moe_{seed}_{j:02}.parquet'
        if path.exists():continue
        t=time.time()
        split=dates[j*63+int(504*.85)]
        tr=(d.Date>=start)&(d.Date<split)
        va=(d.Date>=split)&(d.Date<cut)
        te=(d.Date>=cut)&(d.Date<end)
        p,epoch,w=fit(x,y,tr.values,va.values,te.values,seed)
        block=d.loc[te,['Date','ticker',TARGET]].copy()
        block['MoE_2522']=p
        block['epoch']=epoch
        for k,v in zip((2,5,22),w):block['weight_'+str(k)]=v
        block.to_parquet(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
        print('MoE',seed,j,epoch,round(time.time()-t,1),'s',flush=True)
if __name__=='__main__':
    for seed in sys.argv[1:] or ['0']:run(int(seed))
