"""Run the official rolling fitter one window at a time, saving the frozen MLP too."""
from pathlib import Path
import sys,os,time
root=Path(__file__).resolve().parents[2]
repo=root/'data'/'rg_resmoe'
out=root/'data'/'panel_runs'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(repo/'src'))
import train_rg_resmoe as rg
from walk_forward import FEATURES,TARGET,PROCESSED_DIR
from train_rg_resmoe import pd,np,torch
cols=['ticker','Date',TARGET,'fwd_ret_1']+FEATURES+rg.GATE_AUX_FEATURES
def windows(d):
    dates=np.sort(d.Date.unique())
    cuts=dates[504::63]
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        yield j,dates[63*j],a,b
def go(seed):
    print('device',rg.DEVICE,torch.__version__,flush=True)
    d=pd.read_parquet(PROCESSED_DIR/'panel_systemic.parquet',columns=cols)
    print(d.shape,d.ticker.nunique(),d.Date.nunique(),flush=True)
    # Capture base predictions in the author's inference call without changing training.
    original=rg.predict_residual_datadriven
    cache={}
    def capture(base,experts,gate,x,z):
        pred=original(base,experts,gate,x,z)
        with torch.no_grad():
            cache['MLP_S']=base(torch.tensor(x,dtype=torch.float32,device=rg.DEVICE)).cpu().numpy()
        return pred
    rg.predict_residual_datadriven=capture
    for j,start,cut,end in windows(d):
        path=out/f'rg_{seed}_{j:02}.parquet'
        if path.exists():continue
        t=time.time()
        # Include the first next-block date to get exactly one complete 63-day block.
        sub=d[(d.Date>=start)&(d.Date<=end)]
        pred,_,_=rg.run_walk_forward(sub,alpha=1.,seed=seed,residual_lr=.01,hidden=16)
        assert pred.Date.min()==cut and pred.Date.max()<end and pred.Date.nunique()==63
        pred['MLP_S']=cache['MLP_S']
        pred.to_parquet(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
        print('RG',seed,j,len(pred),round(time.time()-t,2),'sec',flush=True)
    rg.predict_residual_datadriven=original
if __name__=='__main__':
    for seed in sys.argv[1:] or ['0']:go(int(seed))
