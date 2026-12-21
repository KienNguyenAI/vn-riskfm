"""Post-hoc training-duration probe, never used to select a test winner."""
from train import OUT,MARKETS,OLD,load,samples,SEEDS,torch,pd,np,Lookback,nn
from diagnose import DEST,gain
import torch.nn.functional as F

def run(m,h):
    f=load(m)
    ix,origin,y,(a,cut,b,rank,c,stop),_,x=samples(f,h,False)
    ep=pd.read_csv(OUT/m/'epochs.csv')
    ep=ep[(ep.h==h)&(ep.model=='Adaptive')].set_index('seed')
    day=pd.read_csv(OUT/m/f'h{h}_daily.csv',index_col='date',parse_dates=True)
    seeddata=pd.read_csv(OUT/m/f'h{h}_seeds.csv',index_col='date',parse_dates=True)
    assert day.index.equals(ix[stop:])
    scale=y[:a].mean()
    target=torch.tensor(y/scale,dtype=torch.float32)
    epochs=['selected','5','10','20','30']
    pred={e:[] for e in epochs}
    logs=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Lookback('Adaptive')
        opt=torch.optim.Adam(net.parameters(),lr=.004)
        sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=4,factor=.5)
        for e in range(1,31):
            net.train()
            for batch in torch.randperm(a).split(256):
                opt.zero_grad(set_to_none=True)
                loss=F.mse_loss(net(x[batch]),target[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
            net.eval()
            with torch.no_grad():
                v=F.mse_loss(net(x[cut:b]),target[cut:b]).item()
                sched.step(v)
                logs.append(dict(market=m,h=h,seed=seed,epoch=e,val_mse=v*scale**2,
                     train_mse=F.mse_loss(net(x[:a]),target[:a]).item()*scale**2,
                     selected=e==ep.at[seed,'epoch']))
                if e==ep.at[seed,'epoch'] or str(e) in pred:
                    p=net(x[stop:]).numpy()*scale
                    w=net.weights(x[:a]).mean(0)
                    ff=22*w/net.lengths
                    locked=net.head((x[stop:]*ff[net.bins,None]).flatten(1)).flatten().numpy()*scale
                    ww=net.weights(x[stop:])[:,0].numpy()
                    if e==ep.at[seed,'epoch']:
                        np.testing.assert_allclose(p,seeddata[f'Adaptive_{seed}'],atol=1e-5,rtol=2e-6)
                        pred['selected'].append([p,locked,ww])
                    if str(e) in pred:pred[str(e)].append([p,locked,ww])
    rows=[]
    for label in epochs:
        p,locked,ww=np.mean(np.asarray(pred[label],dtype=float),axis=0)
        for period,mask in [('2024',day.index.year==2024),('2025-26',day.index.year>2024)]:
            err=lambda a:(np.array(a)[mask]-day.actual.values[mask])**2
            rows.append(dict(market=m,h=h,period=period,epoch=label,
                 RMSE=np.sqrt(err(p).mean()),vs_frozen=gain(err(p),err(locked)),vs_egarch=gain(err(p),err(day.EGARCH)),
                 vs_selected=gain(err(p),err(day.Adaptive)),recent_sd=ww[mask].std(),
                 abs_change_pct=100*np.mean(abs(p[mask]-locked[mask]))/locked[mask].mean()))
    print(m,h,'checked',flush=True)
    return rows,logs

if __name__=='__main__':
    r=[];l=[]
    for m in MARKETS:
        if m==OLD:continue
        for h in [1,5]:
            rows,logs=run(m,h)
            r.extend(rows);l.extend(logs)
    d=pd.DataFrame(r)
    hist=pd.DataFrame(l)
    d.to_csv(DEST/'epochs.csv',index=False)
    hist.to_csv(DEST/'curves.csv',index=False)
    print(d.groupby('epoch',sort=False).agg({'vs_selected':['median',lambda x:sum(x>0)],'vs_frozen':['median',lambda x:sum(x>0)],'vs_egarch':lambda x:sum(x>0),'abs_change_pct':'median','recent_sd':'median'}).round(4))
    print(hist[hist.selected].epoch.describe())
