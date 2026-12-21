"""Train S&P 500 / VN30 candidates. Test losses are never used in this module."""
from pathlib import Path
import sys,copy
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import variance_paths,load,pd,np,torch,DATA
from networks import EGInformer,Recurrent,SEEDS,L,nn,F
torch.set_num_threads(1)
RES=HERE/'results'
NAMES=['EGARCH_Informer','GRU_EG','LSTM_EG','GRU','TCN','MultiTCN_GRU','Haar_TCN','Patch','Inverted','MoE']

def feed(market):
    raw=load(market)
    raw=raw[['close','r','vix','vix_date']]
    def new(k):
        return pd.read_csv(HERE/'data_cache'/(k+'.csv'),index_col='date',parse_dates=True).value
    close=pd.concat([raw.close,new(market)])
    vix=pd.concat([pd.read_csv(DATA/'vix.csv',index_col='date',parse_dates=True).adj_close.loc[:'2026-11-13'],new('vix')])
    assert close.index.is_unique and close.index.is_monotonic_increasing
    assert vix.index.is_unique and vix.index.is_monotonic_increasing
    add=close.to_frame('close')
    add['r']=100*np.log(close).diff()
    add=add.loc[add.index>raw.index[-1]].copy()
    j=vix.index.searchsorted(add.index,side='right' if market=='sp500' else 'left')-1
    add['vix']=vix.values[j]
    add['vix_date']=vix.index[j]
    f=pd.concat([raw,add])
    assert (f.vix_date<=f.index).all()
    if market=='vn30':assert (f.vix_date<f.index).all()
    f,_=variance_paths(f)
    old=pd.read_csv(HERE.parent/'results'/market/'inputs.csv',index_col='date',parse_dates=True)
    assert old.index.equals(f.index[:len(old)])
    for col in ['r','vix','GARCH1','EGARCH1','GARCH5','EGARCH5']:
        np.testing.assert_allclose(old[col],f.loc[old.index,col],rtol=1e-8,atol=1e-9)
    return f

def design(f,h):
    ix=f.index[L-1+h:]
    origin=f.index[L-1:-h]
    cut,rank,stop=[ix.searchsorted(str(year)+'-01-01') for year in (2022,2023,2024)]
    a,b,c=[ix.searchsorted(origin[t],side='right') for t in (cut,rank,stop)]
    assert (cut-a,rank-b,stop-c)==(h-1,)*3
    assert ix[a-1]<=origin[cut] and ix[b-1]<=origin[rank] and ix[c-1]<=origin[stop]
    y=f.r.loc[ix].values**2
    return ix,origin,y,(a,cut,b,rank,c,stop)

def sequences(f,h):
    ix,origin,y,(a,*_)=design(f,h)
    def norm(d):
        tr=d.loc[:origin[a-1]]
        z=(d-tr.mean())/tr.std(ddof=0)
        seq=np.lib.stride_tricks.sliding_window_view(z.to_numpy(),L,axis=0)[:len(ix)].transpose(0,2,1)
        np.testing.assert_allclose(seq[:,-1,:],z.loc[origin])
        assert np.isfinite(seq).all()
        return torch.tensor(seq.copy(),dtype=torch.float32)
    return norm(f[['r','EGARCH1','vix']]),norm(f.assign(mag=f.r.abs())[['r','mag','vix']])

class Causal(nn.Module):
    def __init__(self,i,o,k,d=1):
        super().__init__()
        self.c=nn.Conv1d(i,o,k,dilation=d)
        self.left=(k-1)*d
    def forward(self,x):
        return F.gelu(self.c(F.pad(x,(self.left,0))))

class ConvNet(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='MultiTCN_GRU':
            self.scales=nn.ModuleList([Causal(3,5,k) for k in (2,5,11)])
            self.gru=nn.GRU(15,16,batch_first=True)
        else:
            self.layers=nn.Sequential(Causal(9 if kind=='Haar_TCN' else 3,16,3),
                Causal(16,16,3,2),nn.Dropout(.1),Causal(16,16,3,4),Causal(16,16,3,8))
        self.proj=nn.Linear(16,1)
    def forward(self,x):
        x=x.transpose(1,2)
        if self.kind=='MultiTCN_GRU':
            z=torch.cat([op(x) for op in self.scales],1).transpose(1,2)
            h=self.gru(z)[0][:,-1]
        else:
            if self.kind=='Haar_TCN':
                # Two undecimated causal Haar scales, entirely inside the observed window.
                lag=F.pad(x,(1,0),mode='replicate')[:,:,:-1]
                avg=(x+lag)/2
                lag2=F.pad(avg,(2,0),mode='replicate')[:,:,:-2]
                x=torch.cat([(x-lag)/2,(avg-lag2)/2,(avg+lag2)/2],dim=1)
            h=self.layers(x)[:,:,-1]
        return F.softplus(self.proj(h).flatten())

class Attention(nn.Module):
    """Small patch-token and variable-token encoders, not exact paper replicas."""
    def __init__(self,kind):
        super().__init__()
        self.patch=kind=='Patch'
        self.embedding=nn.Linear(12 if self.patch else L,16)
        self.pos=nn.Parameter(torch.randn(1,7 if self.patch else 3,16)*.02)
        self.enc=nn.TransformerEncoderLayer(16,2,32,.1,batch_first=True)
        self.out=nn.Linear(16,1)
    def forward(self,x):
        seq=x.unfold(1,4,3).flatten(2) if self.patch else x.transpose(1,2)
        z=self.enc(self.embedding(seq)+self.pos)
        return F.softplus(self.out(z.mean(1)).flatten())

class Mixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(k*3,12),nn.GELU(),nn.Linear(12,1),
                                                       nn.Softplus()) for k in (2,5,L)])
        self.gate=nn.Sequential(nn.Linear(6,8),nn.Tanh(),nn.Linear(8,3))
    def forward(self,x):
        p=torch.cat([op(x[:,-k:].flatten(1)) for op,k in zip(self.experts,[2,5,L])],dim=1)
        w=self.gate(torch.cat([x[:,-1],x.mean(1)],1)).softmax(-1)
        return (p*w).sum(1)

def model(kind):
    if callable(kind):return kind()
    if kind=='EGARCH_Informer':return EGInformer()
    if kind in ('GRU_EG','LSTM_EG','GRU'):return Recurrent(kind.split('_')[0])
    if kind in ('TCN','Haar_TCN','MultiTCN_GRU'):return ConvNet(kind)
    if kind in ('Patch','Inverted'):return Attention(kind)
    assert kind=='MoE'
    return Mixture()

def learn(kind,seed,x,y,split):
    a,cut,b,rank,c,stop=split
    torch.manual_seed(seed)
    m=model(kind)
    opt=torch.optim.Adam(m.parameters(),lr=.004)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=4,factor=.5)
    scale=y[:a].mean()
    target=torch.tensor(y/scale,dtype=torch.float32)
    best=np.inf
    for e in range(1,51):
        m.train()
        for batch in torch.randperm(a).split(256):
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(m(x[batch]),target[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),2.)
            opt.step()
        m.eval()
        with torch.no_grad():v=F.mse_loss(m(x[cut:b]),target[cut:b]).item()
        sched.step(v)
        if v<best:
            best,pos,weights=v,e,copy.deepcopy(m.state_dict())
        if e-pos>=12:break
    m.load_state_dict(weights)
    with torch.no_grad():
        pred=torch.cat([m(z) for z in x[rank:].split(256)]).numpy()*scale
    assert np.isfinite(pred).all() and pred.min()>0
    return pred,pos,best*scale**2

def train(market,h):
    dest=RES/market
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'h{h}_nets.csv'
    log=dest/f'h{h}_epochs.csv'
    f=feed(market)
    if h==1:f.to_csv(dest/'inputs.csv',index_label='date')
    ix,origin,y,parts=design(f,h)
    a,cut,b,rank,c,stop=parts
    print(market,h,parts,flush=True)
    xe,x=sequences(f,h)
    p=pd.DataFrame(index=ix[rank:])
    logs=[]
    for k in NAMES:
        features=xe if k in NAMES[:3] else x
        for seed in SEEDS:
            pred,e,score=learn(k,seed,features,y,parts)
            p[k+'_'+str(seed)]=pred
            logs.append(dict(model=k,seed=seed,epoch=e,train_end=ix[a-1],val_start=ix[cut],
                             val_end=ix[b-1],rank_start=ix[rank],rank_end=ix[c-1],val_mse=score))
        p.to_csv(path,index_label='date')
        pd.DataFrame(logs).to_csv(log,index=False)
        print(market,h,k,[row['epoch'] for row in logs[-3:]],flush=True)

if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]))
