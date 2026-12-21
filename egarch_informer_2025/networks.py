"""Independent implementation of Algorithm 1. Encoder adapted from the project's
sp500_pilot. Top-query attention on a short window with exact query ranking.
"""
import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
L=22
SEEDS=(11,29,47)

class SparseEncoder(nn.Module):
    """Top-query ProbSparse attention. Rank queries using all keys for short series."""
    def __init__(self,w):
        super().__init__()
        self.qkv=nn.Linear(w,3*w)
        self.proj=nn.Linear(w,w)
        self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Dropout(.1),nn.Linear(2*w,w))
        self.n1=nn.LayerNorm(w)
        self.n2=nn.LayerNorm(w)

    def forward(self,x):
        b,t,w=x.shape
        q,k,v=self.qkv(x).reshape(b,t,3,2,w//2).permute(2,0,3,1,4).unbind()
        scores=q@k.transpose(-2,-1)/(w//2)**.5
        imp=scores.amax(-1)-scores.mean(-1)
        pick=imp.topk(min(t,8),dim=-1).indices.unsqueeze(-1)
        best=scores.gather(2,pick.expand(-1,-1,-1,t))
        out=v.mean(2,keepdim=True).expand_as(v).scatter(2,pick.expand(-1,-1,-1,w//2),best.softmax(-1)@v)
        h=self.n1(x+self.proj(out.transpose(1,2).reshape(b,t,w)))
        return self.n2(h+self.ff(h))

class EGInformer(nn.Module):
    # Algorithm 1, one decoder query per independently trained horizon.
    def __init__(self,w=16):
        super().__init__()
        self.embed=nn.Linear(3,w)
        self.pos=nn.Parameter(torch.randn(1,L,w)*.02)
        self.enc=SparseEncoder(w)
        self.dec=nn.TransformerDecoderLayer(w,2,2*w,.1,batch_first=True)
        self.query=nn.Parameter(torch.randn(1,1,w)*.02)
        self.out=nn.Linear(w,1)

    def forward(self,x):
        mem=self.enc(self.embed(x)+self.pos)
        h=self.dec(self.query.expand(len(x),1,-1),mem)
        return F.softplus(self.out(h).flatten())


class Recurrent(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.rnn=getattr(nn,kind)(3,16,batch_first=True)
        self.head=nn.Linear(16,1)
    def forward(self,x):
        return F.softplus(self.head(self.rnn(x)[0][:,-1]).flatten())

def fit(kind, x, y, a, cut, b, seed):
    torch.manual_seed(seed)
    net=EGInformer() if kind=='Informer' else Recurrent(kind)
    optimizer=torch.optim.Adam(net.parameters(),lr=.004)
    schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=6,factor=.5)
    scale=y[:a].mean()
    tgt=torch.tensor(y/scale,dtype=torch.float32)
    best=np.inf
    for epoch in range(1,81):
        net.train()
        for j in torch.randperm(a).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss=F.mse_loss(net(x[j]),tgt[j])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val=F.mse_loss(net(x[cut:b]),tgt[cut:b]).item()
        schedule.step(val)
        if val<best:
            best=val
            chosen=epoch
            weights=copy.deepcopy(net.state_dict())
        if epoch-chosen>=20: break
    net.load_state_dict(weights)
    with torch.no_grad():
        pred=torch.cat([net(chunk) for chunk in x[b:].split(256)]).numpy()*scale
    assert np.isfinite(pred).all() and pred.min()>0
    return pred,chosen,best*scale**2
