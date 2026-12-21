"""Exploratory: retrain MoE controls, leaving the original data split and optimizer unchanged."""
from markets import learn,SEEDS,design,sequences,OUT,RES,pd,np
from learn import Mixture,L,torch
import sys

class Control(Mixture):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
    def forward(self,x):
        if self.mode in (2,5,L):
            j=(2,5,L).index(self.mode)
            return self.experts[j](x[:,-self.mode:].flatten(1)).flatten()
        assert self.mode=='equal'
        return torch.cat([op(x[:,-k:].flatten(1)) for op,k in zip(self.experts,[2,5,L])],dim=1).mean(1)

def run(m):
    path=(RES if m in ['sp500','vn30'] else OUT)/m
    f=pd.read_csv(path/'inputs.csv',index_col='date',parse_dates=True)
    logs=[]
    for h in (1,5):
        ix,o,y,parts=design(f,h)
        _,x=sequences(f,h)
        a,cut,b,rank,c,stop=parts
        src=pd.read_csv(OUT/m/f'h{h}_daily.csv',index_col='date',parse_dates=True)
        out=src[['origin','actual','MoE','Gate4','EGARCH','EGARCH_Informer']].copy()
        assert out.index.equals(ix[stop:])
        for mode,key in [('equal','NeuralEqual'),(2,'MLP2'),(5,'MLP5'),(22,'MLP22')]:
            runs=[]
            for seed in SEEDS:
                pred,epoch,val=learn(lambda:Control(mode),seed,x,y,parts)
                runs.append(pred[stop-rank:])
                logs.append([h,key,seed,epoch,val])
            out[key]=np.mean(np.stack(runs).astype(float),axis=0)
        out['SeparateEqual']=out[['MLP2','MLP5','MLP22']].mean(axis=1)
        out.to_csv(OUT/m/f'h{h}_ablation.csv',index_label='date')
        print(m,h,len(out),flush=True)
    pd.DataFrame(logs,columns=['h','model','seed','epoch','val_mse']).to_csv(OUT/m/'ablation_log.csv',index=False)

if __name__=='__main__':
    for m in sys.argv[1:]:run(m)
