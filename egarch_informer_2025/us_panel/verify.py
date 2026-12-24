"""Check our daily aggregates against author metric functions and raw forecast identities."""
from pathlib import Path
import ast, sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[2]
src=root/'data'/'rg_resmoe'/'src'
out=root/'data'/'panel_runs'
dest=Path(__file__).parent/'results'
TARGET='target_fwd_vol_5'
# Extract just these two pure functions: importing the script would overwrite a report.
path=src/'summarize_results.py'
tree=ast.parse(path.read_text('utf-8'))
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['fast_ic','qlike']]
assert len(tree.body)==2
scope=dict(pd=pd,np=np,TARGET=TARGET,CLIP=1e-4)
exec(compile(tree,str(path),'exec'),scope)
def verify(seed):
    daily=pd.read_csv(dest/f'daily_{seed}.csv',parse_dates=['Date'])
    assert len(daily)==7*1890 and not daily.duplicated(['model','Date']).any()
    assert daily.n.min()>=20 and daily.IC.notna().all()
    audit=pd.read_csv(dest/f'audit_{seed}.csv')
    assert len(audit)==30 and (audit.rows.sum()==1926926)
    np.testing.assert_allclose(audit.filter(regex='^weight_').sum(axis=1),1.,atol=1e-6)
    scores=pd.read_csv(dest/'per_seed.csv')
    for name,group in daily.groupby('model'):
        results=[]
        for j in range(30):
            cls,key={'MoE 2/5/22':(f'moe_{seed}','MoE_2522'),'RG-ResMoE':(f'rg_{seed}','residual_pred'),
                     'MLP-S':(f'rg_{seed}','MLP_S')}.get(name,('linear',name))
            d=pd.read_parquet(out/f'{cls}_{j:02}.parquet',columns=['Date',TARGET,key])
            if j in [0,14,29]:
                g=group[group.block==j].sort_values('Date')
                np.testing.assert_allclose(scope['fast_ic'](d,key),g.IC,atol=1e-10)
                np.testing.assert_allclose(scope['qlike'](d[key].values,d[TARGET].values),g.sq.sum()/g.n.sum())
            results.append(d[[TARGET,key]].to_numpy())
        y,p=np.concatenate(results).T
        row=scores[(scores.scope=='paper')&(scores.model==name)]
        if len(row)>1:row=row[row.seed==seed]
        row=row.iloc[0]
        np.testing.assert_allclose([np.mean((p-y)**2)**.5,1-((p-y)**2).sum()/((y-y.mean())**2).sum(),
            scope['qlike'](p,y),group.IC.mean(),group.IC.mean()/group.IC.std(ddof=0)],
            [row.RMSE,row.R2,row.QLIKE,row.IC,row.ICIR],rtol=1e-8)
    print('OK: seed',seed,'7 systems, all pooled metrics, IC spot checks on 3 blocks')
for seed in sys.argv[1:] or ['0']:verify(int(seed))
