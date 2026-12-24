"""Daily levels on block 28 for inspecting the 2025 RMSE gap."""
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[2]
out=root/'data'/'panel_runs'
dest=Path(__file__).parent/'results'
y='target_fwd_vol_5'
rows=[]
for seed in range(3):
    a=pd.read_parquet(out/f'moe_{seed}_28.parquet')
    b=pd.read_parquet(out/f'rg_{seed}_28.parquet')
    assert a[['Date','ticker',y]].equals(b[['Date','ticker',y]])
    a['RG_ResMoE']=b.residual_pred
    m=a.groupby('Date')[[y,'MoE_2522','RG_ResMoE']].mean()
    m['seed']=seed
    rows.append(m)
d=pd.concat(rows)
d.to_csv(dest/'block28_daily.csv')
print(d.groupby('seed').mean())
