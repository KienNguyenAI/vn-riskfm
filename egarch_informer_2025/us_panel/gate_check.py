"""Three GRU seeds. Recompute all pooled metrics, block sensitivity, paired tests."""
from screen_score import folder,cache,audit,Y,summary,np,pd
from scipy.stats import norm
models=['Equal','Intercept','Gate3','Gate4']
cols=['IC','RMSE','R2','ICIR','QLIKE']
samples=[]
for seed in range(3):
    tag=f'_{seed}' if seed else ''
    frames=[]
    sse=np.zeros(4)
    ql=np.zeros(4)
    w=pd.read_csv(folder/f'weights_{seed}.csv',parse_dates=['last_label'])
    assert (w.last_label[1:]<audit.cut[1:]).all()
    np.testing.assert_allclose(w.iloc[:,2:].sum(axis=1),1)
    for j in range(30):
        g=pd.read_csv(cache/f'gate{tag}_{j:02}.csv')
        r=pd.read_csv(cache/f'daily_{j:02}.csv')
        frames.extend([g[g.model.isin(models)],r[r.model=='EGARCH_Informer']])
        p=pd.read_parquet(cache/f'pred_gate{tag}_{j:02}.parquet')
        rg=pd.read_parquet(cache/f'../rg_{seed}_{j:02}.parquet')
        assert p[['Date','ticker',Y]].equals(rg[['Date','ticker',Y]])
        y=p[Y].values[:,None]
        v=p[models].values
        sse+=((y-v)**2).sum(axis=0)
        ratio=(np.maximum(y,1e-4)/np.maximum(v,1e-4))**2
        ql+=(ratio-np.log(ratio)-1).sum(axis=0)
    base=pd.read_csv(folder.parent/f'daily_{seed}.csv')
    frames.append(base[base.model.isin(['MoE 2/5/22','RG-ResMoE'])])
    z=pd.concat(frames,ignore_index=True)
    s=summary(z)
    assert s.n.eq(1926926).all() and s.days.eq(1890).all() and not z.duplicated(['Date','model']).any()
    np.testing.assert_allclose(s.loc[models].RMSE,np.sqrt(sse/1926926),rtol=1e-7)
    np.testing.assert_allclose(s.loc[models].QLIKE,ql/1926926,rtol=1e-7)
    samples.append(z.assign(seed=seed))
z=pd.concat(samples,ignore_index=True)
all_scores=[]
for scope,d in [('all',z),('boundary',z[z.safe]),('without2020',z[~z.Date.str.startswith('2020')])]:
    for seed,g in d.groupby('seed'):
        all_scores.append(summary(g).assign(scope=scope,seed=seed))
scores=pd.concat(all_scores).reset_index()
scores=scores[(scores.model!='EGARCH_Informer')|(scores.seed==0)]
scores.to_csv(folder/'gate_per_seed.csv',index=False)
agg=scores.groupby(['scope','model'])[cols].mean()
agg['seeds']=scores.groupby(['scope','model']).size()
agg.to_csv(folder/'gate_mean.csv')
print(agg.round(5))
years=[]
for (yr,seed),d in z.groupby([z.Date.str[:4],z.seed]):
    years.append(summary(d).assign(year=yr,seed=seed))
years=pd.concat(years).reset_index().groupby(['year','model'])[cols].mean()
years.to_csv(folder/'gate_yearly.csv')
tests=[]
for metric,v in [('IC',z.IC),('MSE',z.sse/z.n),('QLIKE',z.sq/z.n)]:
    t=z.assign(value=v).pivot_table(index='Date',columns='model',values='value')
    for ref in ['Equal','Intercept','Gate3','RG-ResMoE','MoE 2/5/22']:
        diff=(t.Gate4-t[ref]).values
        u=diff-diff.mean()
        se=np.sqrt(u@u+2*sum((1-i/5)*u[i:]@u[:-i] for i in range(1,5)))/len(u)
        p=2*norm.sf(abs(diff.mean()/se))
        tests.append(dict(metric=metric,reference=ref,delta=diff.mean(),p=p,bonferroni15=min(1.,15*p)))
pd.DataFrame(tests).to_csv(folder/'gate_tests.csv',index=False)
print(pd.DataFrame(tests).round(6))
