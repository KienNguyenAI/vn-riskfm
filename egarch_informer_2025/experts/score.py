"""Forecast comparison and familywise correction for the eight prespecified tests."""
from gate import MODELS,MARKETS,OUT,pd,np
from scipy.stats import norm

def nw(d):
    v=np.asarray(d)
    u=v-v.mean()
    var=u@u+2*sum((1-k/11)*(u[:-k]@u[k:]) for k in range(1,11))
    se=np.sqrt(max(0,var))/len(u)
    return dict(d_mse=v.mean(),lo=v.mean()-1.96*se,hi=v.mean()+1.96*se,
                p=2*norm.sf(abs(v.mean())/se) if se else np.nan)

def evaluate():
    scores=[]
    contrasts=[]
    weights=[]
    for m in MARKETS:
        for h in [1,5]:
            daily=pd.read_csv(OUT/m/f'h{h}_daily.csv',index_col='date',parse_dates=True)
            for period,d in [('2024',daily.loc['2024']),('2025-26',daily.loc['2025':])]:
                fields=dict(market=m,h=h,period=period,n=len(d),first=d.index[0],last=d.index[-1])
                err=d[MODELS].sub(d.actual,axis=0)
                loss=err**2
                rmse=np.sqrt(loss.mean())
                for name in MODELS:
                    scores.append(dict(**fields,model=name,RMSE=rmse[name],MSE=loss[name].mean(),
                      MAE=err[name].abs().mean(),rmse_decimal=rmse[name]*1e-4,
                      mae_decimal=err[name].abs().mean()*1e-4,mse_decimal=loss[name].mean()*1e-8))
                    if name=='Gate4':continue
                    main=period=='2024' and m in ('nasdaq','dow') and name in ['Equal','EGARCH_Informer']
                    contrasts.append(dict(**fields,ref=name,main=main,
                        gain_pct=100*(1-rmse.Gate4/rmse[name]),**nw(loss.Gate4-loss[name])))
                weights.append(dict(**fields,**d.filter(regex='^w_').mean().to_dict()))
    s=pd.DataFrame(scores).sort_values(['market','period','h','RMSE'])
    s['rank']=s.groupby(['market','period','h']).cumcount()+1
    q=pd.DataFrame(contrasts)
    prime=q[q.main].sort_values('p')
    assert len(prime)==8 and prime.p.notna().all()
    q.loc[prime.index,'holm_p']=np.minimum(1,np.maximum.accumulate(prime.p.values*np.arange(8,0,-1)))
    q.to_csv(OUT/'paired.csv',index=False)
    s.to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(weights).to_csv(OUT/'weights.csv',index=False)
    print(s.pivot(index=['market','period','h'],columns='model',values='RMSE').round(5).to_string())
    print(q[q.main][['market','h','ref','gain_pct','p','holm_p']].round(5).to_string(index=False))
if __name__=='__main__':evaluate()
