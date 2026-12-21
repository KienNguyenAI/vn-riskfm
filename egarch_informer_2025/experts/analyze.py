"""Check forecast alignment and compare the original gates to simpler controls."""
from gate import OUT,MARKETS,EXPERTS,MODELS,inputs,assemble,predict,np,pd
from score import nw

EXTRA=['NeuralEqual','MLP2','MLP5','MLP22','SeparateEqual']
MSE_NAMES=['Gate4','Gate3','Intercept']
ALL=MODELS+EXTRA+[x+'_MSE' for x in MSE_NAMES]

def checked(m,h):
    f,d=inputs(m,h)
    def read(label):
        return pd.read_csv(OUT/m/f'h{h}_{label}.csv',index_col='date',parse_dates=['date','origin'])
    day,ab=read('daily'),read('ablation')
    assert day.index.equals(d.loc['2024':].index) and day.index.equals(ab.index)
    assert day.origin.equals(ab.origin) and day.origin.equals(d.origin.loc[day.index])
    for c in set(day)&set(ab)-{'origin'}:
        np.testing.assert_allclose(day[c],ab[c],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(day.actual,np.log(f.close/f.close.shift()).pow(2).loc[day.index]*1e4,atol=1e-11)
    np.testing.assert_allclose(day.filter(regex='^w_').sum(axis=1),1.)
    np.testing.assert_allclose(ab.SeparateEqual,ab[['MLP2','MLP5','MLP22']].mean(axis=1))
    original,logs=predict(assemble(f,d,h))
    alt,altlog=predict(assemble(f,d,h),'mse')
    pd.testing.assert_frame_equal(logs,altlog)
    assert (logs.last_label<=logs.origin).all()
    pd.testing.assert_frame_equal(original,day,check_freq=False,atol=1e-10,rtol=1e-9)
    # Perturb unknown observations, labels and expert forecasts after a cutoff.
    cut=pd.Timestamp('2025-06-30')
    f.loc[f.index>cut,['r','vix']]*=1.43
    d.loc[d.index>cut,'actual']*=2.1
    d.loc[d.origin>cut,EXPERTS[:3]]*=1.7
    changed,_=predict(assemble(f,d,h))
    alt_changed,_=predict(assemble(f,d,h),'mse')
    known=day.origin<=cut
    cols=MODELS+['w_'+x for x in EXPERTS]
    np.testing.assert_allclose(original.loc[known,cols],changed.loc[known,cols],atol=1e-10,rtol=1e-9)
    np.testing.assert_allclose(alt.loc[known,cols],alt_changed.loc[known,cols],atol=1e-10,rtol=1e-9)
    alt[MSE_NAMES+cols[-4:]].to_csv(OUT/m/f'h{h}_mse.csv',index_label='date')
    merged=day.join(ab[EXTRA]).join(alt[MSE_NAMES].add_suffix('_MSE'))
    assert np.isfinite(merged[ALL]).all().all() and merged[ALL].gt(0).all().all()
    return merged

def run():
    scores=[]; tests=[]
    for m in MARKETS:
        log=pd.read_csv(OUT/m/'ablation_log.csv')
        assert len(log)==24 and not log.duplicated(['h','model','seed']).any()
        for h in (1,5):
            daily=checked(m,h)
            for period,d in [('2024',daily.loc['2024']),('2025-26',daily.loc['2025':])]:
                fields=dict(market=m,h=h,period=period,n=len(d),first=d.index[0],last=d.index[-1])
                err=d[ALL].sub(d.actual,axis=0)
                loss=err**2
                mse=loss.mean()
                mae=err.abs().mean()
                for name in ALL:
                    scores.append(dict(**fields,model=name,RMSE=np.sqrt(mse[name]),MSE=mse[name],
                        MAE=mae[name],rmse_decimal=np.sqrt(mse[name])*1e-4,
                        mse_decimal=mse[name]*1e-8,mae_decimal=mae[name]*1e-4))
                for ref in EXTRA+['EGARCH','EGARCH_Informer']:
                    tests.append(dict(**fields,model='MoE',ref=ref,
                         gain_pct=100*(1-np.sqrt(mse.MoE/mse[ref])),**nw(loss.MoE-loss[ref])))
                for ref in ['Gate4','Equal','EGARCH','EGARCH_Informer','Intercept_MSE']:
                    tests.append(dict(**fields,model='Gate4_MSE',ref=ref,
                         gain_pct=100*(1-np.sqrt(mse.Gate4_MSE/mse[ref])),**nw(loss.Gate4_MSE-loss[ref])))
    s=pd.DataFrame(scores).sort_values(['market','period','h','RMSE'])
    assert len(s)==320
    s['rank']=s.groupby(['market','period','h']).cumcount()+1
    prior=pd.read_csv(OUT/'scores.csv')
    key=['market','h','period','model']
    cols=['RMSE','MSE','MAE']
    np.testing.assert_allclose(s.set_index(key).loc[prior.set_index(key).index,cols],prior[cols])
    s.to_csv(OUT/'all_scores.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'ablation_pairs.csv',index=False)
    r=s.pivot(index=['period','market','h'],columns='model',values='RMSE')
    print(r[['EGARCH','EGARCH_Informer','Equal','Gate4','Gate4_MSE','Intercept_MSE']].round(5).to_string())
    for name in ('Gate4_MSE','Gate4','MoE','MLP22'):
        print(name,'wins')
        print(r[['EGARCH','EGARCH_Informer','Equal','NeuralEqual','Gate4','MoE']].gt(r[name],axis=0).groupby(level=0).sum().to_string())
    print('Best by RMSE',s[s['rank']==1][['market','h','period','model','RMSE']].to_string(index=False))
if __name__=='__main__':run()
