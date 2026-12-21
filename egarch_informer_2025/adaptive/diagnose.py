"""Post-hoc diagnostics only. Reuse locked forecasts and the trained Adaptive head."""
from train import OUT, MARKETS, OLD, SEEDS, Lookback, samples, load, np, pd, torch
DEST=OUT/'diagnosis'

def gain(e,ref,idx=None):
    if idx is not None:e,ref=e[idx],ref[idx]
    return 100*(1-np.sqrt(e.mean()/ref.mean()))

@torch.no_grad()
def replay(m,h):
    f=load(m)
    ix,origin,y,(a,cut,b,rank,c,stop),_,x=samples(f,h,m==OLD)
    dest=OUT/m
    day=pd.read_csv(dest/f'h{h}_daily.csv',index_col='date',parse_dates=['date','origin'])
    sd=pd.read_csv(dest/f'h{h}_seeds.csv',index_col='date',parse_dates=True)
    assert day.index.equals(ix[stop:]) and day.index.equals(sd.index)
    assert (day.origin==origin[stop:]).all() and ix[a-1]<origin[stop]
    # Per-seed average mask from training inputs only. Keep the head exactly the same.
    for seed in SEEDS:
        net=Lookback('Adaptive')
        key=f'Adaptive_{seed}'
        net.load_state_dict(torch.load(dest/f'h{h}_{key}.pt',map_location='cpu',weights_only=True))
        net.eval()
        test=x[stop:]
        scale=y[:a].mean()
        np.testing.assert_allclose(net(test).numpy()*scale,sd[key],atol=1e-5,rtol=2e-6)
        mean=net.weights(x[:a]).mean(0)
        factor=22*mean/net.lengths
        sd[f'Frozen_{seed}']=net.head((test*factor[net.bins,None]).flatten(1)).flatten().numpy()*scale
        sd[f'Bypass_{seed}']=net.head(test.flatten(1)).flatten().numpy()*scale
    for name in ['Adaptive','Static','Frozen','Bypass']:
        mu=sd[[f'{name}_{seed}' for seed in SEEDS]].mean(axis=1)
        if name in day:np.testing.assert_allclose(mu,day[name],rtol=2e-7)
        else:day[name]=mu
    day['recent']=sd[[f'Adaptive_{seed}_recent' for seed in SEEDS]].mean(axis=1)
    day['ret_pct']=f.r.loc[day.index]
    # Previsible state, with a training-set threshold set before each forecast.
    v=f.r.pow(2).rolling(5).mean()
    threshold=v.loc[origin[:a]].quantile(.9)
    day['stress']=v.loc[day.origin].values>threshold
    return day,sd

def run():
    DEST.mkdir(exist_ok=True)
    summ=[]; daily=[]; seeds=[]; states=[]
    scores=pd.read_csv(OUT/'scores.csv')
    for m in MARKETS:
        for h in [1,5]:
            day,sd=replay(m,h)
            for period,d0 in ([('2006-08',day)] if m==OLD else [('2024',day.loc['2024']),('2025-26',day.loc['2025':])]):
                d=d0.copy()
                info=dict(market=m,h=h,period=period)
                q=scores[(scores.market==m)&(scores.h==h)&(scores.period==period)].set_index('model')
                names=['Adaptive','Static','Frozen','Bypass','EGARCH','EGARCH_Informer','MLP22','MLP2','MLP5']
                err=d[names].sub(d.actual,axis=0)
                loss=err.pow(2)
                for k in set(names)&set(q.index):
                    np.testing.assert_allclose(loss[k].mean(),q.at[k,'MSE'])
                top=d.actual.nlargest(5).index
                tail=d.index.isin(top)
                d['top5']=tail
                d['delta_sq']=loss.Adaptive-loss.EGARCH
                d['share_sq']=loss.Adaptive/loss.Adaptive.sum()
                for k,v in info.items():d[k]=v
                daily.append(d)
                g=lambda name,idx=None:gain(loss.Adaptive,loss[name],idx)
                for seed in SEEDS:
                    x=sd.loc[d.index]
                    losses={k:(x[f'{k}_{seed}']-d.actual)**2 for k in ['Adaptive','Static','Frozen']}
                    seeds.append(dict(**info,seed=seed,RMSE=np.sqrt(losses['Adaptive'].mean()),
                        vs_static=gain(losses['Adaptive'],losses['Static']),
                        vs_frozen=gain(losses['Adaptive'],losses['Frozen']),
                        vs_egarch=gain(losses['Adaptive'],loss.EGARCH)))
                for state in (True,False):
                    sel=d.stress==state
                    if not sel.any():continue
                    states.append(dict(**info,stress=state,n=int(sel.sum()),w2=d.loc[sel,'recent'].mean(),
                         vs_frozen=g('Frozen',sel),vs_egarch=g('EGARCH',sel),
                         short_vs_long=gain(loss.MLP2,loss.MLP22,sel),
                         actual=d.actual[sel].mean(),pred=d.Adaptive[sel].mean(),egarch=d.EGARCH[sel].mean()))
                summ.append(dict(**info,n=len(d),vs_egarch=g('EGARCH'),vs_static=g('Static'),
                    vs_frozen=g('Frozen'),vs_bypass=g('Bypass'),vs_mlp22=g('MLP22'),
                    abs_change_pct=100*(d.Adaptive-d.Frozen).abs().mean()/d.Frozen.mean(),
                    mean_adaptive=d.Adaptive.mean(),mean_real=d.actual.mean(),mean_egarch=d.EGARCH.mean(),
                    mae_gain_pct=100*(1-err.Adaptive.abs().mean()/err.EGARCH.abs().mean()),
                    wins_pct=100*(loss.Adaptive<loss.EGARCH).mean(),
                    top5_share=100*d.share_sq[tail].sum(),vs_egarch_without5=g('EGARCH',~tail),
                    vs_egarch_without1=g('EGARCH',d.index!=top[0]),
                    top_date=top[0],top_ret=d.at[top[0],'ret_pct'],top_share=100*d.at[top[0],'share_sq'],
                    w2_lo=d.recent.quantile(.05),w2_hi=d.recent.quantile(.95),
                    diff_top5=d.delta_sq[tail].sum()/len(d),diff_rest=d.delta_sq[~tail].sum()/len(d)))
    a,b,c=map(pd.DataFrame,(summ,seeds,states))
    z=pd.concat(daily)
    assert len(a)==18 and len(b)==54 and not z.reset_index().duplicated(['date','market','h']).any()
    for file,data in [('summary',a),('by_seed',b),('by_state',c)]:data.to_csv(DEST/(file+'.csv'),index=False)
    z.to_csv(DEST/'days.csv',index_label='date')
    print(a[['market','period','h','vs_egarch','vs_frozen','vs_bypass','abs_change_pct','top5_share','vs_egarch_without5','wins_pct','mae_gain_pct']].round(3).to_string(index=False))
if __name__=='__main__':run()
