import pandas as pd, numpy as np
p=pd.read_parquet('r9/pred9.parquet',columns=['key','date','target','y','r9','season_half','season_full']); p=p[p.target=='m2']
g=pd.read_parquet('r8/pred8.parquet',columns=['key','date','target','g8']); w=g[g.target.isin(['m1','m3'])].pivot(index=['key','date'],columns='target',values='g8')
q=p.join((w.m1+w.m3).div(2).rename('g8i'),on=['key','date']).dropna(subset=['y','r9','g8i']); b=(q.date.dt.to_period('M')+2).astype(str); q=q[(b>='2022-01')&(b<='2026-11')]; b=b[q.index]
e=pd.DataFrame({c:(np.exp(q[c]-q.y)-1).abs()*100 for c in ('r9','g8i','season_half','season_full')}).assign(key=q.key,b=b)
h=pd.read_csv('r9/head_pool.csv'); c=h[(h.target=='M2')&(h['view']=='all')].set_index('key')
rng=np.random.default_rng(0); r=[]
for k,z in e.groupby('key'):
    d=(z.r9-z.g8i).groupby(z.b).agg(['sum','size']).to_numpy(); n=len(d)
    i=rng.integers(0,n,(2000,n)); m=d[i,0].sum(1)/d[i,1].sum(1); r.append((k,z.r9.mean(),z.g8i.mean(),*np.quantile(m,[.05,.95]),c.decision.get(k),c.best.get(k),c.best_mape.get(k)))
t=pd.DataFrame(r,columns=['key','r9','g8_interp','lo','hi','decision','best','best_mape']); print(t[t.decision.eq('CONFIRMED')|t.key.isin(['beef','onion'])].round(2).to_string()); print('mean gain vs stated best',(1-t.r9/t.best_mape).mean(),'vs g8 interp',(1-t.r9/t.g8_interp).mean(), 'beats interp',(t.r9<t.g8_interp).sum(),len(t))
