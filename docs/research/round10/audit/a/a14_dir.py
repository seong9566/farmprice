import pandas as pd, numpy as np
from scipy.stats import norm
w='/home/user/w/'; b=pd.read_parquet(w+'r10/bands10.parquet'); h=pd.read_csv(w+'r10/head10_direction.csv'); B=np.log(1.03); keys=set(pd.read_csv(w+'r8/spike_cut.csv').key)
b=b[(b.space=='pool')&b.key.isin(keys)&b.y.notna()]; out=[]
for t in('D7','D30','NM'):
    d=b[b.target==t].copy(); d['u'],d['n']=(d.y>B)*1.,(d.y<-B)*1.; s=(d.hi80-d.lo80)/2/norm.ppf(.9); m=(d.hi80+d.lo80)/2; d['pu'],d['pn']=norm.sf((B-m)/s),norm.cdf((-B-m)/s); d['mo']=d.date.dt.month
    for y in range(2022,2027):
        c=d[d.known<pd.Timestamp(y,1,1)].groupby(['key','mo'])[['u','n']].mean().rename(columns={'u':'cu','n':'cn'}); q=d[(d.date.dt.year==y)&d.lo80.notna()].merge(c,on=['key','mo'],how='left').dropna(subset=['cu']); out.append(q)
q=pd.concat(out); f=lambda a,c:(q[a]-q.u)**2+(q[c]-q.n)**2+((1-q[a]-q[c])-(1-q.u-q.n))**2; q['b'],q['bc']=f('pu','pn'),f('cu','cn'); g=q.groupby(['target','key'])[['b','bc']].mean().reset_index().merge(h,on=['target','key']); print(len(g),len(h),(g.b-g.brier).abs().max(),(g.bc-g.brier_climate).abs().max()); print(g.assign(s=1-g.b/g.bc).groupby('target').s.agg(['median',lambda x:(x>0).sum(),'size']))
