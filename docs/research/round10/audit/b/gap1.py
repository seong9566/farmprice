import sys; sys.path.insert(0,'/home/user/farmprice/scripts/research/r10')
import pandas as pd, numpy as np
from stale10 import DAYS,path,after
W='/home/user/w/r10/walk/'
P=pd.concat([pd.read_parquet(W+t+'.parquet').assign(target=t,p=lambda d:d[['lgb','lgbr','rid','krid']].mean(axis=1))[['key','date','target','p','now']] for t in DAYS])
p=P.pivot(index=['key','date'],columns='target',values='p')[list(DAYS)].dropna(); now=P[P.target=='d1'].set_index(['key','date']).now.reindex(p.index).to_numpy()
s=pd.read_parquet('s.parquet'); x={k:g.set_index('date').x.sort_index() for k,g in s.groupby('key')}
key=p.index.get_level_values(0); date=pd.DatetimeIndex(p.index.get_level_values(1)); v=p.to_numpy(); out=[]
for h in (1,3,7,14,30):
  for g in (0,1,3,5,10,15):
    goal=date+pd.Timedelta(days=h+g); y=np.full(len(p),np.nan)
    for k in np.unique(key):
        i=np.where(key==k)[0]; y[i]=after(x[k],goal[i])
    ok=np.isfinite(y)&(goal>='2022-01-01')&(goal<='2026-11-30')
    e=pd.Series(np.abs(np.exp(now+path(v,h+g)-y)-1)[ok]*100).groupby(key[ok]).mean(); out.append(e.rename((h,g)))
o=pd.concat(out,axis=1); r=pd.DataFrame({h:{g:(o[(h,g)]/o[(h,0)]).median() for g in (0,1,3,5,10,15)} for h in (1,3,7,14,30)}); print('오차 배율 중앙값(행=묵은 날수, 열=거리)\n',r.round(2))
print(o.loc[['onion','pork','baechu','tomato'],[(1,0),(1,1),(1,3),(7,0),(7,1),(7,5)]].round(2))
