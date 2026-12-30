# 자료가 하루 묵은 보통 날: 엔진이 넓히는 폭 sqrt((h+gap)/h)으로 실제 포함률
from common import *
from stale10 import DAYS,path,after
W='/home/user/w/r10/'; b=pd.read_parquet(W+'bands10.parquet'); b=b[(b.space=='pool')&b.lo80.notna()]; print(b.target.unique()[:15])
P0=pd.concat([pd.read_parquet(W+f'walk/{t}.parquet',columns=['key','date','now','lgb','lgbr','rid','krid']).assign(target=t,p=lambda d:d[['lgb','lgbr','rid','krid']].mean(axis=1)) for t in DAYS]); p=P0.pivot(index=['key','date'],columns='target',values='p')[list(DAYS)].dropna(); now=P0[P0.target=='d1'].set_index(['key','date']).now.reindex(p.index)
s=pd.read_parquet('s.parquet'); x={k:g.set_index('date').x.sort_index() for k,g in s.groupby('key')}
for t,h in (('d1',1),('d3',3),('d7',7),('d30',30)):
    B=b[b.target==E.C.NAME[t]].set_index(['key','date']); i=p.index.intersection(B.index); i=i[i.get_level_values(1)>='2022-01-01']; q=p.loc[i]; k=i.get_level_values(0); d=pd.DatetimeIndex(i.get_level_values(1))
    for g in (0,1,3,5,10):
        y=np.full(len(i),np.nan); goal=d+pd.Timedelta(days=h+g)
        for kk in np.unique(k): w=np.where(k==kk)[0]; y[w]=after(x[kk],goal[w])
        e=y-now.loc[i].to_numpy()-path(q.to_numpy(),h+g); m=np.sqrt((h+g)/h); lo=(B.lo80-B.p).loc[i].to_numpy()*m; hi=(B.hi80-B.p).loc[i].to_numpy()*m; ok=np.isfinite(e)
        print(t,'묵은 날',g,'80% 포함률',round(((e>=lo)&(e<=hi))[ok].mean()*100,1),end=' | ')
    print()
