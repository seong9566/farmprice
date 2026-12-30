from common import *
RT=pd.read_csv('H2/history/stale_ratio.csv').set_index(['target_name','gap_days']).ratio.to_dict()
from stale10 import DAYS,path
W='/home/user/w/r10/'; b=pd.read_parquet(W+'bands10.parquet'); b=b[(b.space=='pool')&b.lo80.notna()]
R=lambda t:pd.read_parquet(W+f'walk/{t}.parquet',columns=['key','date','now','lgb','lgbr','rid','krid']).assign(target=t,p=lambda d:d[['lgb','lgbr','rid','krid']].mean(axis=1))
P0=pd.concat([R(t) for t in DAYS]); p=P0.pivot(index=['key','date'],columns='target',values='p')[list(DAYS)].dropna()
s=pd.read_parquet('/home/user/audit_b/s.parquet'); x={}
for k,g in s.groupby('key'):
    v=np.exp(g.set_index('date').x.sort_index()); c=v.reindex(pd.date_range(v.index[0],v.index[-1])); x[k]=(c.fillna(0).cumsum(),c.notna().cumsum())
for t,n in (('a7',7),('a30',30)):
    A=R(t).set_index(['key','date']); B=b[b.target==E.C.NAME[t]].set_index(['key','date']); i=p.index.intersection(B.index).intersection(A.index); i=i[i.get_level_values(1)>='2022-01-01']; q=p.loc[i].to_numpy(); k=i.get_level_values(0); d=pd.DatetimeIndex(i.get_level_values(1))
    lv=lambda g:np.log(np.mean([np.exp(path(q,j+g)) for j in range(1,n+1)],axis=0))
    for g in (0,1,3,5,10):
        y=np.full(len(i),np.nan)
        for kk in np.unique(k):
            w=np.where(k==kk)[0]; c,m=x[kk]; a=c.reindex(d[w]+pd.Timedelta(days=g)).to_numpy(); e=c.reindex(d[w]+pd.Timedelta(days=g+n)).to_numpy(); a1=m.reindex(d[w]+pd.Timedelta(days=g)).to_numpy(); e1=m.reindex(d[w]+pd.Timedelta(days=g+n)).to_numpy(); y[w]=np.where(e1-a1>=(3 if n==7 else 5),np.log((e-a)/(e1-a1)),np.nan)
        e=y-A.loc[i].now.to_numpy()-(A.loc[i].p.to_numpy()+lv(g)-lv(0)); lo=(B.lo80-B.p).loc[i].to_numpy(); hi=(B.hi80-B.p).loc[i].to_numpy(); ok=np.isfinite(e); lo=lo*RT[t,g]; hi=hi*RT[t,g]; print(t,'묵은 날',g,'포함률',round(((e>=lo)&(e<=hi))[ok].mean()*100,1),'오차',round((np.abs(np.exp(-e[ok])-1)).mean()*100,2),end=' | ')
    print()
