# 신규 줄(head10_pool, view=all·d23·eom)을 채점 코드 없이 다시 계산
import pandas as pd, numpy as np
from scipy.stats import t as T
w='/home/user/w/'
S={'D1':1,'D3':3,'D7':7,'D14':14,'D30':30,'A7':7,'A30':30}; M={'CM':0,'NM':1,'M2':2,'M3':3,'M6':6,'M12':12}
nm={**{k.lower():k for k in S},'m0':'CM','m1':'NM','m2':'M2','m3':'M3','m6':'M6','m12':'M12'}
A=lambda p,y: np.abs(np.exp(p-y)-1)*100
e=pd.read_parquet(w+'r10/pred10.parquet'); e=e[e.target.isin(nm)&(e.date>='2020-12-01')]
e=e.merge(pd.read_parquet(w+'r9/pred9.parquet',columns=['key','date','target','r9']),on=['key','date','target'],how='left').merge(pd.read_parquet(w+'r8/pred8.parquet',columns=['key','date','target','g8','g8s','lgbm','ridge']),on=['key','date','target'],how='left')
e['T']=e.target.map(nm); per=[]
for t,g in e.groupby('T'):
    b=(g.date+pd.Timedelta(days=S[t])).dt.to_period('M') if t in S else g.date.dt.to_period('M')+M[t]
    per.append(b.astype(str))
e['block']=pd.concat(per); e['now']=0.0
full=e[(e.block>='2022-01')&(e.block<='2026-11')&e.y.notna()]
e=full[full.c10.notna()&full.r9.notna()]
print('정답 있는 줄',len(full),'c10·r9 둘 다',len(e),'c10 없음',full.c10.isna().sum(),'c10 있고 r9 없음',(full.c10.notna()&full.r9.isna()).sum())
h=pd.read_csv(w+'r10/head10_pool.csv'); G=dict(list(e.groupby(['key','T'])))
prev=['now','ma7','ma30','normal','last_year','season_half','season_full','g8','g8s','lgbm','ridge','r9']
rows=[]
for r in h[h['view'].isin(['all','d23','eom'])].itertuples():
    g=G[r.key,r.target]
    if r.view=='d23': g=g[g.date.dt.day.between(19,23)]
    if r.view!='all': g=g[g.date==g.groupby(g.date.dt.to_period('M')).date.transform('max')]
    use=[c for c in prev if g[c].notna().mean()>.9]; n0=len(g); g=g.dropna(subset=use)
    m={c:A(g[c],g.y).mean() for c in use}; b=min(m,key=m.get)
    d=(A(g[r.final],g.y)-A(g[b],g.y)).to_numpy(); s=pd.DataFrame({'b':g.block.to_numpy(),'g':d}).groupby('b').g.agg(['sum','size'])
    k=np.random.default_rng(77).integers(0,len(s),(3000,len(s))); q=np.quantile(s['sum'].to_numpy()[k].sum(1)/s['size'].to_numpy()[k].sum(1),[.05,.95])
    won=(pd.Series(d).groupby(g.block.str[:4].to_numpy()).mean()<0).sum()
    rows.append((r.key,r.target,r.view,n0-len(g),len(g)-r.n,A(g[r.final],g.y).mean()-r.final_mape,m[b]-r.best9_mape,b==r.best9,q[0]-r.ci_low,q[1]-r.ci_high,won-r.years_won,(q[1]<0)!=(r.ci_high<0),r.final_mape))
x=pd.DataFrame(rows,columns='key target view dropped dn dfinal dbest samebest dlo dhi dyears signflip fm'.split())
print(len(x),x[['dn','dfinal','dbest','dyears','dlo','dhi']].abs().max().to_dict(),'best same',x.samebest.mean(),'CI부호 바뀜',x.signflip.sum(),'dropped',x.dropped.sum(),x.sort_values('dropped').tail(3).to_string())
print('상대 CI 끝 차이 중앙', (x.dhi.abs()/x.fm).median())
v=h[h['view']=='all']; print(v.groupby('target').decision.value_counts().unstack(fill_value=0)); print('final<=best9 %',(v.final_mape<v.best9_mape).groupby(v.target).agg(['sum','size']))
i=h[((h['view']=='all')&h.target.isin(['D7','D30','M3','M6']))|((h['view']=='d23')&(h.target=='NM'))]; print('주 가설 칸',len(i),'확인',(i.decision=='CONFIRMED').sum(),'holm<.05',(i.holm_p<.05).sum())
k=i.sort_values('p'); c=np.maximum.accumulate(np.minimum(1,(k.p.notna().sum()-np.arange(len(k)))*k.p)); print('holm diff',(c-k.holm_p).abs().max())
print(i[(i.holm_p<.1)|(i.decision=='CONFIRMED')][['key','target','final','final_mape','best9','best9_mape','ci_low','ci_high','p','holm_p','years_won','years','decision']].to_string())
