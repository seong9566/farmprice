import pandas as pd, numpy as np
p=pd.read_parquet('r9/pred9.parquet',columns=['key','date','target','now','y','r9','ma7','ma30','normal','last_year','season_half','season_full'])
p8=pd.read_parquet('r8/pred8.parquet',columns=['key','date','target','g8','g8s','lgbm','ridge']); p=p.merge(p8,on=['key','date','target'],how='left'); p['now0']=0.
H={'d1':1,'d3':3,'d7':7,'d14':14,'d30':30,'a7':7,'a30':30}; M={'m0':0,'m1':1,'m2':2,'m3':3,'m6':6,'m12':12}; N={'d7':'D7','d30':'D30','m1':'NM','m2':'M2','m3':'M3'}
hp=pd.read_csv('r9/head_pool.csv').set_index(['key','target','view']); dp=pd.read_csv('r9/dev_pool.csv').set_index(['key','target','view'])
def bb(d,size,B=3000):
    r=np.random.default_rng(3); s=d.g.agg(['sum','size']); n=len(s); st=r.integers(0,n,(B,int(np.ceil(n/size)))); i=((st[:,:,None]+np.arange(size))%n).reshape(B,-1)[:,:n]
    m=s['sum'].to_numpy()[i].sum(1)/s['size'].to_numpy()[i].sum(1); return np.quantile(m,[.05,.95]).round(3)
def cell(q,t,a,b):
    e=(np.exp(q[a]-q.y)-1).abs()*100; f=(np.exp(q[b]-q.y)-1).abs()*100
    m=(q.date+pd.Timedelta(days=H[t])).dt.to_period('M') if t in H else q.date.dt.to_period('M')+M[t]; d=pd.DataFrame({'m':m.astype(str),'g':e-f}); return e.mean(),f.mean(),d
def show(name,q,t,a,b):
    for w,(lo,hi) in {'dev':('2017-01','2021-12'),'head':('2022-01','2026-11')}.items():
        m=(q.date+pd.Timedelta(days=H[t])).dt.to_period('M').astype(str) if t in H else (q.date.dt.to_period('M')+M[t]).astype(str)
        z=q[(m>=lo)&(m<=hi)].dropna(subset=['y',a,b]); 
        if len(z)<20: continue
        x,y,d=cell(z,t,a,b); g=d.groupby('m'); yr=d.groupby(d.m.str[:4]).g.mean(); lo1=max(d.g[d.m.str[:4]!=k].mean() for k in yr.index)
        print(name,w,'vs',b,'n',len(z),'mon',d.m.nunique(),f'{x:.3f} vs {y:.3f}','b1',bb(g,1),'b3',bb(g,3),'b6',bb(g,6),'drop1max',round(lo1,3),'yrs',f'{(yr<0).sum()}/{len(yr)}')
for k,t in (('potato','m3'),('rice','d30'),('rice','m1'),('pork','m2'),('beef','m2')):
    q=p[(p.key==k)&(p.target==t)&p.r9.notna()]
    b=hp.loc[(k,N[t],'all'),'best']; b='now0' if b=='now' else b; print('head decision',hp.loc[(k,N[t],'all'),['best','decision','p','holm_p']].tolist(),'dev decision',dp.loc[(k,N[t],'all'),['best','decision','gain_pct']].tolist() if (k,N[t],'all') in dp.index else None)
    show(k+' '+t,q,t,'r9',b)
# old item pear D30 r9b
o=pd.read_parquet('r9/old9_pred.parquet'); q=o[(o['item']=='pear')&(o.target=='D30')]; print(o.columns.tolist())
bk=q.block.astype(str)
for w,(lo,hi) in {'dev':('2017-01','2021-12'),'head':('2022-01','2026-11')}.items():
    z=q[(bk>=lo)&(bk<=hi)]; 
    if len(z)==0: print('no',w); continue
    e=(np.exp(z.r9b-z.actual)-1).abs()*100
    for b in ('prior','g8b'):
        f=(np.exp(z[b]-z.actual)-1).abs()*100; d=pd.DataFrame({'m':z.block.astype(str),'g':e-f}); g=d.groupby('m'); yr=d.groupby(d.m.str[:4]).g.mean()
        print('pear D30 r9b',w,b,len(z),f'{e.mean():.3f} vs {f.mean():.3f}','b1',bb(g,1),'b3',bb(g,3),'b6',bb(g,6),'drop1max',round(max(d.g[d.m.str[:4]!=k].mean() for k in yr.index),3),'yrs',(yr<0).sum(),len(yr))
do=pd.read_csv('r9/dev_old.csv'); print(do[(do['item']=='pear')&(do.target=='D30')&(do.cand=='r9b')][['best','best_mape','r9_mape','ci_low','ci_high','decision','period'] if 'period' in do else ['best','best_mape','r9_mape','ci_low','ci_high','decision']].to_string())
# recompute old scores
ho=pd.read_csv('r9/head_old.csv').set_index(['item','target','view','cand'])
s=pd.read_parquet('r8/series8.parquet'); 
for it,t in (('onion','D7'),('pear','D30'),('pork','M3'),('apple','M6'),('clove','NM')):
    z=o[(o['item']==it)&(o.target==t)]; e=((np.exp(z.r9b-z.actual)-1).abs()*100).mean(); pr=((np.exp(z.prior-z.actual)-1).abs()*100).mean(); print('old',it,t,len(z),round(e,4),ho.loc[(it,t,'all','r9b'),'r9_mape'],'prior',round(pr,4),ho.loc[(it,t,'all','r9b'),'prior_mape'])
# R8 best carried over: compare g8 mapes with r8 pool_scores
ps=pd.read_csv('r8/pool_scores.csv'); print(ps.head(3).to_string())
# chance count of CONFIRMED: sign-flip by month within all/d23 families
c=pd.read_csv('r9/head_pool.csv'); m=c[c['view'].isin(['all','d23'])]; print('cells',len(m),'confirmed',(m.decision=='CONFIRMED').sum(), 'sig worse (ci_low>0)',(m.ci_low>0).sum()); print('all views',len(c),(c.decision=='CONFIRMED').sum(),'worse',(c.ci_low>0).sum(),'holm fam',c.holm_p.notna().sum(),'min holm',c.holm_p.min()); print('confirmed by view all, ci6 fails:',((m.decision=='CONFIRMED')&~(m.ci6_high<0)).sum())
