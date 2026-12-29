import pandas as pd, numpy as np
s=pd.read_parquet('r8/series8.parquet'); raw=pd.read_parquet('r8/kamis_raw.parquet'); print(raw.columns.tolist())
p=pd.read_parquet('r9/pred9.parquet',columns=['key','date','target','now','y','r9']); hp=pd.read_csv('r9/head_pool.csv').set_index(['key','target','view'])
X={k:np.exp(g.set_index('date').x) for k,g in s.groupby('key')}
H={'d1':1,'d3':3,'d7':7,'d14':14,'d30':30}; M={'m0':0,'m1':1,'m2':2,'m3':3,'m6':6}; NM={'d7':'D7','d30':'D30','m1':'NM','m3':'M3','m6':'M6','m2':'M2'}
def truth(k,d,t):
    x=X[k]
    if t in H:
        q=x[d+pd.Timedelta(days=H[t]):d+pd.Timedelta(days=H[t]+3)]; return q.iloc[0] if len(q) else np.nan
    g=d.to_period('M')+M[t]
    if g>=x.index[-1].to_period('M'): return np.nan
    q=x[g.start_time:g.end_time]; return q.mean() if len(q)>=5 else np.nan
cells=[('onion','d7','all'),('onion','m1','d23'),('clove','d30','all'),('pear','d30','all'),('pear','m1','d23'),('pork','m2','all'),('pork','m1','d23'),('beef','d7','all'),('apple','m3','all'),('baechu','m1','d23'),('radish','d30','all'),('potato','m3','all'),('potato','m1','d23'),('rice','d30','all'),('cherry','d7','all'),('jjokpa','d7','all'),('tomato','m6','all'),('strawberry','m1','d23'),('grape_shine','d7','all'),('baechu_highland','m3','all'),('citrus_noji','d30','all'),('apple_hongro','d7','all')]
r=[]
for k,t,v in cells:
    q=p[(p.key==k)&(p.target==t)&(p.date>='2020-06-01')&p.r9.notna()].copy()
    if v=='d23':
        q=q[q.date.dt.day.between(19,23)]; q=q[q.date==q.groupby(q.date.dt.to_period('M')).date.transform('max')]
    q['a']=[truth(k,d,t) for d in q.date]
    b=(q.date+pd.Timedelta(days=H[t])).dt.to_period('M') if t in H else q.date.dt.to_period('M')+M[t]
    q=q[(b>='2022-01')&(b<='2026-11')&q.a.notna()]
    cur=np.array([X[k].get(d,np.nan) for d in q.date])
    e=(cur*np.exp(q.r9)/q.a-1).abs()*100; yy=np.abs(np.log(q.a/cur)-q.y).max()
    st=hp.loc[(k,NM[t],v)] if (k,NM[t],v) in hp.index else None
    r.append((k,t,v,len(q),e.mean(),None if st is None else st.n,None if st is None else st.r9_mape,yy))
r=pd.DataFrame(r,columns=['key','t','view','n','mine','n_st','stored','max_y_diff']); print(r.round(4).to_string()); r.to_csv('r9/audit/recomputed.csv',index=False)
# raw check of the price series itself
raw['date']=pd.to_datetime(raw.exmn_ymd.astype(str)); raw['p']=pd.to_numeric(raw.exmn_dd_avg_prc,errors='coerce')/pd.to_numeric(raw.unit_sz,errors='coerce')
for k,it,v,g in (('onion','양파',['양파','햇양파'],'상품'),('carrot','당근',['무세척(국산)'],'상품'),('rice','쌀',['20kg'],'상품'),('tomato','토마토',['토마토'],'상품'),('potato','감자',['수미(노지)'],'상품')):
    q=raw[(raw.item_nm==it)&raw.vrty_nm.isin(v)&(raw.grd_nm==g)&raw.sgg_cd.astype(str).isin(['1101','2100','2200','2401','2501'])&(raw.p>0)]
    t=q.drop_duplicates(['date','sgg_cd']).pivot(index='date',columns='sgg_cd',values='p'); m=t.mean(axis=1); j=pd.concat([m,X[k]],axis=1).dropna().loc['2022':]; d=(j.iloc[:,0]/j.iloc[:,1]-1).abs(); print(k,len(j),'exact',(d<1e-6).mean().round(3),'median',d.median(),'mean',d.mean())
# pork cuts from raw
c=pd.read_csv('r9/cuts9_pred.csv',low_memory=False); w=pd.read_csv('data/raw/ekape_part_price/pork_part_price_month.csv',index_col='month')
c=c[(c.stage=='도매(부분육)')&(c.target>='2022-01')]
c['act']=[w.at[t,pt] for t,pt in zip(c.target,c.part)]
for m in ('flat','sflat','ecm8','ecm9','avg9'): c['e_'+m]=(np.exp(c[m])/c.act-1).abs()*100
print(c.groupby(['base_day','target'])[[x for x in c if x.startswith('e_')]].mean().groupby('base_day').mean()); print(c.groupby('base_day').target.agg(['min','max','nunique']))
from scipy.stats import rankdata
sp=pd.read_csv('r9/head_spike_prob.csv').set_index(['key','target','side']).auc; d=pd.read_parquet('r9/spike9_pred.parquet'); cut=pd.read_csv('r8/spike_cut.csv',index_col=0).cut
for k,t in (('onion','d30'),('baechu','d7'),('pork','m1'),('tomato','d30')):
    q=d[(d.key==k)&(d.target==t)&(d.date>='2021-06')].copy(); q['a']=[truth(k,x,t) for x in q.date]; q['c']=[X[k][x] for x in q.date]
    b=(q.date+pd.Timedelta(days=H[t])).dt.to_period('M') if t in H else q.date.dt.to_period('M')+1
    q=q[(b>='2022-01')&(b<='2026-11')&q.a.notna()&q.p_up.notna()&q.r9.notna()]
    for side,lab in (('up',q.a/q.c-1>cut[k]),('dn',q.a/q.c-1<-cut[k])):
        l=lab.to_numpy(); rk=rankdata(q['p_'+side]); n1=l.sum(); auc=(rk[l].sum()-n1*(n1+1)/2)/n1/(len(l)-n1) if n1 else np.nan
        print('AUC',k,t,side,len(q),round(auc,4),sp.get((k,NM[t],side)))
