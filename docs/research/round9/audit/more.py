import pandas as pd, numpy as np
# choice9 재확인, 도매 부위 수준 오차의 불확실성, 품종 전환·범위 간단 확인
d=pd.read_csv('r9/dev_old.csv'); q=d[(d['view']=='all')&d.cand.isin(['r9','r9b'])&(d.covered_pct>50)].pivot_table(index=['item','target'],columns='cand',values='r9_mape'); c=pd.read_csv('r9/choice9.csv').set_index(['item','target']); print('choice mismatch',(np.where(q.r9<q.r9b,'r9','r9b')!=c.choice.reindex(q.index)).sum(),len(q))
st=pd.read_csv('r9/cuts9_pred.csv',low_memory=False); st=st[(st.stage=='도매(부분육)')&st.avg9.notna()&(st.target>='2022-01')]; e=((np.exp(st.avg9-st.actual)-1).abs()*100).groupby([st.base_day,st.target]).mean()
rng=np.random.default_rng(0)
for bd in (31,23):
    v=e[bd]; x=v.to_numpy(); n=len(x); i=((rng.integers(0,n,(4000,n//3+1))[:,:,None]+np.arange(3))%n).reshape(4000,-1)[:,:n]; print(bd,'MAPE',x.mean().round(3),'90%',np.quantile(x[i].mean(1),[.05,.95]).round(2),'by year',v.groupby(v.index.str[:4]).mean().round(2).to_dict(),'P(<=2.2)',(x[i].mean(1)<=2.2).mean())
r=pd.read_parquet('r9/range9.parquet'); 
for k,t in (('onion','d30'),('pork','m1'),('baechu','d7')):
    z=r[(r.key==k)&(r.target==t)&(r.date>='2022')].dropna(subset=['y','lo80']); print(k,t,((z.y>=z.lo80)&(z.y<=z.hi80)).mean().round(3))
h=pd.read_csv('r9/head_range.csv'); print('cov80 in 75-85 share',h.cov80.between(75,85).mean().round(3),h.groupby('target').cov80.mean().round(1).to_dict())
f=pd.read_csv('r9/fair9.csv'); f=f[f['view'].isin(['all','d23'])]; print('R9 가 이긴 칸 비율(최고/미리고른/8차 g8)',(f.gain_pct>0).mean(),(f.gain_vs_picked_pct>0).mean(),(f.gain_vs_g8_pct>0).mean())
