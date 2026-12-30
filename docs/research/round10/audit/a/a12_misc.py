import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import score10 as C, pandas as pd, numpy as np
from score7 import holm, block_ci
w=Path('/home/user/w'); o=w/'r10'
h=pd.read_csv(o/'head10_pool.csv'); d=pd.read_csv(o/'dev10_pool.csv'); H=h[h['view']=='all'].set_index(['key','target']); D=d[d['view']=='all'].set_index(['key','target'])
v=h[h.decision=='CONFIRMED']; m=((h['view']=='all')&h.target.isin(['D7','D30','M3','M6']))|((h['view']=='d23')&(h.target=='NM'))
print('pool 주 가설 확인을 kind별',h[m].groupby('kind').decision.apply(lambda s:f"{(s=='CONFIRMED').sum()}/{len(s)}").to_dict(),'view=all 전체',H.groupby('kind').decision.apply(lambda s:f"{(s=='CONFIRMED').sum()}/{len(s)}").to_dict())
n=h[m&(h.kind!='old')]; print('신규만 Holm 최소',min(holm(dict(enumerate(n.p.dropna()))).values()),len(n)); x=n[n.final_mape<n.best9_mape]; print('신규만 낮은 칸',len(x),'/',len(n)); print(n.assign(r=n.final_mape/n.r9_mape_).groupby('target').r.agg(['median','mean',lambda s:(s<1).sum(),'size']).round(3))
# 같은 품목인데 old 표와 pool 표의 판정이 다른 칸
a=pd.read_csv(o/'head10_old.csv'); a=a[a['view'].isin(['all','d23'])].merge(h,left_on=['item','target','view'],right_on=['key','target','view'],suffixes=('_old','_pool')); y=a[(a.decision_pool=='CONFIRMED')]
print(y[['item','target','view','n_old','n_pool','best9_old','best9_mape_old','final_mape_old','decision_old','best9_pool','best9_mape_pool','final_mape_pool','decision_pool']].round(2).to_string())
# keep10: 사후 선택의 낙관
s=pd.read_csv(o/'serve_mape.csv'); s=s[s.base=='now'].set_index(['key','target']); j=s.join(D[['now_mape','final_mape']].add_suffix('_dev'),how='inner'); j['pre']=np.where(j.final_mape_dev>j.now_mape_dev,j.base_mape,j.final_mape)
print('keep 칸',(pd.read_csv(o/'serve_mape.csv').eval('serve==base')).sum(),'개발 기간 표본 있는 칸',len(j),'현재가 유지: 사후',(j.serve=='now').sum(),'개발기간 규칙',(j.final_mape_dev>j.now_mape_dev).sum(),'겹침',((j.serve=='now')&(j.final_mape_dev>j.now_mape_dev)).sum())
print('평균 MAPE 사후',j.serve_mape.mean().round(4),'개발기간 규칙',j.pre.mean().round(4),'늘 final',j.final_mape.mean().round(4),'keep된 칸만',j[j.serve=='now'][['serve_mape','pre','final_mape']].mean().round(3).to_dict())
J=pd.read_csv(o/'serve_mape.csv'); J=J[J.serve==J.base]; print('차이가 1% 안인 keep 칸',(J.final_mape/J.base_mape<1.01).sum(),'5% 안',(J.final_mape/J.base_mape<1.05).sum(),'/',len(J))
# p10 결합 무게 누수
e=pd.read_parquet(o/'walk/m3.parquet'); e['c10']=e[C.E].mean(axis=1).where(e.lgb.notna()); q=e.assign(now=0.0); p0=C.weighted(q,q.c10); q2=q.copy(); i=q2.known>=pd.Timestamp('2024-01-01'); q2.loc[i,'y']+=np.random.default_rng(1).normal(.5,1,i.sum()); p1=C.weighted(q2,q2.c10); k=(e.date<'2025-01-01').to_numpy(); print('p10 m3 2024년까지 차',np.nanmax(np.abs(p0[k]-p1[k])),'2025~ 차',np.nanmax(np.abs(p0[~k]-p1[~k])))
# parity
r=pd.read_csv(o/'parity10.csv'); print(r.groupby('day').diff_pct.describe().round(4)); r['rel']=r.diff_pct; print(r[r.diff_pct>.01].groupby('key').size().to_dict())
# H4 묵은 자료
st=pd.read_csv(o/'head10_stale.csv'); z=st[(st.horizon=='D30')&st.gap_days.between(1,6)]; print('H4',len(z),z.groupby('gap_days').agg(i=('interp10','mean'),c=('cap9','mean'),low=('interp10',lambda s:(s<z.loc[s.index,'cap9']).mean()),sig=('ci_high',lambda s:(s<0).mean())).round(3)); b=st[(st.horizon=='D7')]; print('D7 차',(b.interp10-b.cap9).abs().max())
dv=pd.read_csv(o/'demand_value.csv'); print('H6 수요 칸',len(dv),'Holm 최소(전체)',min(holm(dict(enumerate(dv.p.dropna()))).values()),'이로운 방향이고 CI<0',(dv.ci_high<0).sum())
