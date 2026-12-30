import sys; sys.path[:0]=['/home/user/farmprice/scripts/research/'+r for r in('r10','r9','r8','r7')]
import numpy as np,pandas as pd,econ10 as Q, hypo10 as HY
from pathlib import Path
W=Path('/home/user/w')
# econ: 결과 파일 재현, shift 4
o=pd.read_csv(W/'r10/econ10.csv'); src=open(Q.__file__).read()
a=Q.cuts(W,'2026-11'); z=o[o.user.str.startswith('정육점(돼지')].reset_index(drop=True)
num=['extra_pp','sure_extra_pp','sure_ci_low','sure_ci_high','acted_pct']; print('econ 재현 최대차',(a[num]-z[num]).abs().max().to_dict())
print(z[z.cost_level=='보통'].groupby('user')[['extra_pp','sure_extra_pp']].mean(), z[z.cost_level=='보통'].groupby('user').best_plain.value_counts())
ns={'__file__':Q.__file__,'__name__':'x'}; exec(src.replace('.shift(2)','.shift(4)'),ns); b=ns['cuts'](W,'2026-11'); c=a.merge(b,on=['user','key','cost_level'],suffixes=('','_4')); c=c[c.cost_level=='보통']
c['sig']=c.sure_ci_low>0; c['sig4']=c.sure_ci_low_4>0; print(c.groupby('user')[['sure_extra_pp','sure_extra_pp_4','sig','sig4']].agg({'sure_extra_pp':'mean','sure_extra_pp_4':'mean','sig':'sum','sig4':'sum'})); print(c[['user','key','sure_extra_pp','sure_ci_low','sure_extra_pp_4','sure_ci_low_4']].round(3).to_string())
r=pd.read_parquet(W/'r10/cut10_2026-11.parquet'); r=r[(r.target=='w7')&(r.date.dt.day_of_week==0)&(r.date>='2022-01-01')&(r.part=='삼겹살')].sort_values('date'); print(r[['date','goal']+[c for c in r if 'known' in c]].head(3).to_string())
# hypo
O=HY.main(W); f=pd.read_csv(W/'r10/hypo10.csv'); h=O['hypo10']; print('hypo 재현',len(f)==len(h),(f.holm_p-h.holm_p).abs().max(),(f.verdict==h.verdict).all())
print(f.groupby('hypothesis').size().to_dict(), f[f.verdict.isin(['확인','구간만 통과'])].to_string()); print('H1 품목',f[f.hypothesis.str.startswith('H1')].series.unique(), 'holm nan',f.holm_p.isna().sum(), 'p nan',f.p.isna().sum())
for n,g in f.groupby('hypothesis'):
    q=g.p.dropna().sort_values(); m=len(q); adj=(q*(m-np.arange(m))).cummax().clip(upper=1); print(n,'전체 묶음 Holm과 차이',(adj-g.holm_p).abs().max())
p=pd.read_csv(W/'r10/head10_pool.csv'); print('kind',p.kind.value_counts().to_dict()); print('H2 줄 가운데 통마늘류',f[f.series.str.contains('bulb',na=False)][['hypothesis','series','target','base','new','verdict']].to_string())
m=pd.read_csv(W/'r10/market_fc.csv'); print(m.groupby(['scope','days'])[['recent','last_year','ly_x_recent','mean3']].mean().round(1)); print(pd.read_csv(W/'r10/market_value.csv').query("key=='전체'").round(3).to_string())
