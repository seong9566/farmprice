import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import risk10 as K, pandas as pd, numpy as np
w=Path('/home/user/w'); b=pd.read_parquet(w/'r10/bands10.parquet'); h=pd.read_csv(w/'r10/head10_range.csv')
q=b[b.y.notna()&b.lo80.notna()&(b.block>='2022-01')&(b.block<='2026-11')]
g=q.assign(c50=q.y.between(q.lo50,q.hi50),c80=q.y.between(q.lo80,q.hi80),c90=q.y.between(q.lo90,q.hi90),s=(q.hi80-q.lo80+10*(q.lo80-q.y).clip(lower=0)+10*(q.y-q.hi80).clip(lower=0))*100).groupby(['space','target','key'])[['c50','c80','c90','s']].mean().reset_index()
z=h.merge(g,on=['space','target','key']); print(len(h),len(z),'포함률 차',*( (z['cov'+v]-z['c'+v]*100).abs().max() for v in('50','80','90')),'점수',(z.interval_score80-z.s).abs().max())
print('75~85 칸 %',h.cov80.between(75,85).mean()*100, h.groupby('space').cov80.apply(lambda s:s.between(75,85).mean()*100).to_dict()); print(h.assign(ok=h.cov80.between(75,85)*100).groupby(['space','target'])[['cov50','cov80','cov90','ok','interval_score80']].mean().round(1).to_string())
# 9차 범위와 같은 칸
r9=pd.read_csv(w/'r9/head_range.csv'); print(r9.columns.tolist(), len(r9)); print(r9.head(3).to_string())
D=pd.Timestamp('2024-06-30')  # 달별 갱신의 누수: 그 뒤 공개되는 정답을 흔듦
for sp,t in(('pool','D30'),('old','NM')):
    d=b[(b.space==sp)&(b.target==t)]; cols=['key','cat','date','known','y','p','block','now']
    sc=d.vol if sp=='pool' else pd.Series(1.0,d.index); d=d[cols].assign(scale=sc); a=K.bands(d); e=d.copy(); i=e.known>=pd.Timestamp('2024-06-01'); e.loc[i,'y']+=np.random.default_rng(2).normal(.5,.5,i.sum()); c=K.bands(e)
    m=a[a.date<='2024-06-30'].merge(c,on=['key','date'],suffixes=('','_c')); o=a.merge(b[(b.space==sp)&(b.target==t)],on=['key','date'],suffixes=('','_o'))
    print(sp,t,len(m),'흔든 뒤 차',float((m.lo80-m.lo80_c).abs().max()),float((m.hi90-m.hi90_c).abs().max()),'저장본 차',float((o.lo80-o.lo80_o).abs().max()))
