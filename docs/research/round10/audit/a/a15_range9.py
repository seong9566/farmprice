import pandas as pd, numpy as np, pyarrow.parquet as pq
w='/home/user/w/'; print(pq.read_schema(w+'r9/range9.parquet').names); r=pd.read_parquet(w+'r9/range9.parquet'); N={'d1':'D1','d3':'D3','d7':'D7','d14':'D14','d30':'D30','a7':'A7','a30':'A30','m0':'CM','m1':'NM','m2':'M2','m3':'M3','m6':'M6','m12':'M12'}
r['target']=r.target.replace(N); b=pd.read_parquet(w+'r10/bands10.parquet'); b=b[(b.space=='pool')&b.y.notna()&b.lo80.notna()&b.block.between('2022-01','2026-11')]
z=b.merge(r[['key','date','target','y','lo80','hi80','lo50','hi50']],on=['key','date','target'],suffixes=('','9')); print('줄',len(b),'공통',len(z),'정답 차',(z.y-z.y9).abs().max(),'9차 lo80 중앙',z.lo809.median(),z.lo80.median())
for s in('','9'):
    z['c'+s]=z.y.between(z['lo80'+s],z['hi80'+s])*100.; z['s'+s]=(z['hi80'+s]-z['lo80'+s]+10*(z['lo80'+s]-z.y).clip(lower=0)+10*(z.y-z['hi80'+s]).clip(lower=0))*100; z['wd'+s]=(z['hi80'+s]-z['lo80'+s])*100
g=z.groupby(['target','key'])[['c','c9','s','s9','wd','wd9']].mean().join(z.groupby(['target','key']).size().rename('n')); g=g[g.n>=60]
print('75~85 칸 10차/9차',g.c.between(75,85).mean()*100,g.c9.between(75,85).mean()*100,len(g)); g['rel']=g.s/g.s9
print(g.assign(ok=g.c.between(75,85)*100,ok9=g.c9.between(75,85)*100).groupby('target')[['c','c9','ok','ok9','s','s9','rel','wd','wd9']].mean().round(2).to_string()); print('구간 점수 10차가 낮은 칸',(g.rel<1).mean(),'평균 비',g.rel.mean())
h=pd.read_csv(w+'r9/head_range.csv'); print('9차 저장표 75~85',h.cov80.between(75,85).mean()*100)
