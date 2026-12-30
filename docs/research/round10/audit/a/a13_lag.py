import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import cut10 as K, cutcmp10 as Q, pandas as pd, numpy as np
from score7 import block_ci, block_p; from score9 import long_ci
w=Path('/home/user/w'); out=w/'r10'; L=int(sys.argv[1]); K.WEEK_LAG=L
week,month=K.load(out/'parts.csv'); s=pd.read_parquet(w/'base/series8.parquet'); car=s[s.key=='pork'].set_index('date').x.sort_index(); fc=K.carcass_fc(out,'pork'); 
dd=K.marks(car); dd=dd[dd<='2026-10-31']; f=K.frame(week[K.FIVE],month[K.FIVE],car,fc,dd); f=f[f.target.isin(['m0','m1'])]; f.loc[f.goal.str[:7]>'2026-11','y']=np.nan
r=K.ecm(K.walk(f),month,car)
for v,b in(('23일',23),('말일',31)):
    a=Q.avg9(month[K.FIVE],car,fc[['m0','m1']],23 if b==23 else 30); z=K.view(r[r.target=='m1'],b).merge(a.rename(columns={'target':'goal'})[['part','goal','avg9']],on=['part','goal']).dropna(subset=['actual','avg9','c10']); z=z[z.goal>='2022-01']
    d=(np.abs(np.expm1(z.c10-z.actual))-np.abs(np.expm1(z.avg9-z.actual))).to_numpy()*100
    print('주 지연',L,v,len(z),z.goal.min(),'c10',round(np.abs(np.expm1(z.c10-z.actual)).mean()*100,3),'avg9',round(np.abs(np.expm1(z.avg9-z.actual)).mean()*100,3),'CI',np.round(block_ci(z.goal.to_numpy(),d),3),'6달',np.round(long_ci(z.goal,d),3),'p',round(block_p(z.goal.to_numpy(),d),4),'씨앗별 위 끝',[round(block_ci(z.goal.to_numpy(),d,seed=i)[1],3) for i in range(6)],flush=True)
