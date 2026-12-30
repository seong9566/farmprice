import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import score10 as C, pandas as pd, numpy as np
w=Path('/home/user/w')
e=C.load(w); p=pd.read_parquet(w/'r10/pred10.parquet')
m=e.merge(p,on=['key','date','target'],suffixes=('','_s')); print('pred10 rows',len(e),len(p),'maxdiff',{c:float((m[c]-m[c+'_s']).abs().max()) for c in('c10','g10','p10','y')})
e=e[e.date<'2022-01-01']
old,pl=C.old_rows(w,e),C.pool_rows(w,e); old=old[old.block<'2022-01']
o,om,op=C.old_table(old,'dev',None); q,qm,qp=C.pool_table(pl,'dev',None)
new=pd.concat([op.assign(space='old'),qp.assign(space='pool')])
ch=pd.read_csv(R+'r10/choice10.csv')
z=ch.merge(new,on=['space','key','target'],how='outer',suffixes=('_f','_n'),indicator=True)
print(z._merge.value_counts().to_dict(),'final 다른 칸',(z.final_f!=z.final_n).sum())
for c in ('dev_c10','dev_g10','dev_p10','dev_o10','dev_last'): print(c,(z[c+'_f']-z[c+'_n']).abs().max())
print('pool block max',pl[(pl.block<='2021-12')&pl.y.notna()].known.max())
