import sys; sys.path.insert(0,'/home/user/farmprice/scripts/research/r10')
import engine10 as E, pandas as pd, numpy as np
from pathlib import Path
s=pd.read_parquet('s.parquet'); m=pd.read_csv('m.csv'); full=pd.read_parquet('full.parquet')
e=E.Engine(Path('H0')); cut=pd.Timestamp('2026-01-01'); f=e.frame(s[s.date<cut],m)
for tg in ('d1','d30','a7','a30','m0','m1','m12'):
    p=E.M.table(f,tg); q=E.M.table(full,tg)
    a=p[p.y.notna()&(p.known<cut)].set_index(['key','date']); b=q[q.y.notna()&(q.known<cut)].set_index(['key','date'])
    print(tg,len(a),len(b),'only live',len(a.index.difference(b.index)),'only full',len(b.index.difference(a.index)))
    i=a.index.intersection(b.index); 
    x=(a.loc[i].y-b.loc[i].y).abs(); print('  y diff',(x>1e-9).sum(), x.max(), [ (str(k[0]),str(k[1].date()),str(a.loc[k].known.date())) for k in x[x>1e-9].index[:4]])
    print('  feat',{c:int(((a.loc[i][c].astype(float)-b.loc[i][c].astype(float)).abs()>1e-9).sum()) for c in E.M.COLS if ((a.loc[i][c].astype(float)-b.loc[i][c].astype(float)).abs()>1e-9).any()})
    o=b.index.difference(a.index)
    if len(o): print('  full only ex',o[:5].tolist())
