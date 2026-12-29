import sys; sys.path.insert(0,'/home/user/farmprice/scripts/research/r10')
import engine10 as E, pandas as pd, numpy as np, time
from pathlib import Path
from datetime import datetime
at=lambda d: datetime.fromisoformat(d).replace(hour=9,tzinfo=E.KST)
e=E.Engine(Path('/home/user/audit_b/H0'),at('2026-12-29'))
s,m=e.series(); t=time.time(); full=e.frame(s,m); print('frame',time.time()-t)
s.to_parquet('s.parquet'); m.to_csv('m.csv',index=False); full.to_parquet('full.parquet')
for day in ('2026-01-01','2026-08-25'):
    f=e.frame(s[s.date<day],m)
    a=f[f.date>=pd.Timestamp(day)-pd.Timedelta(days=12)]
    for tg in ('d1','d30','a30','m0','m1','m3','m12'):
        p=E.M.table(a,tg).set_index(['key','date']); q=E.M.table(full,tg).set_index(['key','date']).reindex(p.index)
        bad={}
        for c in E.M.COLS:
            d=(p[c].astype(float)-q[c].astype(float)).abs()
            n=((d>1e-9)|(p[c].isna()!=q[c].isna())).sum()
            if n: bad[c]=(int(n),float(d.max()))
        print(day,tg,len(p),bad)
