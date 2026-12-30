import sys; R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8']
import model10 as M, pandas as pd, numpy as np
r=pd.read_csv('/home/user/w/r10/parity10.csv'); print(r.groupby('target').diff_pct.agg(['median','mean','max']).round(3).T.to_string())
f=pd.read_parquet('/home/user/w/r10/frame10.parquet'); d=M.table(f,'d30'); st=pd.Timestamp('2026-01-01'); b=d[(d.date>=st)&d.date.isin(pd.to_datetime(['2026-02-09','2026-05-18','2026-08-24','2026-11-16']))]
p=b[['key','date']].join(M.Bundle('d30',threads=2).fit(d[d.y.notna()&(d.known<st)]).predict(b)); w=pd.read_parquet('/home/user/w/r10/walk/d30.parquet'); z=p.merge(w,on=['key','date'],suffixes=('','_w')); print('스레드 2 대 저장본(1):',{c:(float((np.expm1(z[c]-z[c+'_w']).abs()*100).median()),float((np.expm1(z[c]-z[c+'_w']).abs()*100).max())) for c in M.EXPERTS})
