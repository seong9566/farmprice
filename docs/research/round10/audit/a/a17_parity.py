import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8']
import frame10 as F, model10 as M, pandas as pd, numpy as np
w=Path('/home/user/w'); s=pd.read_parquet(w/'base/series8.parquet'); m=pd.read_csv(w/'base/series_meta.csv'); f=pd.read_parquet(w/'r10/frame10.parquet')
F.cities=lambda k,x: pd.DataFrame({'key':pd.Series(dtype=str),'date':pd.Series(dtype='datetime64[ns]')})
st=pd.Timestamp('2026-01-01'); g=F.build(s[s.date<st],m,None); par=pd.read_csv(w/'r10/parity10.csv')
for t in('m1',):
    d,q=M.table(f,t),M.table(g,t); a,c=d[d.y.notna()&(d.known<st)],q[q.y.notna()&(q.known<st)]; b=d[d.date>=st]; k=a.merge(c[['key','date']],on=['key','date'],how='left',indicator=True); x=k[k._merge=='left_only']
    print(t,'학습 줄 과거시험',len(a),'그날 자료로 만들면',len(c),'더 든 줄',len(x),'known',x.known.min(),x.known.max(),x.known.value_counts().head(3).to_dict())
    p=M.Bundle(t).fit(c).predict(b); r=pd.read_parquet(w/f'r10/walk/{t}.parquet'); z=b[['key','date','y','cat','known']].join(p).merge(r,on=['key','date'],suffixes=('','_w')); z['L'],z['W']=z[list(M.EXPERTS)].mean(axis=1),z[[e+'_w' for e in M.EXPERTS]].mean(axis=1)
    df=(np.expm1(z.L-z.W).abs()*100); print('  차이 중앙/평균/최대 %',df.median().round(3),df.mean().round(3),df.max().round(3))
    u=par[(par.target==t)&~par.key.isin(['beef','pork'])].copy(); dd={'2026-02-10':None}; 
    z['ds']=z.date; u['day']=pd.to_datetime(u.day)-pd.Timedelta(days=1); h=pd.merge_asof(u.sort_values('day'),z.sort_values('date')[['key','date','L','W']],left_on='day',right_on='date',by='key',direction='backward'); h['bt']=(h.W-h.backtest).abs(); h=h[h.bt<1e-9]; print('  엔진값과 견줌(농산물)',len(h),'엔진-재학습 최대',(h.live-h.L).abs().max(),'엔진-과거시험 최대',(h.live-h.W).abs().max())
    y=z[z.y.notna()]; print('  2026 MAPE 과거시험',(np.expm1(y.W-y.y).abs()*100).mean().round(3),'그날 자료',(np.expm1(y.L-y.y).abs()*100).mean().round(3),len(y))
