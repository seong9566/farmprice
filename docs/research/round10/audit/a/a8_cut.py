import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import cut10 as K, pandas as pd, numpy as np, time
w=Path('/home/user/w'); out=w/'r10'; T=time.time()
week,month=K.load(out/'parts.csv'); s=pd.read_parquet(w/'base/series8.parquet'); car=s[s.key=='pork'].set_index('date').x.sort_index(); fc=K.carcass_fc(out,'pork')
D=pd.Timestamp('2024-06-28')
days=K.marks(car); days=days[days<='2024-08-15']
def run(we,mo,ca,f):
    r=K.frame(we,mo,ca,f,days); r.loc[r.goal.str[:7]>'2026-11','y']=np.nan; return K.ecm(K.walk(r),mo,ca)
a=run(week,month,car,fc); print('t',time.time()-T,flush=True)
old=pd.read_parquet(out/'cut10_2026-11.parquet'); k=['part','date','target']
z=a.merge(old,on=k,suffixes=('','_o')); print('저장본과 같은가',len(z),{c:float((z[c]-z[c+'_o']).abs().max()) for c in('last','mix','ecm','c10')},'NaN 불일치',int((z.c10.isna()!=z.c10_o.isna()).sum()))
rng=np.random.default_rng(3); we,mo,ca,f=week.copy(),month.copy(),car.copy(),fc.copy()
i=we.index+pd.Timedelta(days=6+9)>D; we[i]+=rng.normal(.4,.3,we[i].shape)
j=mo.index.to_timestamp(how='end').normalize()+pd.Timedelta(days=10)>D; mo[j]+=rng.normal(.4,.3,mo[j].shape)
ca[ca.index>D]+=.5; f[f.index>D]+=.5
b=run(we,mo,ca,f); z=a[a.date<=D].merge(b,on=k,suffixes=('','_b')); print('흔든 뒤 D까지',len(z),{c:float((z[c]-z[c+'_b']).abs().max()) for c in('last','mtd','dcar','gap','mom','sea','exp','passn','pass','mix','ecm','c10')},'NaN 불일치',int((z.c10.isna()!=z.c10_b.isna()).sum()))
