import sys; sys.path[:0]=['/home/user/farmprice/scripts/research/r9','/home/user/farmprice/scripts/research/r8']
from pathlib import Path
import pandas as pd, numpy as np, frame9 as G
s=pd.read_parquet('r8/series8.parquet')
k=pd.read_csv('r9/krei9.csv'); po=G.pork_rows(Path('data/raw/krei_pork_outlook/pork_outlook.csv'),Path('r9/krei/index.json'),s)
k=pd.concat([k,po]); k['pub']=pd.to_datetime(k['pub']); k=k[k.k.between(0,2)]
q=k.drop_duplicates(['item','pub']).copy()
q['early']=pd.PeriodIndex(q.issue,freq='M')>q['pub'].dt.to_period('M')
q['late']=pd.PeriodIndex(q.issue,freq='M')<q['pub'].dt.to_period('M')
print(q.groupby(['item',q['pub'].dt.year>=2022]).agg(n=('early','size'),early=('early','mean'),late=('late','mean'),day=('pub',lambda x:x.dt.day.median())))
f=pd.read_parquet('r9/frame9.parquet',columns=['key','date','kr_imp0','kr_imp_t_m1','kr_dprev'])
out=[]
for key,g in f.groupby('key'):
    it=G.KREI.get(key); a=q[q['item']==it].sort_values('pub') if it else q.iloc[:0]
    if len(a)==0: continue
    p=np.sort(a['pub'].unique()); at=np.searchsorted(p,g.date.to_numpy(),side='left')-1
    iss=pd.PeriodIndex(a.drop_duplicates('pub').set_index('pub').issue.reindex(p),freq='M')
    m=pd.PeriodIndex(g.date,freq='M'); leak=(at>=0)&((iss[np.maximum(at,0)]-1)>=m)&g.kr_imp0.notna().to_numpy()
    d=g.date.dt.day.between(19,23).to_numpy(); e=(g.date.dt.day>=25).to_numpy(); y=(g.date>='2022').to_numpy()
    out.append((key,leak[y].mean()*100,leak[y&d].mean()*100,leak[y&e].mean()*100,leak.sum()))
print(pd.DataFrame(out,columns=['key','leak%head','d19-23','d25+','n']).round(1).to_string())
