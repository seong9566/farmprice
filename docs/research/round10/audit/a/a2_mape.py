# 채점 코드(judge, block_ci, holm)를 쓰지 않고 처음부터 다시 계산
import pandas as pd, numpy as np
from scipy.stats import t as T
w='/home/user/w/'; R='/home/user/farmprice/scripts/research/r10/'
ch=pd.read_csv(R+'choice10.csv')
A=lambda p,y: np.abs(np.exp(p-y)-1)*100
def ci(b,g,seed=123,n=4000):
    s=pd.DataFrame({'b':b,'g':g}).groupby('b').g.agg(['sum','size']); k=np.random.default_rng(seed).integers(0,len(s),(n,len(s)))
    m=s['sum'].to_numpy()[k].sum(1)/s['size'].to_numpy()[k].sum(1); return np.quantile(m,[.05,.95])
def nw(b,g):
    m=pd.Series(g).groupby(b).mean().sort_index().to_numpy(); n=len(m); e=m-m.mean(); v=(e@e+ (e[1:]@e[:-1]))/n
    return 2*T.sf(abs(m.mean())/np.sqrt(v/n),n-1) if v>0 else np.nan
o=pd.read_parquet(w+'r10/old10_pred.parquet'); h=pd.read_csv(w+'r10/head10_old.csv'); o=o[o.period=='head']
od=pd.read_parquet(w+'r8/old_day.parquet'); od['date']=pd.to_datetime(od.date); om=pd.read_parquet(w+'r8/old_mon.parquet')
o=o.reset_index(drop=True); a=o.merge(od[['item','date','target','g8b']].drop_duplicates(['item','date','target']),on=['item','date','target'],how='left').g8b.to_numpy()
om['origin']=pd.to_datetime(om.origin); o['origin']=pd.to_datetime(o.origin); b=o.merge(om[['item','origin','k','g8b']].drop_duplicates(['item','origin','k']),on=['item','origin','k'],how='left').g8b.to_numpy()
o['g8b']=np.where(o['name'].isin(['NM','M3','M6']),b,a)
print('old cols',[c for c in o if o[c].dtype!=object][:40]); bad=[];rows=[]
for r in h.itertuples():
    g=o[(o['item']==r.item)&(o.name==r.target)] if False else o[(o['item'].eq(r.item))&(o['name'].eq(r.target))]
    if r.view=='eom': g=g[g.on==g.groupby(g.origin.astype(str).str[:7]).on.transform('max')]
    elif r.view!='all': g=g[g.on==int(r.view[1:])]
    e,b=A(g[r.final],g.actual),A(g[r.best9],g.actual); d=(e-b).to_numpy(); lo,hi=ci(g.block.to_numpy(),d); won=(pd.Series(d).groupby(g.block.str[:4].to_numpy()).mean()<0)
    rows.append((r.item,r.target,r.view,len(g)-r.n,e.mean()-r.final_mape,b.mean()-r.best9_mape,A(g.base,g.actual).mean()-r.oper_mape,lo-r.ci_low,hi-r.ci_high,won.sum()-r.years_won,nw(g.block.to_numpy(),d)-r.p))
x=pd.DataFrame(rows,columns='item target view dn dfinal dbest doper dlo dhi dyears dp'.split()); print(x.iloc[:,3:].abs().max()); print(len(x))
print(x[x.dfinal.abs()>1e-3].head())
print(h[h['view'].isin(['all','d23'])][['item','target','view','blocks','final','oper_mape','best9','best9_mape','final_mape','gain_pct','ci_low','ci_high','p','holm_p','years_won','years','decision','covered_pct']].round(2).to_string())
