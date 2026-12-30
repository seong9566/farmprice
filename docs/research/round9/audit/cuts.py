import sys; sys.path[:0]=['/home/user/farmprice/scripts/research/r9','/home/user/farmprice/scripts/research/r8']
from pathlib import Path
import pandas as pd, numpy as np, cuts9 as C9
C=C9.C; D=Path('data'); a=C.load_auction(D)['pork']; car=C9.carcass(Path('r9'),'experts9.parquet','pork'); P=C.load_pork_wholesale(D)
st=pd.read_csv('r9/cuts9_pred.csv',low_memory=False); st=st[st.stage=='도매(부분육)']
q=st[st.target>='2022-01']; print(q[q.avg9.isna()].groupby(['base_day','target']).size())
# 1) perturb future: for origin c, change p>c-known, a>c-1(23) or >c(31), car dates>base date
rng=np.random.default_rng(1)
for bd in (31,23):
    kn=0 if bd==31 else 1; bad=0;n=0;ex=[]
    for part in ('삼겹살','뒷다리'):
        for o in ('2022-06','2023-03','2024-09','2025-01','2026-05'):
            c=pd.Period(o,'M'); p=P[part].copy(); aa=a.copy(); cc=car.copy()
            p[p.index>c-kn]+=rng.normal(0,.3,(p.index>c-kn).sum()); aa[aa.index>c-kn]+=rng.normal(0,.3,(aa.index>c-kn).sum())
            lim=pd.Timestamp(f'{o}-23') if bd==23 else c.end_time; m=cc.index>lim; cc.loc[m]+=.3
            r=C9.wholesale(p,aa,cc,bd).set_index('origin').loc[o]; s=st[(st.part==part)&(st.base_day==bd)].set_index('origin').loc[o]
            for m_ in ('flat','sflat','ecm8','ecm9','avg9'):
                n+=1; d=abs(r[m_]-s[m_]); bad+=d>1e-9
                if d>1e-9: ex.append((part,o,m_,round(d,4)))
    print('base',bd,'checked',n,'changed',bad,ex[:8])
# 2) Robustness
q=st.dropna(subset=['flat','sflat','ecm8','ecm9','avg9'])
E={m:(np.exp(q[m]-q.actual)-1).abs()*100 for m in ('flat','sflat','ecm8','ecm9','avg9')}; e=pd.DataFrame(E).assign(t=q.target,bd=q.base_day)
def bb(d,size,B=4000):
    r=np.random.default_rng(3); n=len(d); s=r.integers(0,n,(B,int(np.ceil(n/size)))); i=((s[:,:,None]+np.arange(size))%n).reshape(B,-1)[:,:n]; m=d[i].mean(1); return np.quantile(m,[.05,.95]).round(3)
for bd in (31,23):
    for w,(lo,hi) in {'head':('2022-01','2026-11')}.items():
        g=e[(e.bd==bd)&(e.t>=lo)&(e.t<=hi)].groupby('t')[list(E)].mean(); print(bd,w,len(g),g.mean().round(3).to_dict())
        for b in ('sflat','ecm8','ecm9'):
            d=(g.avg9-g[b]); y=d.groupby(d.index.str[:4]).mean(); lo1=[round(d[d.index.str[:4]!=k].mean(),3) for k in y.index]
            print('  avg9-',b,round(d.mean(),3),'b1',bb(d.to_numpy(),1),'b3',bb(d.to_numpy(),3),'b6',bb(d.to_numpy(),6),'drop-year max',max(lo1),'years won',int((y<0).sum()),'/',len(y))
# parts
g=e.assign(part=q.part); print(g[(g.t>='2022-01')].groupby(['bd','part'])[list(E)].mean().round(2))
