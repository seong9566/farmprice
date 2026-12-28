import sys; sys.path[:0]=['/home/user/farmprice/scripts/research/r9','/home/user/farmprice/scripts/research/r8']
from pathlib import Path
import pandas as pd, numpy as np, time, frame9 as G, arrive9 as A, auction9 as U
F=G.F; W=Path('r9'); R=Path('r8'); rng=np.random.default_rng(0)
S=pd.read_parquet(R/'series8.parquet'); meta=pd.read_csv(R/'series_meta.csv'); st=pd.read_parquet(W/'frame9.parquet')
old=pd.read_parquet(R/'frame8.parquet'); wx=old.filter(regex='^w_').groupby(old.date).first(); F.weather=lambda _:wx
K0=pd.read_csv(W/'krei9.csv'); V0=pd.read_parquet(W/'volume9.parquet'); g0=pd.read_parquet(W/'garak_daily.parquet'); g0['date']=pd.to_datetime(g0.date); FM=pd.read_parquet(W/'fm9.parquet')
def arrive(v):
    f=A.frame(v,K0x); f['outlook']=np.log1p(f.outlook.clip(-60,100)/100); f['out_gap']=f.outlook-f.yoy; f['ly_gap']=f.last_year-f.m7; f['recent'],f['season']=f.m7,f.m7+f.move
    first=(v.date.min()+pd.DateOffset(months=24)).normalize(); p=[]
    for t,g in f.groupby('target'):
        g=g.reset_index(drop=True); g['model']=A.model(g,["ly_gap","move","trend","yoy","pyoy","pchg"],first); p.append(g)
    return pd.concat(p)
for D in sys.argv[1:]:
    t0=time.time(); D=pd.Timestamp(D); s=S.copy()
    m=s.date>D
    for c in ('x','mid','seoul'): s.loc[m,c]+=rng.normal(0,.3,m.sum())
    s.loc[m,'spread']*=3; s.loc[m,'heads']*=2
    f=G.year_ahead(F.build(s,meta,R).reset_index(drop=True),s)  # 고친 frame9와 같은 순서
    k=pd.concat([K0,G.pork_rows(Path('data/raw/krei_pork_outlook/pork_outlook.csv'),W/'krei/index.json',s)],ignore_index=True)
    b=pd.to_datetime(k['pub'])>=D
    for c in ('ship','area'): k.loc[b,c]=k.loc[b,c]*-2+5
    for c in ('price',): k.loc[b,c]*=1.5
    K0x=K0.copy(); bb=pd.to_datetime(K0x['pub'])>=D; K0x.loc[bb,['ship','area']]=K0x.loc[bb,['ship','area']]*-2+5
    f=f.join(G.krei_features(f,G.krei_rows(k),s))
    g=g0.copy(); q=g.date>D; g.loc[q,'price_kg_median']*=np.exp(rng.normal(0,.5,q.sum()))
    f=f.merge(U.build(g,s),on=['key','date'],how='left')
    v=V0.astype({'kg':float,'amount':float}); q=v.date>D-pd.Timedelta(days=2); v.loc[q,'kg']*=np.exp(rng.normal(0,.7,q.sum())); v.loc[q,'amount']*=np.exp(rng.normal(0,.7,q.sum()))
    f=f.join(G.volume_features(f,v,arrive(v)))
    fm=FM.copy(); q=pd.to_datetime(fm.date)>D; cs=[c for c in fm if c[0]=='c' and c[1:].isdigit()]; fm.loc[q,cs]+=.5
    f=f.join(G.fm_features(f,fm))
    a=st[st.date<=D].set_index(['key','date']); b=f[f.date<=D].set_index(['key','date']).reindex(a.index)
    r=[]
    for c in a.columns:
        if c.startswith(('y_','known')) or a[c].dtype==object or not pd.api.types.is_numeric_dtype(a[c]): continue
        x,y=a[c].to_numpy(float),b[c].to_numpy(float); d=(np.abs(x-y)>1e-6)|(np.isnan(x)!=np.isnan(y))
        if d.any(): i=a.index[d]; r.append((c,d.sum(),np.nanmax(np.abs(x-y)),sorted(set(i.get_level_values(0)))[:6],i.get_level_values(1).min().date(),i.get_level_values(1).max().date()))
    print(D.date(),'rows',len(a),'cols',a.shape[1],'changed:',len(r),'sec',round(time.time()-t0)); print(pd.DataFrame(r,columns=['col','n','max','keys','from','to']).to_string(),flush=True)
