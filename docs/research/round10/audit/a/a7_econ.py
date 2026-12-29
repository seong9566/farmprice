import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import econ10 as X, pandas as pd, numpy as np
from econ8 import buyer
w=Path('/home/user/w'); r=pd.read_parquet(w/'r10/cut10_2026-11.parquet'); old=pd.read_csv(w/'r10/econ10.csv'); old=old[(old.user=='정육점(돼지 부위)')&(old.cost_level=='보통')].set_index('key')
r=r[(r.target=='w7')&(r.date.dt.day_of_week==0)&(r.date>='2022-01-01')].dropna(subset=['actual'])
s=pd.read_csv(w/'r10/parts.csv',dtype={'grade':str}); q=s[(s.species=='pork')&(s.freq=='W')]; print('등급',q.grade.unique(),'중복',q.duplicated(['part','start']).sum())
now=np.log(q.drop_duplicates(['part','start'],keep='last').assign(d=lambda x:pd.to_datetime(x.start)).pivot(index='d',columns='part',values='won'))
out=[]
for part,g in r.groupby('part'):
    g=g.sort_values('date'); cur=now[part].reindex(g.date).to_numpy(); y=g.actual.to_numpy()-cur; L=g['last'].to_numpy(); c=g.c10.to_numpy(); ok=np.isfinite(y)&np.isfinite(c)
    base=dict(date=g.date.to_numpy()[ok],y=y[ok],now_abs=cur[ok],season_full=(g.sea*7/30.4).to_numpy()[ok],ma30=(-g.mom).to_numpy()[ok])
    v={'보고(p=c10-아는값)':dict(g8=(c-L)[ok]),'계절 이중축소 고침':dict(g8=(c-L)[ok],season_full=g.sea.to_numpy()[ok]),'p=c10-지금 내는 값':dict(g8=(c-cur)[ok],season_full=g.sea.to_numpy()[ok]),'지금 값 알고 평균규칙도':dict(g8=(c-cur)[ok],season_full=(g['last']+g.sea).to_numpy()[ok]-cur[ok],ma30=(L-g.mom.to_numpy()-cur)[ok])}
    for n,z in v.items():
        b=buyer(pd.DataFrame({**base,**z}),.01); out.append((n,part,b['save_forecast_pct'],b['best_no_forecast'],b[f"save_{b['best_no_forecast']}_pct"],b['extra_vs_best_pp'],b['extra_ci_low'],b['extra_ci_high'],b['use_forecast_pct'],b['save_season_pct'],b['use_season_pct']))
    d=(L-cur)[ok]; out.append(('참고: 아는값-지금값 표준편차%/예측변화와 상관',part,d.std()*100,'',np.corrcoef((c-L)[ok],(cur-L)[ok])[0,1],np.corrcoef((c-L)[ok],y[ok])[0,1],np.corrcoef((c-cur)[ok],y[ok])[0,1],*[np.nan]*4))
o=pd.DataFrame(out,columns='판 part fc best plain extra lo hi use season useS'.split()); print(o.round(3).to_string()); print(o.groupby('판')[['fc','plain','extra','lo','useS']].mean().round(3)); print('보고값 재현', (o[o['판'].str.startswith('보고')].set_index('part').fc-old.forecast_pct).abs().max())
print('--- 신중한 규칙(p-2%)')
for part,g in r.groupby('part'):
    g=g.sort_values('date'); cur=now[part].reindex(g.date).to_numpy(); y=g.actual.to_numpy()-cur; ok=np.isfinite(y)&g.c10.notna().to_numpy(); p=(g.c10-g['last']).to_numpy()
    f=lambda se,lo: buyer(pd.DataFrame(dict(date=g.date.to_numpy()[ok],y=y[ok],now_abs=cur[ok],season_full=(g.sea*se).to_numpy()[ok],ma30=(-g.mom).to_numpy()[ok],g8=lo[ok])),.01)
    a,b,c=f(7/30.4,p-.02),f(1,p-.02),f(1,g.c10.to_numpy()-cur-.02)
    print(part,*[f"{z['extra_vs_best_pp']:.3f} [{z['extra_ci_low']:.3f},{z['extra_ci_high']:.3f}] {z['best_no_forecast']}" for z in(a,b,c)])
# 같은 결함이 다른 사용자에도 있는지: bands와 walk의 season_full은 log 변화 전체
