# (1) 저장된 특징으로 m3, m1 을 다시 배워 저장값과 비교  (2) 월보 환산의 당월 전체 평균(미래)을 그날까지 평균으로 바꾼 특징으로 다시 배워 비교
import sys; sys.path[:0]=['/home/user/farmprice/scripts/research/r9','/home/user/farmprice/scripts/research/r8','/home/user/farmprice/scripts/research/r7']
from pathlib import Path
import pandas as pd, numpy as np, time, frame9 as G, model9 as N, score9 as Sc
f=pd.read_parquet('r9/frame9.parquet'); s=pd.read_parquet('r8/series8.parquet')
k0=pd.read_csv('r9/krei9.csv'); k=pd.concat([k0,G.pork_rows(Path('data/raw/krei_pork_outlook/pork_outlook.csv'),Path('r9/krei/index.json'),s)],ignore_index=True)
kr=G.krei_rows(k); cols=[c for c in f if c.startswith('kr_')]; g=f.copy()
# 날마다: 직전 달(issue-1)이 아직 끝나지 않은 달이면, 그날까지의 누계 평균을 쓴다
for key in ('potato','pork'):
    q=kr[kr['item']==key]; x=np.exp(s[s.key==key].set_index('date').x); sub=f[f.key==key]
    pubs=np.sort(q['pub'].unique()); iss=q.drop_duplicates('pub').set_index('pub').issue.reindex(pubs)
    at=np.searchsorted(pubs,sub.date.to_numpy(),side='left')-1; ii=pd.PeriodIndex(iss.to_numpy()[np.maximum(at,0)],freq='M'); bad=(at>=0)&((ii-1)>=pd.PeriodIndex(sub.date,freq='M'))
    days=sub.date[bad]; ser=s[s.key==key]
    for d in days:
        r=ser[ser.date<=d]; one=sub[sub.date==d]; kk=k
        if key=='pork': kk=pd.concat([k0,G.pork_rows(Path('data/raw/krei_pork_outlook/pork_outlook.csv'),Path('r9/krei/index.json'),r)],ignore_index=True)
        new=G.krei_features(one,G.krei_rows(kk),r); g.loc[one.index,cols]=new[cols].to_numpy(dtype=float)
    ch=(g.loc[sub.index,'kr_imp0']-f.loc[sub.index,'kr_imp0']).abs(); print(key,'고친 줄',bad.sum(),'kr_imp0 변화 평균',ch[bad].mean(),'최대',ch.max(),flush=True)
for t in ('m3','m1','d30'):
    st=pd.read_parquet(f'r9/experts9/{t}.parquet'); st['r9']=Sc.primary(st)
    res={}
    for tag,ff in (('same',f),('fixed',g)):
        if tag=='same' and t!='m3': continue
        t0=time.time(); r=N.run_target(ff,t,2026,ablate=False); r['r9']=Sc.primary(r); res[tag]=r; print(t,tag,'sec',round(time.time()-t0),flush=True)
        j=st.merge(r[['key','date',*Sc.MEAN,'r9']],on=['key','date'],suffixes=('','_n'))
        for c in (*Sc.MEAN,'r9'): print('  max|diff|',c,float((j[c]-j[c+'_n']).abs().max()))
        b=(j.date+pd.Timedelta(days=30)).dt.to_period('M').astype(str) if t=='d30' else (j.date.dt.to_period('M')+Sc.MON[t]).astype(str); j=j[(b>='2022-01')&(b<='2026-11')&j.y.notna()&j.r9.notna()]
        for key in ('potato','pork','onion'):
            z=j[j.key==key]; late=z.date.dt.day>=25; print('  ',key,'stored',round(Sc.ape(z.r9,z.y).mean(),3),'new',round(Sc.ape(z.r9_n,z.y).mean(),3),'d25+ stored',round(Sc.ape(z.r9[late],z.y[late]).mean(),3),'new',round(Sc.ape(z.r9_n[late],z.y[late]).mean(),3),flush=True)
# (3) M12: 특징 U/N/L_m12 이 이번 달 전체 평균(기준일 뒤 값 포함)을 쓴다. 그날까지 누계 평균으로 바꿔 다시 배운다
F=G.F; h=f.copy()
for key,z in f.groupby('key'):
    x=s[s.key==key].set_index('date').x; lv=np.exp(x); mth=x.index.to_period('M'); grp=lv.groupby(mth); mon=np.log(grp.mean())[grp.size()>=5]
    ma7=np.log(lv.rolling('7D').mean()); day=pd.DatetimeIndex(z.date); mtd=(z.now-z.mtd_gap).to_numpy(); b=day.to_period('M')
    M_=[mtd if j==1 else mon.reindex(b+12-12*j).to_numpy() for j in range(1,6)]
    Y=[F.before(ma7,day-pd.Timedelta(days=365*j),20) for j in range(1,6)]
    h.loc[z.index,'L_m12']=M_[0]; h.loc[z.index,'N_m12']=F.past_years(lambda j:M_[j-1]); h.loc[z.index,'U_m12']=F.past_years(lambda j:M_[j-1]-Y[j-1])
print('L_m12 변화 평균',(h.L_m12-f.L_m12).abs().mean(),'N',(h.N_m12-f.N_m12).abs().mean())
st=pd.read_parquet('r9/experts9/m12.parquet'); st['r9']=Sc.primary(st); r=N.run_target(h,'m12',2026,ablate=False); r['r9']=Sc.primary(r)
c=['key','date','r9','last_year','normal','season_full','season_half']; j=st.merge(r[c],on=['key','date'],suffixes=('','_n')); b=(j.date.dt.to_period('M')+12).astype(str); j=j[(b>='2022-01')&(b<='2026-11')&j.y.notna()&j.r9.notna()]
o=pd.DataFrame({m:Sc.ape(j[m],j.y) for m in ('r9','r9_n','last_year','last_year_n','normal','normal_n')}).assign(key=j.key.to_numpy()).groupby('key').mean(); print('M12 전체 평균',o.mean().round(3).to_dict()); print(o.loc[['strawberry','onion','apple','pork','potato']].round(3).to_string())
