import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import cut10 as K, cutcmp10 as Q, cuts9 as R9, pandas as pd, numpy as np
from score7 import block_ci, block_p
w=Path('/home/user/w'); out=w/'r10'
week,month=K.load(out/'parts.csv'); s=pd.read_parquet(w/'base/series8.parquet'); car=s[s.key=='pork'].set_index('date').x.sort_index(); fc=K.carcass_fc(out,'pork')
r=pd.read_parquet(out/'cut10_2026-11.parquet')
t,kept=Q.compare(r,month,car,fc[['m0','m1']]); c=pd.read_csv(out/'cutcmp10.csv')
print('cutcmp 재현 최대차',(t.drop(columns=['view','part','c10_years','c10_avg9_years']).to_numpy(float)-c.drop(columns=['view','part','c10_years','c10_avg9_years']).to_numpy(float)).__abs__().max())
# 직접 MAPE
k=pd.read_parquet(out/'cutcmp10_pred.parquet')
for v,g in k.groupby('view'):
    g5=g[g.part.isin(K.FIVE)]; print(v,'n',len(g5),{m:round(np.abs(np.exp(g5[m]-g5.actual)-1).mean()*100,4) for m in('avg9','c10','ecm','c10_avg9','avg9_knows_month')},'발행일 분포',g5.date.dt.day.value_counts().head(6).to_dict())
    x=month.stack().rename('m').reset_index(); x.columns=['k','part','m']; x['goal']=x.k.astype(str); z=g.merge(x,on=['part','goal']); print(' actual==month',np.abs(z.actual-z.m).max())
# 9차 원래 경락가 예측으로 avg9
e9=R9.carcass(w/'r9','experts9.parquet','pork')
p9=pd.read_csv(w/'r9/cuts9_pred.csv'); p9=p9[(p9.species=='pork')&(p9.stage=='도매(부분육)')]
print('cuts9 저장본 말일/23 5부위 avg9', {b:round((np.abs(np.exp(g.avg9-g.actual)-1)*100).mean(),3) for b,g in p9[p9.target.between('2022-01','2026-11')].groupby('base_day')}, p9.part.unique())
for name,day in (('10차 경락가 전망',fc[['m0','m1']]),('9차 경락가 전망',e9[['m0','m1']])):
    for b in (31,30,23):
        q=Q.avg9(month[K.FIVE],car,day,b); q=q[q.target.between('2022-01','2026-11')]; e=np.abs(np.exp(q.avg9-q.actual)-1)*100
        j=q.merge(p9[p9.base_day==(31 if b==31 else 23)],on=['part','target'],suffixes=('','_9'))
        print(name,b,len(q),q.target.nunique(),round(e.mean(),4),'실제값 차이 최대 %',round((np.abs(np.expm1(j.actual-j.actual_9))*100).max(),3) if b!=30 else '','avg9 차이 평균 %',round((np.abs(np.expm1(j.avg9-j.avg9_9))*100).mean(),3) if b!=30 else '')
        if b!=31:
            z=k[(k.view==('23일' if b==23 else '말일'))&k.part.isin(K.FIVE)].merge(q[['part','target','avg9']].rename(columns={'target':'goal','avg9':'a'}),on=['part','goal'])
            d=(np.abs(np.expm1(z.c10-z.actual))-np.abs(np.expm1(z.a-z.actual))).to_numpy()*100
            print('   c10-avg9',round(d.mean(),3),[round(v,3) for v in block_ci(z.goal.to_numpy(),d)],'p',round(block_p(z.goal.to_numpy(),d),4), 'year',(pd.Series(d).groupby(z.goal.str[:4].to_numpy()).mean()<0).sum())
# 말일 규칙: avg9는 day<=30, cut10은 마지막 거래일
pick=lambda b: pd.Series(fc.index,fc.index)[fc.index.day<=b].groupby(fc.index[fc.index.day<=b].to_period('M')).max()
print('30일 상한 때문에 하루 이상 앞선 날을 쓴 달',(pick(30)['2021-12':'2026-10']!=pick(31)['2021-12':'2026-10']).sum())
goal=set(k.goal); print('채점 달',len(goal),'빠진 달',sorted(set(map(str,pd.period_range('2022-01','2026-11',freq='M')))-goal))
print(fc.index[(fc.index>='2026-01-01')].size, e9.index.max())
