from common import *
h=copy('L2'); e=E.Engine(h,at('2027-01-25')); p=e.store.read('parts'); w=p[p.series.str.startswith('pork|')&p.series.str.endswith('|W')]; l=w[w.day==w.day.max()]
for d in ('2026-12-21','2026-12-28','2027-01-04','2027-01-11'): e.store.add('parts',l.assign(day=d)[['series','day','value','extra']],'2027-01-25T09:00:00+09:00')
s=pd.read_parquet('s.parquet'); k=s[s.key.isin(['pork','beef'])]; day=pd.bdate_range('2026-12-29','2027-01-29'); s2=pd.concat([k,*[pd.DataFrame({'key':a,'date':day,'x':g.sort_values('date').x.iloc[-1],'heads':g.heads.median()}) for a,g in k.groupby('key')]])
ids=[]
for today,have in (('2027-01-25','2027-01-21'),('2027-01-26','2027-01-25')):
    e=E.Engine(h,at(today)); r=[x for x in e.cuts(s2[s2.date<=have]) if x['basis']=='23일 기준']; n=e.forecasts.append(r); print(today,'경락가',have,'까지 → 23일 기준',len(r),'새로 기록',n,r[0]['observed_at'],r[0]['forecast_id'])
# 말일을 건너뜀
for today in ('2027-01-30','2027-01-31','2027-02-01'):
    e=E.Engine(h,at(today)); print(today,sorted({x['basis'] for x in e.cuts(s2[s2.date<today])}))
